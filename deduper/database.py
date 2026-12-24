"""
Database module for the deduper service.
Handles SQLAlchemy models and pgvector integration.
"""

import uuid
import hashlib
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from typing import Optional, List, Tuple

from sqlalchemy import (
    BigInteger,
    Column,
    DateTime,
    Index,
    Integer,
    String,
    Text,
    case,
    create_engine,
    delete,
    func,
    select,
    text,
)
from sqlalchemy.orm import sessionmaker, declarative_base, Session
from sqlalchemy.dialects.postgresql import UUID, insert as postgresql_insert
from pgvector.sqlalchemy import Vector

from config import get_settings

# Get settings
settings = get_settings()


def _get_tz():
    return ZoneInfo(settings.timezone)


def _now():
    return datetime.now(_get_tz())


def _naive_now():
    return datetime.now(_get_tz()).replace(tzinfo=None)

# Create engine
engine = create_engine(
    settings.database_url,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
    echo=settings.log_level == "debug"
)

# Create session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Base class for models
Base = declarative_base()


class ArticleEmbedding(Base):
    """
    SQLAlchemy model for article embeddings.
    Stores vector representations of articles for similarity search.
    """
    __tablename__ = "article_embeddings"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    miniflux_entry_id = Column(BigInteger, unique=True, nullable=False, index=True)
    feed_id = Column(Integer, nullable=False, index=True)
    embedding = Column(Vector(settings.embedding_dimensions), nullable=False)
    content_hash = Column(String(64), nullable=False, index=True)
    content = Column(Text, nullable=True)
    created_at = Column(DateTime, default=_naive_now, nullable=False, index=True)
    title = Column(String(500), nullable=True)
    
    # Create HNSW index for fast similarity search
    __table_args__ = (
        Index(
            'idx_embedding_hnsw',
            embedding,
            postgresql_using='hnsw',
            postgresql_with={'m': 16, 'ef_construction': 64},
            postgresql_ops={'embedding': 'vector_cosine_ops'}
        ),
    )
    
    def __repr__(self):
        return f"<ArticleEmbedding(id={self.id}, entry_id={self.miniflux_entry_id}, title='{self.title[:50] if self.title else ''}...')>"


class ProcessedEntry(Base):
    """Durable processing state independent from similarity-search storage."""

    __tablename__ = "processed_entries"

    miniflux_entry_id = Column(BigInteger, primary_key=True, autoincrement=False)
    outcome = Column(String(32), nullable=False, index=True)
    matched_entry_id = Column(BigInteger, nullable=True)
    decision_path = Column(String(64), nullable=False)
    processed_at = Column(DateTime, default=_naive_now, nullable=False, index=True)


def init_database() -> None:
    """
    Initialize the database.
    Creates tables and enables pgvector extension.
    """
    # Enable pgvector extension
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.commit()
    
    # Create tables
    Base.metadata.create_all(bind=engine)
    
    # Create additional indexes
    with engine.connect() as conn:
        # Index on created_at for efficient cleanup queries
        conn.execute(text("""
            CREATE INDEX IF NOT EXISTS idx_created_at 
            ON article_embeddings (created_at DESC)
        """))
        conn.commit()


def get_db() -> Session:
    """
    Get a database session.
    Use as context manager or dependency.
    """
    return SessionLocal()


def get_db_context() -> Session:
    """Context manager for database sessions."""
    return SessionLocal()


def compute_content_hash(text: str) -> str:
    """
    Compute SHA256 hash of content for exact duplicate detection.
    
    Args:
        text: The text content to hash
        
    Returns:
        Hex digest of SHA256 hash
    """
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def find_exact_duplicate(db: Session, content_hash: str) -> Optional[ArticleEmbedding]:
    """
    Find an article with the exact same content hash.
    
    Args:
        db: Database session
        content_hash: SHA256 hash of content
        
    Returns:
        ArticleEmbedding if found, None otherwise
    """
    return db.query(ArticleEmbedding).filter(
        ArticleEmbedding.content_hash == content_hash
    ).first()


def find_similar_articles(
    db: Session,
    embedding: List[float],
    lookback_days: int,
    limit: int = 5
) -> List[Tuple[ArticleEmbedding, float]]:
    """
    Find similar articles using cosine similarity via pgvector.
    
    Args:
        db: Database session
        embedding: Vector embedding to compare
        lookback_days: How many days back to search
        limit: Maximum number of results
        
    Returns:
        List of tuples (ArticleEmbedding, similarity_score)
    """
    cutoff_date = _naive_now() - timedelta(days=lookback_days)
    
    # Use cosine distance operator (<=>) from pgvector
    # For normalized vectors, cosine similarity = 1 - cosine distance
    query = (
        select(
            ArticleEmbedding,
            (1 - ArticleEmbedding.embedding.cosine_distance(embedding)).label('similarity')
        )
        .where(ArticleEmbedding.created_at > cutoff_date)
        .order_by(ArticleEmbedding.embedding.cosine_distance(embedding))
        .limit(limit)
    )
    
    results = db.execute(query).all()
    return [(row.ArticleEmbedding, float(row.similarity)) for row in results]


def store_embedding(
    db: Session,
    miniflux_entry_id: int,
    feed_id: int,
    embedding: List[float],
    content: str,
    title: Optional[str] = None
) -> ArticleEmbedding:
    """
    Store a new article embedding in the database.
    
    Args:
        db: Database session
        miniflux_entry_id: Miniflux entry ID
        feed_id: Miniflux feed ID
        embedding: Vector embedding
        content: Article content (for hash computation)
        title: Article title (for debugging)
        
    Returns:
        Created ArticleEmbedding
    """
    content_hash = compute_content_hash(content)
    
    article_embedding = ArticleEmbedding(
        miniflux_entry_id=miniflux_entry_id,
        feed_id=feed_id,
        embedding=embedding,
        content_hash=content_hash,
        content=content[:1500] if content else None,
        title=title[:500] if title else None
    )
    
    db.add(article_embedding)
    db.flush()
    db.refresh(article_embedding)
    
    return article_embedding


def embedding_exists(db: Session, miniflux_entry_id: int) -> bool:
    """
    Check if an embedding already exists for a Miniflux entry.
    
    Args:
        db: Database session
        miniflux_entry_id: Miniflux entry ID
        
    Returns:
        True if embedding exists, False otherwise
    """
    return db.query(ArticleEmbedding).filter(
        ArticleEmbedding.miniflux_entry_id == miniflux_entry_id
    ).first() is not None


def lock_entry_processing(db: Session, miniflux_entry_id: int) -> None:
    """Serialize active processing of an entry until commit or rollback.

    Negative bigint keys reserve a separate namespace for positive Miniflux IDs.
    This prevents concurrent calls, not retries after a crash before commit.
    """
    db.execute(
        text("SELECT pg_advisory_xact_lock(CAST(:key AS BIGINT))"),
        {"key": -int(miniflux_entry_id)},
    )


def entry_processed(db: Session, miniflux_entry_id: int) -> bool:
    """Return whether an entry has durable processing state."""
    return db.get(ProcessedEntry, miniflux_entry_id) is not None


def mark_entry_processed(
    db: Session,
    miniflux_entry_id: int,
    outcome: str,
    matched_entry_id: Optional[int],
    decision_path: str,
) -> ProcessedEntry:
    """Insert or update durable processing state for a Miniflux entry."""
    processed_at = _naive_now()
    statement = postgresql_insert(ProcessedEntry).values(
        miniflux_entry_id=miniflux_entry_id,
        outcome=outcome,
        matched_entry_id=matched_entry_id,
        decision_path=decision_path,
        processed_at=processed_at,
    )
    preserve_higher_precedence = (
        (
            (ProcessedEntry.outcome == "duplicate")
            & (statement.excluded.outcome != "duplicate")
        )
        | (
            (ProcessedEntry.outcome == "unique")
            & (statement.excluded.outcome == "deferred")
        )
    )
    statement = statement.on_conflict_do_update(
        index_elements=[ProcessedEntry.miniflux_entry_id],
        set_={
            "outcome": case(
                (preserve_higher_precedence, ProcessedEntry.outcome),
                else_=statement.excluded.outcome,
            ),
            "matched_entry_id": case(
                (preserve_higher_precedence, ProcessedEntry.matched_entry_id),
                else_=statement.excluded.matched_entry_id,
            ),
            "decision_path": case(
                (preserve_higher_precedence, ProcessedEntry.decision_path),
                else_=statement.excluded.decision_path,
            ),
            "processed_at": case(
                (preserve_higher_precedence, ProcessedEntry.processed_at),
                else_=statement.excluded.processed_at,
            ),
        },
    )
    db.execute(statement)
    db.flush()
    winner = (
        db.query(ProcessedEntry)
        .filter(ProcessedEntry.miniflux_entry_id == miniflux_entry_id)
        .populate_existing()
        .one()
    )
    # Resolve the row conflict BEFORE deleting: a deferred writer may have an
    # embedding that was invisible when a competing duplicate first committed.
    if winner.outcome == "duplicate":
        delete_embedding(db, miniflux_entry_id)
    return winner


def get_article_content(db: Session, miniflux_entry_id: int) -> Optional[str]:
    """
    Get the stored content for an article.
    
    Args:
        db: Database session
        miniflux_entry_id: Miniflux entry ID
        
    Returns:
        Stored content string or None if not found
    """
    article = db.query(ArticleEmbedding).filter(
        ArticleEmbedding.miniflux_entry_id == miniflux_entry_id
    ).first()
    return article.content if article else None


def delete_embedding(db: Session, miniflux_entry_id: int) -> int:
    """
    Delete a stored embedding by Miniflux entry ID.

    Args:
        db: Database session
        miniflux_entry_id: Miniflux entry ID

    Returns:
        Number of deleted rows
    """
    result = db.execute(
        delete(ArticleEmbedding).where(
            ArticleEmbedding.miniflux_entry_id == miniflux_entry_id
        )
    )
    return result.rowcount or 0


def cleanup_old_embeddings(db: Session, days: int) -> int:
    """
    Delete embeddings older than specified days.
    
    Args:
        db: Database session
        days: Number of days to keep
        
    Returns:
        Number of deleted records
    """
    cutoff_date = _naive_now() - timedelta(days=days)
    
    result = db.execute(
        delete(ArticleEmbedding).where(
            ArticleEmbedding.created_at < cutoff_date,
            ~ArticleEmbedding.miniflux_entry_id.in_(
                select(ProcessedEntry.miniflux_entry_id).where(ProcessedEntry.outcome == "deferred")
            ),
        )
    )
    
    db.commit()
    return result.rowcount


def cleanup_old_processed_entries(db: Session, days: int) -> int:
    """Delete processing state older than the polling safety window."""
    cutoff_date = _naive_now() - timedelta(days=days)
    result = db.execute(
        delete(ProcessedEntry).where(
            ProcessedEntry.processed_at < cutoff_date,
            ProcessedEntry.outcome != "deferred",
        )
    )
    db.commit()
    return result.rowcount or 0


def processing_state_retention_days(
    candidate_lookback_days: int,
    poll_lookback_hours: int,
) -> int:
    """Keep state beyond both candidate and poll lookback horizons."""
    poll_days = (poll_lookback_hours + 23) // 24
    return max(candidate_lookback_days + 2, poll_days + 1)


def get_processed_entry_stats(db: Session) -> dict:
    """Return processing-state totals grouped by outcome."""
    outcome_rows = (
        db.query(ProcessedEntry.outcome, func.count(ProcessedEntry.miniflux_entry_id))
        .group_by(ProcessedEntry.outcome)
        .all()
    )
    by_outcome = {outcome: int(count) for outcome, count in outcome_rows}
    return {
        "processed_entries_total": sum(by_outcome.values()),
        "processed_entries_by_outcome": by_outcome,
    }


def vacuum_analyze(db: Session) -> None:
    """
    Run VACUUM ANALYZE on the database for performance.
    Note: This requires a separate connection as it can't run in a transaction.
    """
    # Close current session and run vacuum
    db.close()
    
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        conn.execute(text("VACUUM ANALYZE article_embeddings"))


def get_stats(db: Session) -> dict:
    """
    Get database statistics.
    
    Returns:
        Dictionary with statistics
    """
    total_count = db.query(ArticleEmbedding).count()
    
    cutoff_date = _naive_now() - timedelta(days=settings.lookback_days)
    recent_count = db.query(ArticleEmbedding).filter(
        ArticleEmbedding.created_at > cutoff_date
    ).count()
    
    return {
        "total_embeddings": total_count,
        "recent_embeddings": recent_count,
        "lookback_days": settings.lookback_days,
        **get_processed_entry_stats(db),
    }
