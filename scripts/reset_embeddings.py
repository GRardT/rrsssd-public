#!/usr/bin/env python3
"""
Clean slate script: Truncates the article_embeddings table.
Run this before starting the deduper with a new embedding model.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deduper"))

from config import get_settings
from database import engine
from sqlalchemy import text

settings = get_settings()

def truncate_embeddings():
    """Truncate the article_embeddings table."""
    print(f"Connecting to database: {settings.database_url.split('@')[1]}")
    
    with engine.connect() as conn:
        conn.execute(text("TRUNCATE TABLE article_embeddings RESTART IDENTITY CASCADE"))
        conn.commit()
        
    print("✓ article_embeddings table truncated successfully")

if __name__ == "__main__":
    confirm = input("This will DELETE all embeddings. Continue? [y/N]: ")
    if confirm.lower() != 'y':
        print("Aborted.")
        sys.exit(1)
    
    truncate_embeddings()
    print("\nClean slate ready. Restart deduper to rebuild embeddings with new model.")
