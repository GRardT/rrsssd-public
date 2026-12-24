"""
Miniflux API client wrapper for the deduper service.
Provides methods to interact with Miniflux with retry logic.
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from zoneinfo import ZoneInfo

import miniflux
from tenacity import (
    retry, stop_after_attempt, wait_exponential, retry_if_exception_type
)

from config import get_settings

# Get settings
settings = get_settings()

# Setup logging
logger = logging.getLogger(__name__)


@dataclass
class Entry:
    """Represents a Miniflux entry/article."""
    id: int
    title: str
    url: str
    content: str
    feed_id: int
    feed_title: str
    status: str  # "unread" or "read"
    published_at: Optional[str] = None
    author: Optional[str] = None
    
    @property
    def is_unread(self) -> bool:
        """Check if entry is unread."""
        return self.status == "unread"


class MinifluxClient:
    """
    Wrapper around the official miniflux Python client.
    Provides retry logic and convenient methods.
    """
    
    def __init__(self, base_url: str, api_key: str):
        """
        Initialize the Miniflux client.
        
        Args:
            base_url: Miniflux instance URL
            api_key: API key for authentication
        """
        self.base_url = base_url
        self.api_key = api_key
        
        if not api_key or api_key == "your-api-token-here":
            logger.error("Miniflux API key not configured properly")
            raise ValueError("Miniflux API key is required")
        
        try:
            self.client = miniflux.Client(base_url, api_key=api_key)
            logger.info(f"Miniflux client initialized: {base_url}")
        except Exception as e:
            logger.error(f"Failed to initialize Miniflux client: {e}")
            raise
    
    @retry(
        retry=retry_if_exception_type((miniflux.ClientError, ConnectionError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True
    )
    def get_unread_entries(self, limit: int = 100) -> List[Entry]:
        """
        Get unread entries from Miniflux.
        
        Args:
            limit: Maximum number of entries to fetch
            
        Returns:
            List of Entry objects
        """
        try:
            # Fetch entries with status=unread, ordered by oldest first
            response = self.client.get_entries(
                status="unread",
                direction="asc",  # Oldest first to preserve original
                limit=limit
            )
            
            entries = response.get("entries", [])
            
            result = []
            for entry_data in entries:
                entry = self._parse_entry(entry_data)
                if entry:
                    result.append(entry)
            
            logger.debug(f"Fetched {len(result)} unread entries")
            return result
            
        except miniflux.ClientError as e:
            logger.error(f"Miniflux API error fetching entries: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error fetching entries: {e}")
            raise

    @retry(
        retry=retry_if_exception_type((miniflux.ClientError, ConnectionError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True
    )
    def get_entries_by_status(
        self,
        status: str,
        limit: int = 100,
        offset: int = 0,
        direction: str = "desc",
    ) -> List[Entry]:
        """
        Get entries for a given status from Miniflux.

        Args:
            status: Entry status, typically "read" or "unread"
            limit: Maximum number of entries to fetch in one page
            offset: Offset into the result set
            direction: Sort direction, "desc" for newest-first or "asc" for oldest-first

        Returns:
            List of Entry objects
        """
        try:
            response = self.client.get_entries(
                status=status,
                direction=direction,
                limit=limit,
                offset=offset,
            )

            entries = response.get("entries", [])
            result = []
            for entry_data in entries:
                entry = self._parse_entry(entry_data)
                if entry:
                    result.append(entry)

            logger.debug(
                f"Fetched {len(result)} {status} entries "
                f"(offset={offset}, limit={limit}, direction={direction})"
            )
            return result

        except miniflux.ClientError as e:
            logger.error(f"Miniflux API error fetching {status} entries: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error fetching {status} entries: {e}")
            raise

    def get_recent_entries(
        self,
        lookback_hours: int,
        page_size: int = 100,
        statuses: Optional[List[str]] = None
    ) -> List[Entry]:
        """
        Fetch read and unread entries from the last N hours.

        Args:
            lookback_hours: Window size in hours
            page_size: Number of entries to fetch per Miniflux API call
            statuses: Entry statuses to include

        Returns:
            Sorted list of entries within the lookback window
        """
        statuses = statuses or ["unread", "read"]
        tz = ZoneInfo(get_settings().timezone)
        cutoff = datetime.now(tz) - timedelta(hours=lookback_hours)
        collected: List[Entry] = []

        for status in statuses:
            offset = 0
            pages_fetched = 0
            while True:
                page = self.get_entries_by_status(
                    status=status,
                    limit=page_size,
                    offset=offset,
                    direction="desc",
                )

                if not page:
                    break
                
                pages_fetched += 1

                reached_cutoff = False
                for entry in page:
                    if self._published_at_within_window(entry.published_at, cutoff):
                        collected.append(entry)
                    else:
                        reached_cutoff = True

                if reached_cutoff:
                    logger.debug(
                        f"Reached lookback cutoff for status={status} after {pages_fetched} page(s)"
                    )
                    break

                if len(page) < page_size:
                    break

                offset += page_size

        collected.sort(
            key=lambda entry: self._published_at_sort_key(entry.published_at)
        )
        logger.info(
            f"Fetched {len(collected)} entries from the last {lookback_hours} hours "
            f"across statuses: {', '.join(statuses)}"
        )
        return collected
    
    @retry(
        retry=retry_if_exception_type((miniflux.ClientError, ConnectionError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True
    )
    def get_entry(self, entry_id: int) -> Optional[Entry]:
        """
        Get a specific entry by ID.
        
        Args:
            entry_id: Miniflux entry ID
            
        Returns:
            Entry object or None if not found
        """
        try:
            entry_data = self.client.get_entry(entry_id)
            return self._parse_entry(entry_data)
            
        except miniflux.ClientError as e:
            if "not found" in str(e).lower():
                logger.warning(f"Entry {entry_id} not found")
                return None
            logger.error(f"Miniflux API error fetching entry {entry_id}: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error fetching entry {entry_id}: {e}")
            raise
    
    @retry(
        retry=retry_if_exception_type((miniflux.ClientError, ConnectionError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True
    )
    def mark_as_read(self, entry_id: int) -> bool:
        """
        Mark an entry as read.
        
        Args:
            entry_id: Miniflux entry ID
            
        Returns:
            True if successful
        """
        try:
            self.client.update_entries([entry_id], status="read")
            logger.debug(f"Marked entry {entry_id} as read")
            return True
            
        except miniflux.ClientError as e:
            logger.error(f"Miniflux API error marking entry {entry_id} as read: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error marking entry {entry_id} as read: {e}")
            raise
    
    @retry(
        retry=retry_if_exception_type((miniflux.ClientError, ConnectionError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True
    )
    def add_label(self, entry_id: int, label: str) -> bool:
        """
        Add a label/tag to an entry.
        
        Args:
            entry_id: Miniflux entry ID
            label: Label name to add
            
        Returns:
            True if successful
        """
        if not all(
            hasattr(self.client, method)
            for method in ("get_labels", "create_label", "add_label_to_entries")
        ):
            logger.debug(
                f"Label support is not available in this Miniflux client; "
                f"skipping label '{label}' for entry {entry_id}"
            )
            return False

        try:
            # First, get or create the label
            labels = self.client.get_labels()
            label_id = None
            
            for l in labels:
                if l.get("title") == label:
                    label_id = l.get("id")
                    break
            
            if label_id is None:
                # Create the label
                new_label = self.client.create_label(label)
                label_id = new_label.get("id")
            
            # Add label to entry
            self.client.add_label_to_entries([entry_id], label_id)
            logger.debug(f"Added label '{label}' to entry {entry_id}")
            return True
            
        except miniflux.ClientError as e:
            logger.error(f"Miniflux API error adding label to entry {entry_id}: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error adding label to entry {entry_id}: {e}")
            raise
    
    @retry(
        retry=retry_if_exception_type((miniflux.ClientError, ConnectionError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True
    )
    def health_check(self) -> bool:
        """
        Check if Miniflux API is accessible.
        
        Returns:
            True if healthy
        """
        try:
            # Try to get user info as health check
            self.client.me()
            return True
        except Exception as e:
            logger.error(f"Miniflux health check failed: {e}")
            return False
    
    def _parse_entry(self, entry_data: Dict[str, Any]) -> Optional[Entry]:
        """
        Parse entry data from Miniflux API into Entry object.
        
        Args:
            entry_data: Raw entry data from API
            
        Returns:
            Entry object or None if parsing fails
        """
        try:
            return Entry(
                id=entry_data.get("id"),
                title=entry_data.get("title", ""),
                url=entry_data.get("url", ""),
                content=entry_data.get("content", ""),
                feed_id=entry_data.get("feed_id", 0),
                feed_title=entry_data.get("feed", {}).get("title", "Unknown"),
                status=entry_data.get("status", "unread"),
                published_at=entry_data.get("published_at"),
                author=entry_data.get("author")
            )
        except Exception as e:
            logger.warning(f"Failed to parse entry data: {e}")
            return None

    @staticmethod
    def _published_at_sort_key(published_at: Optional[str]) -> datetime:
        if not published_at:
            return datetime.min.replace(tzinfo=timezone.utc)
        try:
            return MinifluxClient._parse_datetime(published_at)
        except Exception:
            return datetime.min.replace(tzinfo=timezone.utc)

    @staticmethod
    def _published_at_within_window(
        published_at: Optional[str],
        cutoff: datetime
    ) -> bool:
        if not published_at:
            return True
        try:
            return MinifluxClient._parse_datetime(published_at) >= cutoff
        except Exception:
            return True

    @staticmethod
    def _parse_datetime(value: str) -> datetime:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)


# Global client instance
_client: Optional[MinifluxClient] = None


def get_miniflux_client() -> MinifluxClient:
    """
    Get or create the global Miniflux client instance.
    
    Returns:
        MinifluxClient instance
    """
    global _client
    if _client is None:
        _client = MinifluxClient(settings.miniflux_url, settings.miniflux_api_key)
    return _client


def reset_client():
    """Reset the global client instance (useful for testing)."""
    global _client
    _client = None
