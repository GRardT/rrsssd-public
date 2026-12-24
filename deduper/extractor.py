"""
Text extraction module for the deduper service.
Handles article content extraction using trafilatura.
"""

import logging
import time
from typing import Optional
import trafilatura
from trafilatura.settings import use_config

from config import get_settings

# Get settings
settings = get_settings()

# Setup logging
logger = logging.getLogger(__name__)

# Configure trafilatura
trafilatura_config = use_config()
trafilatura_config.set("DEFAULT", "DOWNLOAD_TIMEOUT", str(settings.extraction_timeout))
trafilatura_config.set("DEFAULT", "USER_AGENT", settings.user_agent)


def extract_article_text(url: str, html_fallback: Optional[str] = None) -> str:
    """
    Extract article text from URL or HTML fallback.
    
    First attempts to fetch and extract from the URL directly.
    If that fails, falls back to extracting from provided HTML.
    
    Args:
        url: Article URL to fetch
        html_fallback: Optional HTML content from Miniflux as fallback
        
    Returns:
        Extracted and cleaned text, or empty string if extraction fails
    """
    extracted_text = ""
    
    # Try fetching from URL first
    try:
        logger.debug(f"Attempting to fetch article from URL: {url}")
        
        downloaded = trafilatura.fetch_url(
            url,
            config=trafilatura_config
        )
        
        if downloaded:
            extracted_text = trafilatura.extract(
                downloaded,
                include_comments=False,
                include_tables=False,
                include_images=False,
                include_links=False,
                deduplicate=True,
                config=trafilatura_config
            ) or ""
            
            if extracted_text and len(extracted_text) >= settings.min_text_length:
                logger.debug(f"Successfully extracted {len(extracted_text)} chars from URL")
                return _clean_text(extracted_text)
            else:
                logger.debug(f"URL extraction yielded insufficient text ({len(extracted_text)} chars)")
        else:
            logger.debug(f"Failed to download from URL: {url}")
            
    except Exception as e:
        logger.warning(f"Error fetching from URL {url}: {e}")
    
    # Fallback to HTML content from Miniflux
    if html_fallback:
        try:
            logger.debug("Attempting extraction from HTML fallback")
            
            extracted_text = trafilatura.extract(
                html_fallback,
                include_comments=False,
                include_tables=False,
                include_images=False,
                include_links=False,
                deduplicate=True,
                config=trafilatura_config
            ) or ""
            
            if extracted_text and len(extracted_text) >= settings.min_text_length:
                logger.debug(f"Successfully extracted {len(extracted_text)} chars from HTML fallback")
                return _clean_text(extracted_text)
            else:
                logger.debug(f"HTML fallback extraction yielded insufficient text ({len(extracted_text)} chars)")
                
        except Exception as e:
            logger.warning(f"Error extracting from HTML fallback: {e}")
    
    # If we got some text but it's too short, return it anyway
    # The caller can decide what to do with it
    if extracted_text:
        return _clean_text(extracted_text)
    
    logger.warning(f"All extraction methods failed for URL: {url}")
    return ""


def extract_from_html(html_content: str) -> str:
    """
    Extract text from HTML content.
    
    Args:
        html_content: Raw HTML content
        
    Returns:
        Extracted and cleaned text
    """
    if not html_content or not html_content.strip():
        return ""
    
    try:
        extracted = trafilatura.extract(
            html_content,
            include_comments=False,
            include_tables=False,
            include_images=False,
            include_links=False,
            deduplicate=True,
            config=trafilatura_config
        ) or ""
        
        return _clean_text(extracted)
        
    except Exception as e:
        logger.warning(f"Error extracting from HTML: {e}")
        return ""


def _clean_text(text: str) -> str:
    """
    Clean extracted text.
    
    Args:
        text: Raw extracted text
        
    Returns:
        Cleaned text
    """
    if not text:
        return ""
    
    # Strip whitespace
    text = text.strip()
    
    # Normalize whitespace (multiple spaces/newlines to single)
    import re
    text = re.sub(r'\s+', ' ', text)
    
    # Limit length for embedding
    if len(text) > settings.max_text_length:
        text = text[:settings.max_text_length]
        logger.debug(f"Text truncated to {settings.max_text_length} characters")
    
    return text


def generate_fallback_text(title: str, content_html: str) -> str:
    """
    Generate fallback text when full extraction fails.
    Uses title + beginning of HTML content.
    
    Args:
        title: Article title
        content_html: HTML content from Miniflux
        
    Returns:
        Combined fallback text
    """
    fallback_parts = []
    
    if title:
        fallback_parts.append(title.strip())
    
    if content_html:
        # Extract text from HTML, limited to 500 chars
        html_text = extract_from_html(content_html)
        if html_text:
            fallback_parts.append(html_text[:500])
    
    return " ".join(fallback_parts)


class RateLimiter:
    """
    Simple rate limiter for HTTP requests.
    Ensures delays between full-text fetches to be respectful to websites.
    """
    
    def __init__(self, delay_ms: int):
        """
        Initialize rate limiter.
        
        Args:
            delay_ms: Minimum delay between requests in milliseconds
        """
        self.delay_ms = delay_ms
        self.last_request_time: Optional[float] = None
    
    def wait(self):
        """Wait if necessary to maintain rate limit."""
        if self.delay_ms <= 0:
            return
        
        current_time = time.time()
        
        if self.last_request_time is not None:
            elapsed_ms = (current_time - self.last_request_time) * 1000
            remaining_ms = self.delay_ms - elapsed_ms
            
            if remaining_ms > 0:
                sleep_seconds = remaining_ms / 1000
                logger.debug(f"Rate limiting: sleeping {sleep_seconds:.3f}s")
                time.sleep(sleep_seconds)
        
        self.last_request_time = time.time()


# Global rate limiter instance
_rate_limiter: Optional[RateLimiter] = None


def get_rate_limiter() -> RateLimiter:
    """
    Get or create the global rate limiter.
    
    Returns:
        RateLimiter instance
    """
    global _rate_limiter
    if _rate_limiter is None:
        _rate_limiter = RateLimiter(settings.fetch_delay_ms)
    return _rate_limiter


def rate_limited_extract(url: str, html_fallback: Optional[str] = None) -> str:
    """
    Extract article text with rate limiting.
    
    Args:
        url: Article URL
        html_fallback: Optional HTML fallback
        
    Returns:
        Extracted text
    """
    limiter = get_rate_limiter()
    limiter.wait()
    
    return extract_article_text(url, html_fallback)
