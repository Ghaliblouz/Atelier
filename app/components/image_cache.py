"""
Persistent image URL cache + parallel batch fetcher.

Why:
  - SerpApi calls take ~1-2 s each. Sequential fetching for 8+ cards per
    section makes the page feel slow.
  - Streamlit's @st.cache_data resets on app restart; a JSON file on disk
    survives restarts so already-fetched URLs are instant.

Usage:
    from app.components.image_cache import get_image, prefetch_images

    # Single item (returns None if SerpApi is unavailable)
    url = get_image("Arrow Men Blue Shirt")

    # Parallel batch — call before rendering cards so all fetches happen
    # concurrently in the background
    prefetch_images(["Arrow Men Blue Shirt", "Levis Jeans", ...])
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_CACHE_FILE = Path(__file__).resolve().parents[2] / "models" / "image_cache.json"
_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Disk cache helpers
# ---------------------------------------------------------------------------

def _load_disk_cache() -> dict[str, str | None]:
    if _CACHE_FILE.exists():
        try:
            with open(_CACHE_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_disk_cache(cache: dict) -> None:
    _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(_CACHE_FILE, "w") as f:
        json.dump(cache, f)


# In-process memory mirror (avoids hitting disk on every card).
# Only successful URLs are loaded from disk; nulls are not persisted so that
# failed lookups are retried in a future session.
_mem_cache: dict[str, str | None] = {
    k: v for k, v in _load_disk_cache().items() if v is not None
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_image(product_name: str) -> str | None:
    """
    Return a product image URL for `product_name`.

    Checks memory → disk → SerpApi, in that order.
    Persists new results to disk for future sessions.
    """
    if product_name in _mem_cache:
        return _mem_cache[product_name]

    # Fetch from SerpApi
    url: str | None = None
    try:
        from src.llm import fetch_image_url
        url = fetch_image_url(product_name)
    except Exception:
        pass

    with _lock:
        _mem_cache[product_name] = url
        if url is not None:
            # Only persist successful URLs — nulls are retried next session
            try:
                _save_disk_cache({k: v for k, v in _mem_cache.items() if v is not None})
            except Exception:
                pass

    return url


def is_cached(name: str) -> bool:
    """Return True if `name` already has an entry in the in-memory cache."""
    return name in _mem_cache


def prefetch_images(names: list[str], max_workers: int = 6) -> None:
    """
    Fire-and-forget parallel prefetch for a list of product names.

    Already-cached names are skipped instantly; uncached names are fetched
    concurrently so the page renders before all images arrive.
    """
    to_fetch = [n for n in names if n not in _mem_cache]
    if not to_fetch:
        return

    def _fetch(name: str) -> None:
        get_image(name)  # side-effect: populates _mem_cache

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_fetch, n): n for n in to_fetch}
        for _ in as_completed(futures):
            pass  # results stored in _mem_cache by _fetch
