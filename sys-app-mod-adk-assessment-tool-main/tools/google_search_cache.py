"""
GoogleSearchTool wrapper with caching, batching, and retry/backoff.
"""

from __future__ import annotations

import time
import random
from typing import Any, Callable, Dict, Optional

from google.adk.tools.google_search_tool import GoogleSearchTool

from config.settings import AppConfig
from tools.cache_utils import get_cached_value, set_cached_value


class GoogleSearchCache:
    def __init__(self, config: AppConfig) -> None:
        self.tool = GoogleSearchTool()
        self.cache_dir = f"{config.cache_dir}/google_search"
        self.max_retries = max(1, config.max_retries)
        self.request_count = 0
        self.cache_hits = 0
        self.cache_misses = 0

    def _invoke_tool(self, query: str) -> Any:
        if hasattr(self.tool, "run"):
            return self.tool.run(query)
        if callable(self.tool):
            return self.tool(query)
        raise RuntimeError("GoogleSearchTool does not expose a callable interface")

    def search(self, query: str) -> Dict[str, Any]:
        key = f"google:{query}"
        cached = get_cached_value(self.cache_dir, key)
        if cached:
            self.cache_hits += 1
            return cached.get("data", {"query": query, "results": []})

        self.cache_misses += 1
        for attempt in range(1, self.max_retries + 1):
            try:
                result = self._invoke_tool(query)
                self.request_count += 1
                payload = {"query": query, "results": result}
                set_cached_value(self.cache_dir, key, payload, ttl_seconds=14 * 24 * 3600, is_negative=False)
                return payload
            except Exception:
                if attempt >= self.max_retries:
                    negative = {"query": query, "results": []}
                    set_cached_value(self.cache_dir, key, negative, ttl_seconds=2 * 24 * 3600, is_negative=True)
                    return negative
                backoff = 2 ** (attempt - 1) + random.uniform(0.0, 0.3)
                time.sleep(backoff)
        return {"query": query, "results": []}

    def search_batch(
        self,
        queries: list[str],
        progress_cb: Optional[Callable[[int], None]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        results: Dict[str, Dict[str, Any]] = {}
        for query in queries:
            results[query] = self.search(query)
            if progress_cb:
                progress_cb(1)
        return results
