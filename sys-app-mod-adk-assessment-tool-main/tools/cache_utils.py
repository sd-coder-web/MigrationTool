"""
Cache utilities for remediation consultant tooling.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Optional


def _hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _cache_path(cache_dir: str, key: str) -> Path:
    hashed = _hash_key(key)
    return Path(cache_dir) / f"{hashed}.json"


def get_cached_value(cache_dir: str, key: str) -> Optional[dict[str, Any]]:
    path = _cache_path(cache_dir, key)
    if not path.exists():
        return None

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        stored_at = float(payload.get("stored_at", 0))
        ttl = float(payload.get("ttl_seconds", 0))
        if stored_at <= 0 or ttl <= 0:
            return None
        if time.time() - stored_at > ttl:
            try:
                path.unlink()
            except Exception:
                pass
            return None
        return payload
    except Exception:
        return None


def set_cached_value(
    cache_dir: str,
    key: str,
    data: Any,
    ttl_seconds: int,
    is_negative: bool = False,
) -> None:
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    path = _cache_path(cache_dir, key)
    payload = {
        "stored_at": time.time(),
        "ttl_seconds": ttl_seconds,
        "is_negative": is_negative,
        "data": data,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def clear_cache_dir(cache_dir: Optional[str] = None) -> None:
    cache_dir = cache_dir or os.getenv("CACHE_DIR", "./cache")
    if not os.path.exists(cache_dir):
        return
    shutil.rmtree(cache_dir, ignore_errors=True)
