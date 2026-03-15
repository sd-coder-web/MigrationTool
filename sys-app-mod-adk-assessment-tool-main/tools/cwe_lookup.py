"""
CWE lookup helper with lightweight keyword mapping and caching.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

from tools.cache_utils import get_cached_value, set_cached_value

_CWE_KEYWORD_MAP = {
    "sql injection": "CWE-89",
    "path traversal": "CWE-22",
    "command injection": "CWE-77",
    "code injection": "CWE-94",
    "deserialization": "CWE-502",
    "hardcoded": "CWE-798",
    "hardcoded credential": "CWE-798",
    "hardcoded password": "CWE-259",
    "hardcoded api key": "CWE-798",
    "insecure yaml": "CWE-502",
    "insecure deserialization": "CWE-502",
    "xxe": "CWE-611",
    "ssrf": "CWE-918",
    "xss": "CWE-79",
    "csrf": "CWE-352",
    "open redirect": "CWE-601",
    "file inclusion": "CWE-98",
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _extract_cwe_id(text: str) -> Optional[str]:
    match = re.search(r"CWE-\d+", text or "", re.IGNORECASE)
    return match.group(0).upper() if match else None


def lookup_cwe(
    finding_title: str,
    finding_type: str = "",
    description: str = "",
    cache_dir: str = "./cache/cwe",
) -> Dict[str, Any]:
    key = f"cwe:{finding_title}:{finding_type}:{description}"
    cached = get_cached_value(cache_dir, key)
    if cached:
        return cached.get("data", {"found": False})

    cwe_id = _extract_cwe_id(finding_title) or _extract_cwe_id(finding_type) or _extract_cwe_id(description)
    text = " ".join([finding_title, finding_type, description])
    normalized = _normalize(text)

    if not cwe_id:
        for keyword, mapped in _CWE_KEYWORD_MAP.items():
            if keyword in normalized:
                cwe_id = mapped
                break

    if not cwe_id:
        result = {"found": False}
        set_cached_value(cache_dir, key, result, ttl_seconds=7 * 24 * 3600, is_negative=True)
        return result

    result = {
        "found": True,
        "cwe_id": cwe_id,
        "references": [
            f"https://cwe.mitre.org/data/definitions/{cwe_id.split('-')[1]}.html",
            "https://owasp.org/www-community/", 
        ],
    }
    set_cached_value(cache_dir, key, result, ttl_seconds=30 * 24 * 3600, is_negative=False)
    return result
