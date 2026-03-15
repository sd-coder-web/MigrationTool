"""
NVD API client with caching, batching, and retry/backoff.
"""

from __future__ import annotations

import json
import logging
import time
import random
from typing import Any, Callable, Dict, Optional
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from config.settings import AppConfig
from tools.cache_utils import get_cached_value, set_cached_value

logger = logging.getLogger(__name__)


class NvdApiClient:
    def __init__(self, config: AppConfig) -> None:
        self.api_key = config.nvd_api_token
        self.cache_dir = f"{config.cache_dir}/nvd"
        self.timeout = config.request_timeout
        self.max_retries = max(1, config.max_retries)
        self.min_interval_seconds = 0.5 if self.api_key else 6.0
        self._last_request_time = 0.0
        self.request_count = 0
        self.cache_hits = 0
        self.cache_misses = 0

    def _throttle(self) -> None:
        elapsed = time.time() - self._last_request_time
        if elapsed < self.min_interval_seconds:
            time.sleep(self.min_interval_seconds - elapsed)

    def _build_request(self, url: str) -> Request:
        headers = {
            "Accept": "application/json",
        }
        if self.api_key:
            headers["apiKey"] = self.api_key
        return Request(url, headers=headers)

    def _request_with_retry(self, url: str) -> Optional[Dict[str, Any]]:
        for attempt in range(1, self.max_retries + 1):
            try:
                self._throttle()
                request = self._build_request(url)
                with urlopen(request, timeout=self.timeout) as response:
                    self._last_request_time = time.time()
                    self.request_count += 1
                    payload = json.loads(response.read().decode("utf-8"))
                    return payload
            except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
                if attempt >= self.max_retries:
                    logger.warning("NVD request failed after retries: %s", exc)
                    return None
                backoff = 2 ** (attempt - 1) + random.uniform(0.0, 0.3)
                time.sleep(backoff)
        return None

    def fetch_cve(self, cve_id: str) -> Dict[str, Any]:
        key = f"nvd:{cve_id}"
        cached = get_cached_value(self.cache_dir, key)
        if cached:
            self.cache_hits += 1
            return cached.get("data", {"found": False})

        self.cache_misses += 1
        url = f"https://services.nvd.nist.gov/rest/json/cves/2.0?cveId={cve_id}"
        payload = self._request_with_retry(url)
        if not payload:
            set_cached_value(self.cache_dir, key, {"found": False}, ttl_seconds=86400, is_negative=True)
            return {"found": False}

        vulnerabilities = payload.get("vulnerabilities", [])
        if not vulnerabilities:
            set_cached_value(self.cache_dir, key, {"found": False}, ttl_seconds=86400, is_negative=True)
            return {"found": False}

        cve_data = vulnerabilities[0].get("cve", {})
        description = ""
        for desc in cve_data.get("descriptions", []) or []:
            if desc.get("lang") == "en":
                description = desc.get("value", "")
                break

        cvss_score = None
        cvss_vector = None
        metrics = cve_data.get("metrics", {}) or {}
        for key_name in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
            metric_list = metrics.get(key_name) or []
            if metric_list:
                metric = metric_list[0].get("cvssData", {})
                cvss_score = metric.get("baseScore")
                cvss_vector = metric.get("vectorString")
                break

        references = [ref.get("url") for ref in cve_data.get("references", []) or [] if ref.get("url")]
        weaknesses = cve_data.get("weaknesses", []) or []
        cwe_ids = []
        for weakness in weaknesses:
            for desc in weakness.get("description", []) or []:
                value = desc.get("value", "")
                if value.startswith("CWE-"):
                    cwe_ids.append(value)

        result = {
            "found": True,
            "cve_id": cve_id,
            "description": description,
            "cvss_score": cvss_score,
            "cvss_vector": cvss_vector,
            "references": references,
            "cwe_ids": list(dict.fromkeys(cwe_ids)),
        }
        set_cached_value(self.cache_dir, key, result, ttl_seconds=7 * 24 * 3600, is_negative=False)
        return result

    def fetch_cves_batch(
        self,
        cve_ids: list[str],
        progress_cb: Optional[Callable[[int], None]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        results: Dict[str, Dict[str, Any]] = {}
        for cve_id in cve_ids:
            results[cve_id] = self.fetch_cve(cve_id)
            if progress_cb:
                progress_cb(1)
        return results
