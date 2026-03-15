"""
Remediation Consultant Agent

Generates human-actionable remediation guidance for security and code quality findings.
This agent does not perform code changes; it produces structured developer TODOs.
"""

from __future__ import annotations

import concurrent.futures
import logging
import threading
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools.google_search_tool import GoogleSearchTool
from litellm import completion

from config.settings import AppConfig
from rag.chroma_client import ChromaDBClient
from tools.remediation_tools import (
    collect_findings,
    aggregate_findings,
    ProgressTracker,
    AggregatedFinding,
    build_finding_key,
)
from tools.nvd_api_client import NvdApiClient
from tools.cwe_lookup import lookup_cwe
from tools.google_search_cache import GoogleSearchCache
from tools.cache_utils import get_cached_value, set_cached_value
from utils.prompt_loader import load_prompt

logger = logging.getLogger(__name__)
MAX_REFERENCE_COUNT = 5

# Rate limiting: Use a lock and timestamp to enforce minimum delay between LLM calls
_llm_call_lock = threading.Lock()
_last_llm_call_time = 0.0
MIN_LLM_CALL_INTERVAL = 3.5  # seconds between LLM API calls (17 req/min to stay under 20/min quota)


def _priority_score(severity: str, cvss_score: Optional[float]) -> float:
    base_map = {
        "CRITICAL": 9.0,
        "HIGH": 7.0,
        "MEDIUM": 5.0,
        "LOW": 3.0,
    }
    base = base_map.get(severity.upper(), 5.0)
    if cvss_score is None:
        return base
    try:
        return max(base, min(10.0, float(cvss_score)))
    except Exception:
        return base


def _format_references(refs: List[str]) -> List[str]:
    seen = set()
    ordered = []
    for ref in refs:
        if not ref or ref in seen:
            continue
        seen.add(ref)
        ordered.append(ref)
    return ordered


def _limit_references(refs: List[str], limit: int = MAX_REFERENCE_COUNT) -> List[str]:
    if not refs:
        return []
    return refs[: max(1, limit)]


def _llm_guidance(prompt: str, config: AppConfig) -> str:
    cache_key = f"remediation:llm:{hash(prompt)}"
    cache_dir = f"{config.cache_dir}/remediation_guidance"
    cached = get_cached_value(cache_dir, cache_key)
    if cached:
        cached_text = cached.get("data", "")
        if isinstance(cached_text, str) and cached_text.strip():
            return cached_text

    # Rate limit LLM API calls globally across all threads
    global _last_llm_call_time
    with _llm_call_lock:
        elapsed = time.time() - _last_llm_call_time
        if elapsed < MIN_LLM_CALL_INTERVAL:
            time.sleep(MIN_LLM_CALL_INTERVAL - elapsed)
        _last_llm_call_time = time.time()

    max_retries = max(1, config.max_retries)
    for attempt in range(1, max_retries + 1):
        try:
            response = completion(
                model=config.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=config.max_output_tokens,
                temperature=0.2,
            )
            text = response.choices[0].message.content.strip()
            if text:
                set_cached_value(cache_dir, cache_key, text, ttl_seconds=14 * 24 * 3600, is_negative=False)
                return text
        except Exception as exc:
            error_str = str(exc)
            # Check for rate limit errors
            if "429" in error_str or "RateLimitError" in error_str or "rate limit" in error_str.lower():
                # Exponential backoff for rate limits: 5s, 10s, 20s
                delay = 5 * (2 ** (attempt - 1))
                logger.warning("LLM rate limit hit (attempt %d/%d), waiting %ds: %s", attempt, max_retries, delay, exc)
                if attempt < max_retries:
                    time.sleep(delay)
                    continue
            elif attempt >= max_retries:
                logger.warning("LLM remediation generation failed after retries: %s", exc)
                break
            else:
                delay = 2 ** (attempt - 1)
                time.sleep(delay)
    return "1) Review the issue context and affected code paths\n2) Apply secure coding best practices to mitigate the risk\n3) Add tests or validation to prevent regressions"


def _build_llm_prompt(finding: AggregatedFinding, sources: List[str], reference_text: str) -> str:
    base = load_prompt("remediation_consultant_agent.txt")
    if not base:
        raise RuntimeError("Missing prompt: remediation_consultant_agent.txt")
    identifiers = " | ".join([i for i in [finding.cve_id, finding.cwe_id, finding.finding_type] if i])
    return (
        f"{base}\n\n"
        f"FINDING_TITLE: {finding.title}\n"
        f"SEVERITY: {finding.severity}\n"
        f"IDENTIFIERS: {identifiers}\n"
        f"DESCRIPTION: {finding.description}\n"
        f"SOURCES: {reference_text}\n"
        "\nReturn steps as:\n1) ...\n2) ..."
    )


def _process_single_cve_finding(
    finding: AggregatedFinding,
    cve_data: Dict[str, Any],
    config: AppConfig,
) -> Dict[str, Any]:
    """Process a single CVE finding (for parallel execution)."""
    cve_id = finding.cve_id or ""
    data = cve_data.get(cve_id, {"found": False})
    references = [f"https://nvd.nist.gov/vuln/detail/{cve_id}"] if cve_id else []
    references.extend(data.get("references", []) or [])
    if data.get("cwe_ids"):
        references.extend(
            [f"https://cwe.mitre.org/data/definitions/{cid.split('-')[1]}.html" for cid in data["cwe_ids"]]
        )
    references = _limit_references(_format_references(references))
    ref_text = "\n".join(references)
    prompt = _build_llm_prompt(finding, references, ref_text)
    guidance = _llm_guidance(prompt, config)
    return {
        "key": finding.key,
        "guidance": guidance,
        "references": references,
        "cvss_score": data.get("cvss_score"),
        "cvss_vector": data.get("cvss_vector"),
        "cwe_ids": data.get("cwe_ids", []),
        "failed": not guidance,
    }


def _process_cve_findings(
    config: AppConfig,
    findings: List[AggregatedFinding],
    tracker: ProgressTracker,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, int], int]:
    nvd_client = NvdApiClient(config)
    cve_ids = sorted({f.cve_id for f in findings if f.cve_id})
    cve_data = nvd_client.fetch_cves_batch(cve_ids)

    results: Dict[str, Dict[str, Any]] = {}
    failures = 0
    
    # Process findings in parallel with reduced workers to avoid rate limits
    # Using 3 workers to stay well under NVD's 50 req/30s limit (with built-in throttling)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        future_to_finding = {
            executor.submit(_process_single_cve_finding, finding, cve_data, config): finding
            for finding in findings
        }
        
        for future in concurrent.futures.as_completed(future_to_finding):
            try:
                result = future.result()
                key = result.pop("key")
                failed = result.pop("failed")
                if failed:
                    failures += 1
                results[key] = result
            except Exception as exc:
                logger.warning("CVE finding processing failed: %s", exc)
                failures += 1
            finally:
                tracker.update(1)

    stats = {
        "api_calls": nvd_client.request_count,
        "cache_hits": nvd_client.cache_hits,
        "cache_misses": nvd_client.cache_misses,
    }
    return results, stats, failures


def _process_single_non_cve_finding(
    finding: AggregatedFinding,
    query_results: Dict[str, Any],
    config: AppConfig,
) -> Dict[str, Any]:
    """Process a single non-CVE finding (for parallel execution)."""
    cwe_result = lookup_cwe(
        finding_title=finding.title,
        finding_type=finding.finding_type,
        description=finding.description,
        cache_dir=f"{config.cache_dir}/cwe",
    )
    cwe_id = finding.cwe_id
    if cwe_result.get("found"):
        cwe_id = cwe_id or cwe_result.get("cwe_id")

    query = f"{finding.title} remediation OWASP".strip()
    search_result = query_results.get(query, {"results": []})
    references = []
    raw_results = search_result.get("results", [])
    if isinstance(raw_results, list):
        for item in raw_results[:5]:
            if isinstance(item, dict):
                url = item.get("link") or item.get("url")
                if url:
                    references.append(url)
    if cwe_result.get("references"):
        references.extend(cwe_result.get("references", []))
    references = _limit_references(_format_references(references))
    ref_text = "\n".join(references)
    prompt = _build_llm_prompt(finding, references, ref_text)
    guidance = _llm_guidance(prompt, config)
    return {
        "key": finding.key,
        "guidance": guidance,
        "references": references,
        "cwe_ids": [cwe_id] if cwe_id else [],
        "failed": not guidance,
    }


def _process_non_cve_findings(
    config: AppConfig,
    findings: List[AggregatedFinding],
    tracker: ProgressTracker,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, int], int]:
    search_client = GoogleSearchCache(config)
    failures = 0
    results: Dict[str, Dict[str, Any]] = {}

    # Batch fetch all search results upfront
    query_map: Dict[str, str] = {}
    for finding in findings:
        query_map[finding.key] = f"{finding.title} remediation OWASP".strip()
    unique_queries = sorted(set(query_map.values()))
    query_results = search_client.search_batch(unique_queries)

    # Process findings in parallel with reduced workers to avoid LLM rate limits
    # Using 3 workers with 1.5s delay between calls = ~2 calls/sec across threads
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        future_to_finding = {
            executor.submit(_process_single_non_cve_finding, finding, query_results, config): finding
            for finding in findings
        }
        
        for future in concurrent.futures.as_completed(future_to_finding):
            try:
                result = future.result()
                key = result.pop("key")
                failed = result.pop("failed")
                if failed:
                    failures += 1
                results[key] = result
            except Exception as exc:
                logger.warning("Non-CVE finding processing failed: %s", exc)
                failures += 1
            finally:
                tracker.update(1)

    stats = {
        "api_calls": search_client.request_count,
        "cache_hits": search_client.cache_hits,
        "cache_misses": search_client.cache_misses,
    }
    return results, stats, failures


def _write_consultant_report(
    output_dir: str,
    repo_identifier: str,
    findings: List[AggregatedFinding],
    remediation: Dict[str, Dict[str, Any]],
    stats: Dict[str, Any],
) -> str:
    from pathlib import Path

    output_path = Path(output_dir) / "todos" / f"{repo_identifier}_remediation_consultant.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines: List[str] = []
    lines.append("CONSULTANT_STATISTICS:")
    for key, value in stats.items():
        lines.append(f"  - {key}: {value}")
    lines.append("")

    severity_order = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    grouped: Dict[str, List[AggregatedFinding]] = {k: [] for k in severity_order}
    for finding in findings:
        sev = finding.severity.upper()
        if sev not in grouped:
            grouped[sev] = []
        grouped[sev].append(finding)

    for severity in severity_order:
        entries = grouped.get(severity, [])
        if not entries:
            continue
        lines.append(f"{severity}_FINDINGS: {len(entries)}")
        for finding in entries:
            info = remediation.get(finding.key, {})
            references = info.get("references", [])
            cwe_ids = info.get("cwe_ids", [])
            cvss_score = info.get("cvss_score")
            priority = _priority_score(severity, cvss_score)
            identifiers = [i for i in [finding.cve_id, finding.cwe_id] if i]
            identifiers.extend([cid for cid in cwe_ids if cid and cid not in identifiers])
            if not identifiers:
                identifiers = [finding.finding_type] if finding.finding_type else ["UNSPECIFIED"]

            # Build title line with optional type
            title_parts = [f"title: {finding.title}"]
            if finding.finding_type and finding.finding_type.strip():
                title_parts.append(f"type: {finding.finding_type}")
            title_parts.append(f"severity: {severity}")
            lines.append(f"  - {' | '.join(title_parts)}")
            
            lines.append(f"    IDENTIFIERS: {', '.join(identifiers)}")
            
            # Populate locations, excluding empty strings, bare line numbers, and invalid entries
            # Only include locations that have a filename (contain ':' or '.' or '/')
            valid_locations = []
            for loc in finding.locations:
                if not loc or not loc.strip():
                    continue
                # Skip bare line numbers - must have filename context
                if loc.strip().isdigit():
                    continue
                # Must contain filename indicators like ':' (file:line), '.' (file extension), or '/' (path)
                if ':' in loc or '.' in loc or '/' in loc:
                    valid_locations.append(loc.strip())
            
            unique_locations = sorted(set(valid_locations))
            if unique_locations:
                lines.append(f"    LOCATIONS ({len(unique_locations)}):")
                for loc in unique_locations:
                    lines.append(f"      - {loc}")
            else:
                lines.append(f"    LOCATIONS (1):")
                lines.append(f"      - Not specified")
            
            lines.append("    REMEDIATION_GUIDANCE:")
            guidance = info.get("guidance", "Manual remediation required")
            for line in guidance.splitlines():
                lines.append(f"      {line.strip()}")
            if references:
                lines.append("    REFERENCES:")
                for ref in references:
                    lines.append(f"      - {ref}")
            lines.append(f"    PRIORITY_SCORE: {priority:.1f}")
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return str(output_path)


def _generate_consultant_report_impl(
    config: AppConfig,
    chroma: ChromaDBClient,
    repo_identifier: str,
) -> Dict[str, Any]:
    start = time.time()
    findings = collect_findings(chroma, repo_identifier)
    if not findings:
        return {"success": False, "message": "No findings available"}

    aggregated = aggregate_findings(findings)

    if not aggregated:
        return {"success": False, "message": "No findings available"}

    logger.info(
        "Remediation aggregation: %s raw findings -> %s aggregated findings",
        len(findings),
        len(aggregated),
    )

    source_counts = Counter([f.get("source", "unknown") for f in findings])
    key_counts = Counter([build_finding_key(f) for f in findings])
    duplicated_keys = {k: v for k, v in key_counts.items() if v > 1}
    logger.info(
        "Remediation intake: %s total findings (security=%s, code_quality=%s)",
        len(findings),
        source_counts.get("security", 0),
        source_counts.get("code_quality", 0),
    )
    logger.info(
        "Remediation intake: %s unique keys; %s findings collapsed into %s duplicate keys",
        len(key_counts),
        sum(v - 1 for v in duplicated_keys.values()),
        len(duplicated_keys),
    )
    if duplicated_keys:
        top_dupes = sorted(duplicated_keys.items(), key=lambda item: item[1], reverse=True)[:5]
        logger.info("Top duplicate keys: %s", ", ".join([f"{k} (x{v})" for k, v in top_dupes]))

    tracker = ProgressTracker(total=len(aggregated))
    cve_findings = [f for f in aggregated if f.cve_id]
    non_cve_findings = [f for f in aggregated if not f.cve_id]

    total = len(aggregated)
    cve_result: Tuple[Dict[str, Any], Dict[str, int], int] = ({}, {}, 0)
    non_cve_result: Tuple[Dict[str, Any], Dict[str, int], int] = ({}, {}, 0)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = {
            executor.submit(_process_cve_findings, config, cve_findings, tracker): "cve",
            executor.submit(_process_non_cve_findings, config, non_cve_findings, tracker): "non_cve",
        }
        for future in concurrent.futures.as_completed(futures):
            kind = futures[future]
            try:
                if kind == "cve":
                    cve_result = future.result()
                else:
                    non_cve_result = future.result()
            except Exception as exc:
                logger.warning("Remediation pipeline failed (%s): %s", kind, exc)
                if kind == "cve":
                    tracker.update(len(cve_findings))
                else:
                    tracker.update(len(non_cve_findings))
    cve_guidance, cve_stats, cve_failures = cve_result
    non_cve_guidance, non_cve_stats, non_cve_failures = non_cve_result

    remediation: Dict[str, Dict[str, Any]] = {**cve_guidance, **non_cve_guidance}
    stats = {
        "totalFindings": total,
        "uniqueFindings": len(aggregated),
        "cveFindings": len(cve_findings),
        "nonCveFindings": len(non_cve_findings),
        "apiCalls": cve_stats.get("api_calls", 0) + non_cve_stats.get("api_calls", 0),
        "cacheHits": cve_stats.get("cache_hits", 0) + non_cve_stats.get("cache_hits", 0),
        "cacheMisses": cve_stats.get("cache_misses", 0) + non_cve_stats.get("cache_misses", 0),
        "failures": cve_failures + non_cve_failures,
        "durationSeconds": int(time.time() - start),
    }

    report_path = _write_consultant_report(config.outputs_dir, repo_identifier, aggregated, remediation, stats)

    return {
        "success": True,
        "repo": repo_identifier,
        "report_path": report_path,
        "total_findings": stats["totalFindings"],
        "unique_findings": stats["uniqueFindings"],
        "statistics": stats,
    }


def remediation_consultant_direct(
    config: AppConfig,
    chroma: ChromaDBClient,
    repo_identifier: str,
) -> Dict[str, Any]:
    return _generate_consultant_report_impl(config, chroma, repo_identifier)


def build_agent(config: AppConfig, chroma: ChromaDBClient) -> Agent:
    instruction = load_prompt("remediation_consultant_agent.txt")
    if not instruction:
        raise RuntimeError("Missing prompt: remediation_consultant_agent.txt")

    model = LiteLlm(model=config.model_name)

    def generate_report_tool(repo_identifier: str) -> Dict[str, Any]:
        return _generate_consultant_report_impl(config, chroma, repo_identifier)

    return Agent(
        name="remediation_consultant",
        model=model,
        description="Generates remediation TODO guidance from assessment findings",
        instruction=instruction,
        tools=[generate_report_tool, GoogleSearchTool()],
    )
