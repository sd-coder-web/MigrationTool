"""Utilities for remediation consultant processing."""

from __future__ import annotations

import re
import time
import threading
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple

from rag.chroma_client import ChromaDBClient, CollectionName


def extract_cve_id(text: str) -> Optional[str]:
    match = re.search(r"CVE-\d{4}-\d+", text or "", re.IGNORECASE)
    return match.group(0).upper() if match else None


def extract_cwe_id(text: str) -> Optional[str]:
    match = re.search(r"CWE-\d+", text or "", re.IGNORECASE)
    return match.group(0).upper() if match else None


def build_finding_key(finding: Dict[str, Any]) -> str:
    title = finding.get("title", "")
    finding_type = finding.get("type", "")
    severity = finding.get("severity", "MEDIUM")

    cve_id = extract_cve_id(title) or extract_cve_id(finding_type)
    cwe_id = extract_cwe_id(title) or extract_cwe_id(finding_type)
    return cve_id or cwe_id or f"{finding_type}|{title}|{severity}"


@dataclass
class AggregatedFinding:
    key: str
    title: str
    severity: str
    finding_type: str
    source: str
    locations: List[str] = field(default_factory=list)
    description: str = ""
    cve_id: Optional[str] = None
    cwe_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def _parse_document(document: str) -> Tuple[str, str, str]:
    title = ""
    location = ""
    impact = ""
    if document:
        parts = document.split(" | ")
        if len(parts) >= 1:
            title = parts[0]
        if len(parts) >= 2:
            location = parts[1]
        for part in parts[2:]:
            if part.startswith("impact: "):
                impact = part.replace("impact: ", "")
                break
    return title, location, impact


def _split_locations(location: str) -> List[str]:
    if not location:
        return []
    parts = [part.strip() for part in location.split(",")]
    return [part for part in parts if part]


def collect_findings(chroma: ChromaDBClient, repo_identifier: str) -> List[Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    sources = [
        ("security", CollectionName.SECURITY_FINDINGS),
        ("code_quality", CollectionName.CODE_QUALITY_FINDINGS),
    ]

    for source, collection in sources:
        results = chroma.get(collection=collection, where={"repo": repo_identifier}, limit=2000)
        if not results or not results.get("ids"):
            continue
        for idx, finding_id in enumerate(results["ids"]):
            metadata = results["metadatas"][idx]
            document = results.get("documents", [""] * len(results["ids"]))[idx]
            title, doc_location, impact = _parse_document(document)
            
            # Use location from metadata first (code quality), fallback to parsed document (security)
            location = metadata.get("location") or doc_location or metadata.get("file_path", "")
            
            findings.append({
                "id": finding_id,
                "source": source,
                "title": title or metadata.get("title", ""),
                "type": metadata.get("type", ""),
                "severity": metadata.get("severity", "MEDIUM"),
                "location": location,
                "description": metadata.get("description", "") or impact,
                "metadata": metadata,
            })
    return findings


def aggregate_findings(findings: List[Dict[str, Any]]) -> List[AggregatedFinding]:
    aggregated: Dict[str, AggregatedFinding] = {}
    for finding in findings:
        title = finding.get("title", "")
        finding_type = finding.get("type", "")
        severity = finding.get("severity", "MEDIUM")
        description = finding.get("description", "")

        key = build_finding_key(finding)
        cve_id = extract_cve_id(title) or extract_cve_id(finding_type)
        cwe_id = extract_cwe_id(title) or extract_cwe_id(finding_type)

        if key not in aggregated:
            aggregated[key] = AggregatedFinding(
                key=key,
                title=title,
                severity=severity,
                finding_type=finding_type,
                source=finding.get("source", ""),
                description=description,
                cve_id=cve_id,
                cwe_id=cwe_id,
                metadata=finding.get("metadata", {}),
            )
        location = finding.get("location")
        if location:
            for loc in _split_locations(location):
                aggregated[key].locations.append(loc)
    return list(aggregated.values())


class ProgressTracker:
    def __init__(self, total: int) -> None:
        self.total = max(total, 1)
        self.completed = 0
        self.last_percent = -1
        self.start_time = time.time()
        self._lock = threading.Lock()

    def update(self, count: int = 1) -> None:
        with self._lock:
            self.completed += count
            percent = int((self.completed / self.total) * 100)
            if percent != self.last_percent:
                self.last_percent = percent
                print(f"[INF] Remediation guidance: {percent}% ({self.completed}/{self.total})", flush=True)
