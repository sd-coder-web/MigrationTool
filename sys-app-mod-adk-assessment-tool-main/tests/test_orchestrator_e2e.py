import os
import re
from pathlib import Path

import pytest

from config.settings import load_env
from rag.chroma_client import ChromaDBClient, CollectionName


@pytest.mark.parametrize("phase", ["ingestion", "security"])
def test_completed_phases(workflow_result, phase):
    assert "completed_phases" in workflow_result
    assert phase in workflow_result["completed_phases"], f"{phase} did not complete"


def test_ingestion_embeddings_present(workflow_result):
    cfg = load_env()
    chroma = ChromaDBClient(cfg.chroma_dir)
    ing = workflow_result.get("ingestion", {})
    repo_id = ing.get("repo_identifier")
    assert repo_id, "Missing repo_identifier from ingestion result"

    # Fetch by metadata filter without requiring embedding vector dimension
    res = chroma.get(
        collection=CollectionName.CODE_EMBEDDINGS,
        where={"repo": repo_id},
        limit=1,
    )
    # Expect at least one match for this repo id
    assert res and res.get("ids"), "No embeddings returned for repo"


@pytest.mark.skipif(
    os.environ.get("SKIP_SCANNER_ASSERTS") == "1",
    reason="Scanner checks skipped by env",
)
def test_security_report_file_exists(workflow_result):
    sec = workflow_result.get("security", {})
    report_path = sec.get("report_path")
    assert report_path and Path(report_path).exists(), "Security report not found"
    content = Path(report_path).read_text(encoding="utf-8")
    assert content.startswith("EXECUTIVE_SUMMARY:"), "Report missing EXECUTIVE_SUMMARY header"


def test_security_report_has_sbom_section(workflow_result):
    sec = workflow_result.get("security", {})
    report_path = sec.get("report_path")
    assert report_path and Path(report_path).exists(), "Security report not found"
    text = Path(report_path).read_text(encoding="utf-8")
    # Header present with count
    m = re.search(r"^SOFTWARE_BILL_OF_MATERIALS: (\d+)$", text, re.MULTILINE)
    assert m, "SBOM section header missing"
    # Either has at least one item line or the NONE placeholder
    has_item = re.search(r"^\s+- package: .+\|version: .+\|type: .+\|vulnerabilities: \d+$", text, re.MULTILINE)
    has_none = re.search(r"^\s+- package: NONE\|version: NONE\|type: NONE\|vulnerabilities: 0$", text, re.MULTILINE)
    assert has_item or has_none, "SBOM section lacks entries or placeholder"


def test_security_report_has_remediation_priorities(workflow_result):
    sec = workflow_result.get("security", {})
    report_path = sec.get("report_path")
    assert report_path and Path(report_path).exists(), "Security report not found"
    text = Path(report_path).read_text(encoding="utf-8")
    m = re.search(r"^REMEDIATION_PRIORITIES: (\d+)$", text, re.MULTILINE)
    assert m, "Remediation section header missing"
    # Must include at least one remediation entry (or our fallback low-priority maintenance action)
    has_item = re.search(r"^\s+- priority: (CRITICAL|HIGH|MEDIUM|LOW)\|action: .+\|category: .+\|effort: (LOW|MEDIUM|HIGH)\|impact: .+$", text, re.MULTILINE)
    assert has_item, "No remediation items found"


def test_security_report_counts_match_entries(workflow_result):
    sec = workflow_result.get("security", {})
    report_path = sec.get("report_path")
    assert report_path and Path(report_path).exists(), "Security report not found"
    text = Path(report_path).read_text(encoding="utf-8")

    # Extract counts from EXECUTIVE_SUMMARY
    total_m = re.search(r"^EXECUTIVE_SUMMARY: (\d+)$", text, re.MULTILINE)
    crit_m = re.search(r"^\s+- criticalFindings: (\d+)$", text, re.MULTILINE)
    high_m = re.search(r"^\s+- highFindings: (\d+)$", text, re.MULTILINE)
    med_m = re.search(r"^\s+- mediumFindings: (\d+)$", text, re.MULTILINE)
    low_m = re.search(r"^\s+- lowFindings: (\d+)$", text, re.MULTILINE)
    assert all([total_m, crit_m, high_m, med_m, low_m]), "Missing summary counts"

    total = int(total_m.group(1))
    crit = int(crit_m.group(1))
    high = int(high_m.group(1))
    med = int(med_m.group(1))
    low = int(low_m.group(1))
    assert total == crit + high + med + low, "Total findings does not match severity sum"

    # Count entries under each section to match headers
    def count_section(title: str) -> int:
        sec_m = re.search(rf"^{title}: (\d+)$", text, re.MULTILINE)
        assert sec_m, f"Missing {title} header"
        start = sec_m.end()
        # Find the start of the next section header
        next_m = re.search(r"^[A-Z_]+: \d+$", text[start:], re.MULTILINE)
        segment = text[start: start + next_m.start()] if next_m else text[start:]
        # Count entry lines within this segment
        return len(re.findall(r"^\s+- title: ", segment, re.MULTILINE))

    c_count = count_section("CRITICAL_VULNERABILITIES")
    h_count = count_section("HIGH_VULNERABILITIES")
    m_count = count_section("MEDIUM_VULNERABILITIES")
    l_count = count_section("LOW_VULNERABILITIES")
    assert (crit, high, med, low) == (c_count, h_count, m_count, l_count), "Section counts mismatch entries"


def test_security_report_has_total_files(workflow_result):
    sec = workflow_result.get("security", {})
    report_path = sec.get("report_path")
    assert report_path and Path(report_path).exists(), "Security report not found"
    text = Path(report_path).read_text(encoding="utf-8")
    m = re.search(r"^\s+- totalFiles: (\d+)$", text, re.MULTILINE)
    assert m, "totalFiles missing or not numeric"


def test_planning_report_exists(workflow_result):
    completed = workflow_result.get("completed_phases", [])
    if "planning" not in completed:
        pytest.skip("Planning phase not executed")

    planning = workflow_result.get("planning", {})
    report_path = planning.get("txt_path")
    assert report_path and Path(report_path).exists(), "Planning report not found"
    content = Path(report_path).read_text(encoding="utf-8")
    assert content.startswith("PLAN_STEPS:"), "Planning report missing PLAN_STEPS header"


def test_planning_report_has_steps(workflow_result):
    completed = workflow_result.get("completed_phases", [])
    if "planning" not in completed:
        pytest.skip("Planning phase not executed")

    planning = workflow_result.get("planning", {})
    report_path = planning.get("txt_path")
    assert report_path and Path(report_path).exists(), "Planning report not found"
    text = Path(report_path).read_text(encoding="utf-8")
    assert "- id:" in text, "Planning report missing step entries"
    assert "PHASES:" in text, "Planning report missing PHASES section"


def test_planning_report_all_sections_present(workflow_result):
    completed = workflow_result.get("completed_phases", [])
    if "planning" not in completed:
        pytest.skip("Planning phase not executed")

    planning = workflow_result.get("planning", {})
    report_path = planning.get("txt_path")
    assert report_path and Path(report_path).exists(), "Planning report not found"
    text = Path(report_path).read_text(encoding="utf-8")

    sections = [
        "PLAN_STEPS",
        "PHASES",
        "ASSUMPTIONS",
        "RISKS",
        "VALIDATION",
        "FEEDBACK_CHECKLIST",
    ]

    for sec in sections:
        header = re.search(rf"^{sec}: \d+", text, re.MULTILINE)
        assert header, f"Missing {sec} header"
        start = header.end()
        next_m = re.search(r"^[A-Z_]+: \d+", text[start:], re.MULTILINE)
        block = text[start : start + next_m.start()] if next_m else text[start:]
        assert block.strip(), f"Section {sec} is empty; expected content or placeholder"


def test_review_report_exists(workflow_result):
    completed = workflow_result.get("completed_phases", [])
    if "review" not in completed:
        pytest.skip("Review phase not executed")

    review = workflow_result.get("review", {})
    report_path = review.get("txt_path")
    assert report_path and Path(report_path).exists(), "Review report not found"
    content = Path(report_path).read_text(encoding="utf-8")
    assert "SCORE:" in content, "Review report missing SCORE"
    assert "DECISION:" in content, "Review report missing DECISION"


def test_review_report_all_sections_present(workflow_result):
    completed = workflow_result.get("completed_phases", [])
    if "review" not in completed:
        pytest.skip("Review phase not executed")

    review = workflow_result.get("review", {})
    report_path = review.get("txt_path")
    assert report_path and Path(report_path).exists(), "Review report not found"
    text = Path(report_path).read_text(encoding="utf-8")

    sections = [
        "SCORE",
        "DECISION",
        "SUMMARY",
        "SPECIFIC_ISSUES",
        "SUGGESTED_FIXES",
        "KEEP_UNCHANGED",
        "QUALITY",
        "NOTES",
    ]

    for sec in sections:
        header = re.search(rf"^{sec}:", text, re.MULTILINE)
        assert header, f"Missing {sec} header"
        start = header.end()
        next_m = re.search(r"^[A-Z_]+:", text[start:], re.MULTILINE)
        block = text[start : start + next_m.start()] if next_m else text[start:]
        assert block.strip(), f"Section {sec} is empty; expected content or placeholder"
