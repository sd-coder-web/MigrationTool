from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from tools.security_tools import require_binary


def analyze_evidence(evidence_items: List[EvidenceItem], tool_type: str) -> AnalysisResult:
    """
    Analyze evidence and extract structured signals without complexity classification.
    
    This function processes raw evidence from various tools and produces structured
    analysis results that can be passed to a complexity scoring agent for LLM-based
    classification with detailed justifications.
    
    Args:
        evidence_items: List of EvidenceItem objects with file, line, and snippet
        tool_type: Type of tool used (semgrep, grep, trivy, etc.)
    
    Returns:
        AnalysisResult with structured signals: file count, affected lines, 
        pattern categories, quantitative metrics, etc.
    """
    if not evidence_items:
        return AnalysisResult(
            file_count=0,
            affected_lines=[],
            pattern_categories=[],
            quantitative_metrics={"total_matches": 0},
            tool_type=tool_type,
            raw_evidence=[]
        )
    
    # Extract file paths and count unique files affected
    affected_files = {}
    for item in evidence_items:
        if item.file not in affected_files:
            affected_files[item.file] = []
        affected_files[item.file].append(item.line)
    
    file_count = len(affected_files)
    affected_lines = []
    for lines in affected_files.values():
        affected_lines.extend(lines)
    
    # Identify patterns in evidence (basic pattern detection)
    pattern_categories = _identify_patterns(evidence_items)
    
    # Quantitative metrics
    quantitative_metrics = {
        "total_matches": len(evidence_items),
        "unique_files": file_count,
        "average_matches_per_file": len(evidence_items) / file_count if file_count > 0 else 0,
        "max_matches_in_file": max(len(lines) for lines in affected_files.values()) if affected_files else 0,
    }
    
    return AnalysisResult(
        file_count=file_count,
        affected_lines=sorted(affected_lines),
        pattern_categories=pattern_categories,
        quantitative_metrics=quantitative_metrics,
        tool_type=tool_type,
        raw_evidence=evidence_items[:50]  # Limit to first 50 for storage
    )


def _identify_patterns(evidence_items: List[EvidenceItem]) -> List[str]:
    """Identify common patterns in evidence snippets."""
    patterns = set()
    
    for item in evidence_items:
        snippet_lower = item.snippet.lower()
        
        # Language/runtime patterns
        if "import" in snippet_lower or "package" in snippet_lower:
            patterns.add("imports_detected")
        if any(kw in snippet_lower for kw in ["python", "python3", "pip"]):
            patterns.add("python_usage")
        if any(kw in snippet_lower for kw in ["java", "jar", "gradle", "maven"]):
            patterns.add("java_usage")
        if any(kw in snippet_lower for kw in ["scala", "spark"]):
            patterns.add("scala_spark_usage")
        
        # API patterns
        if "rdd" in snippet_lower:
            patterns.add("rdd_api_usage")
        if "dataframe" in snippet_lower or "spark.sql" in snippet_lower:
            patterns.add("dataframe_sql_api_usage")
        if "udf" in snippet_lower or "register" in snippet_lower:
            patterns.add("udf_detected")
        
        # Configuration patterns
        if any(kw in snippet_lower for kw in ["config", "properties", "yml", "yaml"]):
            patterns.add("config_files")
        if any(kw in snippet_lower for kw in ["password", "secret", "key", "token", "credential"]):
            patterns.add("secrets_in_code")
        if any(kw in snippet_lower for kw in ["hardcoded", "localhost", "127.0.0.1"]):
            patterns.add("hardcoded_values")
        
        # Infrastructure patterns
        if any(kw in snippet_lower for kw in ["hdfs", "yarn", "hadoop"]):
            patterns.add("hadoop_infrastructure_coupling")
        if any(kw in snippet_lower for kw in ["kafka", "redis", "mongodb", "mysql", "postgres"]):
            patterns.add("external_services_coupling")
        
        # Code quality patterns
        if any(kw in snippet_lower for kw in ["sql injection", "vulnerability", "cve"]):
            patterns.add("security_issues_detected")
        if "test" in snippet_lower:
            patterns.add("test_code_present")
    
    return sorted(list(patterns))


@dataclass
class MigrationRule:
    id: str
    question: str
    weight: int
    tool: str
    command_payload: str
    target_files: List[str]
    if_found: float
    if_not_found: float
    low_complexity_criteria: str = ""
    moderate_complexity_criteria: str = ""
    high_complexity_criteria: str = ""
    combiner: str = "any_match"


@dataclass
class EvidenceItem:
    file: str
    line: int
    snippet: str


@dataclass
class AnalysisResult:
    """Structured result from evidence analysis without complexity classification."""
    file_count: int
    affected_lines: List[int]
    pattern_categories: List[str]
    quantitative_metrics: Dict[str, Any]
    tool_type: str
    raw_evidence: List[EvidenceItem]


@dataclass
class ComplexityScoreResult:
    """Result from complexity scoring agent with detailed reasoning."""
    complexity_value: int  # 1 (low), 2 (moderate), 3 (high), 0 (inconclusive)
    matched_criteria: str  # 'low', 'moderate', 'high', or 'inconclusive'
    justification: str  # Detailed reasoning with evidence citations
    confidence: float  # 0.0-1.0
    analysis_summary: Dict[str, Any]  # Structured evidence signals


DEFAULT_RULES_PATH = Path(__file__).resolve().parents[1] / "inputs" / "migrations" / "monolith_to_cloud.json"
MIGRATIONS_DIR = Path(__file__).resolve().parents[1] / "inputs" / "migrations"


def resolve_rules_path(custom_path: Optional[str]) -> Path:
    if custom_path:
        path = Path(custom_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[1] / path
    else:
        path = DEFAULT_RULES_PATH
    if not path.exists():
        raise FileNotFoundError(f"Migration rules file not found: {path}")
    return path


def load_migration_rules(custom_path: Optional[str]) -> Dict[str, Any]:
    path = resolve_rules_path(custom_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Migration rules JSON must be an object")
    if "migration_type" not in data or "rules" not in data:
        raise ValueError("Migration rules JSON must include 'migration_type' and 'rules'")
    if not isinstance(data["rules"], list):
        raise ValueError("'rules' must be an array")
    return data


def normalize_rules(data: Dict[str, Any]) -> tuple[str, List[MigrationRule]]:
    migration_type = data.get("migration_type", "Unknown")
    rules_raw = data.get("rules", [])
    rules: List[MigrationRule] = []

    for raw in rules_raw:
        # Support both new schema (analysis_strategy) and old schema (analysis_vector)
        analysis = raw.get("analysis_strategy") or raw.get("analysis_vector", {})
        scoring = raw.get("scoring_mapping", {})
        rule = MigrationRule(
            id=str(raw.get("id")),
            question=str(raw.get("question")),
            weight=int(raw.get("weight", 1)),
            tool=str(analysis.get("tool")),
            command_payload=str(analysis.get("command_payload")),
            target_files=list(analysis.get("target_files") or []),
            if_found=float(scoring.get("if_found", 0.0)),
            if_not_found=float(scoring.get("if_not_found", 0.0)),
            low_complexity_criteria=str(raw.get("low_complexity_criteria", "")),
            moderate_complexity_criteria=str(raw.get("moderate_complexity_criteria", "")),
            high_complexity_criteria=str(raw.get("high_complexity_criteria", "")),
            combiner=str(raw.get("combiner") or analysis.get("combiner") or "any_match"),
        )
        rules.append(rule)

    return migration_type, rules


def _collect_target_files(repo_path: str, globs: Iterable[str]) -> List[Path]:
    root = Path(repo_path)
    if not globs:
        return [root]
    files: List[Path] = []
    for pattern in globs:
        for match in root.glob(pattern):
            files.append(match)
    return list({p for p in files if p.exists()})


def run_semgrep_custom(repo_path: str, config_path: str, target_files: List[str]) -> Dict[str, Any]:
    require_binary("semgrep")
    config = Path(config_path)
    if not config.is_absolute():
        repo_candidate = Path(repo_path) / config
        if repo_candidate.exists():
            config = repo_candidate
        else:
            project_candidate = Path(__file__).resolve().parents[1] / config
            if project_candidate.exists():
                config = project_candidate
    if config_path and not config.exists():
        config = Path("auto")
    paths = _collect_target_files(repo_path, target_files)
    if not paths:
        paths = [Path(repo_path)]
    cmd = ["semgrep", "scan", "--config", str(config), "--quiet", "--json"] + [str(p) for p in paths]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode not in (0, 1):
        return {"error": "semgrep_failed", "stderr": proc.stderr}
    try:
        return json.loads(proc.stdout or "{}")
    except Exception:
        return {"error": "invalid_semgrep_json"}


def _regex_search_in_file(file_path: Path, pattern: re.Pattern[str]) -> List[EvidenceItem]:
    evidence: List[EvidenceItem] = []
    try:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return evidence

    for idx, line in enumerate(content.splitlines(), start=1):
        if pattern.search(line):
            snippet = re.sub(r"\s+", " ", line.strip())
            evidence.append(EvidenceItem(file=str(file_path), line=idx, snippet=snippet[:200]))
    return evidence


def run_grep_search(repo_path: str, regex: str, target_files: List[str]) -> List[EvidenceItem]:
    pattern = re.compile(regex)
    paths = _collect_target_files(repo_path, target_files)
    evidence: List[EvidenceItem] = []

    if not paths:
        paths = [Path(repo_path)]

    # Directories irrelevant to application assessment (only directories, not files)
    exclude_dirs = {
        ".git", ".github",                 # Version control
        "__pycache__", ".pytest_cache",    # Python cache
        "node_modules", ".venv", "venv",   # Dependencies
        ".egg-info", "dist", "build",      # Build artifacts
        ".svn", ".hg", ".bzr",             # Other VCS
        ".idea", ".vscode",                # IDE/editor directories
    }

    def is_excluded_path(file_path: Path) -> bool:
        return any(part in exclude_dirs for part in file_path.parts)

    for path in paths:
        if path.is_dir():
            for file_path in path.rglob("*"):
                # Skip if any parent directory is in exclude_dirs
                if file_path.is_file() and not is_excluded_path(file_path):
                    evidence.extend(_regex_search_in_file(file_path, pattern))
        elif path.is_file() and not is_excluded_path(path):
            evidence.extend(_regex_search_in_file(path, pattern))

    return evidence


def run_ast_parser_search(repo_path: str, query: str, target_files: List[str]) -> List[EvidenceItem]:
    # Placeholder: fall back to regex search until AST support is added
    return run_grep_search(repo_path, query, target_files)


def run_manual_analysis(repo_path: str, query: str, target_files: List[str]) -> List[EvidenceItem]:
    """Manual analysis tool - returns empty evidence list (requires user input)."""
    return []


def extract_semgrep_evidence(results: Dict[str, Any]) -> List[EvidenceItem]:
    evidence: List[EvidenceItem] = []
    for res in results.get("results", []) if isinstance(results, dict) else []:
        path = res.get("path") or "unknown"
        start = res.get("start", {})
        line = int(start.get("line") or 0)
        message = (res.get("extra", {}) or {}).get("message", "")
        snippet = re.sub(r"\s+", " ", str(message).strip())
        evidence.append(EvidenceItem(file=str(path), line=line, snippet=snippet[:200]))
    return evidence


def extract_trivy_evidence(results: Dict[str, Any]) -> List[EvidenceItem]:
    evidence: List[EvidenceItem] = []
    for res in results.get("Results", []) if isinstance(results, dict) else []:
        target = res.get("Target") or res.get("Type") or "repo"
        for vuln in res.get("Vulnerabilities", []) or []:
            title = vuln.get("VulnerabilityID") or vuln.get("Title") or "Trivy finding"
            evidence.append(EvidenceItem(file=str(target), line=0, snippet=str(title)[:200]))
        for mis in res.get("Misconfigurations", []) or []:
            title = mis.get("ID") or mis.get("Title") or "Trivy misconfig"
            evidence.append(EvidenceItem(file=str(target), line=0, snippet=str(title)[:200]))
        for secret in res.get("Secrets", []) or []:
            title = secret.get("Title") or secret.get("RuleID") or "Trivy secret"
            evidence.append(EvidenceItem(file=str(target), line=0, snippet=str(title)[:200]))
    return evidence
