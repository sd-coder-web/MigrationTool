import json
import os
import shutil
import subprocess
import re
import time
import threading
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List, DefaultDict
from collections import defaultdict
from utils.logging import log_with_timestamp

_TRIVY_DB_PREWARMED = False
_TRIVY_DB_LOCK = threading.Lock()


class ScannerNotInstalled(Exception):
    pass


def require_binary(name: str) -> None:
    if shutil.which(name) is None:
        raise ScannerNotInstalled(f"Required binary not found: {name}")


def validate_security_tools() -> None:
    """Validate that both Trivy and Semgrep are installed.
    
    Raises:
        ScannerNotInstalled: If either Trivy or Semgrep is not found in PATH
    """
    missing_tools = []
    
    if shutil.which("trivy") is None:
        missing_tools.append("trivy")
    
    if shutil.which("semgrep") is None:
        missing_tools.append("semgrep")
    
    if missing_tools:
        tool_names = ", ".join(missing_tools)
        error_msg = (
            f"Required security tools not found: {tool_names}. "
            f"Please install them before running the assessment. "
            f"Trivy: https://github.com/aquasecurity/trivy, "
            f"Semgrep: https://semgrep.dev/install"
        )
        log_with_timestamp("ERROR", error_msg)
        raise ScannerNotInstalled(error_msg)


def _get_env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except Exception:
        return default


def _get_env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _run_command_with_progress(
    cmd: List[str],
    timeout_seconds: Optional[int],
    progress_interval_seconds: int,
    action_label: str,
) -> subprocess.CompletedProcess:
    start = time.monotonic()
    next_log = progress_interval_seconds
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
        while True:
            ret = proc.poll()
            elapsed = time.monotonic() - start
            if ret is not None:
                stdout, stderr = proc.communicate()
                return subprocess.CompletedProcess(cmd, ret, stdout, stderr)
            if timeout_seconds is not None and elapsed >= timeout_seconds:
                proc.kill()
                stdout, stderr = proc.communicate()
                raise subprocess.TimeoutExpired(cmd, timeout_seconds, output=stdout, stderr=stderr)
            if progress_interval_seconds > 0 and elapsed >= next_log:
                log_with_timestamp("INFO", f"{action_label} running ({int(elapsed)}s elapsed)")
                next_log += progress_interval_seconds
            time.sleep(1)


def _prewarm_trivy_db(timeout_seconds: int, progress_interval_seconds: int) -> None:
    global _TRIVY_DB_PREWARMED
    with _TRIVY_DB_LOCK:
        if _TRIVY_DB_PREWARMED:
            return
        if not _get_env_bool("TRIVY_PREWARM_DB", True):
            return

        cmd = [
            "trivy",
            "image",
            "--download-db-only",
        ]
        log_with_timestamp("INFO", "Starting Trivy DB pre-warm")
        try:
            proc = _run_command_with_progress(
                cmd,
                timeout_seconds=timeout_seconds,
                progress_interval_seconds=progress_interval_seconds,
                action_label="Trivy DB pre-warm",
            )
            if proc.returncode != 0:
                log_with_timestamp("WARNING", f"Trivy DB pre-warm failed (exit {proc.returncode}): {proc.stderr}")
                return
            _TRIVY_DB_PREWARMED = True
            log_with_timestamp("INFO", "Trivy DB pre-warm completed")
        except subprocess.TimeoutExpired:
            log_with_timestamp("WARNING", f"Trivy DB pre-warm timed out after {timeout_seconds}s")
        except Exception as exc:
            log_with_timestamp("WARNING", f"Trivy DB pre-warm failed: {exc}")


def run_semgrep_scan(repo_path: str, config: Optional[Any] = None) -> Dict[str, Any]:
    from config.settings import AppConfig, load_env
    
    validate_security_tools()
    
    # Load config if not provided
    if config is None:
        config = load_env()
    
    timeout_seconds = config.semgrep_timeout_seconds
    progress_interval_seconds = config.semgrep_progress_interval_seconds
    
    cmd = [
        "semgrep",
        "scan",
        "--config",
        "auto",
        "--quiet",
        "--json",
        repo_path,
    ]
    
    log_with_timestamp("INFO", f"Starting Semgrep scan with {timeout_seconds}s timeout")
    try:
        proc = _run_command_with_progress(
            cmd,
            timeout_seconds=timeout_seconds,
            progress_interval_seconds=progress_interval_seconds,
            action_label="Semgrep scan",
        )
        if proc.returncode not in (0, 1):
            raise RuntimeError(f"semgrep failed: {proc.stderr}")
        log_with_timestamp("INFO", "Semgrep scan completed successfully")
        try:
            return json.loads(proc.stdout or "{}")
        except Exception:
            return {"error": "invalid_semgrep_json"}
    except subprocess.TimeoutExpired:
        log_with_timestamp("ERROR", f"Semgrep scan timed out after {timeout_seconds}s")
        raise RuntimeError(f"Semgrep scan timed out after {timeout_seconds}s")
    except Exception as e:
        log_with_timestamp("ERROR", f"Semgrep scan failed: {e}")
        raise


def run_trivy_scan(repo_path: str, repo_id: str = "") -> Dict[str, Any]:
    validate_security_tools()
    progress_interval_seconds = _get_env_int("TRIVY_PROGRESS_INTERVAL_SECONDS", 60)
    _prewarm_trivy_db(timeout_seconds=1800, progress_interval_seconds=progress_interval_seconds)
    
    # Create output file for Trivy to write to
    sbom_dir = Path("./outputs/sbom")
    sbom_dir.mkdir(parents=True, exist_ok=True)
    temp_output_file = sbom_dir / f"{repo_id or 'trivy'}_raw_temp.json"
    
    cmd = [
        "trivy",
        "fs",
        "--timeout",
        "30m",
        "--scanners",
        "vuln,secret,misconfig",
        "--format",
        "json",
        "--output",
        str(temp_output_file),
        repo_path,
    ]
    log_with_timestamp("INFO", f"Starting Trivy scan on {repo_path}")
    
    # Give process 35 minutes to allow Trivy's 30m timeout to complete
    proc = _run_command_with_progress(
        cmd,
        timeout_seconds=2100,
        progress_interval_seconds=progress_interval_seconds,
        action_label="Trivy scan",
    )
    
    if proc.returncode not in (0, 1):
        log_with_timestamp("ERROR", f"trivy failed with return code {proc.returncode}: {proc.stderr}")
    
    # Read the JSON output file that Trivy wrote
    trivy_json = {}
    try:
        if temp_output_file.exists():
            with open(temp_output_file, "r", encoding="utf-8") as f:
                trivy_json = json.load(f)
            log_with_timestamp("INFO", "Successfully read Trivy output")
        else:
            log_with_timestamp("WARNING", "Trivy output file not created")
            trivy_json = {"Results": []}
    except Exception as e:
        log_with_timestamp("ERROR", f"Failed to read Trivy JSON: {e}")
        trivy_json = {"Results": []}
    finally:
        # Always clean up the temp output file
        if temp_output_file.exists():
            try:
                temp_output_file.unlink()
            except Exception:
                pass

    return trivy_json


def _to_ascii(s: str, limit: int = 400) -> str:
    try:
        s = s.encode("ascii", errors="ignore").decode("ascii")
    except Exception:
        pass
    # Replace separators that would break our schema and collapse whitespace/newlines
    s = s.replace("|", "/")
    s = re.sub(r"[\r\n\t]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > limit:
        s = s[:limit]
    return s


def _semgrep_severity_map(sev: str) -> str:
    sev = (sev or "").upper()
    if sev == "ERROR":
        return "HIGH"
    if sev == "WARNING":
        return "MEDIUM"
    return "LOW"


def _trivy_severity_map(sev: str) -> str:
    sev = (sev or "").upper()
    if sev in {"CRITICAL", "HIGH", "MEDIUM", "LOW"}:
        return sev
    return "LOW"


def _extract_cvss(vuln: Dict[str, Any]) -> float:
    # Try common locations for CVSS in Trivy results
    cvss = vuln.get("CVSS") or {}
    for source in ("nvd", "redhat", "ghsa", "osv"):
        src = cvss.get(source) or {}
        score = src.get("V3Score") or src.get("V2Score")
        if isinstance(score, (float, int)):
            return float(score)
    # Fallback
    score = vuln.get("CVSSScore")
    try:
        return float(score)
    except Exception:
        return 0.0


def write_plaintext_findings(output_dir: str, repo_id: str, semgrep: Dict[str, Any], trivy: Dict[str, Any], total_files: Optional[int] = None) -> str:
    out_dir = Path(output_dir) / "findings"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{repo_id}_security_report.txt"

    # Gather Semgrep findings
    semgrep_results: List[Dict[str, Any]] = []
    try:
        semgrep_results = list(semgrep.get("results", [])) if isinstance(semgrep, dict) else []
    except Exception:
        semgrep_results = []

    # Gather Trivy findings and SBOM info
    trivy_results = trivy.get("Results", []) if isinstance(trivy, dict) else []
    trivy_vulns: List[Dict[str, Any]] = []
    trivy_misconfigs: List[Dict[str, Any]] = []
    trivy_secrets: List[Dict[str, Any]] = []
    sbom_pkgs: DefaultDict[str, Dict[str, Any]] = defaultdict(lambda: {"version": "", "type": "", "vuln_count": 0})

    for r in trivy_results or []:
        ptype = r.get("Type") or r.get("Class") or "filesystem"
        for v in r.get("Vulnerabilities", []) or []:
            v_copy = dict(v)
            v_copy["_ptype"] = ptype
            trivy_vulns.append(v_copy)
            pkg = v.get("PkgName") or "unknown"
            ver = v.get("InstalledVersion") or "unknown"
            key = f"{pkg}|{ver}|{ptype}"
            sbom_pkgs[key] = {"version": ver, "type": ptype, "vuln_count": sbom_pkgs[key]["vuln_count"] + 1}
        for m in r.get("Misconfigurations", []) or []:
            m_copy = dict(m)
            m_copy["_ptype"] = ptype
            trivy_misconfigs.append(m_copy)
        for s in r.get("Secrets", []) or []:
            s_copy = dict(s)
            s_copy["_ptype"] = ptype
            trivy_secrets.append(s_copy)

    # Build categorized lists by severity
    buckets: Dict[str, List[str]] = {"CRITICAL": [], "HIGH": [], "MEDIUM": [], "LOW": []}

    # Semgrep → map severities, create entries
    for res in semgrep_results:
        extra = res.get("extra", {})
        sev = _semgrep_severity_map(extra.get("severity", ""))
        check_id = extra.get("check_id") or extra.get("engine_kind") or "semgrep_finding"
        file_path = res.get("path") or "unknown"
        start = res.get("start", {})
        end = res.get("end", {})
        sl = start.get("line") or 0
        el = end.get("line") or sl
        msg = _to_ascii(extra.get("message", "NONE"))
        title = _to_ascii(str(check_id))
        location = _to_ascii(f"{file_path}:{sl}-{el}")
        entry = f"  - title: {title}|type: SAST|location: {location}|cvssScore: 0|impact: {msg}|remediation: NONE"
        buckets[sev].append(entry)

    # Trivy vulnerabilities (CVE)
    for v in trivy_vulns:
        sev = _trivy_severity_map(v.get("Severity", ""))
        vid = v.get("VulnerabilityID") or "CVE-UNKNOWN"
        pkg = v.get("PkgName") or "unknown"
        ver = v.get("InstalledVersion") or "unknown"
        score = _extract_cvss(v)
        impact = _to_ascii(v.get("Description", "NONE"))
        fix = v.get("FixedVersion")
        remediation = f"upgrade {pkg} to {fix}" if fix else "monitor vendor advisories"
        title = _to_ascii(f"{vid} {pkg}")
        location = _to_ascii(f"{pkg}:{ver}")
        entry = f"  - title: {title}|type: CVE|location: {location}|cvssScore: {score}|impact: {impact}|remediation: {remediation}"
        buckets[sev].append(entry)

    # Trivy misconfigurations → map to MEDIUM by default if unknown
    for m in trivy_misconfigs:
        sev = _trivy_severity_map(m.get("Severity", ""))
        title = _to_ascii(m.get("ID") or m.get("Title") or "misconfiguration")
        msg = _to_ascii(m.get("Message", "NONE"))
        location = _to_ascii(m.get("Resource") or m.get("Target") or "config")
        entry = f"  - title: {title}|type: SAST|location: {location}|cvssScore: 0|impact: {msg}|remediation: harden configuration"
        buckets[sev].append(entry)

    # Trivy secrets → treat as HIGH by default
    for s in trivy_secrets:
        title = _to_ascii(s.get("Title") or s.get("RuleID") or "secret")
        location = _to_ascii(s.get("Target") or s.get("FilePath") or "repo")
        entry = f"  - title: {title}|type: SAST|location: {location}|cvssScore: 0|impact: potential secret exposed|remediation: rotate and remove from repo"
        buckets["HIGH"].append(entry)

    # Sort entries within each severity alphabetically for determinism
    for k in buckets.keys():
        buckets[k] = sorted(buckets[k])

    # Counts
    total_semgrep = len(semgrep_results)
    total_trivy = len(trivy_vulns) + len(trivy_misconfigs) + len(trivy_secrets)
    critical = len(buckets["CRITICAL"])  # includes CVEs and any mapped criticals
    high = len(buckets["HIGH"]) + 0
    medium = len(buckets["MEDIUM"]) + 0
    low = len(buckets["LOW"]) + 0
    total = critical + high + medium + low

    # Build SBOM section
    sbom_lines: List[str] = []
    for key in sorted(sbom_pkgs.keys()):
        pkg, ver, ptype = key.split("|")
        vuln_count = sbom_pkgs[key]["vuln_count"]
        sbom_lines.append(f"  - package: {pkg}|version: {ver}|type: {ptype}|vulnerabilities: {vuln_count}")

    # Remediation priorities (simple heuristic)
    remediation: List[str] = []
    # Top CVE packages to upgrade first
    top_pkgs = sorted(sbom_pkgs.items(), key=lambda kv: (-kv[1]["vuln_count"], kv[0]))[:5]
    for key, meta in top_pkgs:
        pkg, ver, ptype = key.split("|")
        remediation.append(
            f"  - priority: HIGH|action: upgrade {pkg} from {ver}|category: dependency|effort: MEDIUM|impact: reduce CVE exposure"
        )
    # Secrets handling
    if trivy_secrets:
        remediation.append(
            "  - priority: CRITICAL|action: rotate exposed secrets and purge history|category: secret|effort: HIGH|impact: prevent credential compromise"
        )
    # SAST high-level
    if total_semgrep:
        remediation.append(
            "  - priority: HIGH|action: address top SAST rules (input validation, authz)|category: code|effort: MEDIUM|impact: mitigate exploitable flaws"
        )
    if not remediation:
        remediation.append(
            "  - priority: LOW|action: maintain dependency hygiene and monitoring|category: maintenance|effort: LOW|impact: continuous risk reduction"
        )

    # Compose report per schema
    lines: List[str] = []
    lines.append(f"EXECUTIVE_SUMMARY: {total}")
    tf_val = str(total_files) if isinstance(total_files, int) else "NONE"
    lines.append(f"  - totalFiles: {tf_val}")
    lines.append(f"  - semgrepViolations: {total_semgrep}")
    lines.append(f"  - trivyVulnerabilities: {total_trivy}")
    lines.append(f"  - criticalFindings: {critical}")
    lines.append(f"  - highFindings: {high}")
    lines.append(f"  - mediumFindings: {medium}")
    lines.append(f"  - lowFindings: {low}")
    lines.append("")

    lines.append(f"CRITICAL_VULNERABILITIES: {len(buckets['CRITICAL'])}")
    if buckets["CRITICAL"]:
        lines.extend(buckets["CRITICAL"])
    else:
        lines.append("  - title: NONE|type: NONE|location: NONE|cvssScore: 0|impact: NONE|remediation: NONE")
    lines.append("")

    lines.append(f"HIGH_VULNERABILITIES: {len(buckets['HIGH'])}")
    if buckets["HIGH"]:
        lines.extend(buckets["HIGH"])
    else:
        lines.append("  - title: NONE|type: NONE|location: NONE|cvssScore: 0|impact: NONE|remediation: NONE")
    lines.append("")

    lines.append(f"MEDIUM_VULNERABILITIES: {len(buckets['MEDIUM'])}")
    if buckets["MEDIUM"]:
        lines.extend(buckets["MEDIUM"])
    else:
        lines.append("  - title: NONE|type: NONE|location: NONE|cvssScore: 0|impact: NONE|remediation: NONE")
    lines.append("")

    lines.append(f"LOW_VULNERABILITIES: {len(buckets['LOW'])}")
    if buckets["LOW"]:
        lines.extend(buckets["LOW"])
    else:
        lines.append("  - title: NONE|type: NONE|location: NONE|cvssScore: 0|impact: NONE|remediation: NONE")
    lines.append("")

    lines.append(f"SOFTWARE_BILL_OF_MATERIALS: {len(sbom_lines)}")
    lines.extend(sbom_lines or ["  - package: NONE|version: NONE|type: NONE|vulnerabilities: 0"])
    lines.append("")

    lines.append(f"REMEDIATION_PRIORITIES: {len(remediation)}")
    lines.extend(remediation)

    content = "\n".join(lines)
    path.write_text(content, encoding="utf-8")
    return str(path)


def extract_normalized_findings(semgrep: Dict[str, Any], trivy: Dict[str, Any]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []

    # Semgrep findings
    try:
        semgrep_results = list(semgrep.get("results", [])) if isinstance(semgrep, dict) else []
    except Exception:
        semgrep_results = []
    for res in semgrep_results:
        extra = res.get("extra", {})
        severity = _semgrep_severity_map(extra.get("severity", ""))
        check_id = extra.get("check_id") or extra.get("engine_kind") or "semgrep_finding"
        file_path = res.get("path") or "unknown"
        start = res.get("start", {})
        end = res.get("end", {})
        sl = start.get("line") or 0
        el = end.get("line") or sl
        msg = _to_ascii(extra.get("message", "NONE"))
        title = _to_ascii(str(check_id))
        location = _to_ascii(f"{file_path}:{sl}-{el}")
        items.append({
            "severity": severity,
            "type": "SAST",
            "title": title,
            "location": location,
            "cvssScore": 0.0,
            "impact": msg,
            "remediation": "NONE",
        })

    # Trivy vulnerabilities
    trivy_results = trivy.get("Results", []) if isinstance(trivy, dict) else []
    trivy_vulns: List[Dict[str, Any]] = []
    trivy_misconfigs: List[Dict[str, Any]] = []
    trivy_secrets: List[Dict[str, Any]] = []
    for r in trivy_results or []:
        ptype = r.get("Type") or r.get("Class") or "filesystem"
        for v in r.get("Vulnerabilities", []) or []:
            v_copy = dict(v)
            v_copy["_ptype"] = ptype
            trivy_vulns.append(v_copy)
        for m in r.get("Misconfigurations", []) or []:
            m_copy = dict(m)
            m_copy["_ptype"] = ptype
            trivy_misconfigs.append(m_copy)
        for s in r.get("Secrets", []) or []:
            s_copy = dict(s)
            s_copy["_ptype"] = ptype
            trivy_secrets.append(s_copy)

    for v in trivy_vulns:
        severity = _trivy_severity_map(v.get("Severity", ""))
        vid = v.get("VulnerabilityID") or "CVE-UNKNOWN"
        pkg = v.get("PkgName") or "unknown"
        ver = v.get("InstalledVersion") or "unknown"
        score = _extract_cvss(v)
        impact = _to_ascii(v.get("Description", "NONE"))
        fix = v.get("FixedVersion")
        remediation = f"upgrade {pkg} to {fix}" if fix else "monitor vendor advisories"
        title = _to_ascii(f"{vid} {pkg}")
        location = _to_ascii(f"{pkg}:{ver}")
        items.append({
            "severity": severity,
            "type": "CVE",
            "title": title,
            "location": location,
            "cvssScore": float(score),
            "impact": impact,
            "remediation": remediation,
        })

    for m in trivy_misconfigs:
        severity = _trivy_severity_map(m.get("Severity", ""))
        title = _to_ascii(m.get("ID") or m.get("Title") or "misconfiguration")
        msg = _to_ascii(m.get("Message", "NONE"))
        location = _to_ascii(m.get("Resource") or m.get("Target") or "config")
        items.append({
            "severity": severity,
            "type": "SAST",
            "title": title,
            "location": location,
            "cvssScore": 0.0,
            "impact": msg,
            "remediation": "harden configuration",
        })

    for s in trivy_secrets:
        title = _to_ascii(s.get("Title") or s.get("RuleID") or "secret")
        location = _to_ascii(s.get("Target") or s.get("FilePath") or "repo")
        items.append({
            "severity": "HIGH",
            "type": "SAST",
            "title": title,
            "location": location,
            "cvssScore": 0.0,
            "impact": "potential secret exposed",
            "remediation": "rotate and remove from repo",
        })

    return items


def write_sbom(output_dir: str, repo_id: str, trivy: Dict[str, Any]) -> Optional[str]:
    """Generate SBOM in markdown format from Trivy scan results.

    Args:
        output_dir: Output directory path
        repo_id: Repository identifier
        trivy: Parsed Trivy JSON results

    Returns:
        Path to markdown SBOM if successful, None if failed
    """
    from datetime import datetime
    
    sbom_dir = Path(output_dir) / "sbom"
    sbom_dir.mkdir(parents=True, exist_ok=True)
    
    md_sbom_path = sbom_dir / f"{repo_id}_sbom.md"
    
    try:
        # Extract data from Trivy results
        trivy_results = trivy.get("Results", []) if isinstance(trivy, dict) else []
        
        # Collect all packages and vulnerabilities
        all_packages: List[Dict[str, Any]] = []
        all_vulnerabilities: List[Dict[str, Any]] = []
        package_vuln_map: Dict[str, int] = {}
        scan_diagnostics: List[str] = []
        
        for result in trivy_results:
            result_type = result.get("Type") or result.get("Class") or "unknown"
            target = result.get("Target", "unknown")
            
            # Log what was scanned
            scan_diagnostics.append(f"Scanned {result_type}: {target}")
            
            # Process packages (from package manager scan results)
            packages_in_result = result.get("Packages", []) or []
            if not packages_in_result and result_type in ["java", "python", "npm", "gem", "composer"]:
                scan_diagnostics.append(f"  → No packages found for {result_type} (no package manager file detected)")
            
            for pkg in packages_in_result:
                pkg_name = pkg.get("Name", "unknown")
                pkg_version = pkg.get("Version", "unknown")
                pkg_key = f"{pkg_name}@{pkg_version}"
                
                pkg_entry = {
                    "name": pkg_name,
                    "version": pkg_version,
                    "type": result_type,
                    "target": target,
                    "purl": pkg.get("Identifier", {}).get("PURL", "") if isinstance(pkg.get("Identifier"), dict) else "",
                    "licenses": pkg.get("Licenses", []),
                    "vulnerability_count": 0,
                }
                all_packages.append(pkg_entry)
                package_vuln_map[pkg_key] = 0
            
            # Process vulnerabilities (linked to packages)
            for vuln in result.get("Vulnerabilities", []) or []:
                vuln_copy = dict(vuln)
                vuln_copy["_result_type"] = result_type
                vuln_copy["_target"] = target
                all_vulnerabilities.append(vuln_copy)
                
                # Track vulnerability count per package
                pkg_name = vuln.get("PkgName", "unknown")
                pkg_version = vuln.get("InstalledVersion", "unknown")
                pkg_key = f"{pkg_name}@{pkg_version}"
                if pkg_key in package_vuln_map:
                    package_vuln_map[pkg_key] += 1
            
            # Update package entries with vulnerability counts
            for pkg_entry in all_packages:
                pkg_key = f"{pkg_entry['name']}@{pkg_entry['version']}"
                if pkg_key in package_vuln_map:
                    pkg_entry["vulnerability_count"] = package_vuln_map[pkg_key]
        
        # Calculate severity counts
        severity_counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
        for vuln in all_vulnerabilities:
            sev = _trivy_severity_map(vuln.get("Severity", ""))
            if sev in severity_counts:
                severity_counts[sev] += 1
        
        # Generate markdown SBOM content
        md_lines = []
        
        # Title
        md_lines.append(f"# Software Bill of Materials (SBOM)")
        md_lines.append(f"")
        md_lines.append(f"**Repository:** `{repo_id}`")
        md_lines.append(f"**Scan Time:** {datetime.utcnow().isoformat()}Z")
        md_lines.append(f"")
        
        # Table of Contents
        md_lines.append("## Table of Contents")
        md_lines.append("")
        md_lines.append("- [Overview](#overview)")
        md_lines.append("- [Scan Diagnostics](#scan-diagnostics)")
        md_lines.append("- [Software Inventory](#software-inventory)")
        if all_vulnerabilities:
            md_lines.append("- [Vulnerabilities](#vulnerabilities)")
            if severity_counts.get("CRITICAL"):
                md_lines.append("  - [Critical](#critical)")
            if severity_counts.get("HIGH"):
                md_lines.append("  - [High](#high)")
            if severity_counts.get("MEDIUM"):
                md_lines.append("  - [Medium](#medium)")
            if severity_counts.get("LOW"):
                md_lines.append("  - [Low](#low)")
        md_lines.append("")
        md_lines.append("---")
        md_lines.append("")
        
        # Overview Section
        md_lines.append("## Overview")
        md_lines.append("")
        md_lines.append(f"- **Total Packages Scanned:** {len(all_packages)}")
        md_lines.append(f"- **Total Vulnerabilities:** {len(all_vulnerabilities)}")
        md_lines.append(f"  - Critical: {severity_counts['CRITICAL']}")
        md_lines.append(f"  - High: {severity_counts['HIGH']}")
        md_lines.append(f"  - Medium: {severity_counts['MEDIUM']}")
        md_lines.append(f"  - Low: {severity_counts['LOW']}")
        md_lines.append("")
        md_lines.append("---")
        md_lines.append("")
        
        # Scan Diagnostics Section
        md_lines.append("## Scan Diagnostics")
        md_lines.append("")
        if scan_diagnostics:
            md_lines.append("**Scanning Results:**")
            md_lines.append("")
            for diag in scan_diagnostics:
                md_lines.append(f"- {diag}")
            md_lines.append("")
        else:
            md_lines.append("*No scan results available.*")
            md_lines.append("")
        
        if not all_packages:
            md_lines.append("**Why No Packages Detected?**")
            md_lines.append("")
            md_lines.append("Possible reasons:")
            md_lines.append("- No package manager files found (pom.xml, requirements.txt, package.json, Gemfile, composer.json, etc.)")
            md_lines.append("- Repository contains source code without explicit dependency declarations")
            md_lines.append("- Trivy scan detected only secrets or misconfigurations, not package vulnerabilities")
            md_lines.append("")
        
        md_lines.append("---")
        md_lines.append("")
        
        # Software Inventory Section
        md_lines.append("## Software Inventory")
        md_lines.append("")
        
        if all_packages:
            # Sort packages by vulnerability count (descending), then by name
            sorted_packages = sorted(
                all_packages,
                key=lambda p: (-p["vulnerability_count"], p["name"])
            )
            
            md_lines.append("| Package Name | Version | Type | Vulnerabilities |")
            md_lines.append("|--------------|---------|------|-----------------|")
            
            for pkg in sorted_packages:
                name = pkg["name"]
                version = pkg["version"]
                pkg_type = pkg["type"]
                vuln_count = pkg["vulnerability_count"]
                md_lines.append(f"| {name} | {version} | {pkg_type} | {vuln_count} |")
        else:
            md_lines.append("*No packages detected.*")
        
        md_lines.append("")
        md_lines.append("---")
        md_lines.append("")
        
        # Vulnerabilities Section
        if all_vulnerabilities:
            md_lines.append("## Vulnerabilities")
            md_lines.append("")
            
            severity_groups = _group_vulns_by_severity(all_vulnerabilities)
            
            # Process each severity level
            for severity_level in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
                vulns = severity_groups.get(severity_level, [])
                if not vulns:
                    continue
                
                md_lines.append(f"### {severity_level.title()}")
                md_lines.append("")
                md_lines.append(f"**Total {severity_level.title()} Vulnerabilities:** {len(vulns)}")
                md_lines.append("")
                
                # Sort by CVSS score (descending)
                sorted_vulns = sorted(vulns, key=lambda v: _extract_cvss(v), reverse=True)
                
                for i, vuln in enumerate(sorted_vulns, 1):
                    cve_id = vuln.get("VulnerabilityID", "UNKNOWN")
                    pkg_name = vuln.get("PkgName", "unknown")
                    installed_ver = vuln.get("InstalledVersion", "unknown")
                    fixed_ver = vuln.get("FixedVersion", "")
                    cvss_score = _extract_cvss(vuln)
                    title = vuln.get("Title", "")
                    description = vuln.get("Description", "No description available.")
                    
                    md_lines.append(f"#### {i}. {cve_id} - {pkg_name}")
                    md_lines.append("")
                    md_lines.append(f"- **Package:** {pkg_name}")
                    md_lines.append(f"- **Installed Version:** {installed_ver}")
                    if fixed_ver:
                        md_lines.append(f"- **Fixed Version:** {fixed_ver}")
                        md_lines.append(f"- **Remediation:** Upgrade {pkg_name} to version {fixed_ver}")
                    else:
                        md_lines.append(f"- **Fixed Version:** Not available")
                        md_lines.append(f"- **Remediation:** Monitor vendor advisories for patches")
                    md_lines.append(f"- **CVSS Score:** {cvss_score}")
                    md_lines.append(f"- **Severity:** {severity_level}")
                    if title:
                        md_lines.append(f"- **Title:** {title}")
                    md_lines.append("")
                    md_lines.append(f"**Description:**")
                    md_lines.append("")
                    md_lines.append(f"{description}")
                    md_lines.append("")
                    
                    # Add references if available
                    refs = vuln.get("References", [])
                    if refs:
                        md_lines.append("**References:**")
                        md_lines.append("")
                        for ref in refs[:5]:  # Limit to first 5 references
                            md_lines.append(f"- {ref}")
                        md_lines.append("")
                    
                    md_lines.append("---")
                    md_lines.append("")
        
        # Write markdown file
        content = "\n".join(md_lines)
        md_sbom_path.write_text(content, encoding="utf-8")
        log_with_timestamp("INFO", "Generated markdown SBOM")

        # Clean up any legacy raw JSON artifacts
        legacy_raw = sbom_dir / f"{repo_id}_trivy_raw.json"
        if legacy_raw.exists():
            try:
                legacy_raw.unlink()
            except Exception:
                pass
        for temp_path in sbom_dir.glob("*_raw_temp.json"):
            try:
                temp_path.unlink()
            except Exception:
                pass
        
        return str(md_sbom_path)
        
    except Exception as e:
        log_with_timestamp("ERROR", f"SBOM generation failed: {e}")
        return None


def _group_vulns_by_severity(vulnerabilities: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Group vulnerabilities by severity level."""
    groups: Dict[str, List[Dict[str, Any]]] = {
        "CRITICAL": [],
        "HIGH": [],
        "MEDIUM": [],
        "LOW": []
    }
    
    for vuln in vulnerabilities:
        severity = _trivy_severity_map(vuln.get("Severity", ""))
        if severity in groups:
            groups[severity].append(vuln)
    
    return groups
