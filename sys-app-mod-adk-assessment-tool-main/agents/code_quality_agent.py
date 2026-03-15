from typing import Dict, Any, List, Optional
import json
import time
import re
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from litellm import completion
from pathlib import Path

from config.settings import AppConfig
from rag.chroma_client import ChromaDBClient, CollectionName
from utils.prompt_loader import load_prompt
from utils.logging import log_with_timestamp


def _validate_finding_schema(finding: Dict[str, Any]) -> bool:
    """Validate that a finding has required fields.
    
    Args:
        finding: Finding dictionary to validate
        
    Returns:
        True if finding has all required fields, False otherwise
    """
    required_fields = {"title", "severity", "category", "location", "description", "recommendation"}
    return all(field in finding and finding[field] for field in required_fields)


def _extract_json_array(content: str) -> Optional[List[Dict[str, Any]]]:
    """Extract and parse JSON array from content with robust extraction.
    
    Args:
        content: String content potentially containing JSON
        
    Returns:
        Parsed list of dictionaries or None if extraction fails
    """
    # Try to find JSON array using regex
    match = re.search(r'\[.*\]', content, re.DOTALL)
    if not match:
        return None
    
    json_str = match.group(0)
    try:
        parsed = json.loads(json_str)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass
    
    return None


def _run_quality_analysis_batch_with_retry(
    config: AppConfig, 
    analysis_prompt: str, 
    repo_identifier: str, 
    batch_num: int,
    max_retries: int = 3
) -> List[Dict[str, Any]]:
    """Run quality analysis for a batch with retry logic and exponential backoff.
    
    Args:
        config: Application configuration
        analysis_prompt: The prompt to send to LLM
        repo_identifier: Repository identifier for logging
        batch_num: Batch number for logging
        max_retries: Maximum number of retry attempts (hardcoded to 3)
        
    Returns:
        List of findings from this batch, or empty list if all retries fail
    """
    batch_findings: List[Dict[str, Any]] = []
    backoff_delays = [1, 2, 4]  # Exponential backoff: 1s, 2s, 4s
    
    for attempt in range(max_retries):
        try:
            log_with_timestamp("DEBUG", f"Code quality analysis for {repo_identifier} (batch {batch_num}, attempt {attempt + 1}/{max_retries})")
            
            response = completion(
                model=config.model_name,
                messages=[{"role": "user", "content": analysis_prompt}],
                temperature=0.3,
                max_tokens=8000,
            )
            content = response.choices[0].message.content
            
            # Try to extract JSON array
            parsed_json = _extract_json_array(content)
            if parsed_json is None:
                raise ValueError("No JSON array found in response")
            
            # Validate each finding
            validated_findings = []
            for finding in parsed_json:
                if _validate_finding_schema(finding):
                    validated_findings.append(finding)
                else:
                    log_with_timestamp("WARNING", f"Skipping invalid finding schema in batch {batch_num}: missing required fields")
            
            if not validated_findings:
                raise ValueError("No findings passed schema validation")
            
            batch_findings = validated_findings
            log_with_timestamp("INFO", f"Successfully extracted {len(batch_findings)} findings from batch {batch_num}")
            break  # Success, exit retry loop
            
        except json.JSONDecodeError as e:
            log_with_timestamp("WARNING", f"JSON parse error for {repo_identifier} (batch {batch_num}, attempt {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                delay = backoff_delays[attempt]
                log_with_timestamp("INFO", f"Retrying batch {batch_num} in {delay}s...")
                time.sleep(delay)
        except ValueError as e:
            log_with_timestamp("WARNING", f"Invalid JSON structure in {repo_identifier} (batch {batch_num}, attempt {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                delay = backoff_delays[attempt]
                log_with_timestamp("INFO", f"Retrying batch {batch_num} in {delay}s...")
                time.sleep(delay)
        except Exception as e:
            log_with_timestamp("ERROR", f"LLM analysis failed for {repo_identifier} (batch {batch_num}, attempt {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                delay = backoff_delays[attempt]
                log_with_timestamp("INFO", f"Retrying batch {batch_num} in {delay}s...")
                time.sleep(delay)
    
    if not batch_findings:
        log_with_timestamp("WARNING", f"Batch {batch_num} skipped after {max_retries} attempts - no valid findings extracted")
    
    return batch_findings


def _run_quality_analysis(config: AppConfig, chroma: ChromaDBClient, repo_identifier: str, total_files: int | None = None) -> tuple[str, List[Dict[str, Any]]]:
    """Run LLM-based code quality analysis on code embeddings."""

    results = chroma.get(
        collection=CollectionName.CODE_EMBEDDINGS,
        where={"repo": repo_identifier},
        limit=100,  # Limit to avoid token overflow
    )

    if not results or not results.get("documents"):
        return _write_empty_quality_report(config.outputs_dir, repo_identifier, total_files), []

    documents = results["documents"]
    metadatas = results.get("metadatas", [])

    prompt_template = load_prompt("code_quality_agent.txt")
    if not prompt_template:
        raise RuntimeError("Missing prompt: code_quality_agent.txt")

    all_findings: List[Dict[str, Any]] = []
    batch_size = 10
    skipped_batches = []

    for i in range(0, len(documents), batch_size):
        batch_docs = documents[i : i + batch_size]
        batch_metas = metadatas[i : i + batch_size]
        batch_num = i // batch_size + 1

        code_samples = []
        for j, (doc, meta) in enumerate(zip(batch_docs, batch_metas)):
            file_path = meta.get("file_path", meta.get("source", f"file_{i + j}"))
            start_line = meta.get("start_line", 0)
            end_line = meta.get("end_line", 0)
            location = f"{file_path}:{start_line}-{end_line}" if start_line > 0 else file_path
            code_samples.append(f"### {location}\n{doc[:1000]}")

        analysis_prompt = f"{prompt_template}\n\nRepository: {repo_identifier}\n\nCode to analyze:\n\n" + "\n\n".join(code_samples)

        batch_findings = _run_quality_analysis_batch_with_retry(
            config, analysis_prompt, repo_identifier, batch_num, max_retries=3
        )
        
        if batch_findings:
            all_findings.extend(batch_findings)
        else:
            skipped_batches.append(batch_num)

    report_path = _write_quality_report(config.outputs_dir, repo_identifier, all_findings, total_files, skipped_batches)

    return report_path, all_findings


def _write_empty_quality_report(output_dir: str, repo_id: str, total_files: int | None) -> str:
    """Write empty quality report when no code found."""
    out_dir = Path(output_dir) / "findings"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{repo_id}_code_quality_report.txt"
    
    tf_val = str(total_files) if isinstance(total_files, int) else "NONE"
    content = f"""EXECUTIVE_SUMMARY: 0
  - totalFiles: {tf_val}
  - qualityIssues: 0
  - criticalIssues: 0
  - highIssues: 0
  - mediumIssues: 0
  - lowIssues: 0

CRITICAL_QUALITY_ISSUES: 0
  - title: NONE|category: NONE|location: NONE|description: NONE|recommendation: NONE

HIGH_QUALITY_ISSUES: 0
  - title: NONE|category: NONE|location: NONE|description: NONE|recommendation: NONE

MEDIUM_QUALITY_ISSUES: 0
  - title: NONE|category: NONE|location: NONE|description: NONE|recommendation: NONE

LOW_QUALITY_ISSUES: 0
  - title: NONE|category: NONE|location: NONE|description: NONE|recommendation: NONE
"""
    path.write_text(content, encoding="utf-8")
    return str(path)


def _write_quality_report(output_dir: str, repo_id: str, findings: List[Dict[str, Any]], total_files: int | None, skipped_batches: List[int] | None = None) -> str:
    """Write code quality findings to structured plaintext report."""
    out_dir = Path(output_dir) / "findings"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{repo_id}_code_quality_report.txt"
    
    # Categorize by severity
    buckets = {"CRITICAL": [], "HIGH": [], "MEDIUM": [], "LOW": []}
    for f in findings:
        sev = f.get("severity", "MEDIUM").upper()
        if sev not in buckets:
            sev = "MEDIUM"
        title = f.get("title", "Quality Issue").replace("|", "/").replace("\n", " ")[:200]
        category = f.get("category", "Other").replace("|", "/")[:50]
        location = f.get("location", "unknown").replace("|", "/")[:200]
        description = f.get("description", "NONE").replace("|", "/").replace("\n", " ")[:400]
        recommendation = f.get("recommendation", "review").replace("|", "/").replace("\n", " ")[:400]
        entry = f"  - title: {title}|category: {category}|location: {location}|description: {description}|recommendation: {recommendation}"
        buckets[sev].append(entry)
    
    # Sort for determinism
    for k in buckets:
        buckets[k] = sorted(buckets[k])
    
    # Build report
    critical = len(buckets["CRITICAL"])
    high = len(buckets["HIGH"])
    medium = len(buckets["MEDIUM"])
    low = len(buckets["LOW"])
    total = critical + high + medium + low
    
    tf_val = str(total_files) if isinstance(total_files, int) else "NONE"
    lines = [
        f"EXECUTIVE_SUMMARY: {total}",
        f"  - totalFiles: {tf_val}",
        f"  - qualityIssues: {total}",
        f"  - criticalIssues: {critical}",
        f"  - highIssues: {high}",
        f"  - mediumIssues: {medium}",
        f"  - lowIssues: {low}",
        "",
        f"CRITICAL_QUALITY_ISSUES: {critical}",
    ]
    if buckets["CRITICAL"]:
        lines.extend(buckets["CRITICAL"])
    else:
        lines.append("  - title: NONE|category: NONE|location: NONE|description: NONE|recommendation: NONE")
    lines.append("")
    
    lines.append(f"HIGH_QUALITY_ISSUES: {high}")
    if buckets["HIGH"]:
        lines.extend(buckets["HIGH"])
    else:
        lines.append("  - title: NONE|category: NONE|location: NONE|description: NONE|recommendation: NONE")
    lines.append("")
    
    lines.append(f"MEDIUM_QUALITY_ISSUES: {medium}")
    if buckets["MEDIUM"]:
        lines.extend(buckets["MEDIUM"])
    else:
        lines.append("  - title: NONE|category: NONE|location: NONE|description: NONE|recommendation: NONE")
    lines.append("")
    
    lines.append(f"LOW_QUALITY_ISSUES: {low}")
    if buckets["LOW"]:
        lines.extend(buckets["LOW"])
    else:
        lines.append("  - title: NONE|category: NONE|location: NONE|description: NONE|recommendation: NONE")
    
    # Add incomplete scan note if batches were skipped
    if skipped_batches:
        lines.append("")
        lines.append(f"⚠️ INCOMPLETE SCAN: {len(skipped_batches)} batches skipped due to parsing failures (batches: {', '.join(map(str, skipped_batches))})")
    
    content = "\n".join(lines)
    path.write_text(content, encoding="utf-8")
    return str(path)


def _analyze_impl(config: AppConfig, chroma: ChromaDBClient, repo_identifier: str, repo_path: str, total_files: int | None = None) -> Dict[str, Any]:
    """Run LLM-based code quality analysis."""
    # Run quality analysis
    quality_report_path, quality_findings = _run_quality_analysis(config, chroma, repo_identifier, total_files)

    # Index code quality findings in Chroma
    if quality_findings:
        texts: List[str] = []
        metas: List[Dict[str, Any]] = []
        ids: List[str] = []
        for i, f in enumerate(quality_findings):
            title = f.get("title", "Quality Issue")
            category = f.get("category", "Other")
            location = f.get("location", "unknown")
            description = f.get("description", "NONE")
            recommendation = f.get("recommendation", "review")
            text = f"{title} | {category} | {location} | description: {description} | recommendation: {recommendation}"
            texts.append(text)
            metas.append({
                "repo": repo_identifier,
                "kind": "quality_finding",
                "severity": f.get("severity", "MEDIUM"),
                "category": category,
                "location": location,
            })
            ids.append(f"{repo_identifier}:quality:{i}")
        # Use placeholder 3D vectors to match existing collection dimension
        vectors = [[0.0, 0.0, 0.0] for _ in texts]
        chroma.add_embeddings(
            collection=CollectionName.CODE_QUALITY_FINDINGS,
            ids=ids,
            embeddings=vectors,
            metadatas=metas,
            documents=texts,
        )

    return {
        "success": True,
        "repo_identifier": repo_identifier,
        "quality_report_path": quality_report_path,
        "quality_findings_count": len(quality_findings),
        "collections": [CollectionName.CODE_QUALITY_FINDINGS],
    }


def build_agent(config: AppConfig, chroma: ChromaDBClient) -> Agent:
    instruction = load_prompt("code_quality_agent.txt")
    if not instruction:
        raise RuntimeError("Missing prompt: code_quality_agent.txt")

    model = LiteLlm(model=config.model_name)

    def analyze_quality(repo_identifier: str, repo_path: str, total_files: int | None = None) -> Dict[str, Any]:
        """Run LLM-based code quality analysis on indexed code.

        Args:
            repo_identifier: The short repo id (e.g., directory name)
            repo_path: Absolute path to local repo folder (unused, for signature compatibility)
            total_files: Total number of code files analyzed
        Returns:
            A dictionary with quality report path and findings count
        """
        return _analyze_impl(config, chroma, repo_identifier, repo_path, total_files)

    agent = Agent(
        name="code_quality",
        model=model,
        description="Runs LLM-based code quality analysis, writes report, indexes metadata",
        instruction=instruction,
        tools=[analyze_quality],
    )

    return agent


def code_quality_analyze_direct(config: AppConfig, chroma: ChromaDBClient, repo_identifier: str, repo_path: str, total_files: int | None = None) -> Dict[str, Any]:
    """Direct callable for orchestrator to run quality analysis without ADK tool dispatch."""
    return _analyze_impl(config, chroma, repo_identifier, repo_path, total_files=total_files)
