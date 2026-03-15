from __future__ import annotations

import json
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path

from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm

from config.settings import AppConfig
from rag.chroma_client import ChromaDBClient, CollectionName
from utils.logging import log_with_timestamp
from tools.migration_tools import (
    load_migration_rules,
    normalize_rules,
    analyze_evidence,
    MigrationRule,
    AnalysisResult,
    ComplexityScoreResult,
    run_semgrep_custom,
    run_grep_search,
    run_ast_parser_search,
    run_manual_analysis,
    extract_semgrep_evidence,
    extract_trivy_evidence,
)
from tools.security_tools import run_trivy_scan
from agents.complexity_scoring_agent import score_rule_batch
from utils.prompt_loader import load_prompt


def _score_to_recommendation(score: float) -> str:
    """
    Map complexity score to migration recommendation.
    
    Score ranges:
    - 1.0 - 3.5: Rehost (Lift & Shift)
    - 3.6 - 7.0: Replatform (Lift & Reshape)  
    - 7.1 - 10.0: Refactor / Re-architect
    """
    if score <= 3.5:
        return "Rehost (Lift & Shift)"
    if score <= 7.0:
        return "Replatform (Lift & Reshape)"
    return "Refactor / Re-architect"


def _apply_combiner(combiner: str, evidence_count: int) -> bool:
    if combiner == "any_match":
        return evidence_count > 0
    return evidence_count > 0


def _to_relative(repo_path: str, file_path: str) -> str:
    try:
        repo_root = Path(repo_path).resolve()
        target = Path(file_path).resolve()
        return str(target.relative_to(repo_root))
    except Exception:
        return file_path


def _group_rules_by_domain(rules: List[MigrationRule]) -> List[List[MigrationRule]]:
    """
    Batch rules into groups for efficient LLM-based complexity scoring.
    
    This function is domain-agnostic - it batches rules sequentially without
    assuming any knowledge about rule domains or migration type. This ensures
    the agent works with any migration type and any rule structure.
    
    Rules are batched in groups of 5-6 to enable the LLM to reason over
    multiple related rules together while reducing token overhead.
    
    Args:
        rules: List of migration rules (order-preserving from JSON)
    
    Returns:
        List of rule batches, each containing 5-6 rules
    """
    batches: List[List[MigrationRule]] = []
    
    # Batch rules sequentially without domain assumptions
    for i in range(0, len(rules), 6):
        batch = rules[i : i + 6]
        batches.append(batch)
    
    return batches


def _write_migration_report(
    output_dir: str,
    repo_id: str,
    migration_type: str,
    complexity_score: float,
    recommended_path: str,
    rule_results: List[Dict[str, Any]],
) -> str:
    out_dir = Path(output_dir) / "findings"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{repo_id}_migration_assessment.md"

    lines: List[str] = [
        "# Migration Assessment Report",
        "",
        f"- migration_type: {migration_type}",
        f"- overall_complexity_score: {complexity_score:.2f}",
        f"- recommended_path: {recommended_path}",
        "",
        "## Detailed Answers",
        "",
    ]

    for result in rule_results:
        lines.append(f"### {result['id']}: {result['question']}")
        lines.append("")
        lines.append(f"- weight: {result['weight']}")
        lines.append(f"- finding_value: {result['finding_value']}")
        lines.append(f"- matched_complexity: {result.get('matched_complexity', 'none')}")
        lines.append(f"- weighted_contribution: {result['weighted_contribution']:.2f}")
        lines.append(f"- justification: {result.get('justification', 'No justification available')}")
        lines.append(f"- confidence: {result.get('confidence', 0):.2f}")
        lines.append("- evidence:")
        if result["evidence"]:
            for ev in result["evidence"]:
                lines.append(f"  - {ev['file']}:{ev['line']} — {ev['snippet']}")
        else:
            lines.append("  - No evidence found")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


def _analyze_impl(
    config: AppConfig,
    chroma: ChromaDBClient,
    repo_identifier: str,
    repo_path: str,
    migration_rules_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Analyze migration feasibility using rule-batched evidence collection and LLM-based complexity scoring.
    
    Workflow:
    1. Load migration rules
    2. Collect and analyze evidence for each rule (without classification)
    3. Group rules into batches (5-6 rules per batch)
    4. Score each batch using complexity scoring agent with LLM reasoning
    5. Assemble results and write report
    
    Args:
        config: Application configuration
        chroma: ChromaDB client for storage
        repo_identifier: Unique repo identifier
        repo_path: Absolute path to repository
        migration_rules_path: Optional custom rules path
    
    Returns:
        Dictionary with assessment results and report path
    """
    try:
        # Load and normalize rules
        rules_data = load_migration_rules(migration_rules_path or config.migration_rules_path)
        migration_type, rules = normalize_rules(rules_data)
        log_with_timestamp("INFO", f"Loaded {len(rules)} migration rules for type: {migration_type}")

        if not rules:
            log_with_timestamp("ERROR", "No migration rules provided")
            return {
                "success": False,
                "error": "No migration rules provided",
                "repo_identifier": repo_identifier,
            }

        # Phase 1: Collect and analyze evidence for all rules
        evidence_by_rule: Dict[str, Tuple[List[Any], AnalysisResult]] = {}
        
        for rule in rules:
            evidence = []
            tool = rule.tool
            log_with_timestamp("INFO", f"Processing rule {rule.id}: {rule.question}")

            # Run appropriate analysis tool
            if tool == "semgrep":
                semgrep_results = run_semgrep_custom(repo_path, rule.command_payload, rule.target_files)
                evidence = extract_semgrep_evidence(semgrep_results)
            elif tool == "trivy":
                trivy_results = run_trivy_scan(repo_path)
                evidence = extract_trivy_evidence(trivy_results)
            elif tool == "grep":
                evidence = run_grep_search(repo_path, rule.command_payload, rule.target_files)
            elif tool == "ast_parser":
                evidence = run_ast_parser_search(repo_path, rule.command_payload, rule.target_files)
            elif tool == "manual":
                evidence = run_manual_analysis(repo_path, rule.command_payload, rule.target_files)
            else:
                evidence = []

            log_with_timestamp("INFO", f"  Rule {rule.id}: Found {len(evidence)} evidence items")

            # Check if evidence satisfies combiner logic
            found = _apply_combiner(rule.combiner, len(evidence))
            
            # Analyze evidence into structured signals (no classification yet)
            if found:
                analysis = analyze_evidence(evidence, tool)
            else:
                analysis = AnalysisResult(
                    file_count=0,
                    affected_lines=[],
                    pattern_categories=[],
                    quantitative_metrics={"total_matches": 0},
                    tool_type=tool,
                    raw_evidence=[]
                )
            
            evidence_by_rule[rule.id] = (evidence, analysis)

        # Phase 2: Group rules into batches and score using LLM
        rule_batches = _group_rules_by_domain(rules)
        model = LiteLlm(model=config.model_name)
        log_with_timestamp("INFO", f"Created {len(rule_batches)} rule batches for complexity scoring")
        
        complexity_scores: Dict[str, ComplexityScoreResult] = {}
        
        for batch_idx, batch in enumerate(rule_batches, 1):
            log_with_timestamp("INFO", f"Scoring batch {batch_idx}/{len(rule_batches)} with {len(batch)} rules: {[r.id for r in batch]}")
            # Extract corresponding analysis results for this batch
            analysis_batch = [evidence_by_rule[rule.id][1] for rule in batch]
            
            # Score the batch using LLM-based complexity scoring agent
            batch_scores = score_rule_batch(config, model, batch, analysis_batch)
            log_with_timestamp("INFO", f"  Batch {batch_idx}: Received {len(batch_scores)} scores")
            
            # Store scores by rule ID
            for rule, score in zip(batch, batch_scores):
                complexity_scores[rule.id] = score
                log_with_timestamp("INFO", f"    {rule.id}: {score.matched_criteria} (confidence: {score.confidence:.2f})")

        log_with_timestamp("INFO", f"Complexity scoring complete. Received scores for {len(complexity_scores)} rules")

        # Phase 3: Assemble final results
        rule_results: List[Dict[str, Any]] = []
        total_weight = 0.0
        total_score = 0.0

        for rule in rules:
            evidence, analysis = evidence_by_rule[rule.id]
            score_result = complexity_scores.get(rule.id)
            
            if score_result is None:
                # Fallback if scoring failed
                finding_value = 0
                matched_complexity = "inconclusive"
                justification = "Complexity scoring failed - result unavailable"
                confidence = 0.0
            else:
                finding_value = score_result.complexity_value
                matched_complexity = score_result.matched_criteria
                justification = score_result.justification
                confidence = score_result.confidence
            
            weighted = finding_value * rule.weight
            total_weight += float(rule.weight)
            total_score += float(weighted)

            rule_results.append({
                "id": rule.id,
                "question": rule.question,
                "weight": rule.weight,
                "finding_value": finding_value,
                "matched_complexity": matched_complexity,
                "weighted_contribution": weighted,
                "justification": justification,
                "confidence": confidence,
                "evidence": [
                    {"file": _to_relative(repo_path, ev.file), "line": ev.line, "snippet": ev.snippet}
                    for ev in evidence[:10]
                ],
            })

        # Apply weighted normalization formula with 3-point max
        if total_weight <= 0:
            complexity_score = 1.0
        else:
            max_possible_score = 3.0 * total_weight
            complexity_score = (total_score / max_possible_score) * 10.0
            complexity_score = max(1.0, min(10.0, complexity_score))

        recommended_path = _score_to_recommendation(complexity_score)

        report_path = _write_migration_report(
            config.outputs_dir,
            repo_identifier,
            migration_type,
            complexity_score,
            recommended_path,
            rule_results,
        )

        # Phase 4: Store findings in vector database
        if rule_results:
            texts: List[str] = []
            metas: List[Dict[str, Any]] = []
            ids: List[str] = []
            for i, r in enumerate(rule_results):
                text = f"{r['id']} | {r['question']} | finding: {r['finding_value']} | {r['matched_complexity']}"
                texts.append(text)
                metas.append({
                    "repo": repo_identifier,
                    "kind": "migration_finding",
                    "rule_id": r["id"],
                    "weight": r["weight"],
                    "found": r["finding_value"] > 0,
                    "migration_type": migration_type,
                    "complexity_level": r["matched_complexity"],
                    "complexity_value": r["finding_value"],
                    "confidence": r.get("confidence", 0),
                    "severity": "HIGH" if r["finding_value"] >= 3 else "MEDIUM" if r["finding_value"] >= 1.5 else "LOW",
                })
                ids.append(f"{repo_identifier}:migration:{i}")
            vectors = [[0.0, 0.0, 0.0] for _ in texts]
            chroma.add_embeddings(
                collection=CollectionName.MIGRATION_FINDINGS,
                ids=ids,
                embeddings=vectors,
                metadatas=metas,
                documents=texts,
            )

        return {
            "success": True,
            "repo_identifier": repo_identifier,
            "migration_type": migration_type,
            "complexity_score": complexity_score,
            "recommended_path": recommended_path,
            "report_path": report_path,
            "collections": [CollectionName.MIGRATION_FINDINGS],
        }
    except Exception as exc:
        import traceback
        return {
            "success": False,
            "error": str(exc),
            "repo_identifier": repo_identifier,
            "traceback": traceback.format_exc(),
        }


def build_agent(config: AppConfig, chroma: ChromaDBClient) -> Agent:
    instruction = load_prompt("migration_assessment_agent.txt")
    if not instruction:
        raise RuntimeError("Missing prompt: migration_assessment_agent.txt")

    model = LiteLlm(model=config.model_name)

    def migration_assess(repo_identifier: str, repo_path: str, migration_rules_path: Optional[str] = None) -> Dict[str, Any]:
        """Run migration assessment and write markdown report.

        Args:
            repo_identifier: The short repo id (e.g., directory name)
            repo_path: Absolute path to local repo folder
            migration_rules_path: Optional path to schema rules JSON
        Returns:
            A dictionary with report path, score, and recommended path
        """
        return _analyze_impl(config, chroma, repo_identifier, repo_path, migration_rules_path)

    agent = Agent(
        name="migration_assessment",
        model=model,
        description="Assesses migration feasibility and outputs complexity scoring",
        instruction=instruction,
        tools=[migration_assess],
    )

    return agent


def migration_assess_direct(
    config: AppConfig,
    chroma: ChromaDBClient,
    repo_identifier: str,
    repo_path: str,
    migration_rules_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Direct callable for orchestrator to run migration assessment."""
    return _analyze_impl(config, chroma, repo_identifier, repo_path, migration_rules_path)
