from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from litellm import completion

from config.settings import AppConfig
from tools.migration_tools import (
    MigrationRule,
    AnalysisResult,
    ComplexityScoreResult,
)
from utils.prompt_loader import load_prompt
from utils.logging import log_with_timestamp


def _format_analysis_for_scoring(rule: MigrationRule, analysis: AnalysisResult) -> Dict[str, Any]:
    """
    Format structured analysis result into a readable summary for the LLM.
    
    Args:
        rule: The migration rule with question and criteria
        analysis: The structured analysis result
    
    Returns:
        Dictionary with formatted analysis suitable for LLM consumption
    """
    return {
        "rule_id": rule.id,
        "question": rule.question,
        "tool_type": analysis.tool_type,
        "evidence_count": len(analysis.raw_evidence),
        "unique_files_affected": analysis.file_count,
        "patterns_detected": analysis.pattern_categories,
        "quantitative_summary": {
            "total_matches": analysis.quantitative_metrics.get("total_matches", 0),
            "files_with_evidence": analysis.file_count,
            "average_per_file": round(analysis.quantitative_metrics.get("average_matches_per_file", 0), 2),
        },
        "sample_evidence": [
            {"file": ev.file, "line": ev.line, "snippet": ev.snippet}
            for ev in analysis.raw_evidence[:5]
        ],
        "low_complexity_criteria": rule.low_complexity_criteria,
        "moderate_complexity_criteria": rule.moderate_complexity_criteria,
        "high_complexity_criteria": rule.high_complexity_criteria,
    }


def _parse_scoring_response(response_text: str, rule_ids: List[str]) -> List[Dict[str, Any]]:
    """
    Parse LLM response with complexity scores for multiple rules.
    
    Expected format: JSON array with objects containing:
    - rule_id: str
    - complexity_level: "low" | "moderate" | "high" | "inconclusive"
    - complexity_value: 1 | 2 | 3 | 0
    - confidence: float (0.0-1.0)
    - justification: str
    - analysis_summary: dict
    
    Prompt enforces pure JSON output with no markdown or extra text.
    
    Args:
        response_text: Raw JSON response from LLM
        rule_ids: Expected rule IDs for validation
    
    Returns:
        List of parsed score dictionaries
    """
    try:
        # Parse JSON directly (prompt enforces pure JSON output)
        parsed = json.loads(response_text.strip())
        
        if not isinstance(parsed, list):
            raise ValueError("Expected JSON array")
        
        # Validate and normalize each score item
        valid_scores = []
        for item in parsed:
            if not isinstance(item, dict) or "rule_id" not in item or "complexity_level" not in item:
                continue
            
            # Normalize complexity level
            level = item.get("complexity_level", "inconclusive").lower()
            if level not in ["low", "moderate", "high", "inconclusive"]:
                level = "inconclusive"
            
            # Extract or compute complexity value
            value = item.get("complexity_value", 0)
            if not isinstance(value, int) or value not in [0, 1, 2, 3]:
                value = {"low": 1, "moderate": 2, "high": 3, "inconclusive": 0}.get(level, 0)
            
            score_item = {
                "rule_id": item.get("rule_id"),
                "complexity_level": level,
                "complexity_value": value,
                "confidence": float(item.get("confidence", 0.5)),
                "justification": item.get("justification", "No justification provided"),
                "analysis_summary": item.get("analysis_summary", {}),
            }
            valid_scores.append(score_item)
        log_with_timestamp("INFO", f"Successfully parsed {len(valid_scores)} valid scores from LLM response")
        return valid_scores
        
    except (json.JSONDecodeError, ValueError) as e:
        log_with_timestamp("ERROR", f"JSON parsing failed: {e}")
        
        # Try to recover by finding the last complete JSON object and closing the array
        try:
            log_with_timestamp("DEBUG", "Attempting JSON recovery...")
            # Find all closing braces and try progressively from the end
            text = response_text.strip()
            for i in range(len(text) - 1, -1, -1):
                if text[i] == '}':
                    # Try closing the array at this position
                    attempt = text[:i+1] + "]"
                    try:
                        parsed = json.loads(attempt)
                        if isinstance(parsed, list) and len(parsed) > 0:
                            log_with_timestamp("DEBUG", f"JSON recovery successful at position {i}")
                            # Return what we recovered
                            valid_scores = []
                            for item in parsed:
                                if isinstance(item, dict) and "rule_id" in item and "complexity_level" in item:
                                    level = item.get("complexity_level", "inconclusive").lower()
                                    if level not in ["low", "moderate", "high", "inconclusive"]:
                                        level = "inconclusive"
                                    value = item.get("complexity_value", 0)
                                    if not isinstance(value, int) or value not in [0, 1, 2, 3]:
                                        value = {"low": 1, "moderate": 2, "high": 3, "inconclusive": 0}.get(level, 0)
                                    score_item = {
                                        "rule_id": item.get("rule_id"),
                                        "complexity_level": level,
                                        "complexity_value": value,
                                        "confidence": float(item.get("confidence", 0.5)),
                                        "justification": item.get("justification", "No justification provided"),
                                        "analysis_summary": item.get("analysis_summary", {}),
                                    }
                                    valid_scores.append(score_item)
                            log_with_timestamp("INFO", f"Successfully recovered {len(valid_scores)} valid scores from malformed JSON")
                            return valid_scores
                    except:
                        continue
        except Exception as recovery_err:
            log_with_timestamp("DEBUG", f"JSON recovery failed: {recovery_err}")
        
        log_with_timestamp("WARNING", f"Returning inconclusive for all {len(rule_ids)} rules")
        return [
            {
                "rule_id": rid,
                "complexity_level": "inconclusive",
                "complexity_value": 0,
                "confidence": 0.0,
                "justification": "LLM response parsing failed",
                "analysis_summary": {},
            }
            for rid in rule_ids
        ]


def score_rule_batch(
    config: AppConfig,
    model: LiteLlm,
    rule_batch: List[MigrationRule],
    analysis_batch: List[AnalysisResult],
) -> List[ComplexityScoreResult]:
    """
    Score a batch of rules (5-6 domain-grouped rules) using LLM reasoning.
    
    This function processes multiple rules of similar domain in a single LLM call,
    enabling the model to reason about patterns across related questions while
    reducing token overhead.
    
    Args:
        config: Application configuration
        model: LiteLlm model instance for inference
        rule_batch: List of 5-6 migration rules (should be domain-grouped)
        analysis_batch: Corresponding analysis results for each rule
    
    Returns:
        List of ComplexityScoreResult objects with detailed justifications
    """
    if len(rule_batch) != len(analysis_batch):
        raise ValueError("Rule batch and analysis batch must have same length")
    
    if not rule_batch:
        return []
    
    log_with_timestamp("INFO", f"Scoring batch of {len(rule_batch)} rules: {[r.id for r in rule_batch]}")
    
    # Format analyses for the prompt
    formatted_analyses = [
        _format_analysis_for_scoring(rule, analysis)
        for rule, analysis in zip(rule_batch, analysis_batch)
    ]
    
    # Load the complexity scoring prompt template
    prompt_template = load_prompt("complexity_scoring_agent.txt")
    if not prompt_template:
        raise RuntimeError("Missing prompt: complexity_scoring_agent.txt")
    
    # Build the prompt with rule batches
    rule_sections = "\n".join([
        json.dumps(analysis, indent=2)
        for analysis in formatted_analyses
    ])
    
    prompt = f"""## Rules to Score (Batch of {len(rule_batch)}):

{rule_sections}

Analyze each rule's evidence and classify its complexity level. Return ONLY a valid JSON array with no markdown, preamble, or trailing text. Start with [ and end with ]."""
    
    log_with_timestamp("DEBUG", f"Built prompt with {len(prompt)} characters for batch scoring")
    
    try:
        # Call LLM for scoring
        log_with_timestamp("INFO", f"Calling LLM for batch complexity scoring...")
        response = completion(
            model=config.model_name,
            messages=[
                {"role": "system", "content": prompt_template},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=1500,
        )

        response_text = response.choices[0].message.content.strip()
        log_with_timestamp("DEBUG", f"Received LLM response ({len(response_text)} chars)")
        
        # Parse response
        parsed_scores = _parse_scoring_response(response_text, [r.id for r in rule_batch])
        
        # Validate we got scores for all rules
        if len(parsed_scores) != len(rule_batch):
            log_with_timestamp("WARNING", f"Batch returned {len(parsed_scores)} scores but expected {len(rule_batch)}")
            # Fill missing scores with inconclusive
            score_map = {s["rule_id"]: s for s in parsed_scores}
            parsed_scores = []
            for rule in rule_batch:
                if rule.id in score_map:
                    parsed_scores.append(score_map[rule.id])
                else:
                    log_with_timestamp("WARNING", f"Missing score for rule {rule.id} - using inconclusive")
                    parsed_scores.append({
                        "rule_id": rule.id,
                        "complexity_level": "inconclusive",
                        "complexity_value": 0,
                        "confidence": 0.0,
                        "justification": "LLM did not return score for this rule",
                        "analysis_summary": {},
                    })
        
        # Convert parsed scores to ComplexityScoreResult objects
        results = []
        for parsed in parsed_scores:
            result = ComplexityScoreResult(
                complexity_value=parsed["complexity_value"],
                matched_criteria=parsed["complexity_level"],
                justification=parsed["justification"],
                confidence=parsed["confidence"],
                analysis_summary=parsed.get("analysis_summary", {}),
            )
            results.append(result)
        
        return results
    
    except Exception as e:
        log_with_timestamp("ERROR", f"Batch scoring failed: {e}")
        # If LLM call fails, return inconclusive results
        return [
            ComplexityScoreResult(
                complexity_value=0,
                matched_criteria="inconclusive",
                justification=f"Complexity scoring failed: {str(e)}",
                confidence=0.0,
                analysis_summary={},
            )
            for _ in rule_batch
        ]


def build_agent(config: AppConfig) -> Agent:
    """Build the complexity scoring agent."""
    instruction = load_prompt("complexity_scoring_agent.txt")
    if not instruction:
        raise RuntimeError("Missing prompt: complexity_scoring_agent.txt")
    
    model = LiteLlm(model=config.model_name)
    
    def score_rules_batch(
        rules_json: str,
        analyses_json: str,
    ) -> Dict[str, Any]:
        """
        Score a batch of rules using LLM reasoning.
        
        Args:
            rules_json: JSON string of MigrationRule objects
            analyses_json: JSON string of AnalysisResult objects
        
        Returns:
            Dictionary with scoring results
        """
        try:
            rules_data = json.loads(rules_json)
            analyses_data = json.loads(analyses_json)
            
            # Reconstruct rule and analysis objects
            rules = []
            for r in rules_data:
                rule = MigrationRule(
                    id=r["id"],
                    question=r["question"],
                    weight=r["weight"],
                    tool=r["tool"],
                    command_payload=r["command_payload"],
                    target_files=r["target_files"],
                    if_found=r.get("if_found", 0.0),
                    if_not_found=r.get("if_not_found", 0.0),
                    low_complexity_criteria=r.get("low_complexity_criteria", ""),
                    moderate_complexity_criteria=r.get("moderate_complexity_criteria", ""),
                    high_complexity_criteria=r.get("high_complexity_criteria", ""),
                    combiner=r.get("combiner", "any_match"),
                )
                rules.append(rule)
            
            analyses = []
            for a in analyses_data:
                analysis = AnalysisResult(
                    file_count=a["file_count"],
                    affected_lines=a["affected_lines"],
                    pattern_categories=a["pattern_categories"],
                    quantitative_metrics=a["quantitative_metrics"],
                    tool_type=a["tool_type"],
                    raw_evidence=[],  # Evidence items not serialized in JSON
                )
                analyses.append(analysis)
            
            # Score the batch
            results = score_rule_batch(config, model, rules, analyses)
            
            return {
                "success": True,
                "results": [
                    {
                        "complexity_value": r.complexity_value,
                        "matched_criteria": r.matched_criteria,
                        "justification": r.justification,
                        "confidence": r.confidence,
                        "analysis_summary": r.analysis_summary,
                    }
                    for r in results
                ],
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
            }
    
    agent = Agent(
        name="complexity_scoring",
        model=model,
        description="Scores migration complexity using LLM reasoning over structured evidence",
        instruction=instruction,
        tools=[score_rules_batch],
    )
    
    return agent
