from typing import Dict, Any, List, Optional
import os
import json
from pathlib import Path
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from litellm import completion

from config.settings import AppConfig
from rag.chroma_client import ChromaDBClient, CollectionName
from utils.prompt_loader import load_prompt


def _query_security_findings(
    chroma: ChromaDBClient,
    repo_identifier: str,
    limit: int = 20
) -> Dict[str, Any]:
    """Query security findings from ChromaDB."""
    try:
        results = chroma.get(
            collection=CollectionName.SECURITY_FINDINGS,
            where={"repo": repo_identifier},
            limit=limit,
        )

        if not results or not results.get("documents"):
            return {
                "success": False,
                "count": 0,
                "findings": []
            }

        findings_text = []
        for doc, meta in zip(results.get("documents", []), results.get("metadatas", [])):
            findings_text.append(f"{meta.get('severity', 'UNKNOWN')}: {doc[:300]}")

        return {
            "success": True,
            "count": len(findings_text),
            "findings": findings_text
        }
    except Exception as e:
        return {
            "success": False,
            "count": 0,
            "error": str(e),
            "findings": []
        }


def _query_migration_findings(
    chroma: ChromaDBClient,
    repo_identifier: str,
    limit: int = 20
) -> Dict[str, Any]:
    """Query migration assessment findings from ChromaDB."""
    try:
        results = chroma.get(
            collection=CollectionName.MIGRATION_FINDINGS,
            where={"repo": repo_identifier},
            limit=limit,
        )

        if not results or not results.get("documents"):
            return {
                "success": False,
                "count": 0,
                "findings": []
            }

        findings_text = []
        for doc, meta in zip(results.get("documents", []), results.get("metadatas", [])):
            findings_text.append(f"{meta.get('severity', 'UNKNOWN')}: {doc[:300]}")

        return {
            "success": True,
            "count": len(findings_text),
            "findings": findings_text
        }
    except Exception as e:
        return {
            "success": False,
            "count": 0,
            "error": str(e),
            "findings": []
        }


def _query_code_quality_findings(
    chroma: ChromaDBClient,
    repo_identifier: str,
    limit: int = 20
) -> Dict[str, Any]:
    """Query code quality findings from ChromaDB."""
    try:
        results = chroma.get(
            collection=CollectionName.CODE_QUALITY_FINDINGS,
            where={"repo": repo_identifier},
            limit=limit,
        )

        if not results or not results.get("documents"):
            return {
                "success": False,
                "count": 0,
                "findings": []
            }

        findings_text = []
        for doc, meta in zip(results.get("documents", []), results.get("metadatas", [])):
            findings_text.append(f"{meta.get('severity', 'UNKNOWN')}: {doc[:300]}")

        return {
            "success": True,
            "count": len(findings_text),
            "findings": findings_text
        }
    except Exception as e:
        return {
            "success": False,
            "count": 0,
            "error": str(e),
            "findings": []
        }


def _extract_findings_summary(findings_content: str) -> Dict[str, str]:
    """Extract key metrics from findings file content."""
    summary = {}
    lines = findings_content.split('\n')
    
    for i, line in enumerate(lines):
        line_lower = line.lower()
        if 'executive_summary' in line_lower and ':' in line:
            summary['executive_summary'] = line.split(':', 1)[1].strip()
        elif 'overall_complexity_score' in line_lower and ':' in line:
            summary['overall_complexity_score'] = line.split(':', 1)[1].strip()
        elif 'recommended_path' in line_lower and ':' in line:
            summary['recommended_path'] = line.split(':', 1)[1].strip()
        elif line_lower.startswith('critical') and ':' in line:
            summary['criticalfindings'] = line.split(':', 1)[1].strip().split()[0]
        elif line_lower.startswith('high') and ':' in line:
            summary['highfindings'] = line.split(':', 1)[1].strip().split()[0]
        elif line_lower.startswith('medium') and ':' in line:
            summary['mediumfindings'] = line.split(':', 1)[1].strip().split()[0]
        elif line_lower.startswith('low') and ':' in line:
            summary['lowfindings'] = line.split(':', 1)[1].strip().split()[0]
        elif 'aws' in line_lower and 'dependenc' in line_lower and ':' in line:
            summary['awsdependencies'] = line.split(':', 1)[1].strip().split()[0]
        elif 'azure' in line_lower and 'dependenc' in line_lower and ':' in line:
            summary['azuredependencies'] = line.split(':', 1)[1].strip().split()[0]
        elif 'on-prem' in line_lower or 'onprem' in line_lower and 'dependenc' in line_lower and ':' in line:
            summary['onpremdependencies'] = line.split(':', 1)[1].strip().split()[0]
        elif '12-factor' in line_lower or 'twelve' in line_lower and 'violation' in line_lower and ':' in line:
            summary['twelveFactorviolations'] = line.split(':', 1)[1].strip().split()[0]
        elif 'gcp' in line_lower and ':' in line:
            summary['gcprecommendations'] = line.split(':', 1)[1].strip().split()[0]
        elif 'total_issues' in line_lower or 'code quality issues' in line_lower and ':' in line:
            summary['total_issues'] = line.split(':', 1)[1].strip().split()[0]
    
    return summary


def _read_findings_file(config: AppConfig, repo_identifier: str, finding_type: str) -> Optional[str]:
    """Read findings file for the given type (security, code_quality, migration)."""
    try:
        findings_dir = Path(config.outputs_dir) / "findings"
        if not findings_dir.exists():
            return None

        # Map finding type to file pattern
        patterns = {
            "security": f"{repo_identifier.replace('/', '_')}_security_report.txt",
            "code_quality": f"{repo_identifier.replace('/', '_')}_code_quality_report.txt",
            "migration": f"{repo_identifier.replace('/', '_')}_migration_assessment.md"
        }

        if finding_type not in patterns:
            return None

        file_path = findings_dir / patterns[finding_type]
        if file_path.exists():
            with open(file_path, 'r') as f:
                return f.read()

        return None
    except Exception as e:
        print(f"Error reading findings file: {e}", flush=True)
        return None


def _get_repository_stats(config: AppConfig, repo_identifier: str) -> Dict[str, Any]:
    """Get basic repository statistics."""
    try:
        repo_path = Path(config.repos_dir) / repo_identifier.split('/')[-1]

        if not repo_path.exists():
            return {
                "success": False,
                "error": "Repository path not found"
            }

        # Count files by extension
        file_counts = {}
        total_files = 0

        for file_path in repo_path.rglob("*"):
            if file_path.is_file() and not any(x in str(file_path) for x in [".git", "__pycache__", "node_modules"]):
                ext = file_path.suffix or "no_extension"
                file_counts[ext] = file_counts.get(ext, 0) + 1
                total_files += 1

        return {
            "success": True,
            "total_files": total_files,
            "file_types": file_counts,
            "repo_path": str(repo_path)
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


def scoping_analyze_direct(
    config: AppConfig,
    repo_identifier: str,
    available_findings: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Execute scoping analysis using RAG approach to focus on relevant findings.

    Args:
        config: Application configuration
        repo_identifier: Repository identifier (e.g., "owner/repo")
        available_findings: List of finding types available (e.g., ["security", "migration"])

    Returns:
        Dictionary with success status and scope definition
    """
    try:
        # Initialize ChromaDB client
        chroma = ChromaDBClient(config.chroma_dir)
        available_findings = available_findings or []

        # Get repository stats (lightweight metadata)
        repo_stats = _get_repository_stats(config, repo_identifier)
        
        # Build focused findings context using RAG queries + summary metrics
        findings_context = ""
        
        # Security findings: summary metrics + RAG-selected top issues
        if "security" in available_findings:
            security_file = _read_findings_file(config, repo_identifier, "security")
            if security_file:
                summary = _extract_findings_summary(security_file)
                findings_context += "\n## SECURITY FINDINGS\n"
                findings_context += f"- Total vulnerabilities: {summary.get('executive_summary', 'unknown')}\n"
                findings_context += f"- Critical: {summary.get('criticalfindings', '0')}\n"
                findings_context += f"- High: {summary.get('highfindings', '0')}\n"
                findings_context += f"- Medium: {summary.get('mediumfindings', '0')}\n"
                
                # Use RAG to get top 3 most relevant security findings
                security_findings = _query_security_findings(chroma, repo_identifier, limit=5)
                if security_findings.get("success") and security_findings.get("findings"):
                    findings_context += "\n### Top Security Issues (from RAG):\n"
                    for finding in security_findings["findings"][:3]:
                        findings_context += f"- {finding}\n"

        # Code quality findings: summary + RAG-selected issues
        if "code_quality" in available_findings:
            quality_file = _read_findings_file(config, repo_identifier, "code_quality")
            if quality_file:
                summary = _extract_findings_summary(quality_file)
                findings_context += "\n## CODE QUALITY FINDINGS\n"
                findings_context += f"- Code quality issues: {summary.get('total_issues', '0')}\n"
                
                # Use RAG for top code quality findings
                quality_findings = _query_code_quality_findings(chroma, repo_identifier, limit=5)
                if quality_findings.get("success") and quality_findings.get("findings"):
                    findings_context += "\n### Top Code Quality Issues (from RAG):\n"
                    for finding in quality_findings["findings"][:3]:
                        findings_context += f"- {finding}\n"

        # Migration assessment findings: summary + RAG-selected issues
        if "migration" in available_findings:
            migration_file = _read_findings_file(config, repo_identifier, "migration")
            summary = _extract_findings_summary(migration_file) if migration_file else {}
            findings_context += "\n## MIGRATION ASSESSMENT FINDINGS\n"
            findings_context += f"- Overall complexity: {summary.get('overall_complexity_score', 'unknown')}\n"
            findings_context += f"- Recommended path: {summary.get('recommended_path', 'unknown')}\n"
            
            # Use RAG to get top migration findings
            migration_findings = _query_migration_findings(chroma, repo_identifier, limit=5)
            if migration_findings.get("success") and migration_findings.get("findings"):
                findings_context += "\n### Top Migration Issues (from RAG):\n"
                for finding in migration_findings["findings"][:3]:
                    findings_context += f"- {finding}\n"

        # Load system prompt
        prompt_template = load_prompt("scoping_agent.txt")
        if not prompt_template:
            raise RuntimeError("Missing prompt: scoping_agent.txt")

        # Build focused analysis prompt with RAG-filtered findings
        analysis_prompt = f"""{prompt_template}

Repository: {repo_identifier}
Total Files: {repo_stats.get('total_files', 'unknown')}

Available Findings: {', '.join(available_findings) if available_findings else 'None'}
{findings_context}

Based on the specific findings above, create a comprehensive scope definition. Focus on the concrete issues identified."""

        # Call LLM for scoping analysis
        response = completion(
            model=config.model_name,
            messages=[{"role": "user", "content": analysis_prompt}],
            temperature=0.1,
            max_tokens=8000,
        )

        scope_text = response.choices[0].message.content.strip()

        # Validate that output starts with PRIORITIES and contains expected sections
        if not scope_text.startswith("PRIORITIES"):
            # If not starting with PRIORITIES, try to extract it
            if "PRIORITIES" in scope_text:
                scope_text = scope_text[scope_text.find("PRIORITIES"):]
            else:
                # Malformed response
                return {
                    "success": False,
                    "error": "LLM response did not contain expected PRIORITIES section",
                    "response_length": len(scope_text)
                }

        # Write to file
        output_file = Path(config.outputs_dir) / "findings" / f"{repo_identifier.replace('/', '_')}_scope.txt"
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w') as f:
            f.write(scope_text)

        # Parse declared counts from section headers for accurate logging
        sections = {
            "priorities": 0,
            "key_files": 0,
            "constraints": 0,
            "success_metrics": 0,
            "anti_goals": 0,
            "risks": 0,
            "assumptions": 0,
            "unknowns": 0,
            "phases": 0,
            "validation": 0,
            "cost_constraints": 0,
            "slo_targets": 0,
        }

        section_map = {
            "PRIORITIES": "priorities",
            "KEY_FILES": "key_files",
            "CONSTRAINTS": "constraints",
            "SUCCESS_METRICS": "success_metrics",
            "ANTI_GOALS": "anti_goals",
            "RISKS": "risks",
            "ASSUMPTIONS": "assumptions",
            "UNKNOWNS": "unknowns",
            "INCREMENTAL_PLAN": "phases",
            "VALIDATION_PLAN": "validation",
            "COST_CONSTRAINTS": "cost_constraints",
            "SLO_TARGETS": "slo_targets",
        }

        for line in scope_text.splitlines():
            if ":" not in line:
                continue
            key_part, remainder = line.split(":", 1)
            header = key_part.strip()
            target = section_map.get(header)
            if not target:
                continue
            try:
                declared_count = int(remainder.strip().split()[0])
            except (ValueError, IndexError):
                continue
            sections[target] = declared_count

        return {
            "success": True,
            "scope_text": scope_text,
            "txt_path": str(output_file),
            "sections": sections,
            "repo_identifier": repo_identifier,
            "available_findings": available_findings,
            "output_length": len(scope_text)
        }

    except Exception as e:
        import traceback
        return {
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc(),
            "repo_identifier": repo_identifier
        }


def build_agent(config: AppConfig) -> Agent:
    """Build ADK agent for scoping analysis."""
    # Initialize LiteLLM model
    model = LiteLlm(model=config.model_name)

    # Load system instruction
    system_instruction = load_prompt("scoping_agent.txt")
    if not system_instruction:
        raise RuntimeError("Missing prompt: scoping_agent.txt")

    def scoping_analyze(repo_identifier: str, available_findings: Optional[List[str]] = None) -> Dict[str, Any]:
        """Analyze repository scope."""
        return scoping_analyze_direct(config, repo_identifier, available_findings=available_findings)

    # Create agent
    agent = Agent(
        name="scoping_agent",
        model=model,
        description="Creates comprehensive scope definitions from available findings",
        instruction=system_instruction,
        tools=[scoping_analyze],
    )

    return agent
