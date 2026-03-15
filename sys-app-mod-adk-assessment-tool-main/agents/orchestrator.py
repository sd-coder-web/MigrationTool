import asyncio
from typing import Dict, Any, Optional
from google.adk.agents import Agent, ParallelAgent
from google.adk.runners import Runner
from google.adk.models.lite_llm import LiteLlm

from config.settings import AppConfig
from rag.chroma_client import ChromaDBClient
from agents.repository_ingestion_agent import build_agent as build_ingestion_agent, ingest_repository_direct
from agents.security_analysis_agent import build_agent as build_security_agent, security_analyze_direct
from agents.code_quality_agent import build_agent as build_quality_agent, code_quality_analyze_direct
from agents.migration_assessment_agent import build_agent as build_migration_agent, migration_assess_direct
from agents.remediation_consultant_agent import build_agent as build_remediation_agent, remediation_consultant_direct
from agents.scoping_agent import build_agent as build_scoping_agent, scoping_analyze_direct
from tools.git_tools import parse_repo_identifier
from tools.storage_tools import cleanup_old_findings
from tools.parsing_tools import count_code_files
from utils.prompt_loader import load_prompt


class AppAssessmentOrchestrator:
    def __init__(self, config: AppConfig, chroma: ChromaDBClient) -> None:
        self.config = config
        self.chroma = chroma
        self.ingestion_agent = build_ingestion_agent(config, chroma)
        self.security_agent = build_security_agent(config, chroma)
        self.quality_agent = build_quality_agent(config, chroma)
        self.migration_agent = build_migration_agent(config, chroma)
        self.remediation_agent = build_remediation_agent(config, chroma)
        self.scoping_agent = build_scoping_agent(config)

        instruction = load_prompt("orchestrator_agent.txt")
        if not instruction:
            raise RuntimeError("Missing prompt: orchestrator_agent.txt")

        self.agent = Agent(
            name="orchestrator",
            model=LiteLlm(model=config.model_name),
            description="Coordinates ingestion, security, code quality, remediation, and scoping phases",
            instruction=instruction,
            tools=[
                self.invoke_repository_ingestion,
                self.invoke_security_analysis,
                self.invoke_code_quality_analysis,
                self.invoke_migration_assessment,
                self.invoke_remediation_enrichment,
                self.invoke_scoping_analysis,
                self.cleanup_storage,
            ],
        )

    def invoke_repository_ingestion(self, repo_url: str) -> Dict[str, Any]:
        """Invoke repository ingestion and return its result."""
        # Call direct ingestion function to ensure deterministic behavior
        return ingest_repository_direct(self.config, self.chroma, repo_url)

    def invoke_security_analysis(self, repo_identifier: str, repo_path: str, total_files: int | None = None) -> Dict[str, Any]:
        """Invoke security analysis on a local repository path."""
        # Call direct security function to ensure deterministic behavior
        return security_analyze_direct(self.config, self.chroma, repo_identifier, repo_path, total_files=total_files)

    def invoke_code_quality_analysis(self, repo_identifier: str, repo_path: str, total_files: int | None = None) -> Dict[str, Any]:
        """Invoke LLM-based code quality analysis on indexed code."""
        # Call direct quality function
        return code_quality_analyze_direct(self.config, self.chroma, repo_identifier, repo_path, total_files=total_files)

    def invoke_migration_assessment(self, repo_identifier: str, repo_path: str) -> Dict[str, Any]:
        """Invoke migration assessment on a local repository path."""
        return migration_assess_direct(self.config, self.chroma, repo_identifier, repo_path)

    def invoke_remediation_enrichment(self, repo_identifier: str) -> Dict[str, Any]:
        """Invoke remediation consultant to generate developer TODO guidance."""
        return remediation_consultant_direct(self.config, self.chroma, repo_identifier)

    def invoke_scoping_analysis(self, repo_identifier: str, available_findings: Optional[list] = None) -> Dict[str, Any]:
        """Invoke scoping analysis to create comprehensive scope definitions."""
        # Call direct scoping function
        return scoping_analyze_direct(self.config, repo_identifier, available_findings=available_findings)

    def cleanup_storage(self, keep_last: int = 5) -> Dict[str, Any]:
        """Cleanup old findings in outputs directory."""
        cleanup_old_findings(self.config.outputs_dir, keep_last=keep_last)
        return {"success": True, "kept": keep_last}

    async def _security_analysis_async(self, repo_identifier: str, repo_path: str, total_files: int | None = None) -> Dict[str, Any]:
        """Async wrapper for security analysis (runs in thread pool)."""
        return await asyncio.to_thread(
            security_analyze_direct, 
            self.config, 
            self.chroma, 
            repo_identifier, 
            repo_path, 
            total_files=total_files
        )

    async def _code_quality_analysis_async(self, repo_identifier: str, repo_path: str, total_files: int | None = None) -> Dict[str, Any]:
        """Async wrapper for code quality analysis (runs in thread pool)."""
        return await asyncio.to_thread(
            code_quality_analyze_direct, 
            self.config, 
            self.chroma, 
            repo_identifier, 
            repo_path, 
            total_files=total_files
        )

    async def _migration_assessment_async(self, repo_identifier: str, repo_path: str) -> Dict[str, Any]:
        """Async wrapper for migration assessment (runs in thread pool)."""
        return await asyncio.to_thread(
            migration_assess_direct, 
            self.config, 
            self.chroma, 
            repo_identifier, 
            repo_path
        )

    async def run(self, repo_url: str, phases: Optional[str] = None) -> Dict[str, Any]:
        phases_list = [p.strip() for p in (phases or "ingestion,security,quality,migration,scoping").split(",") if p.strip()]
        status: Dict[str, Any] = {"completed_phases": [], "artifacts": {}}

        if "ingestion" in phases_list:
            print("[INF] Repository Ingestion", flush=True)
            ing = self.invoke_repository_ingestion(repo_url)
            status["ingestion"] = ing
            if ing.get("success"):
                status["completed_phases"].append("ingestion")
                chunk_count = ing.get("chunks", 0)
                print(f"      └─ {chunk_count} code chunks ingested ✓", flush=True)
            else:
                print(f"      └─ Failed: {ing.get('error', 'Unknown error')} ✗", flush=True)
                return status

        # Run security, quality, and migration in parallel if multiple are requested
        parallel_phases = [p for p in ["security", "quality", "migration"] if p in phases_list]
        
        if parallel_phases:
            repo_id = status.get("ingestion", {}).get("repo_identifier") or parse_repo_identifier(repo_url)
            repo_path = status.get("ingestion", {}).get("repo_path")
            if not repo_path:
                raise RuntimeError("repo_path missing for analysis phases")
            
            # Count code files once for all phases
            try:
                total_files = count_code_files(repo_path)
            except Exception:
                total_files = None

            # Run parallel analysis phases
            print(f"[INF] Running {len(parallel_phases)} analysis phases in parallel: {', '.join(parallel_phases)}", flush=True)
            
            try:
                # Create tasks for parallel execution
                tasks = {}
                if "security" in parallel_phases:
                    tasks["security"] = self._security_analysis_async(repo_id, repo_path, total_files)
                if "quality" in parallel_phases:
                    tasks["quality"] = self._code_quality_analysis_async(repo_id, repo_path, total_files)
                if "migration" in parallel_phases:
                    tasks["migration"] = self._migration_assessment_async(repo_id, repo_path)
                
                # Execute all tasks concurrently
                results = await asyncio.gather(*tasks.values(), return_exceptions=True)
                
                # Process results
                for phase_name, result in zip(tasks.keys(), results):
                    if isinstance(result, Exception):
                        print(f"[ERR] {phase_name.capitalize()} Analysis failed with exception: {result}", flush=True)
                        status[phase_name] = {"success": False, "error": str(result)}
                        raise result  # Fail entire workflow on any parallel agent failure
                    else:
                        status[phase_name] = result
                        
                        # Log phase-specific results
                        if phase_name == "security" and result.get("success"):
                            status["completed_phases"].append("security")
                            report_path = result.get("report_path", "")
                            findings_count = 0
                            critical = 0
                            high = 0
                            medium = 0
                            low = 0
                            if report_path:
                                try:
                                    with open(report_path, 'r') as f:
                                        first_line = f.readline()
                                        if first_line.startswith("EXECUTIVE_SUMMARY:"):
                                            findings_count = int(first_line.split(":")[1].strip())
                                        for _ in range(15):
                                            line = f.readline()
                                            if "criticalFindings:" in line:
                                                critical = int(line.split(":")[1].strip())
                                            elif "highFindings:" in line:
                                                high = int(line.split(":")[1].strip())
                                            elif "mediumFindings:" in line:
                                                medium = int(line.split(":")[1].strip())
                                            elif "lowFindings:" in line:
                                                low = int(line.split(":")[1].strip())
                                except Exception:
                                    pass
                            print(f"      └─ Security: {findings_count} findings (C:{critical} H:{high} M:{medium} L:{low}) ✓", flush=True)
                        elif phase_name == "security":
                            print(f"      └─ Security: Failed: {result.get('error', 'Unknown error')} ✗", flush=True)
                        
                        if phase_name == "quality" and result.get("success"):
                            status["completed_phases"].append("quality")
                            issues_count = result.get("quality_findings_count", 0)
                            print(f"      └─ Code Quality: {issues_count} issues identified ✓", flush=True)
                        elif phase_name == "quality":
                            print(f"      └─ Code Quality: Failed: {result.get('error', 'Unknown error')} ✗", flush=True)
                        
                        if phase_name == "migration" and result.get("success"):
                            status["completed_phases"].append("migration")
                            score = result.get("complexity_score", 0)
                            path = result.get("recommended_path", "Unknown")
                            print(f"      └─ Migration: Complexity Score: {score:.2f}/10 ({path}) ✓", flush=True)
                        elif phase_name == "migration":
                            print(f"      └─ Migration: Failed: {result.get('error', 'Unknown error')} ✗", flush=True)
                
            except Exception as e:
                print(f"[ERR] Parallel analysis failed: {e}", flush=True)
                raise

        if "remediation" in phases_list:
            print("[INF] Remediation Consultant", flush=True)
            repo_id = status.get("ingestion", {}).get("repo_identifier") or parse_repo_identifier(repo_url)
            # Only run if we have findings from previous phases
            has_findings = any(
                phase in status["completed_phases"]
                for phase in ["security", "quality"]
            )
            if has_findings:
                remediation = self.invoke_remediation_enrichment(repo_identifier=repo_id)
                status["remediation"] = remediation
                if remediation.get("success"):
                    status["completed_phases"].append("remediation")
                    total_count = remediation.get("total_findings", 0)
                    unique_count = remediation.get("unique_findings", 0)
                    print(f"      └─ {total_count} findings processed ({unique_count} unique) ✓", flush=True)
                else:
                    print(f"      └─ Failed: {remediation.get('error', 'Unknown error')} ✗", flush=True)
            else:
                status["remediation"] = {"success": False, "message": "No findings to enrich"}
                print(f"      └─ Skipped (no findings from earlier phases)", flush=True)

        if "scoping" in phases_list:
            print("[INF] Scoping Analysis", flush=True)
            repo_id = status.get("ingestion", {}).get("repo_identifier") or parse_repo_identifier(repo_url)
            # Determine which findings are available
            available_findings = []
            if "security" in status.get("completed_phases", []):
                available_findings.append("security")
            if "quality" in status.get("completed_phases", []):
                available_findings.append("code_quality")
            if "migration" in status.get("completed_phases", []):
                available_findings.append("migration")
            
            scoping = self.invoke_scoping_analysis(repo_identifier=repo_id, available_findings=available_findings)
            status["scoping"] = scoping
            if scoping.get("success"):
                status["completed_phases"].append("scoping")
                sections = scoping.get("sections", {})
                priorities_count = sections.get("priorities", 0)
                phases_count = sections.get("phases", 0)
                print(f"      └─ Scope created ({priorities_count} priorities, {phases_count} phases) ✓", flush=True)
            else:
                print(f"      └─ Failed: {scoping.get('error', 'Unknown error')} ✗", flush=True)

        return status
