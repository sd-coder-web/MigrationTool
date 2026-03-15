from typing import Dict, Any, List
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm

from config.settings import AppConfig
from rag.chroma_client import ChromaDBClient, CollectionName
from tools.security_tools import run_semgrep_scan, run_trivy_scan, write_plaintext_findings, write_sbom, extract_normalized_findings
from tools.git_tools import parse_repo_identifier
from utils.prompt_loader import load_prompt
from tools.embedding_tools import generate_embeddings


def _analyze_impl(config: AppConfig, chroma: ChromaDBClient, repo_identifier: str, repo_path: str, total_files: int | None = None) -> Dict[str, Any]:
    # Run security scans (Semgrep auto + Trivy)
    semgrep = run_semgrep_scan(repo_path, config)
    trivy = run_trivy_scan(repo_path, repo_identifier)

    # Write security findings report and SBOM
    report_path = write_plaintext_findings(config.outputs_dir, repo_identifier, semgrep, trivy, total_files=total_files)
    sbom_path = write_sbom(config.outputs_dir, repo_identifier, trivy)

    # Index security findings in Chroma
    findings: List[Dict[str, Any]] = extract_normalized_findings(semgrep, trivy)
    if findings:
        texts: List[str] = []
        metas: List[Dict[str, Any]] = []
        ids: List[str] = []
        for i, f in enumerate(findings):
            text = f"{f['title']} | {f['type']} | {f['location']} | impact: {f['impact']} | remediation: {f['remediation']}"
            texts.append(text)
            metas.append({
                "repo": repo_identifier,
                "kind": "finding",
                "severity": f.get("severity"),
                "type": f.get("type"),
                "location": f.get("location"),
                "cvssScore": f.get("cvssScore", 0.0),
            })
            ids.append(f"{repo_identifier}:finding:{i}")
        # Use placeholder 3D vectors to match existing collection dimension
        vectors = [[0.0, 0.0, 0.0] for _ in texts]
        chroma.add_embeddings(
            collection=CollectionName.SECURITY_FINDINGS,
            ids=ids,
            embeddings=vectors,
            metadatas=metas,
            documents=texts,
        )

    return {
        "success": True,
        "repo_identifier": repo_identifier,
        "report_path": report_path,
        "sbom_path": sbom_path,
        "collections": [CollectionName.SECURITY_FINDINGS],
    }


def build_agent(config: AppConfig, chroma: ChromaDBClient) -> Agent:
    instruction = load_prompt("security_analysis_agent.txt")
    if not instruction:
        raise RuntimeError("Missing prompt: security_analysis_agent.txt")

    model = LiteLlm(model=config.model_name)

    def security_analyze(repo_identifier: str, repo_path: str) -> Dict[str, Any]:
        """Run Semgrep and Trivy scanners, write plaintext report and SBOM, and store metadata.

        Args:
            repo_identifier: The short repo id (e.g., directory name)
            repo_path: Absolute path to local repo folder
        Returns:
            A dictionary with report path, sbom path, and collection names
        """
        return _analyze_impl(config, chroma, repo_identifier, repo_path)

    agent = Agent(
        name="security_analysis",
        model=model,
        description="Runs Semgrep/Trivy, writes report and SBOM, indexes metadata",
        instruction=instruction,
        tools=[security_analyze],
    )

    return agent


def security_analyze_direct(config: AppConfig, chroma: ChromaDBClient, repo_identifier: str, repo_path: str, total_files: int | None = None) -> Dict[str, Any]:
    """Direct callable for orchestrator to run security analysis without ADK tool dispatch."""
    return _analyze_impl(config, chroma, repo_identifier, repo_path, total_files=total_files)
