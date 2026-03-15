import asyncio
from typing import Dict, Any, Optional
from config.settings import load_env
from rag.chroma_client import ChromaDBClient
from agents.orchestrator import AppAssessmentOrchestrator
from utils.logging import setup_logger
from utils.preflight import check_scanners_installed


async def run_workflow(repo_url: str, phases: Optional[str] = None) -> Dict[str, Any]:
    logger = setup_logger()
    cfg = load_env()
    logger.info(f"Using model={cfg.model_name} embeddings={cfg.embedding_model}")
    chroma = ChromaDBClient(cfg.chroma_dir)

    orch = AppAssessmentOrchestrator(cfg, chroma)
    # Require scanners since orchestrator runs all phases by default
    check_scanners_installed()
    
    print("\n" + "="*60)
    print("Starting ADK Assessment Workflow")
    print("="*60)
    
    result = await orch.run(repo_url=repo_url, phases=phases)
    
    print("\n" + "="*60)
    print(f"Completed phases: {', '.join(result.get('completed_phases', []))}")
    print("="*60 + "\n")
    
    return result
