from typing import Dict, Any, List
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm

from config.settings import AppConfig
from rag.chroma_client import ChromaDBClient, CollectionName
from tools.git_tools import clone_repository, parse_repo_identifier
from tools.parsing_tools import parse_code_files
from tools.embedding_tools import generate_embeddings
from utils.prompt_loader import load_prompt


def _ingest_impl(config: AppConfig, chroma: ChromaDBClient, repo_url: str, force_reindex: bool = False) -> Dict[str, Any]:
    repo_id, repo_path = clone_repository(repo_url, config.repos_dir, token=getattr(config, "git_token", None))

    docs = parse_code_files(repo_path)
    if not docs:
        return {
            "success": False,
            "repo_identifier": repo_id,
            "repo_path": repo_path,
            "chunks": 0,
            "embeddings": 0,
            "message": "No code files found",
        }

    ids: List[str] = []
    texts: List[str] = []
    metas: List[Dict[str, Any]] = []
    for doc_id, text, metadata in docs:
        ids.append(f"{repo_id}:{doc_id}")
        texts.append(text)
        # Merge repo identifier with chunk metadata (file_path, chunk_index, start_line, end_line)
        meta = {"repo": repo_id, "source": str(doc_id)}
        meta.update(metadata)
        metas.append(meta)

    # Embed in one batch for now (can batch in future)
    vectors = generate_embeddings(texts, model=config.embedding_model)
    chroma.add_embeddings(
        collection=CollectionName.CODE_EMBEDDINGS,
        ids=ids,
        embeddings=vectors,
        metadatas=metas,
        documents=texts,
    )

    return {
        "success": True,
        "repo_identifier": repo_id,
        "repo_path": repo_path,
        "chunks": len(texts),
        "embeddings": len(vectors),
        "collection": CollectionName.CODE_EMBEDDINGS,
    }


def build_agent(config: AppConfig, chroma: ChromaDBClient) -> Agent:
    instruction = load_prompt("repository_ingestion_agent.txt")
    if not instruction:
        raise RuntimeError("Missing prompt: repository_ingestion_agent.txt")

    model = LiteLlm(model=config.model_name)

    def ingest_repository(repo_url: str, force_reindex: bool = False) -> Dict[str, Any]:
        """Clone a repository, parse code files into chunks, embed, and index into ChromaDB.

        Args:
            repo_url: The git URL to the repository.
            force_reindex: If true, reindex even if repository already exists locally.
        Returns:
            A dictionary with ingestion stats and paths.
        """
        return _ingest_impl(config, chroma, repo_url, force_reindex)

    agent = Agent(
        name="repository_ingestion",
        model=model,
        description="Indexes code into ChromaDB for downstream RAG",
        instruction=instruction,
        tools=[ingest_repository],
    )

    return agent


def ingest_repository_direct(config: AppConfig, chroma: ChromaDBClient, repo_url: str, force_reindex: bool = False) -> Dict[str, Any]:
    """Direct callable for orchestrator to run ingestion without ADK tool dispatch."""
    return _ingest_impl(config, chroma, repo_url, force_reindex)
