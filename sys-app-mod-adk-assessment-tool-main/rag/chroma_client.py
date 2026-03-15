from typing import Iterable, List, Dict, Any, Optional
import chromadb
from chromadb import Client
from chromadb.config import Settings


class CollectionName:
    CODE_EMBEDDINGS = "code_embeddings"
    SECURITY_FINDINGS = "security_findings"
    CODE_QUALITY_FINDINGS = "code_quality_findings"
    MIGRATION_FINDINGS = "migration_findings"


class ChromaDBClient:
    def __init__(self, persist_dir: str) -> None:
        self._client: Client = chromadb.PersistentClient(path=persist_dir, settings=Settings())

    def get_or_create(self, name: str):
        return self._client.get_or_create_collection(name=name)

    def add_embeddings(
        self,
        collection: str,
        ids: List[str],
        embeddings: List[List[float]],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        documents: Optional[List[str]] = None,
    ) -> None:
        col = self.get_or_create(collection)
        col.add(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents)

    def query(
        self,
        collection: str,
        query_vectors: List[List[float]],
        n_results: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        col = self.get_or_create(collection)
        return col.query(query_embeddings=query_vectors, n_results=n_results, where=where)

    def get(
        self,
        collection: str,
        where: Optional[Dict[str, Any]] = None,
        limit: Optional[int] = 1,
        include: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        col = self.get_or_create(collection)
        return col.get(where=where, limit=limit, include=include or ["metadatas", "documents"])

    def update(
        self,
        collection: str,
        ids: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        documents: Optional[List[str]] = None,
    ) -> None:
        """Update existing items in a collection.
        
        Args:
            collection: Collection name
            ids: List of document IDs to update
            metadatas: Optional list of metadata dictionaries
            documents: Optional list of document texts
        """
        col = self.get_or_create(collection)
        col.update(ids=ids, metadatas=metadatas, documents=documents) 
