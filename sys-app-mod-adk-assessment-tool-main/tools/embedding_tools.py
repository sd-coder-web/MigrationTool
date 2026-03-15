from typing import List, Tuple, Dict, Any
import os
import litellm


def generate_embeddings(texts: List[str], model: str) -> List[List[float]]:
    # Uses LiteLLM to route to the provider embedding model
    resp = litellm.embedding(model=model, input=texts)
    # LiteLLM returns a standard OpenAI-like response structure
    data = resp["data"] if isinstance(resp, dict) else resp.data
    vectors = [d["embedding"] if isinstance(d, dict) else d.embedding for d in data]
    return vectors
