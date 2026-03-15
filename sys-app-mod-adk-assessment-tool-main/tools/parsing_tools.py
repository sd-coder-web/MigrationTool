from pathlib import Path
from typing import Iterable, List, Tuple, Dict, Any

# Programming language extensions
CODE_EXTS = {".py", ".js", ".ts", ".java", ".go", ".rb", ".cs", ".cpp", ".c", ".rs", ".php", ".swift", ".kt", ".scala"}

# Configuration and infrastructure file extensions
CONFIG_EXTS = {
    ".xml", ".json", ".yaml", ".yml", ".toml", ".ini", ".conf", ".config",
    ".properties", ".tf", ".tfvars", ".hcl", ".sh", ".bash", ".ps1"
}

# Specific configuration filenames (case-insensitive matching)
CONFIG_FILENAMES = {
    "dockerfile", "docker-compose.yml", "docker-compose.yaml",
    "makefile", "cmakelists.txt", "jenkinsfile", "vagrantfile",
    "requirements.txt", "pipfile", "gemfile", "cargo.toml", "go.mod", "go.sum",
    "package.json", "package-lock.json", "yarn.lock", "pom.xml", "build.gradle",
    ".env", ".env.example", ".gitignore", ".dockerignore"
}


def iter_code_files(root: str) -> Iterable[Path]:
    """Iterate over code, configuration, and infrastructure files in repository."""
    base = Path(root)
    for p in base.rglob('*'):
        if not p.is_file():
            continue
        
        # Check by extension
        if p.suffix.lower() in CODE_EXTS or p.suffix.lower() in CONFIG_EXTS:
            yield p
            continue
        
        # Check by specific filename (case-insensitive)
        if p.name.lower() in CONFIG_FILENAMES:
            yield p
            continue
        
        # Check for Dockerfile variants (Dockerfile.*, *.dockerfile)
        if p.name.lower().startswith("dockerfile") or p.name.lower().endswith(".dockerfile"):
            yield p
            continue


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[Tuple[str, int, int]]:
    """
    Chunk text and track start/end line numbers for each chunk.
    
    Returns:
        List of (chunk_text, start_line, end_line) tuples
    """
    chunks: List[Tuple[str, int, int]] = []
    i = 0
    while i < len(text):
        chunk_end = min(i + chunk_size, len(text))
        chunk = text[i:chunk_end]
        
        # Count line numbers: lines before chunk + lines in chunk
        start_line = text[:i].count('\n') + 1
        end_line = text[:chunk_end].count('\n') + 1
        
        chunks.append((chunk, start_line, end_line))
        i += chunk_size - overlap
    return chunks


def parse_code_files(root: str, max_file_bytes: int = 300_000) -> List[Tuple[str, str, Dict[str, Any]]]:
    """
    Parse code files and return chunks with metadata.
    
    Returns:
        List of (doc_id, chunk_text, metadata) tuples where metadata includes line numbers
    """
    docs: List[Tuple[str, str, Dict[str, Any]]] = []
    for f in iter_code_files(root):
        try:
            if f.stat().st_size > max_file_bytes:
                continue
            txt = f.read_text(encoding="utf-8", errors="ignore")
            for idx, (chunk, start_line, end_line) in enumerate(chunk_text(txt)):
                doc_id = f"{f}:{idx}"
                metadata = {
                    "file_path": str(f),
                    "chunk_index": idx,
                    "start_line": start_line,
                    "end_line": end_line,
                }
                docs.append((doc_id, chunk, metadata))
        except Exception:
            continue
    return docs


def count_code_files(root: str, max_file_bytes: int = 300_000) -> int:
    count = 0
    for f in iter_code_files(root):
        try:
            if f.stat().st_size > max_file_bytes:
                continue
            count += 1
        except Exception:
            continue
    return count
