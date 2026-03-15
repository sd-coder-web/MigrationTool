import os
from dataclasses import dataclass
from typing import Optional

try:
    from dotenv import load_dotenv  # type: ignore
except Exception:
    load_dotenv = None


@dataclass
class AppConfig:
    model_name: str
    embedding_model: str
    openai_api_key: Optional[str]
    openai_api_base: Optional[str]
    google_api_key: Optional[str]
    git_token: Optional[str]
    chroma_dir: str
    repos_dir: str
    outputs_dir: str
    temperature: float = 0.1
    max_output_tokens: int = 4096
    max_retries: int = 3
    request_timeout: int = 90
    review_score_threshold: float = 0.8
    max_replan_attempts: int = 5
    max_output_retries: int = 2
    migration_rules_path: Optional[str] = None
    trivy_timeout_seconds: int = 600
    trivy_progress_interval_seconds: int = 30
    trivy_prewarm_db: bool = True
    semgrep_timeout_seconds: int = 600
    semgrep_progress_interval_seconds: int = 30
    nvd_api_token: Optional[str] = None
    cache_dir: str = "./cache"


def load_env(env_path: Optional[str] = None) -> AppConfig:
    if load_dotenv and (env_path or os.path.exists('.env')):
        load_dotenv(env_path or '.env')

    model_name = os.getenv('MODEL_NAME')
    embedding_model = os.getenv('EMBEDDING_MODEL')
    if not model_name or not embedding_model:
        raise RuntimeError('MODEL_NAME and EMBEDDING_MODEL must be set in environment/.env')

    def _env_bool(name: str, default: bool) -> bool:
        raw = os.getenv(name)
        if raw is None:
            return default
        return raw.strip().lower() in {"1", "true", "yes", "y", "on"}

    return AppConfig(
        model_name=model_name,
        embedding_model=embedding_model,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE'),
        google_api_key=os.getenv('GOOGLE_API_KEY'),
        git_token=os.getenv('GITHUB_TOKEN'),
        chroma_dir=os.getenv('CHROMA_PERSIST_DIR', './chroma_db'),
        repos_dir=os.getenv('REPOS_BASE_DIR', './repos'),
        outputs_dir=os.getenv('OUTPUTS_DIR', './outputs'),
        temperature=float(os.getenv('TEMPERATURE', '0.1')),
        max_output_tokens=int(os.getenv('MAX_OUTPUT_TOKENS', '4096')),
        max_retries=int(os.getenv('MAX_RETRIES', '3')),
        request_timeout=int(os.getenv('REQUEST_TIMEOUT', '90')),
        review_score_threshold=float(os.getenv('REVIEW_SCORE_THRESHOLD', '0.8')),
        max_replan_attempts=int(os.getenv('MAX_REPLAN_ATTEMPTS', '5')),
        max_output_retries=int(os.getenv('MAX_OUTPUT_RETRIES', '2')),
        migration_rules_path=os.getenv('MIGRATION_RULES_PATH'),
        trivy_timeout_seconds=int(os.getenv('TRIVY_TIMEOUT_SECONDS', '600')),
        trivy_progress_interval_seconds=int(os.getenv('TRIVY_PROGRESS_INTERVAL_SECONDS', '30')),
        trivy_prewarm_db=_env_bool('TRIVY_PREWARM_DB', True),
        semgrep_timeout_seconds=int(os.getenv('SEMGREP_TIMEOUT_SECONDS', '600')),
        semgrep_progress_interval_seconds=int(os.getenv('SEMGREP_PROGRESS_INTERVAL_SECONDS', '30')),
        nvd_api_token=os.getenv('NVD_API_TOKEN'),
        cache_dir=os.getenv('CACHE_DIR', './cache'),
    )
