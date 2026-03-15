import os
import subprocess
from pathlib import Path
from typing import Tuple, Optional
from urllib.parse import urlparse


def parse_repo_identifier(repo_url: str) -> str:
    repo = repo_url.rstrip('/').split('/')[-1]
    if repo.endswith('.git'):
        repo = repo[:-4]
    return repo


def _to_https_if_needed(repo_url: str) -> str:
    """Normalize SSH-style Git URLs to HTTPS for header-based auth.

    Examples:
    - git@github.com:owner/repo.git -> https://github.com/owner/repo.git
    - ssh://git@github.com/owner/repo.git -> https://github.com/owner/repo.git
    Leaves HTTPS and HTTP URLs unchanged.
    """
    if repo_url.startswith("git@") and ":" in repo_url:
        host, path = repo_url.split(":", 1)
        host = host.split("@", 1)[-1]
        return f"https://{host}/{path}"
    if repo_url.startswith("ssh://"):
        parsed = urlparse(repo_url)
        host = parsed.hostname or ""
        # Strip leading '/'
        path = parsed.path[1:] if parsed.path.startswith("/") else parsed.path
        return f"https://{host}/{path}"
    return repo_url


def _run_git(cmd: list, token: Optional[str] = None) -> None:
    """Run a git command, masking tokens in errors and capturing output."""
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except subprocess.CalledProcessError as e:
        msg = (e.stderr or e.stdout or str(e))
        if token:
            msg = msg.replace(token, "***")
        raise RuntimeError(f"git command failed: {msg}") from None


def clone_repository(repo_url: str, base_dir: str, token: Optional[str] = None) -> Tuple[str, str]:
    os.makedirs(base_dir, exist_ok=True)
    repo_id = parse_repo_identifier(repo_url)
    target = Path(base_dir) / repo_id
    if target.exists():
        return repo_id, str(target)
    
    url_for_clone = repo_url
    if token:
        # Normalize to HTTPS if SSH
        url_for_clone = _to_https_if_needed(repo_url)
        # Embed token in URL: https://TOKEN@github.com/owner/repo
        # This is GitHub's recommended approach for PAT authentication
        url_for_clone = url_for_clone.replace("https://", f"https://{token}@")

    cmd = ["git", "clone", "--depth", "1", url_for_clone, str(target)]
    _run_git(cmd, token=token)

    # Optionally initialize submodules with the same auth
    gitmodules = target / ".gitmodules"
    if gitmodules.exists():
        try:
            _run_git(["git", "-C", str(target), "submodule", "update", "--init", "--recursive"], token=token)
        except RuntimeError:
            # Submodule init can fail if not accessible, don't block main clone
            pass
    
    return repo_id, str(target)
