import logging
from tools.security_tools import require_binary, ScannerNotInstalled

logger = logging.getLogger(__name__)


def check_scanners_installed() -> None:
    """Ensure required security scanners are available on PATH.
    Raises ScannerNotInstalled if missing.
    """
    require_binary("semgrep")
    require_binary("trivy")


