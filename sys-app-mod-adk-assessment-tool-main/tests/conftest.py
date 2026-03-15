import os
import sys
import asyncio
from pathlib import Path
import shutil
import pytest

# Ensure project root is on sys.path for imports like 'orchestrator.*'
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orchestrator.runner import run_workflow
from utils.preflight import check_scanners_installed

REPO_URL = os.environ.get(
    "TEST_REPO_URL",
    "https://github.com/badal-io/vulnerable-sample-app",
)


def _binaries_available() -> bool:
    try:
        check_scanners_installed()
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def workflow_result() -> dict:
    # Run the full workflow once per test session
    # Request the full set of phases including remediation explicitly so tests
    # remain deterministic after remediation was made opt-in.
    phases = "ingestion,security,quality,migration,remediation,scoping"
    result = asyncio.run(run_workflow(repo_url=REPO_URL, phases=phases))
    return result
