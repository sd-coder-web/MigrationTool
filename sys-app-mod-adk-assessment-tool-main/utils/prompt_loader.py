from pathlib import Path
from typing import Optional

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load_prompt(name: str) -> Optional[str]:
    path = PROMPTS_DIR / name
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")
