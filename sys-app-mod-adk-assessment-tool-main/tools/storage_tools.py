from pathlib import Path
from typing import Optional


def save_text_output(outputs_dir: str, subdir: str, filename: str, content: str) -> str:
    base = Path(outputs_dir) / subdir
    base.mkdir(parents=True, exist_ok=True)
    path = base / filename
    path.write_text(content, encoding="utf-8")
    return str(path)


def cleanup_old_findings(outputs_dir: str, keep_last: int = 5) -> None:
    base = Path(outputs_dir) / "findings"
    if not base.exists():
        return
    files = sorted(base.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
    for f in files[keep_last:]:
        try:
            f.unlink()
        except Exception:
            pass
