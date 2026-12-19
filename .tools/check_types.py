"""Check public stubs and the Python implementations they shadow in mypy."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "gal3d"


if __name__ == "__main__":
    mypy = [sys.executable, "-m", "mypy", "--config-file=pyproject.toml"]
    subprocess.run([*mypy, PACKAGE], cwd=ROOT, check=True)
    implementations = sorted(p for p in PACKAGE.rglob("*.py") if p.with_suffix(".pyi").exists())
    if implementations:
        subprocess.run([*mypy, *implementations], cwd=ROOT, check=True)
