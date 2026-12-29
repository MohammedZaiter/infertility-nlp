"""Build infertility_nlp_project.zip, the code upload the Kaggle notebooks expect.

Usage:  python tools/make_kaggle_zip.py [output.zip]

The zip holds one top folder, infertility_nlp_project/, with pyproject.toml inside it. Only the code is
packed: results, reports, trained adapters, documents and any private data stay out.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOP = "infertility_nlp_project"
INCLUDE = ["pyproject.toml", "README.md", "configs", "src", "knowledge", "tools", "tests"]
SKIP_DIRS = {"__pycache__", ".pytest_cache", "node_modules", ".ipynb_checkpoints"}
SKIP_SUFFIXES = {".pyc", ".pyo"}


def files() -> list[Path]:
    found = []
    for name in INCLUDE:
        path = ROOT / name
        if path.is_file():
            found.append(path)
            continue
        for f in sorted(path.rglob("*")):
            parts = set(f.relative_to(ROOT).parts)
            if f.is_file() and not parts & SKIP_DIRS and f.suffix not in SKIP_SUFFIXES \
                    and not any(p.endswith(".egg-info") for p in parts):
                found.append(f)
    return found


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / f"{TOP}.zip"
    packed = files()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in packed:
            z.write(f, f"{TOP}/{f.relative_to(ROOT).as_posix()}")
    print(f"{out}: {len(packed)} files, {out.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
