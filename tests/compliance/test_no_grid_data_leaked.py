"""Automated GRID Data License Compliance Guard.

Verifies zero prohibited GRID raw/derived data files exist inside the repository tree.
Per `cloud9esports/stl-hackathon-2026-grid-starter`, committing .zst, .jsonl, .parquet,
.duckdb, or .sqlite files derived from GRID feeds is strictly prohibited.
"""

from __future__ import annotations

from pathlib import Path

PROHIBITED_SUFFIXES = {".zst", ".jsonl", ".parquet", ".duckdb", ".sqlite", ".sqlite3"}
IGNORED_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}


def test_no_grid_data_files_in_repo() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    leaked: list[str] = []

    for path in repo_root.rglob("*"):
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        if path.is_file() and path.suffix.lower() in PROHIBITED_SUFFIXES:
            leaked.append(str(path.relative_to(repo_root)))
        if path.is_dir() and path.name == "stl-hackathon-2026-grid-starter":
            leaked.append(str(path.relative_to(repo_root)))

    assert not leaked, (
        "GRID DATA LICENSE VIOLATION: Found prohibited data files inside repository: "
        + ", ".join(leaked)
    )
