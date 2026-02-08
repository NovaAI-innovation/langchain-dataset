#!/usr/bin/env python3
"""
collect_corpus.py — layout-agnostic, bootstrap-safe

• Can be run from an EMPTY directory
• Creates workspace + output directories
• Clones LangChain / LangGraph / Docs repos (unless --no-clone)
• Collects:
  - ALL .md/.mdx from docs repo
  - Python + docs from LangChain + LangGraph
• Skips binaries and web build junk
• Writes manifest.jsonl

Tested logic: no hardcoded repo layouts.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence


# -----------------------------
# Repos
# -----------------------------
REPOS = {
    "docs": "https://github.com/langchain-ai/docs.git",
    "langchain": "https://github.com/langchain-ai/langchain.git",
    "langgraph": "https://github.com/langchain-ai/langgraph.git",
}

DOC_EXT = {".md", ".mdx"}
CODE_EXT = {".py", ".md", ".mdx"}

IGNORE_DIRS = {
    ".git", ".github", "__pycache__", "node_modules", "dist", "build",
    ".venv", "venv", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".idea", ".vscode", ".next", "site", "storybook-static"
}

IGNORE_FILES = [
    "*.png", "*.jpg", "*.jpeg", "*.gif", "*.svg", "*.ico",
    "*.pdf", "*.zip", "*.tar", "*.gz", "*.7z", "*.mp4",
    "*.woff", "*.woff2", "*.ttf", "*.eot",
]

KEEP_PATH_HINTS = (
    "/langchain/",
    "/langgraph/",
    "/langsmith/",
    "/examples/",
    "/templates/",
    "/docs/",
)


# -----------------------------
# Data model
# -----------------------------
@dataclass(frozen=True)
class FileRecord:
    repo: str
    repo_rel_path: str
    out_rel_path: str
    size_bytes: int
    sha256: str
    ext: str


# -----------------------------
# Utilities
# -----------------------------
def run(cmd: Sequence[str], cwd: Optional[Path] = None) -> None:
    subprocess.check_call(list(cmd), cwd=str(cwd) if cwd else None)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ignored_file(p: Path) -> bool:
    for pat in IGNORE_FILES:
        if fnmatch.fnmatch(p.name.lower(), pat):
            return True
    return False


def walk(repo_root: Path) -> Iterator[Path]:
    for root, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]
        for fn in files:
            p = Path(root) / fn
            if not ignored_file(p):
                yield p


def ensure_repo(name: str, path: Path, clone: bool, depth: int) -> Path:
    if path.exists() and (path / ".git").exists():
        return path
    if not clone:
        raise RuntimeError(f"{name} repo missing and --no-clone set")
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[clone] {name} -> {path}")
    run(["git", "clone", f"--depth={depth}", REPOS[name], str(path)])
    return path


def keep_docs(p: Path) -> bool:
    return p.suffix.lower() in DOC_EXT


def keep_code(p: Path, root: Path) -> bool:
    if p.suffix.lower() not in CODE_EXT:
        return False
    rel = "/" + p.relative_to(root).as_posix().lower()
    return any(h in rel for h in KEEP_PATH_HINTS)


def copy_and_record(repo: str, root: Path, src: Path, out: Path) -> FileRecord:
    rel = src.relative_to(root)
    dst = out / repo / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return FileRecord(
        repo=repo,
        repo_rel_path=rel.as_posix(),
        out_rel_path=f"{repo}/{rel.as_posix()}",
        size_bytes=src.stat().st_size,
        sha256=sha256(src),
        ext=src.suffix.lower(),
    )


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default="./agent_sources")
    ap.add_argument("--out", default="./corpus_out")
    ap.add_argument("--manifest", default="manifest.jsonl")
    ap.add_argument("--clean-out", action="store_true")
    ap.add_argument("--clone-depth", type=int, default=1)
    ap.add_argument("--no-clone", action="store_true")
    args = ap.parse_args()

    workspace = Path(args.workspace).resolve()
    out_root = Path(args.out).resolve()
    manifest_path = out_root / args.manifest

    workspace.mkdir(parents=True, exist_ok=True)
    if args.clean_out and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # Repo locations
    docs_root = ensure_repo("docs", workspace / "docs", not args.no_clone, args.clone_depth)
    lc_root = ensure_repo("langchain", workspace / "langchain", not args.no_clone, args.clone_depth)
    lg_root = ensure_repo("langgraph", workspace / "langgraph", not args.no_clone, args.clone_depth)

    records: list[FileRecord] = []

    print("\n[collect] docs")
    for p in walk(docs_root):
        if keep_docs(p):
            records.append(copy_and_record("docs", docs_root, p, out_root))
    print(f"  docs files: {sum(r.repo=='docs' for r in records)}")

    print("\n[collect] langchain")
    for p in walk(lc_root):
        if keep_code(p, lc_root):
            records.append(copy_and_record("langchain", lc_root, p, out_root))
    print(f"  langchain files: {sum(r.repo=='langchain' for r in records)}")

    print("\n[collect] langgraph")
    for p in walk(lg_root):
        if keep_code(p, lg_root):
            records.append(copy_and_record("langgraph", lg_root, p, out_root))
    print(f"  langgraph files: {sum(r.repo=='langgraph' for r in records)}")

    # Manifest
    with manifest_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({
            "schema": "langchain_langgraph_corpus.v6",
            "file_count": len(records)
        }) + "\n")
        for r in records:
            f.write(json.dumps(r.__dict__) + "\n")

    total_mb = sum(r.size_bytes for r in records) / (1024 * 1024)
    print("\n[done]")
    print(f"Files: {len(records)}")
    print(f"Size: {total_mb:.2f} MiB")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()