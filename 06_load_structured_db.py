#!/usr/bin/env python3
"""
06_load_structured_db.py

Creates/updates a structured SQLite DB that complements the vector index.

What it does:
- Creates tables for: components, patterns, rules, snippets (from optional seed JSONL)
- Creates a symbol index from knowledge_objects.jsonl (code_chunk metadata)
- Creates a doc index summary from doc_chunk metadata
- Stores provenance (repo/path/authority/citations) so you can filter/inspect without vectors

Inputs:
- knowledge_objects.jsonl (required)
- optional seed JSONL:
  - components_seed.jsonl
  - patterns_seed.jsonl
  - rules_seed.jsonl
  - snippets_seed.jsonl

Usage:
  python 06_load_structured_db.py \
    --knowledge ./build/knowledge/knowledge_objects.jsonl \
    --out_db ./build/structured/structured.sqlite

  python 06_load_structured_db.py \
    --knowledge ./build/knowledge/knowledge_objects.jsonl \
    --out_db ./build/structured/structured.sqlite \
    --components_seed ./seed/components_seed.jsonl \
    --patterns_seed ./seed/patterns_seed.jsonl \
    --rules_seed ./seed/rules_seed.jsonl
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Optional


# -----------------------------
# JSONL helpers
# -----------------------------
def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {e}") from e


def now_epoch() -> int:
    return int(time.time())


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


# -----------------------------
# Schema
# -----------------------------
DDL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

-- Canonical record of objects (without vectors)
CREATE TABLE IF NOT EXISTS objects (
  id TEXT PRIMARY KEY,
  kind TEXT NOT NULL,
  framework TEXT,
  repo TEXT,
  path TEXT,
  authority_level TEXT,
  title TEXT,
  heading_path TEXT,           -- JSON
  symbol_name TEXT,
  signature TEXT,
  tags TEXT,                   -- JSON array
  citations TEXT,              -- JSON array
  content_len INTEGER,
  created_at_epoch INTEGER NOT NULL,
  updated_at_epoch INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_objects_kind ON objects(kind);
CREATE INDEX IF NOT EXISTS idx_objects_repo ON objects(repo);
CREATE INDEX IF NOT EXISTS idx_objects_framework ON objects(framework);
CREATE INDEX IF NOT EXISTS idx_objects_authority ON objects(authority_level);
CREATE INDEX IF NOT EXISTS idx_objects_path ON objects(path);
CREATE INDEX IF NOT EXISTS idx_objects_symbol ON objects(symbol_name);

-- Structured seeds (optional)
CREATE TABLE IF NOT EXISTS component_specs (
  id TEXT PRIMARY KEY,
  framework TEXT,
  version TEXT,
  component_type TEXT,
  name TEXT,
  description TEXT,
  input_schema_json TEXT,
  output_schema_json TEXT,
  config_schema_json TEXT,
  rules_json TEXT,
  refs_json TEXT,
  created_at_epoch INTEGER NOT NULL,
  updated_at_epoch INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS patterns (
  id TEXT PRIMARY KEY,
  framework TEXT,
  version TEXT,
  name TEXT,
  topology_json TEXT,
  use_cases_json TEXT,
  tradeoffs_json TEXT,
  component_refs_json TEXT,
  rules_json TEXT,
  refs_json TEXT,
  created_at_epoch INTEGER NOT NULL,
  updated_at_epoch INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS rules (
  id TEXT PRIMARY KEY,
  framework TEXT,
  version TEXT,
  scope TEXT,
  condition_json TEXT,
  assertion_json TEXT,
  severity TEXT,
  autofix_hint TEXT,
  refs_json TEXT,
  created_at_epoch INTEGER NOT NULL,
  updated_at_epoch INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS snippets (
  id TEXT PRIMARY KEY,
  framework TEXT,
  version TEXT,
  language TEXT,
  name TEXT,
  code TEXT,
  params_json TEXT,
  refs_json TEXT,
  created_at_epoch INTEGER NOT NULL,
  updated_at_epoch INTEGER NOT NULL
);
"""


def upsert_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta(key,value) VALUES(?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )


def upsert_object(conn: sqlite3.Connection, row: Dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO objects(
          id, kind, framework, repo, path, authority_level, title, heading_path,
          symbol_name, signature, tags, citations, content_len,
          created_at_epoch, updated_at_epoch
        ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(id) DO UPDATE SET
          kind=excluded.kind,
          framework=excluded.framework,
          repo=excluded.repo,
          path=excluded.path,
          authority_level=excluded.authority_level,
          title=excluded.title,
          heading_path=excluded.heading_path,
          symbol_name=excluded.symbol_name,
          signature=excluded.signature,
          tags=excluded.tags,
          citations=excluded.citations,
          content_len=excluded.content_len,
          updated_at_epoch=excluded.updated_at_epoch
        """,
        (
            row["id"],
            row["kind"],
            row.get("framework"),
            row.get("repo"),
            row.get("path"),
            row.get("authority_level"),
            row.get("title"),
            json.dumps(row.get("heading_path")) if row.get("heading_path") is not None else None,
            row.get("symbol_name"),
            row.get("signature"),
            json.dumps(row.get("tags")) if row.get("tags") is not None else None,
            json.dumps(row.get("citations")) if row.get("citations") is not None else None,
            row.get("content_len"),
            row.get("created_at_epoch", now_epoch()),
            row.get("updated_at_epoch", now_epoch()),
        ),
    )


def upsert_seed_generic(
    conn: sqlite3.Connection,
    table: str,
    obj: Dict[str, Any],
    columns: Iterable[str],
) -> None:
    cols = list(columns)
    placeholders = ",".join(["?"] * len(cols))
    col_list = ",".join(cols)
    update_list = ",".join([f"{c}=excluded.{c}" for c in cols if c not in ("id", "created_at_epoch")])

    values = []
    for c in cols:
        v = obj.get(c)
        if isinstance(v, (dict, list)):
            v = json.dumps(v, ensure_ascii=False)
        values.append(v)

    conn.execute(
        f"""
        INSERT INTO {table}({col_list}) VALUES({placeholders})
        ON CONFLICT(id) DO UPDATE SET {update_list}
        """,
        values,
    )


# -----------------------------
# Knowledge object extraction
# -----------------------------
def normalize_ko_to_object_row(ko: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Accepts a knowledge object (from 04) and maps it into the structured `objects` table.
    Designed to tolerate minor schema differences.
    """
    ko_id = ko.get("id") or ko.get("chunk_id")
    kind = ko.get("kind") or ko.get("content_type")
    if not ko_id or not kind:
        return None

    framework = ko.get("framework")
    repo = ko.get("repo")
    path = ko.get("path") or ko.get("rel_path")
    authority = ko.get("authority_level")

    meta = ko.get("metadata") or {}
    title = ko.get("title") or meta.get("title")
    heading_path = ko.get("heading_path") or meta.get("heading_path")
    symbol_name = meta.get("symbol") or meta.get("symbol_name") or ko.get("symbol_name")
    signature = meta.get("signature") or ko.get("signature")
    tags = meta.get("tags") or ko.get("tags")
    citations = meta.get("citations") or ko.get("citations")

    # content length for quick heuristics (use content, text, or code)
    content = ko.get("content") or ko.get("text") or ko.get("code") or ""
    content_len = len(content) if isinstance(content, str) else None

    return {
        "id": ko_id,
        "kind": kind,
        "framework": framework,
        "repo": repo,
        "path": path,
        "authority_level": authority,
        "title": title,
        "heading_path": heading_path,
        "symbol_name": symbol_name,
        "signature": signature,
        "tags": tags,
        "citations": citations,
        "content_len": content_len,
        "created_at_epoch": now_epoch(),
        "updated_at_epoch": now_epoch(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--knowledge", required=True, help="Path to knowledge_objects.jsonl")
    ap.add_argument("--out_db", required=True, help="Output SQLite DB path")

    ap.add_argument("--components_seed", default=None)
    ap.add_argument("--patterns_seed", default=None)
    ap.add_argument("--rules_seed", default=None)
    ap.add_argument("--snippets_seed", default=None)

    ap.add_argument("--rebuild", action="store_true", help="Drop tables and rebuild (destructive).")
    args = ap.parse_args()

    knowledge_path = Path(args.knowledge)
    out_db = Path(args.out_db)
    ensure_parent(out_db)

    conn = sqlite3.connect(str(out_db))
    conn.row_factory = sqlite3.Row

    if args.rebuild:
        conn.executescript(
            """
            DROP TABLE IF EXISTS meta;
            DROP TABLE IF EXISTS objects;
            DROP TABLE IF EXISTS component_specs;
            DROP TABLE IF EXISTS patterns;
            DROP TABLE IF EXISTS rules;
            DROP TABLE IF EXISTS snippets;
            """
        )

    conn.executescript(DDL)
    upsert_meta(conn, "created_at_epoch", str(now_epoch()))
    upsert_meta(conn, "knowledge_path", str(knowledge_path))

    # Load knowledge objects into objects table
    inserted = 0
    skipped = 0
    for ko in iter_jsonl(knowledge_path):
        row = normalize_ko_to_object_row(ko)
        if row is None:
            skipped += 1
            continue
        upsert_object(conn, row)
        inserted += 1

    # Load seeds (optional)
    def load_seed(path_str: Optional[str], table: str, cols: list[str]) -> int:
        if not path_str:
            return 0
        p = Path(path_str)
        if not p.exists():
            print(f"[warn] seed not found: {p}")
            return 0
        n = 0
        for obj in iter_jsonl(p):
            if "id" not in obj:
                continue
            obj.setdefault("created_at_epoch", now_epoch())
            obj["updated_at_epoch"] = now_epoch()
            upsert_seed_generic(conn, table, obj, cols)
            n += 1
        return n

    comps_n = load_seed(
        args.components_seed,
        "component_specs",
        [
            "id", "framework", "version", "component_type", "name", "description",
            "input_schema_json", "output_schema_json", "config_schema_json",
            "rules_json", "refs_json", "created_at_epoch", "updated_at_epoch"
        ],
    )
    patterns_n = load_seed(
        args.patterns_seed,
        "patterns",
        [
            "id", "framework", "version", "name", "topology_json",
            "use_cases_json", "tradeoffs_json", "component_refs_json",
            "rules_json", "refs_json", "created_at_epoch", "updated_at_epoch"
        ],
    )
    rules_n = load_seed(
        args.rules_seed,
        "rules",
        [
            "id", "framework", "version", "scope", "condition_json",
            "assertion_json", "severity", "autofix_hint", "refs_json",
            "created_at_epoch", "updated_at_epoch"
        ],
    )
    snips_n = load_seed(
        args.snippets_seed,
        "snippets",
        [
            "id", "framework", "version", "language", "name", "code",
            "params_json", "refs_json", "created_at_epoch", "updated_at_epoch"
        ],
    )

    conn.commit()
    conn.close()

    print("[done]")
    print(f"Structured DB: {out_db}")
    print(f"objects upserted: {inserted}, skipped: {skipped}")
    print(f"seed loaded: components={comps_n}, patterns={patterns_n}, rules={rules_n}, snippets={snips_n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
