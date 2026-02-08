#!/usr/bin/env python3
"""
05_embed_and_index.py — Embeddings + vector index creation

Purpose
- Turn knowledge_objects.jsonl into a searchable vector index suitable for RAG-based agent construction.
- This script does NO reasoning: it only embeds and stores.

Hard constraints (sanity checklist for downstream)
- Script 3 must use AST, not regex.
- Script 4 must unify schemas, not pass through raw chunks.
- Script 5 must embed incrementally, not blindly recompute.
- Every embedded object must have provenance.

Inputs
- knowledge_objects.jsonl (from 04_build_knowledge_objects.py)

Embedding config
- provider: openai | sentence-transformers
- model: model name (e.g., text-embedding-3-small or all-MiniLM-L6-v2)

Storage config
- sqlite | files | pgvector (pgvector scaffold only)

Content selection rules
Embed ONLY:
- kind IN ("doc_chunk", "code_chunk")
Skip:
- kind IN ("rule", "pattern", "component")

Text preparation
Docs:
- title + heading_path + content
Code:
- symbol_name + signature + docstring (+ optionally code body)

⚠️ Do not embed raw file paths alone.

Incremental embedding (NON-OPTIONAL)
- For each object:
  - compute content hash of embedding payload text
  - check if already embedded for provider+model
  - skip if unchanged

IMPORTANT UPDATE (fix for OpenAI 8192-token input limits)
- We enforce a hard cap on embedding payload size before calling the embedding API.
- Default cap is conservative and can be tuned:
    --max_embed_chars (default 6000)
  This prevents 400 errors for oversized inputs while keeping full content elsewhere.

Output options
Option A: SQLite (simple, local)
- objects(id, kind, framework, repo, path, authority_level, metadata_json, content_hash, updated_at_epoch)
- embeddings(id, vector BLOB, dim, model, provider, updated_at_epoch)
- meta(key, value)

Option C: Filesystem
- embeddings.npy, ids.json, metadata.jsonl, embed_run.json

Validation expectations
- Vector count ≈ number of doc + code chunks (excluding skipped kinds)
- All embeddings same dimension
- Embedding provider/model metadata recorded

Example (OpenAI + sqlite):
python 05_embed_and_index.py \
  --in ./build/knowledge/knowledge_objects.jsonl \
  --provider openai \
  --model text-embedding-3-small \
  --storage sqlite \
  --sqlite_path ./build/index/embeddings.sqlite \
  --batch_size 128 \
  --max_embed_chars 6000
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sqlite3
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np


# ----------------------------
# Utilities
# ----------------------------

def sha256_hex(data: bytes) -> str:
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()

def safe_json_loads(line: str) -> Optional[Dict[str, Any]]:
    line = line.strip()
    if not line:
        return None
    try:
        obj = json.loads(line)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None

def write_jsonl(fp: io.TextIOBase, obj: Dict[str, Any]) -> None:
    fp.write(json.dumps(obj, ensure_ascii=False) + "\n")

def is_truthy(v: Any) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "y", "on")

def now_epoch() -> int:
    return int(time.time())

def compact(s: str) -> str:
    # Keep whitespace reasonable; don't aggressively normalize semantics.
    return "\n".join([ln.rstrip() for ln in (s or "").splitlines()]).strip()


# ----------------------------
# Embedding text builders
# ----------------------------

def truncate_for_embedding(text: str, max_embed_chars: int) -> str:
    """
    Hard cap to avoid embedding provider context length errors.
    We cap by characters (fast, provider-agnostic). For OpenAI embeddings,
    this avoids >8192 token failures in practice if set conservatively.
    """
    if max_embed_chars <= 0:
        return text
    if len(text) <= max_embed_chars:
        return text
    return text[:max_embed_chars]


def build_embed_text(ko: Dict[str, Any], embed_code_body: bool, max_embed_chars: int) -> str:
    """
    Build the string to embed based on kind.
    IMPORTANT: Do not embed raw file paths alone.
    We also truncate to max_embed_chars to avoid oversized inputs.
    """
    kind = str(ko.get("kind") or "")
    content = str(ko.get("content") or "")
    md = ko.get("metadata") or {}
    if not isinstance(md, dict):
        md = {}

    if kind == "doc_chunk":
        title = str(md.get("title") or "")
        heading_path = md.get("heading_path") or []
        if not isinstance(heading_path, list):
            heading_path = []
        heading_str = " / ".join([str(x) for x in heading_path if x])

        parts = []
        if title.strip():
            parts.append(f"Title: {title.strip()}")
        if heading_str.strip():
            parts.append(f"Heading: {heading_str.strip()}")
        parts.append(content)
        text = compact("\n\n".join(parts))
        return truncate_for_embedding(text, max_embed_chars)

    if kind == "code_chunk":
        symbol = str(md.get("symbol") or "")
        signature = str(md.get("signature") or "")
        docstring = str(md.get("docstring") or "")

        parts = []
        if symbol.strip():
            parts.append(f"Symbol: {symbol.strip()}")
        if signature.strip():
            parts.append(f"Signature: {signature.strip()}")
        if docstring.strip():
            parts.append(f"Docstring:\n{docstring.strip()}")
        if embed_code_body:
            parts.append(f"Code:\n{content}")
        text = compact("\n\n".join(parts))
        return truncate_for_embedding(text, max_embed_chars)

    return ""


def embed_payload_hash(embed_text: str) -> str:
    """
    Content hash for incremental embedding.
    Must be based on embedding text payload, NOT paths.
    """
    return sha256_hex(embed_text.encode("utf-8", errors="ignore"))


# ----------------------------
# Embedding providers
# ----------------------------

class Embedder:
    def __init__(self, provider: str, model: str, batch_size: int):
        self.provider = provider
        self.model = model
        self.batch_size = batch_size

    def embed(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError


class SentenceTransformersEmbedder(Embedder):
    def __init__(self, model: str, batch_size: int, device: Optional[str] = None):
        super().__init__("sentence-transformers", model, batch_size)
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "sentence-transformers provider selected, but sentence-transformers is not installed. "
                "Install it (pip install sentence-transformers) or use --provider openai."
            ) from e
        self._st = SentenceTransformer(model, device=device)

    def embed(self, texts: List[str]) -> np.ndarray:
        vecs = self._st.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )
        return np.asarray(vecs, dtype=np.float32)


class OpenAIEmbedder(Embedder):
    def __init__(self, model: str, batch_size: int, api_key: Optional[str] = None):
        super().__init__("openai", model, batch_size)
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OpenAI provider selected but OPENAI_API_KEY is not set.")

        try:
            from openai import OpenAI  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "OpenAI provider selected, but the OpenAI Python SDK is not installed. "
                "Install it (pip install openai)."
            ) from e

        self._client = OpenAI(api_key=api_key)

    def embed(self, texts: List[str]) -> np.ndarray:
        all_vecs: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            resp = self._client.embeddings.create(model=self.model, input=batch)
            batch_vecs = [d.embedding for d in resp.data]
            all_vecs.extend(batch_vecs)
        return np.asarray(all_vecs, dtype=np.float32)


def make_embedder(args: argparse.Namespace) -> Embedder:
    provider = args.provider.strip().lower()
    if provider in ("sentence-transformers", "sentence_transformers", "st"):
        return SentenceTransformersEmbedder(model=args.model, batch_size=args.batch_size, device=args.device)
    if provider == "openai":
        return OpenAIEmbedder(model=args.model, batch_size=args.batch_size, api_key=args.openai_api_key)
    raise ValueError(f"Unknown provider: {args.provider}")


# ----------------------------
# Storage backends
# ----------------------------

class Storage:
    def __init__(self, provider: str, model: str):
        self.provider = provider
        self.model = model

    def begin(self) -> None:
        pass

    def close(self) -> None:
        pass

    def has_unchanged(self, obj_id: str, content_hash: str) -> bool:
        raise NotImplementedError

    def upsert_object(self, ko: Dict[str, Any], content_hash: str) -> None:
        raise NotImplementedError

    def upsert_embedding(self, obj_id: str, vector: np.ndarray, dim: int) -> None:
        raise NotImplementedError

    def finalize(self) -> None:
        pass


class SQLiteStorage(Storage):
    def __init__(self, sqlite_path: Path, provider: str, model: str):
        super().__init__(provider, model)
        sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(sqlite_path))
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA temp_store=MEMORY;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS objects (
              id TEXT PRIMARY KEY,
              kind TEXT NOT NULL,
              framework TEXT NOT NULL,
              repo TEXT NOT NULL,
              path TEXT NOT NULL,
              authority_level TEXT NOT NULL,
              metadata_json TEXT NOT NULL,
              content_hash TEXT NOT NULL,
              updated_at_epoch INTEGER NOT NULL
            );
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
              id TEXT PRIMARY KEY,
              vector BLOB NOT NULL,
              dim INTEGER NOT NULL,
              model TEXT NOT NULL,
              provider TEXT NOT NULL,
              updated_at_epoch INTEGER NOT NULL,
              FOREIGN KEY(id) REFERENCES objects(id)
            );
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS meta (
              key TEXT PRIMARY KEY,
              value TEXT NOT NULL
            );
            """
        )
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_objects_kind ON objects(kind);")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_objects_framework ON objects(framework);")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_objects_repo ON objects(repo);")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_objects_path ON objects(path);")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_objects_content_hash ON objects(content_hash);")
        self.conn.commit()

    def begin(self) -> None:
        self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", ("embedding_provider", self.provider))
        self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", ("embedding_model", self.model))
        self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", ("last_run_epoch", str(now_epoch())))
        self.conn.commit()

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()

    def has_unchanged(self, obj_id: str, content_hash: str) -> bool:
        cur = self.conn.execute("SELECT content_hash FROM objects WHERE id = ?", (obj_id,))
        row = cur.fetchone()
        if not row:
            return False
        if row[0] != content_hash:
            return False
        cur2 = self.conn.execute(
            "SELECT 1 FROM embeddings WHERE id = ? AND provider = ? AND model = ?",
            (obj_id, self.provider, self.model),
        )
        return cur2.fetchone() is not None

    def upsert_object(self, ko: Dict[str, Any], content_hash: str) -> None:
        md = ko.get("metadata") or {}
        if not isinstance(md, dict):
            md = {}
        metadata_json = json.dumps(md, ensure_ascii=False)
        self.conn.execute(
            """
            INSERT INTO objects(id, kind, framework, repo, path, authority_level, metadata_json, content_hash, updated_at_epoch)
            VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
              kind=excluded.kind,
              framework=excluded.framework,
              repo=excluded.repo,
              path=excluded.path,
              authority_level=excluded.authority_level,
              metadata_json=excluded.metadata_json,
              content_hash=excluded.content_hash,
              updated_at_epoch=excluded.updated_at_epoch
            """,
            (
                ko["id"],
                ko["kind"],
                ko["framework"],
                ko["repo"],
                ko["path"],
                ko["authority_level"],
                metadata_json,
                content_hash,
                now_epoch(),
            ),
        )

    def upsert_embedding(self, obj_id: str, vector: np.ndarray, dim: int) -> None:
        vec = np.asarray(vector, dtype=np.float32)
        blob = vec.tobytes(order="C")
        self.conn.execute(
            """
            INSERT INTO embeddings(id, vector, dim, model, provider, updated_at_epoch)
            VALUES(?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
              vector=excluded.vector,
              dim=excluded.dim,
              model=excluded.model,
              provider=excluded.provider,
              updated_at_epoch=excluded.updated_at_epoch
            """,
            (obj_id, sqlite3.Binary(blob), dim, self.model, self.provider, now_epoch()),
        )

    def finalize(self) -> None:
        self.conn.commit()


class FilesStorage(Storage):
    """
    Filesystem storage writes:
      embeddings.npy  (float32 [N, dim])
      ids.json
      metadata.jsonl  (aligned to rows)
      embed_run.json

    Incremental logic:
      - reads existing metadata.jsonl + embeddings.npy if present
      - only recomputes missing/changed embeddings
      - rewrites full set deterministically in encounter order
    """
    def __init__(self, out_dir: Path, provider: str, model: str):
        super().__init__(provider, model)
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.ids_path = self.out_dir / "ids.json"
        self.emb_path = self.out_dir / "embeddings.npy"
        self.meta_path = self.out_dir / "metadata.jsonl"
        self.run_path = self.out_dir / "embed_run.json"

        self.existing: Dict[str, Dict[str, Any]] = {}
        self.existing_vectors: Optional[np.ndarray] = None
        self._load_existing()

        self.new_ids: List[str] = []
        self.new_meta_rows: List[Dict[str, Any]] = []
        self.new_vectors: List[np.ndarray] = []
        self.dim: Optional[int] = None

    def _load_existing(self) -> None:
        if self.meta_path.exists() and self.emb_path.exists():
            with self.meta_path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    obj = safe_json_loads(line)
                    if not obj:
                        continue
                    oid = str(obj.get("id") or "")
                    if oid:
                        self.existing[oid] = obj
            try:
                self.existing_vectors = np.load(self.emb_path)
            except Exception:
                self.existing_vectors = None

            if self.existing_vectors is not None and len(self.existing) != self.existing_vectors.shape[0]:
                self.existing_vectors = None

    def has_unchanged(self, obj_id: str, content_hash: str) -> bool:
        row = self.existing.get(obj_id)
        if not row:
            return False
        if row.get("content_hash") != content_hash:
            return False
        if row.get("provider") != self.provider or row.get("model") != self.model:
            return False
        return self.existing_vectors is not None

    def upsert_object(self, ko: Dict[str, Any], content_hash: str) -> None:
        pass

    def upsert_embedding(self, obj_id: str, vector: np.ndarray, dim: int) -> None:
        if self.dim is None:
            self.dim = dim
        elif self.dim != dim:
            raise RuntimeError(f"Embedding dimension mismatch: expected {self.dim}, got {dim}")
        self.new_vectors.append(np.asarray(vector, dtype=np.float32))

    def append_row(self, ko: Dict[str, Any], content_hash: str, vector: np.ndarray) -> None:
        oid = str(ko["id"])
        self.new_ids.append(oid)
        md = ko.get("metadata") or {}
        if not isinstance(md, dict):
            md = {}
        row = {
            "id": oid,
            "kind": ko.get("kind"),
            "framework": ko.get("framework"),
            "repo": ko.get("repo"),
            "path": ko.get("path"),
            "authority_level": ko.get("authority_level"),
            "content_hash": content_hash,
            "provider": self.provider,
            "model": self.model,
            "references": md.get("references"),
            "citations": md.get("citations"),
            "topics": md.get("topics"),
            "component_type": md.get("component_type"),
        }
        self.new_meta_rows.append(row)

    def reuse_existing_vector(self, obj_id: str) -> np.ndarray:
        if self.existing_vectors is None:
            raise RuntimeError("No existing vectors loaded to reuse.")
        # Find row index by scanning metadata.jsonl (safe, not too expensive relative to rerun)
        idx = 0
        with self.meta_path.open("r", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                obj = safe_json_loads(line)
                if obj and str(obj.get("id") or "") == obj_id:
                    idx = i
                    break
        return np.asarray(self.existing_vectors[idx], dtype=np.float32)

    def finalize(self) -> None:
        if not self.new_vectors:
            run = {"generated_at_epoch": now_epoch(), "provider": self.provider, "model": self.model, "note": "No embeddings produced."}
            self.run_path.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
            return

        vecs = np.stack(self.new_vectors, axis=0).astype(np.float32)
        np.save(self.emb_path, vecs)
        self.ids_path.write_text(json.dumps(self.new_ids, ensure_ascii=False, indent=2), encoding="utf-8")
        with self.meta_path.open("w", encoding="utf-8") as f:
            for row in self.new_meta_rows:
                write_jsonl(f, row)
        run = {
            "generated_at_epoch": now_epoch(),
            "provider": self.provider,
            "model": self.model,
            "dim": int(vecs.shape[1]),
            "count": int(vecs.shape[0]),
        }
        self.run_path.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")


def make_storage(args: argparse.Namespace, provider: str, model: str) -> Storage:
    st = args.storage.strip().lower()
    if st == "sqlite":
        return SQLiteStorage(sqlite_path=Path(args.sqlite_path).resolve(), provider=provider, model=model)
    if st in ("files", "filesystem"):
        return FilesStorage(out_dir=Path(args.out_dir).resolve(), provider=provider, model=model)
    if st == "pgvector":
        raise NotImplementedError("pgvector storage is not implemented in this script. Use sqlite or files.")
    raise ValueError(f"Unknown storage: {args.storage}")


# ----------------------------
# Main pipeline
# ----------------------------

@dataclass
class Pending:
    obj_id: str
    ko: Dict[str, Any]
    embed_text: str
    content_hash: str


def iter_knowledge_objects(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            obj = safe_json_loads(line)
            if obj:
                yield obj


def main() -> int:
    ap = argparse.ArgumentParser(description="Embed knowledge_objects and write a vector index (incremental).")
    ap.add_argument("--in", dest="inp", required=True, help="knowledge_objects.jsonl")
    ap.add_argument("--provider", required=True, help="openai | sentence-transformers")
    ap.add_argument("--model", required=True, help="Embedding model name")
    ap.add_argument("--storage", required=True, choices=("sqlite", "files", "pgvector"), help="Storage backend")
    ap.add_argument("--batch_size", type=int, default=64)

    # OpenAI
    ap.add_argument("--openai_api_key", default=None, help="Optional; otherwise uses OPENAI_API_KEY env var")

    # sentence-transformers
    ap.add_argument("--device", default=None, help="Optional device for sentence-transformers (e.g., cpu, cuda)")

    # storage args
    ap.add_argument("--sqlite_path", default="./build/index/embeddings.sqlite", help="Used when --storage sqlite")
    ap.add_argument("--out_dir", default="./build/index/files", help="Used when --storage files")

    # embedding options
    ap.add_argument("--embed_code_body", default="false", help="true|false (default false)")
    ap.add_argument("--max_embed_chars", type=int, default=6000, help="Hard cap on embedding payload length (chars).")

    # performance / safety
    ap.add_argument("--commit_every", type=int, default=500, help="SQLite commit frequency")
    ap.add_argument("--max_objects", type=int, default=0, help="0 means no limit (debug)")

    args = ap.parse_args()

    in_path = Path(args.inp).resolve()
    if not in_path.exists():
        print(f"ERROR: input file not found: {in_path}", file=sys.stderr)
        return 2

    embed_code_body = is_truthy(args.embed_code_body)

    embedder = make_embedder(args)
    storage = make_storage(args, provider=embedder.provider, model=embedder.model)
    storage.begin()

    files_storage: Optional[FilesStorage] = storage if isinstance(storage, FilesStorage) else None

    counters = Counter()
    pending: List[Pending] = []
    dim: Optional[int] = None

    def flush_batch() -> None:
        nonlocal dim, pending
        if not pending:
            return

        texts = [p.embed_text for p in pending]
        vecs = embedder.embed(texts)
        if vecs.ndim != 2:
            raise RuntimeError(f"Expected 2D embeddings, got shape {vecs.shape}")

        bdim = int(vecs.shape[1])
        if dim is None:
            dim = bdim
        elif dim != bdim:
            raise RuntimeError(f"Embedding dimension mismatch: expected {dim}, got {bdim}")

        for i, p in enumerate(pending):
            v = vecs[i]
            if isinstance(storage, SQLiteStorage):
                storage.upsert_object(p.ko, p.content_hash)
                storage.upsert_embedding(p.obj_id, v, bdim)
            elif isinstance(storage, FilesStorage):
                storage.upsert_embedding(p.obj_id, v, bdim)
                storage.append_row(p.ko, p.content_hash, v)
            else:
                raise NotImplementedError

            counters["embedded"] += 1

        if isinstance(storage, SQLiteStorage):
            storage.conn.commit()

        pending = []

    try:
        for idx, ko in enumerate(iter_knowledge_objects(in_path), start=1):
            if args.max_objects and idx > args.max_objects:
                break

            kind = str(ko.get("kind") or "")
            if kind not in ("doc_chunk", "code_chunk"):
                counters["skipped_non_embeddable_kind"] += 1
                continue

            # Minimal provenance requirement
            if not ko.get("id") or not ko.get("path") or not ko.get("repo") or not ko.get("metadata"):
                counters["skipped_missing_provenance"] += 1
                continue

            embed_text = build_embed_text(ko, embed_code_body=embed_code_body, max_embed_chars=args.max_embed_chars)
            if not embed_text.strip():
                counters["skipped_empty_embed_text"] += 1
                continue

            chash = embed_payload_hash(embed_text)
            obj_id = str(ko["id"])

            if storage.has_unchanged(obj_id, chash):
                counters["skipped_unchanged"] += 1
                if files_storage is not None:
                    v = files_storage.reuse_existing_vector(obj_id)
                    bdim = int(v.shape[0]) if v.ndim == 1 else int(v.shape[-1])
                    if dim is None:
                        dim = bdim
                    elif dim != bdim:
                        raise RuntimeError(f"Embedding dimension mismatch during reuse: expected {dim}, got {bdim}")
                    files_storage.upsert_embedding(obj_id, v, bdim)
                    files_storage.append_row(ko, chash, v)
                    counters["reused_vector"] += 1
                continue

            pending.append(Pending(obj_id=obj_id, ko=ko, embed_text=embed_text, content_hash=chash))
            counters["to_embed"] += 1

            if len(pending) >= args.batch_size:
                flush_batch()

            if isinstance(storage, SQLiteStorage) and (idx % args.commit_every == 0):
                storage.conn.commit()

        flush_batch()
        storage.finalize()

    finally:
        storage.close()

    summary = {
        "generated_at_epoch": now_epoch(),
        "input": str(in_path),
        "provider": embedder.provider,
        "model": embedder.model,
        "storage": args.storage,
        "embed_code_body": embed_code_body,
        "max_embed_chars": args.max_embed_chars,
        "dim": dim,
        "counters": dict(counters),
        "constraints": [
            "Script 3 uses AST, not regex",
            "Script 4 unifies schemas, not raw passthrough",
            "Script 5 embeds incrementally (content-hash skip), not full recompute",
            "Every embedded object has provenance (repo/path/references/citations)",
        ],
    }

    if args.storage == "sqlite":
        run_path = Path(args.sqlite_path).resolve().parent / "embed_run.json"
        run_path.parent.mkdir(parents=True, exist_ok=True)
        run_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote: {run_path}")
    elif args.storage in ("files", "filesystem"):
        run_path = Path(args.out_dir).resolve() / "embed_run.json"
        run_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote: {run_path}")

    print("Done.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
