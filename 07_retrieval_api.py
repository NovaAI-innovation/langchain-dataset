#!/usr/bin/env python3
"""
07_retrieval_api.py

FastAPI retrieval service over:
- embeddings SQLite DB (from 05_embed_and_index.py)
- structured SQLite DB (from 06_load_structured_db.py)

Features:
- Vector similarity search (cosine) over doc_chunk + code_chunk
- Metadata filtering (kind/framework/repo/authority)
- Returns provenance/citations from structured DB

Run:
  export OPENAI_API_KEY=...
  python 07_retrieval_api.py \
    --emb_db ./build/index/embeddings.sqlite \
    --struct_db ./build/structured/structured.sqlite \
    --host 127.0.0.1 --port 8000

Then:
  curl -X POST http://127.0.0.1:8000/search -H "Content-Type: application/json" -d '{"query":"How do I build a supervisor agent in LangGraph?","k":8}'
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ----------------------------
# Embedding provider (OpenAI)
# ----------------------------
def embed_openai(texts: List[str], model: str) -> np.ndarray:
    """
    Returns float32 numpy array of shape (N, dim).
    Requires: OPENAI_API_KEY
    """
    from openai import OpenAI  # pip install openai

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    if not client.api_key:
        raise RuntimeError("OPENAI_API_KEY not set")

    resp = client.embeddings.create(model=model, input=texts)
    vecs = [np.array(d.embedding, dtype=np.float32) for d in resp.data]
    return np.vstack(vecs)


# ----------------------------
# SQLite introspection helpers
# ----------------------------
def table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (name,),
    ).fetchone()
    return row is not None


def get_columns(conn: sqlite3.Connection, table: str) -> List[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return [r[1] for r in rows]


def load_embeddings_sqlite(emb_db: Path) -> Tuple[List[str], np.ndarray, Dict[str, Dict[str, Any]]]:
    """
    Loads all embeddings into memory.
    Returns:
      ids: list[str]
      matrix: np.ndarray shape (N, dim) float32, L2-normalized
      meta: dict[id] -> minimal metadata from embeddings DB (kind/framework/repo/path, if available)
    """
    conn = sqlite3.connect(str(emb_db))
    conn.row_factory = sqlite3.Row

    meta: Dict[str, Dict[str, Any]] = {}

    # Common schema: objects + embeddings tables
    if table_exists(conn, "objects") and table_exists(conn, "embeddings"):
        obj_cols = set(get_columns(conn, "objects"))
        emb_cols = set(get_columns(conn, "embeddings"))

        # figure out vector storage column name
        vec_col = "vector" if "vector" in emb_cols else ("embedding" if "embedding" in emb_cols else None)
        if vec_col is None:
            raise RuntimeError("Could not find vector column in embeddings table")

        # pull objects metadata (if present)
        select_cols = ["id"]
        for c in ["kind", "framework", "repo", "path", "authority_level"]:
            if c in obj_cols:
                select_cols.append(c)
        for row in conn.execute(f"SELECT {','.join(select_cols)} FROM objects"):
            rid = row["id"]
            meta[rid] = {c: row[c] for c in select_cols if c != "id"}

        # pull embeddings
        ids: List[str] = []
        vecs: List[np.ndarray] = []
        for row in conn.execute(f"SELECT id, dim, {vec_col} as v FROM embeddings"):
            rid = row["id"]
            dim = int(row["dim"])
            blob = row["v"]
            v = np.frombuffer(blob, dtype=np.float32, count=dim)
            ids.append(rid)
            vecs.append(v)

        M = np.vstack(vecs).astype(np.float32)

    # Fallback: single table that includes both metadata + vector
    else:
        # try a best-effort guess
        # find a table that has an 'id' column and a blob/embedding column
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        candidate = None
        for t in tables:
            cols = set(get_columns(conn, t))
            if "id" in cols and ("vector" in cols or "embedding" in cols):
                candidate = t
                break
        if candidate is None:
            raise RuntimeError("Could not find a usable embeddings table")

        cols = set(get_columns(conn, candidate))
        vec_col = "vector" if "vector" in cols else "embedding"
        dim_col = "dim" if "dim" in cols else None

        select_cols = ["id"]
        for c in ["kind", "framework", "repo", "path", "authority_level"]:
            if c in cols:
                select_cols.append(c)

        ids = []
        vecs = []

        q = f"SELECT {','.join(select_cols)}," + (f"{dim_col}," if dim_col else "") + f"{vec_col} as v FROM {candidate}"
        for row in conn.execute(q):
            rid = row["id"]
            if len(select_cols) > 1:
                meta[rid] = {c: row[c] for c in select_cols if c != "id"}

            blob = row["v"]
            if dim_col:
                dim = int(row[dim_col])
                v = np.frombuffer(blob, dtype=np.float32, count=dim)
            else:
                # if dim not stored, infer from blob length / 4
                dim = len(blob) // 4
                v = np.frombuffer(blob, dtype=np.float32, count=dim)

            ids.append(rid)
            vecs.append(v)

        M = np.vstack(vecs).astype(np.float32)

    conn.close()

    # Normalize for cosine similarity via dot product
    norms = np.linalg.norm(M, axis=1, keepdims=True) + 1e-12
    M = M / norms
    return ids, M, meta


# ----------------------------
# Structured DB access
# ----------------------------
def get_object_details(struct_db: Path, obj_id: str) -> Dict[str, Any]:
    conn = sqlite3.connect(str(struct_db))
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM objects WHERE id=?", (obj_id,)).fetchone()
    conn.close()
    if not row:
        return {}
    d = dict(row)
    # decode JSON fields
    for k in ["heading_path", "tags", "citations"]:
        if d.get(k):
            try:
                d[k] = json.loads(d[k])
            except Exception:
                pass
    return d


# ----------------------------
# API models
# ----------------------------
class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2)
    k: int = Field(10, ge=1, le=50)

    # Optional filters
    kinds: Optional[List[str]] = None          # e.g. ["doc_chunk","code_chunk"]
    frameworks: Optional[List[str]] = None     # ["langchain","langgraph"]
    repos: Optional[List[str]] = None          # ["docs","langchain","langgraph"]
    authority: Optional[List[str]] = None      # ["ground_truth","conceptual","example"]


class SearchHit(BaseModel):
    id: str
    score: float
    kind: Optional[str] = None
    framework: Optional[str] = None
    repo: Optional[str] = None
    path: Optional[str] = None
    authority_level: Optional[str] = None
    title: Optional[str] = None
    heading_path: Optional[List[str]] = None
    symbol_name: Optional[str] = None
    signature: Optional[str] = None
    citations: Optional[Any] = None


class SearchResponse(BaseModel):
    query: str
    k: int
    took_ms: int
    hits: List[SearchHit]


# ----------------------------
# App
# ----------------------------
@dataclass
class State:
    ids: List[str]
    M: np.ndarray
    meta: Dict[str, Dict[str, Any]]
    struct_db: Path
    emb_model: str


def build_filter_mask(
    ids: List[str],
    meta: Dict[str, Dict[str, Any]],
    req: SearchRequest,
) -> np.ndarray:
    """
    Returns boolean mask of length N indicating which IDs are eligible.
    Uses metadata if present; if metadata missing, mask remains True.
    """
    N = len(ids)
    mask = np.ones(N, dtype=bool)

    def allowed(val: Optional[str], allowed_list: Optional[List[str]]) -> bool:
        if allowed_list is None:
            return True
        if val is None:
            return False
        return val in allowed_list

    for i, obj_id in enumerate(ids):
        m = meta.get(obj_id, {})
        if req.kinds is not None and not allowed(m.get("kind"), req.kinds):
            mask[i] = False
            continue
        if req.frameworks is not None and not allowed(m.get("framework"), req.frameworks):
            mask[i] = False
            continue
        if req.repos is not None and not allowed(m.get("repo"), req.repos):
            mask[i] = False
            continue
        if req.authority is not None and not allowed(m.get("authority_level"), req.authority):
            mask[i] = False
            continue

    return mask


def cosine_topk(M: np.ndarray, q: np.ndarray, k: int, mask: Optional[np.ndarray]) -> List[Tuple[int, float]]:
    """
    M: (N, dim) normalized
    q: (dim,) normalized
    mask: boolean length N
    Returns list of (index, score) sorted desc
    """
    if mask is not None:
        idxs = np.where(mask)[0]
        scores = M[idxs] @ q
        top = np.argpartition(-scores, min(k, len(scores)) - 1)[:k]
        pairs = [(int(idxs[j]), float(scores[j])) for j in top]
    else:
        scores = M @ q
        top = np.argpartition(-scores, min(k, len(scores)) - 1)[:k]
        pairs = [(int(i), float(scores[i])) for i in top]

    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs[:k]


def create_app(state: State) -> FastAPI:
    app = FastAPI(title="RAG Retrieval API", version="0.1")

    @app.get("/health")
    def health():
        return {
            "ok": True,
            "vectors": int(state.M.shape[0]),
            "dim": int(state.M.shape[1]),
            "emb_model": state.emb_model,
        }

    @app.get("/object/{obj_id}")
    def get_object(obj_id: str):
        d = get_object_details(state.struct_db, obj_id)
        if not d:
            raise HTTPException(status_code=404, detail="Object not found in structured DB")
        return d

    @app.post("/search", response_model=SearchResponse)
    def search(req: SearchRequest):
        t0 = time.time()

        # embed query
        qv = embed_openai([req.query], model=state.emb_model)[0]
        qn = qv / (np.linalg.norm(qv) + 1e-12)

        mask = build_filter_mask(state.ids, state.meta, req)
        pairs = cosine_topk(state.M, qn, req.k, mask)

        hits: List[SearchHit] = []
        for idx, score in pairs:
            obj_id = state.ids[idx]
            m = state.meta.get(obj_id, {})
            details = get_object_details(state.struct_db, obj_id)

            # Prefer structured DB details (richer), fall back to embeddings meta
            kind = details.get("kind") or m.get("kind")
            framework = details.get("framework") or m.get("framework")
            repo = details.get("repo") or m.get("repo")
            path = details.get("path") or m.get("path")
            authority = details.get("authority_level") or m.get("authority_level")

            hits.append(
                SearchHit(
                    id=obj_id,
                    score=score,
                    kind=kind,
                    framework=framework,
                    repo=repo,
                    path=path,
                    authority_level=authority,
                    title=details.get("title"),
                    heading_path=details.get("heading_path"),
                    symbol_name=details.get("symbol_name"),
                    signature=details.get("signature"),
                    citations=details.get("citations"),
                )
            )

        took_ms = int((time.time() - t0) * 1000)
        return SearchResponse(query=req.query, k=req.k, took_ms=took_ms, hits=hits)

    return app


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_db", required=True, help="SQLite embeddings DB from script 05")
    ap.add_argument("--struct_db", required=True, help="Structured DB from script 06")
    ap.add_argument("--model", default="text-embedding-3-small", help="OpenAI embedding model for queries")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    emb_db = Path(args.emb_db)
    struct_db = Path(args.struct_db)
    if not emb_db.exists():
        raise SystemExit(f"emb_db not found: {emb_db}")
    if not struct_db.exists():
        raise SystemExit(f"struct_db not found: {struct_db}")

    print("[load] embeddings into memory...")
    ids, M, meta = load_embeddings_sqlite(emb_db)
    print(f"[ok] vectors={len(ids)} dim={M.shape[1]}")

    state = State(ids=ids, M=M, meta=meta, struct_db=struct_db, emb_model=args.model)
    app = create_app(state)

    import uvicorn  # pip install uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
