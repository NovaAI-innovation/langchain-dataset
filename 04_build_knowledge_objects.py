#!/usr/bin/env python3
"""
04_build_knowledge_objects.py
Normalize docs + code into a unified knowledge layer.

Purpose
- Create a single canonical dataset that downstream systems treat as the knowledge base.
- Merge docs chunks + code chunks + optional seed files.
- Normalize structure, enrich metadata, deduplicate, and cross-link.

Inputs
  Required:
    --docs_chunks  ./build/chunks/docs_chunks.jsonl
    --code_chunks  ./build/chunks/code_chunks.jsonl
    --out          ./build/knowledge/knowledge_objects.jsonl
  Optional:
    --components_seed ./seed/components_seed.jsonl
    --patterns_seed   ./seed/patterns_seed.jsonl
    --rules_seed      ./seed/rules_seed.jsonl

Side outputs
  --schema_out   ./build/knowledge/objects.schema.json
  --summary_out  ./build/knowledge/knowledge_summary.json
  --warnings_out ./build/knowledge/knowledge_warnings.jsonl

Design goals
- Deterministic IDs
- No mixed schemas
- Every object traceable to source file + locator
- Streaming-friendly (does not require loading all chunks)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# ---------------------------
# Utilities
# ---------------------------

TOPIC_PATTERNS = [
    (re.compile(r"\bagent(s)?\b", re.I), "agents"),
    (re.compile(r"\btool(s)?\b", re.I), "tools"),
    (re.compile(r"\bmemory\b", re.I), "memory"),
    (re.compile(r"\bgraph(s)?\b|\bstategraph\b", re.I), "graphs"),
    (re.compile(r"\beval(uation)?\b|\bbenchmark\b|\bgrading\b", re.I), "evaluation"),
    (re.compile(r"\bretriev(al|er)\b|\bvector\b|\bembedding\b", re.I), "retrieval"),
]

COMPONENT_TYPE_PATTERNS = [
    (re.compile(r"\bplanner\b", re.I), "planner"),
    (re.compile(r"\bexecutor\b|\bexecute\b", re.I), "executor"),
    (re.compile(r"\brouter\b|\brouting\b", re.I), "router"),
    (re.compile(r"\bsupervisor\b", re.I), "supervisor"),
    (re.compile(r"\btool\b", re.I), "tool"),
    (re.compile(r"\bmemory\b|\bcheckpoint\b", re.I), "memory"),
]

# Identify likely python symbol mentions in docs
# - Qualified: Foo.bar or pkg.mod.Foo
# - CamelCase class-ish tokens
RE_SYMBOL_MENTION = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\b"
)
RE_CAMEL_CLASS = re.compile(r"\b([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+)\b")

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

def framework_from_path(path: str) -> str:
    p = (path or "").lower()
    if "langgraph" in p:
        return "langgraph"
    return "langchain"

def authority_from_inputs(kind: str, repo: str, src_meta: Dict[str, Any]) -> str:
    # Rules:
    # repo == docs -> conceptual
    # code_chunk -> ground_truth
    # examples -> example
    if repo == "docs":
        return "conceptual"
    if kind == "code_chunk":
        # determine if example
        rp = (src_meta.get("rel_path") or src_meta.get("path") or "").lower()
        if "/examples/" in rp or rp.startswith("examples/") or src_meta.get("category") == "example":
            return "example"
        return "ground_truth"
    # seeds default conceptual unless specified
    return src_meta.get("authority_level") or "conceptual"

def ko_id(kind: str, content_hash: str, extra: str = "") -> str:
    base = f"{kind}|{content_hash}|{extra}".encode("utf-8")
    return "ko_" + sha256_hex(base)[:24]

def content_hash(text: str) -> str:
    return sha256_hex((text or "").encode("utf-8", errors="ignore"))

def normalize_topics(text: str, tags: List[str]) -> List[str]:
    s = (text or "")
    tset = set()

    for rx, topic in TOPIC_PATTERNS:
        if rx.search(s):
            tset.add(topic)

    for tag in tags or []:
        low = str(tag).lower()
        # map some common tag forms into topic buckets
        if low in ("agent", "agents"):
            tset.add("agents")
        if low in ("tool", "tools"):
            tset.add("tools")
        if low in ("memory", "checkpoint"):
            tset.add("memory")
        if low in ("graph", "graphs", "stategraph", "langgraph"):
            tset.add("graphs")
        if low in ("eval", "evaluation", "benchmark"):
            tset.add("evaluation")
        if low in ("retrieval", "embedding", "vectorstore", "vectorstores"):
            tset.add("retrieval")

    return sorted(tset)

def component_type_from_text(text: str, tags: List[str]) -> Optional[str]:
    s = (text or "")
    for rx, ctype in COMPONENT_TYPE_PATTERNS:
        if rx.search(s):
            return ctype
    # fallback based on tags
    for t in tags or []:
        low = str(t).lower()
        if low in ("planner", "executor", "router", "supervisor", "tool", "memory"):
            return low
    return None

def extract_doc_symbol_mentions(doc_text: str) -> List[str]:
    mentions = set()
    for m in RE_SYMBOL_MENTION.finditer(doc_text or ""):
        mentions.add(m.group(1))
    # also add CamelCase class tokens (lower confidence)
    for m in RE_CAMEL_CLASS.finditer(doc_text or ""):
        mentions.add(m.group(1))
    # limit for efficiency
    out = sorted(mentions)
    return out[:200]

# ---------------------------
# Schema
# ---------------------------

OBJECT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "KnowledgeObject",
    "type": "object",
    "required": ["id", "kind", "framework", "repo", "path", "authority_level", "content", "metadata"],
    "properties": {
        "id": {"type": "string"},
        "kind": {"type": "string", "enum": ["doc_chunk", "code_chunk", "component", "pattern", "rule"]},
        "framework": {"type": "string", "enum": ["langchain", "langgraph"]},
        "repo": {"type": "string"},
        "path": {"type": "string"},
        "authority_level": {"type": "string", "enum": ["conceptual", "ground_truth", "example", "reference"]},
        "content": {"type": "string"},
        "metadata": {
            "type": "object",
            "properties": {
                "topics": {"type": "array", "items": {"type": "string"}},
                "component_type": {"type": ["string", "null"]},
                "references": {"type": "object"},
                "citations": {"type": "array", "items": {"type": "object"}},
                "related_ids": {"type": "array", "items": {"type": "string"}},
            },
            "additionalProperties": True,
        },
    },
    "additionalProperties": True,
}

# ---------------------------
# Cross-linking index (bounded)
# ---------------------------

@dataclass
class CodeIndexEntry:
    ko_id: str
    symbol_name: str
    signature: str
    repo: str
    path: str

def build_code_symbol_index(
    code_chunks_path: Path,
    max_entries: int,
    warnings_fp: io.TextIOBase,
    counters: Counter,
) -> Tuple[Dict[str, List[CodeIndexEntry]], Dict[str, List[CodeIndexEntry]]]:
    """
    Build two indices from code chunks:
      - by qualified symbol (exact): "AgentExecutor.invoke" -> [entries]
      - by simple token (best-effort): "AgentExecutor" -> [entries], "invoke" -> [entries]
    Note: We only keep minimal metadata to keep memory bounded.
    """
    by_qual: Dict[str, List[CodeIndexEntry]] = defaultdict(list)
    by_token: Dict[str, List[CodeIndexEntry]] = defaultdict(list)

    n = 0
    with code_chunks_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            obj = safe_json_loads(line)
            if not obj:
                continue
            if obj.get("content_type") != "code_chunk":
                continue

            symbol = str(obj.get("symbol_name") or "")
            sig = str(obj.get("signature") or "")
            repo = str(obj.get("repo") or "")
            path = str(obj.get("rel_path") or obj.get("path") or "")
            cid = str(obj.get("chunk_id") or "")

            # Deterministic KO id for this code chunk
            c_hash = content_hash(str(obj.get("code") or ""))
            ko = ko_id("code_chunk", c_hash, extra=f"{cid}")

            entry = CodeIndexEntry(ko_id=ko, symbol_name=symbol, signature=sig, repo=repo, path=path)

            if symbol:
                by_qual[symbol].append(entry)
                # tokenization: split on dots; also include last token
                toks = [t for t in symbol.split(".") if t]
                for t in toks[-2:]:  # keep last couple tokens to avoid huge fan-out
                    if len(t) >= 3:
                        by_token[t].append(entry)

            n += 1
            if n >= max_entries:
                counters["code_index_truncated"] += 1
                write_jsonl(warnings_fp, {"reason": "code_index_truncated", "kept_entries": n})
                break

    counters["code_index_entries"] += n
    return by_qual, by_token

# ---------------------------
# Main normalization builders
# ---------------------------

def normalize_doc_chunk(doc: Dict[str, Any]) -> Dict[str, Any]:
    repo = str(doc.get("repo") or "")
    path = str(doc.get("rel_path") or doc.get("path") or "")
    text = str(doc.get("text") or doc.get("content") or "")
    tags = doc.get("tags") or []
    if not isinstance(tags, list):
        tags = []

    auth = str(doc.get("authority_level") or ("conceptual" if repo == "docs" else "conceptual"))
    fw = framework_from_path(path)

    # citations
    line_start = doc.get("line_start")
    line_end = doc.get("line_end")
    citations = []
    if isinstance(line_start, int) and isinstance(line_end, int):
        citations.append({"path": path, "lines": f"{line_start}-{line_end}"})

    # references
    refs = {
        "file_id": doc.get("file_id"),
        "chunk_id": doc.get("chunk_id"),
        "content_type": doc.get("content_type") or "doc_chunk",
        "heading_path": doc.get("heading_path"),
        "title": doc.get("title"),
    }

    topics = normalize_topics(text, tags)
    ctype = component_type_from_text(text, tags)

    chash = content_hash(text)
    kid = ko_id("doc_chunk", chash, extra=str(doc.get("chunk_id") or ""))

    ko = {
        "id": kid,
        "kind": "doc_chunk",
        "framework": fw,
        "repo": repo,
        "path": path,
        "authority_level": auth,
        "content": text,
        "metadata": {
            "topics": topics,
            "component_type": ctype,
            "references": refs,
            "citations": citations,
            "related_ids": [],
            "tags": tags,
            "heading_path": doc.get("heading_path") or [],
            "title": doc.get("title"),
            "frontmatter": doc.get("frontmatter") if isinstance(doc.get("frontmatter"), dict) else None,
        },
    }
    return ko

def normalize_code_chunk(code: Dict[str, Any]) -> Dict[str, Any]:
    repo = str(code.get("repo") or "")
    path = str(code.get("rel_path") or code.get("path") or "")
    symbol = str(code.get("symbol_name") or "")
    sig = str(code.get("signature") or "")
    docstring = str(code.get("docstring") or "")
    code_text = str(code.get("code") or "")
    tags = code.get("tags") or []
    if not isinstance(tags, list):
        tags = []

    fw = framework_from_path(path)
    auth = authority_from_inputs("code_chunk", repo, {"rel_path": path, "category": None})

    line_start = code.get("line_start")
    line_end = code.get("line_end")
    citations = []
    if isinstance(line_start, int) and isinstance(line_end, int):
        citations.append({"path": path, "lines": f"{line_start}-{line_end}"})

    topics = normalize_topics(docstring + "\n" + code_text, tags)
    ctype = component_type_from_text(docstring + "\n" + code_text, tags)

    # Dedup key: content hash + (symbol+signature)
    chash = content_hash(code_text)
    extra = f"{symbol}|{sig}|{code.get('chunk_id','')}"
    kid = ko_id("code_chunk", chash, extra=extra)

    ko = {
        "id": kid,
        "kind": "code_chunk",
        "framework": fw,
        "repo": repo,
        "path": path,
        "authority_level": auth,
        "content": code_text,
        "metadata": {
            "symbol": symbol,
            "signature": sig,
            "docstring": docstring,
            "topics": topics,
            "component_type": ctype,
            "references": {
                "file_id": code.get("file_id"),
                "chunk_id": code.get("chunk_id"),
                "content_type": code.get("content_type") or "code_chunk",
                "symbol_type": code.get("symbol_type"),
            },
            "citations": citations,
            "related_ids": [],
            "tags": tags,
        },
    }
    return ko

def normalize_seed(seed: Dict[str, Any], kind: str) -> Dict[str, Any]:
    """
    Seeds are expected to be JSONL; best-effort mapping.
    Require at least: content or text.
    """
    content = str(seed.get("content") or seed.get("text") or "")
    if not content.strip():
        content = json.dumps(seed, ensure_ascii=False)

    path = str(seed.get("path") or seed.get("id") or f"seed/{kind}")
    repo = str(seed.get("repo") or "seed")
    fw = framework_from_path(path)
    auth = str(seed.get("authority_level") or "conceptual")

    tags = seed.get("tags") or []
    if not isinstance(tags, list):
        tags = []

    topics = normalize_topics(content, tags)
    ctype = component_type_from_text(content, tags)
    ch = content_hash(content)
    kid = ko_id(kind, ch, extra=str(seed.get("id") or path))

    ko = {
        "id": kid,
        "kind": kind,
        "framework": fw,
        "repo": repo,
        "path": path,
        "authority_level": auth,
        "content": content,
        "metadata": {
            "topics": topics,
            "component_type": ctype,
            "references": {"seed_id": seed.get("id"), "source": kind},
            "citations": seed.get("citations") if isinstance(seed.get("citations"), list) else [],
            "related_ids": [],
            "tags": tags,
            **{k: v for k, v in seed.items() if k not in ("content", "text")},
        },
    }
    return ko

# ---------------------------
# Dedup + Linking
# ---------------------------

def dedup_key_for_ko(ko: Dict[str, Any]) -> Tuple[str, str]:
    """
    Deduplicate by:
      - identical content hash
      - identical symbol+signature for code
      - identical doc section text (covered by content hash)
    """
    kind = ko.get("kind", "")
    c_hash = content_hash(str(ko.get("content") or ""))
    if kind == "code_chunk":
        sym = str(ko.get("metadata", {}).get("symbol") or "")
        sig = str(ko.get("metadata", {}).get("signature") or "")
        return ("code", f"{c_hash}|{sym}|{sig}")
    return ("content", c_hash)

def link_docs_to_code(
    ko_doc: Dict[str, Any],
    code_by_qual: Dict[str, List[CodeIndexEntry]],
    code_by_token: Dict[str, List[CodeIndexEntry]],
    max_links: int = 8,
) -> List[str]:
    """
    Find related code chunk IDs by symbol mentions in doc content.
    Strategy:
      - exact qualified mentions
      - token fallback for CamelCase / method names
    """
    txt = str(ko_doc.get("content") or "")
    mentions = extract_doc_symbol_mentions(txt)

    related: List[str] = []
    seen = set()

    # exact hits
    for m in mentions:
        if m in code_by_qual:
            for e in code_by_qual[m][:2]:
                if e.ko_id not in seen:
                    related.append(e.ko_id)
                    seen.add(e.ko_id)
                    if len(related) >= max_links:
                        return related

    # token fallback (use last token of qualified mentions, plus CamelCase)
    for m in mentions:
        tok = m.split(".")[-1]
        if tok in code_by_token:
            for e in code_by_token[tok][:1]:
                if e.ko_id not in seen:
                    related.append(e.ko_id)
                    seen.add(e.ko_id)
                    if len(related) >= max_links:
                        return related

    return related

def link_code_to_docs(
    ko_code: Dict[str, Any],
    doc_inverted: Dict[str, List[str]],
    max_links: int = 6,
) -> List[str]:
    """
    Use inverted index built from docs:
      token -> [doc_ko_id...]
    Link by symbol tokens.
    """
    sym = str(ko_code.get("metadata", {}).get("symbol") or "")
    toks = [t for t in re.split(r"[^\w]+", sym) if t]
    toks = [t for t in toks if len(t) >= 3]

    related: List[str] = []
    seen = set()
    for t in toks[-3:]:
        for doc_id in doc_inverted.get(t, [])[:3]:
            if doc_id not in seen:
                related.append(doc_id)
                seen.add(doc_id)
                if len(related) >= max_links:
                    return related
    return related

def build_doc_inverted_index(docs_kos: List[Dict[str, Any]], max_tokens_per_doc: int = 60) -> Dict[str, List[str]]:
    """
    In-memory inverted index (token -> doc_ko_ids). Keep it bounded.
    Intended for linking code -> docs.
    """
    inv: Dict[str, List[str]] = defaultdict(list)
    for ko in docs_kos:
        doc_id = str(ko.get("id") or "")
        txt = str(ko.get("content") or "")
        # harvest tokens from headings/tags too
        tags = ko.get("metadata", {}).get("tags") or []
        if not isinstance(tags, list):
            tags = []
        tokens = set()

        for m in RE_SYMBOL_MENTION.finditer(txt):
            tokens.add(m.group(1).split(".")[-1])
        for m in RE_CAMEL_CLASS.finditer(txt):
            tokens.add(m.group(1))
        for t in tags:
            tt = str(t)
            if len(tt) >= 3:
                tokens.add(tt)

        # limit
        toks = list(tokens)[:max_tokens_per_doc]
        for t in toks:
            inv[t].append(doc_id)
    return inv

# ---------------------------
# Main
# ---------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Normalize docs + code chunks into unified knowledge objects.")
    ap.add_argument("--docs_chunks", required=True, help="docs_chunks.jsonl")
    ap.add_argument("--code_chunks", required=True, help="code_chunks.jsonl")
    ap.add_argument("--out", default="./build/knowledge/knowledge_objects.jsonl", help="Output knowledge_objects.jsonl")

    ap.add_argument("--components_seed", default=None, help="Optional components_seed.jsonl")
    ap.add_argument("--patterns_seed", default=None, help="Optional patterns_seed.jsonl")
    ap.add_argument("--rules_seed", default=None, help="Optional rules_seed.jsonl")

    ap.add_argument("--schema_out", default="./build/knowledge/objects.schema.json")
    ap.add_argument("--summary_out", default="./build/knowledge/knowledge_summary.json")
    ap.add_argument("--warnings_out", default="./build/knowledge/knowledge_warnings.jsonl")

    ap.add_argument("--max_code_index_entries", type=int, default=250000, help="Cap memory for code index.")
    ap.add_argument("--max_docs_for_inverted", type=int, default=200000, help="Cap docs stored for inverted index.")
    ap.add_argument("--emit_doc_inverted_only_for_conceptual", default="true", help="true|false")

    args = ap.parse_args()

    docs_chunks_path = Path(args.docs_chunks).resolve()
    code_chunks_path = Path(args.code_chunks).resolve()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    schema_out = Path(args.schema_out).resolve()
    schema_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out = Path(args.summary_out).resolve()
    warnings_out = Path(args.warnings_out).resolve()

    emit_doc_inv_conceptual_only = str(args.emit_doc_inverted_only_for_conceptual).strip().lower() in ("1", "true", "yes", "y")

    counters = Counter()

    # Write schema
    schema_out.write_text(json.dumps(OBJECT_SCHEMA, ensure_ascii=False, indent=2), encoding="utf-8")

    # Warnings file handle
    with warnings_out.open("w", encoding="utf-8") as f_warn:
        # Build code index for doc->code linking
        code_by_qual, code_by_token = build_code_symbol_index(
            code_chunks_path,
            max_entries=args.max_code_index_entries,
            warnings_fp=f_warn,
            counters=counters,
        )

        # Phase 1: normalize docs, retain some for inverted index + linking
        # For scalability: we store docs KOs up to max_docs_for_inverted to build inverted index later.
        docs_kos_for_inv: List[Dict[str, Any]] = []
        doc_dedup_seen = set()

        # We'll stream the final output but we need code<->docs linking.
        # Strategy:
        #   - Normalize docs, compute doc->code related ids using code index now.
        #   - Keep docs KOs in memory (bounded) for inverted index (code->docs later).
        #   - Then stream code and add code->docs links using inverted index.

        normalized_docs_stream: List[Dict[str, Any]] = []  # minimal buffer for writing later
        # But we can also write docs immediately; only code->docs requires inverted index.
        # We'll write docs immediately, but still keep a bounded subset for inverted index.

        # Dedup global across everything:
        global_dedup = set()

        # Open output file
        with out_path.open("w", encoding="utf-8") as f_out:
            # DOCS
            with docs_chunks_path.open("r", encoding="utf-8", errors="replace") as f_docs:
                for line in f_docs:
                    d = safe_json_loads(line)
                    if not d:
                        continue
                    # normalize only doc chunks (ignore doc_code_block unless you want them as doc_chunk)
                    ctype = d.get("content_type")
                    if ctype not in ("doc_chunk", "doc_code_block"):
                        continue

                    ko = normalize_doc_chunk(d)
                    # authority rules: docs are conceptual; doc_code_block stays conceptual too
                    ko["authority_level"] = "conceptual" if ko.get("repo") == "docs" else ko.get("authority_level", "conceptual")

                    # doc->code linking
                    rel = link_docs_to_code(ko, code_by_qual, code_by_token)
                    if rel:
                        ko["metadata"]["related_ids"] = sorted(set(rel))[:10]
                        counters["doc_linked_to_code"] += 1

                    # dedup
                    dk = dedup_key_for_ko(ko)
                    if dk in global_dedup:
                        counters["dedup_doc"] += 1
                        continue
                    global_dedup.add(dk)

                    write_jsonl(f_out, ko)
                    counters["objects_written"] += 1
                    counters["doc_objects_written"] += 1

                    # keep for inverted index (bounded)
                    if len(docs_kos_for_inv) < args.max_docs_for_inverted:
                        if not emit_doc_inv_conceptual_only or ko.get("authority_level") == "conceptual":
                            docs_kos_for_inv.append(ko)

            # Build inverted index from (subset of) docs for code->docs linking
            doc_inverted = build_doc_inverted_index(docs_kos_for_inv)
            counters["doc_inverted_tokens"] += len(doc_inverted)
            counters["docs_kept_for_inverted"] += len(docs_kos_for_inv)

            # CODE
            with code_chunks_path.open("r", encoding="utf-8", errors="replace") as f_code:
                for line in f_code:
                    c = safe_json_loads(line)
                    if not c:
                        continue
                    if c.get("content_type") != "code_chunk":
                        continue

                    ko = normalize_code_chunk(c)

                    # code->docs linking
                    rel = link_code_to_docs(ko, doc_inverted)
                    if rel:
                        ko["metadata"]["related_ids"] = sorted(set(rel))[:10]
                        counters["code_linked_to_docs"] += 1

                    # dedup
                    dk = dedup_key_for_ko(ko)
                    if dk in global_dedup:
                        counters["dedup_code"] += 1
                        continue
                    global_dedup.add(dk)

                    write_jsonl(f_out, ko)
                    counters["objects_written"] += 1
                    counters["code_objects_written"] += 1

            # SEEDS
            def load_seed(path: Optional[str], kind: str) -> None:
                if not path:
                    return
                sp = Path(path).resolve()
                if not sp.exists():
                    write_jsonl(f_warn, {"reason": "seed_missing", "kind": kind, "path": str(sp)})
                    counters["seed_missing"] += 1
                    return
                with sp.open("r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        obj = safe_json_loads(line)
                        if not obj:
                            continue
                        ko = normalize_seed(obj, kind)
                        dk = dedup_key_for_ko(ko)
                        if dk in global_dedup:
                            counters[f"dedup_{kind}"] += 1
                            continue
                        global_dedup.add(dk)
                        write_jsonl(f_out, ko)
                        counters["objects_written"] += 1
                        counters[f"{kind}_objects_written"] += 1

            load_seed(args.components_seed, "component")
            load_seed(args.patterns_seed, "pattern")
            load_seed(args.rules_seed, "rule")

    # Summary
    summary = {
        "generated_at_epoch": int(time.time()),
        "inputs": {
            "docs_chunks": str(docs_chunks_path),
            "code_chunks": str(code_chunks_path),
            "components_seed": args.components_seed,
            "patterns_seed": args.patterns_seed,
            "rules_seed": args.rules_seed,
        },
        "outputs": {
            "knowledge_objects": str(out_path),
            "schema": str(schema_out),
            "summary": str(summary_out),
            "warnings": str(warnings_out),
        },
        "counters": dict(counters),
        "notes": {
            "dedup_keys": [
                "doc: content hash",
                "code: content hash + symbol + signature",
                "seeds: content hash",
            ],
            "cross_linking": [
                "doc->code by symbol mentions (qualified + token fallback)",
                "code->docs by inverted token index from docs subset",
            ],
        },
    }
    summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote: {out_path}")
    print(f"Wrote: {schema_out}")
    print(f"Wrote: {summary_out}")
    print(f"Wrote: {warnings_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
