#!/usr/bin/env python3
"""
03_extract_and_chunk_code.py — Python source → symbol-level code chunks

Purpose
- Turn raw Python files from files.jsonl into semantic, symbol-level code chunks that represent
  ground truth APIs (classes, functions, methods, module-level contracts). Prevents hallucinated APIs.

Inputs
  Required:
    --files_index ./build/scan/files.jsonl
    --corpus_dir   ./corpus_out
    --out          ./build/chunks/code_chunks.jsonl
  Optional:
    --max_chars            (default 7000)
    --include_examples     true|false (default false)
    --include_tests        true|false (default false)
    --split_large_classes  true|false (default true)
    --skip_private         true|false (default true)

Selection (IMPORTANT)
- From files.jsonl include where:
    language == "python"
    repo in ("langchain","langgraph")
    category in ("api_source", "example" if include_examples)
- Exclude:
    tests unless include_tests
    generated files (is_probably_generated true)
    obvious tooling/scripts not under package roots (best-effort heuristic)

Output
- code_chunks.jsonl (JSONL) records shaped like:
  {
    "chunk_id": "cc_....",
    "file_id": "f_...",
    "repo": "langchain",
    "rel_path": "...",
    "symbol_type": "class|function|method|module",
    "symbol_name": "AgentExecutor.invoke",
    "signature": "def invoke(self, input: dict[str, Any], *, config: RunnableConfig | None = None) -> Any",
    "docstring": "...",
    "code": "...",
    "line_start": 120,
    "line_end": 198,
    "content_type": "code_chunk",
    "authority_level": "ground_truth",
    "tags": [...]
  }

Notes
- Uses AST (non-negotiable) for correct signatures, decorators, and nesting.
- Uses content-derived stable IDs:
    cc_<sha256(file_id + symbol_name + start_line + sha256(code))[:24]>
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

PACKAGE_ROOT_HINTS = (
    "/langchain/",
    "/langchain_core/",
    "/langchain_community/",
    "/langchain_experimental/",
    "/langgraph/",
)

TAG_MAP = [
    (re.compile(r"\bagent(s)?\b", re.I), "agent"),
    (re.compile(r"\btool(s)?\b", re.I), "tool"),
    (re.compile(r"\brunnable(s)?\b", re.I), "runnable"),
    (re.compile(r"\bgraph(s)?\b", re.I), "graph"),
    (re.compile(r"\bmemory\b", re.I), "memory"),
    (re.compile(r"\bexecutor\b", re.I), "execution"),
]


def sha256_hex(data: bytes) -> str:
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()


def stable_chunk_id(file_id: str, symbol_name: str, start_line: int, code: str) -> str:
    code_hash = sha256_hex(code.encode("utf-8", errors="ignore"))
    base = f"{file_id}{symbol_name}{start_line}{code_hash}".encode("utf-8")
    return "cc_" + sha256_hex(base)[:24]


def safe_json_loads(line: str) -> Optional[Dict[str, Any]]:
    line = line.strip()
    if not line:
        return None
    try:
        obj = json.loads(line)
        if isinstance(obj, dict):
            return obj
    except Exception:
        return None
    return None


def decode_bytes(raw: bytes) -> Tuple[Optional[str], Optional[str]]:
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw.decode(enc), enc
        except Exception:
            continue
    return None, None


def is_truthy(v: Any) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "y", "on")


def should_skip_file(rec: Dict[str, Any], include_examples: bool, include_tests: bool) -> Tuple[bool, str]:
    if rec.get("language") != "python":
        return True, "not_python"
    repo = rec.get("repo")
    if repo not in ("langchain", "langgraph"):
        return True, "wrong_repo"

    if rec.get("is_probably_generated") is True:
        return True, "generated"

    cat = rec.get("category")
    if cat == "api_source":
        pass
    elif cat == "example":
        if not include_examples:
            return True, "examples_disabled"
    else:
        return True, "wrong_category"

    rel_path = str(rec.get("rel_path") or "")
    p = rel_path.lower()

    if ("/tests/" in p or p.startswith("tests/") or p.endswith("_test.py") or p.endswith("test_.py")) and not include_tests:
        return True, "tests_disabled"

    # best-effort: exclude obvious scripts/tooling outside package roots
    # (If rel_path doesn't contain any known package hints, likely not core API)
    if not any(h in ("/" + p).replace("\\", "/") for h in PACKAGE_ROOT_HINTS):
        # allow some common layouts, still best-effort
        if not ("/libs/" in p or "/src/" in p):
            return True, "outside_package_roots"

    return False, ""


def normalize_token(s: str) -> str:
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return s


def derive_tags(symbol_name: str, rel_path: str, docstring: str) -> List[str]:
    tags = set()

    # path segments
    parts = [p for p in re.split(r"[\\/]+", rel_path) if p]
    for p in parts:
        p2 = normalize_token(p)
        for tok in p2.split():
            if tok and len(tok) >= 3:
                tags.add(tok)

    # symbol parts
    for tok in normalize_token(symbol_name).split():
        if tok and len(tok) >= 3:
            tags.add(tok)

    # docstring mapping
    sample = (docstring or "")[:5000]
    for rx, tag in TAG_MAP:
        if rx.search(sample) or rx.search(symbol_name):
            tags.add(tag)

    # keep tags reasonably sized/deterministic
    out = sorted(tags)
    return out[:40]


def get_docstring(node: ast.AST) -> str:
    try:
        ds = ast.get_docstring(node, clean=False)
        return ds or ""
    except Exception:
        return ""


def get_source_segment_fallback(source: str, node: ast.AST) -> str:
    """
    ast.get_source_segment is nice but may return None in some edge cases.
    Use line/col offsets as fallback.
    """
    seg = None
    try:
        seg = ast.get_source_segment(source, node)  # type: ignore[attr-defined]
    except Exception:
        seg = None
    if seg:
        return seg

    # Fallback: slice by line_start/line_end (inclusive)
    if hasattr(node, "lineno") and hasattr(node, "end_lineno") and node.lineno and node.end_lineno:
        lines = source.splitlines(True)
        a = max(1, int(node.lineno))
        b = max(a, int(node.end_lineno))
        return "".join(lines[a - 1 : b])
    return ""


def unparse_expr(expr: Optional[ast.AST]) -> str:
    if expr is None:
        return ""
    try:
        # Python 3.9+
        return ast.unparse(expr)  # type: ignore[attr-defined]
    except Exception:
        # fallback: very rough
        return "<EXPR>"


def render_default(expr: Optional[ast.AST]) -> str:
    if expr is None:
        return ""
    s = unparse_expr(expr).strip()
    # If default is complex or long, collapse to <DEFAULT>
    if len(s) > 40 or any(ch in s for ch in ("{", "[", "(", "lambda", "dict", "list", "set", "Path", "os.")):
        return "<DEFAULT>"
    return s or "<DEFAULT>"


def render_annotation(expr: Optional[ast.AST]) -> str:
    if expr is None:
        return ""
    s = unparse_expr(expr).strip()
    return s if s else "Any"


def format_args(fn: ast.AST) -> str:
    """
    Render signature arguments including:
      positional-only, args, vararg, kw-only, kwarg
    with defaults.
    """
    assert isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
    a = fn.args

    parts: List[str] = []

    # positional-only
    posonly = getattr(a, "posonlyargs", []) or []
    defaults = list(a.defaults or [])
    # defaults align to last N of (posonlyargs + args)
    normal_args = list(a.args or [])
    all_pos = list(posonly) + list(normal_args)
    num_pos = len(all_pos)
    num_defaults = len(defaults)
    default_start = num_pos - num_defaults

    def arg_str(arg: ast.arg, default_expr: Optional[ast.AST]) -> str:
        name = arg.arg
        ann = render_annotation(arg.annotation)
        s = name
        if arg.annotation is not None:
            s += f": {ann}"
        if default_expr is not None:
            s += f" = {render_default(default_expr)}"
        return s

    for i, arg in enumerate(posonly):
        d = defaults[i - default_start] if i >= default_start and (i - default_start) < len(defaults) else None
        parts.append(arg_str(arg, d))
    if posonly:
        parts.append("/")

    # normal args
    for i, arg in enumerate(normal_args, start=len(posonly)):
        d = defaults[i - default_start] if i >= default_start and (i - default_start) < len(defaults) else None
        parts.append(arg_str(arg, d))

    # vararg
    if a.vararg is not None:
        name = a.vararg.arg
        ann = render_annotation(a.vararg.annotation)
        s = f"*{name}"
        if a.vararg.annotation is not None:
            s += f": {ann}"
        parts.append(s)
    else:
        # if no vararg but there are kwonly args, need bare *
        if a.kwonlyargs:
            parts.append("*")

    # kw-only args and defaults
    kw_defaults = list(a.kw_defaults or [])
    for i, arg in enumerate(a.kwonlyargs or []):
        d = kw_defaults[i] if i < len(kw_defaults) else None
        parts.append(arg_str(arg, d))

    # kwarg
    if a.kwarg is not None:
        name = a.kwarg.arg
        ann = render_annotation(a.kwarg.annotation)
        s = f"**{name}"
        if a.kwarg.annotation is not None:
            s += f": {ann}"
        parts.append(s)

    return ", ".join(parts)


def format_function_signature(fn: ast.AST) -> str:
    assert isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
    args_str = format_args(fn)
    ret = ""
    if fn.returns is not None:
        ret = f" -> {render_annotation(fn.returns)}"
    prefix = "async def" if isinstance(fn, ast.AsyncFunctionDef) else "def"
    return f"{prefix} {fn.name}({args_str}){ret}"


def render_decorators(node: ast.AST) -> List[str]:
    decs: List[str] = []
    deco_list = getattr(node, "decorator_list", []) or []
    for d in deco_list:
        try:
            decs.append("@" + unparse_expr(d))
        except Exception:
            decs.append("@<DECORATOR>")
    return decs


def class_signature(cls: ast.ClassDef) -> str:
    bases = []
    for b in cls.bases:
        bases.append(unparse_expr(b) or "<BASE>")
    kw = []
    for k in getattr(cls, "keywords", []) or []:
        if k.arg is None:
            kw.append(unparse_expr(k.value) or "<KW>")
        else:
            kw.append(f"{k.arg}={unparse_expr(k.value) or '<KW>'}")
    all_bases = bases + kw
    if all_bases:
        return f"class {cls.name}({', '.join(all_bases)}):"
    return f"class {cls.name}:"


def is_private_symbol(name: str) -> bool:
    return name.startswith("_") and not name.startswith("__")


def module_symbol_name(repo: str, rel_path: str) -> str:
    """
    Convert rel_path to a plausible module import path.
    Best-effort:
      - strip leading libs/*/ or src/
      - strip .py
      - convert / to .
    """
    p = rel_path.replace("\\", "/")
    p = re.sub(r"^.*?/site-packages/", "", p)
    # common monorepo layouts
    p = re.sub(r"^libs/[^/]+/", "", p)
    p = re.sub(r"^src/", "", p)
    if p.endswith(".py"):
        p = p[:-3]
    return p.replace("/", ".")


@dataclass
class Chunk:
    chunk_id: str
    file_id: str
    repo: str
    rel_path: str
    symbol_type: str
    symbol_name: str
    signature: str
    docstring: str
    code: str
    line_start: int
    line_end: int
    tags: List[str]


def split_code_body(signature_lines: List[str], docstring: str, body: str, max_chars: int) -> List[str]:
    """
    If function/method body is huge, split into blocks.
    Each split repeats signature + docstring.
    """
    header = "\n".join(signature_lines).rstrip() + "\n"
    if docstring:
        header += f'"""{docstring}"""\n'
    # If already fits, return as single
    full = header + body
    if len(full) <= max_chars:
        return [full]

    # Split by blank lines first
    blocks = re.split(r"\n\s*\n", body)
    chunks: List[str] = []
    cur = header
    for b in blocks:
        piece = b.strip("\n")
        if not piece:
            continue
        candidate = (cur.rstrip() + "\n\n" + piece + "\n")
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            if cur.strip() != header.strip():
                chunks.append(cur.rstrip() + "\n")
            # start new chunk with header + this block
            cur = header + piece + "\n"
            # if still too big, hard split
            if len(cur) > max_chars:
                hard = cur
                # hard slicing while preserving header each time
                payload = (piece + "\n")
                step = max(200, max_chars - len(header))
                start = 0
                while start < len(payload):
                    part = payload[start : start + step]
                    chunks.append((header + part).rstrip() + "\n")
                    start += step
                cur = header
    if cur.strip() and cur.strip() != header.strip():
        chunks.append(cur.rstrip() + "\n")
    return chunks


def extract_module_chunk(tree: ast.Module, source: str, repo: str, rel_path: str, file_id: str, max_chars: int) -> Optional[Chunk]:
    ds = get_docstring(tree)
    # Module-level "contracts": keep docstring plus simple assignments/AnnAssign
    body_nodes: List[ast.stmt] = list(tree.body or [])

    # Remove leading docstring expr node if present
    if body_nodes and isinstance(body_nodes[0], ast.Expr) and isinstance(body_nodes[0].value, ast.Constant) and isinstance(body_nodes[0].value.value, str):
        body_nodes_wo_doc = body_nodes[1:]
    else:
        body_nodes_wo_doc = body_nodes

    contract_nodes: List[ast.stmt] = []
    for n in body_nodes_wo_doc:
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            contract_nodes.append(n)
        # could add module-level __all__ or TYPE_CHECKING, etc.
        if isinstance(n, ast.If):
            # keep if it's guarded by TYPE_CHECKING
            test = unparse_expr(n.test)
            if "TYPE_CHECKING" in test:
                contract_nodes.append(n)

    if not ds and not contract_nodes:
        return None

    contract_code = ""
    if contract_nodes:
        # join source segments
        segs = [get_source_segment_fallback(source, n).rstrip() for n in contract_nodes]
        contract_code = "\n\n".join([s for s in segs if s])

    sym_name = module_symbol_name(repo, rel_path)
    signature = f"module {sym_name}"
    code = ""
    if ds:
        code += f'"""{ds}"""\n\n'
    if contract_code:
        code += contract_code + "\n"

    # Determine line span: from first node to last contract node or docstring line
    line_start = 1
    line_end = 1
    if contract_nodes:
        line_start = int(getattr(contract_nodes[0], "lineno", 1) or 1)
        line_end = int(getattr(contract_nodes[-1], "end_lineno", getattr(contract_nodes[-1], "lineno", 1)) or 1)
    elif ds:
        # docstring node span
        n0 = tree.body[0] if tree.body else None
        if n0 and hasattr(n0, "lineno"):
            line_start = int(n0.lineno or 1)
            line_end = int(getattr(n0, "end_lineno", n0.lineno) or 1)

    # Trim if massive
    if len(code) > max_chars:
        code = code[:max_chars] + "\n# ... <TRUNCATED>\n"

    cid = stable_chunk_id(file_id, sym_name, line_start, code)
    tags = derive_tags(sym_name, rel_path, ds or "")
    return Chunk(
        chunk_id=cid,
        file_id=file_id,
        repo=repo,
        rel_path=rel_path,
        symbol_type="module",
        symbol_name=sym_name,
        signature=signature,
        docstring=ds or "",
        code=code,
        line_start=line_start,
        line_end=line_end,
        tags=tags,
    )


def extract_function_chunk(
    fn: ast.AST,
    source: str,
    repo: str,
    rel_path: str,
    file_id: str,
    qualname: str,
    max_chars: int,
) -> List[Chunk]:
    assert isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
    doc = get_docstring(fn)
    decs = render_decorators(fn)
    sig = format_function_signature(fn)

    start_line = int(getattr(fn, "lineno", 1) or 1)
    end_line = int(getattr(fn, "end_lineno", start_line) or start_line)

    # full source
    src = get_source_segment_fallback(source, fn).rstrip() + "\n"
    if not src.strip():
        # fallback build minimal
        src_lines = []
        src_lines.extend(decs)
        src_lines.append(sig + ":")
        if doc:
            src_lines.append(f'    """{doc}"""')
        src_lines.append("    ...")
        src = "\n".join(src_lines) + "\n"

    # If too large, split with repeated header/docstring
    if len(src) > max_chars:
        # Attempt to split by body blocks, keeping signature
        # Build header lines with decorators + signature
        sig_lines = []
        sig_lines.extend(decs)
        sig_lines.append(sig + ":")
        # Extract body portion (naively by removing the first line(s) in src up to first newline after signature)
        # More robust: use AST line spans, but segment-level is fine for chunking here.
        body = src
        # Try to remove header if present
        if "\n" in src:
            body = "\n".join(src.splitlines()[1:]) + "\n"
        split_parts = split_code_body(sig_lines, doc, body, max_chars)

        chunks: List[Chunk] = []
        for i, part in enumerate(split_parts):
            # Stable id includes start_line; for split pieces, include start_line + i (deterministic)
            cid = stable_chunk_id(file_id, f"{qualname}#{i}", start_line, part)
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    file_id=file_id,
                    repo=repo,
                    rel_path=rel_path,
                    symbol_type="function",
                    symbol_name=qualname,
                    signature=sig,
                    docstring=doc or "",
                    code=part,
                    line_start=start_line,
                    line_end=end_line,
                    tags=derive_tags(qualname, rel_path, doc or ""),
                )
            )
        return chunks

    cid = stable_chunk_id(file_id, qualname, start_line, src)
    return [
        Chunk(
            chunk_id=cid,
            file_id=file_id,
            repo=repo,
            rel_path=rel_path,
            symbol_type="function",
            symbol_name=qualname,
            signature=sig,
            docstring=doc or "",
            code=src,
            line_start=start_line,
            line_end=end_line,
            tags=derive_tags(qualname, rel_path, doc or ""),
        )
    ]


def extract_class_chunks(
    cls: ast.ClassDef,
    source: str,
    repo: str,
    rel_path: str,
    file_id: str,
    max_chars: int,
    split_large_classes: bool,
    skip_private: bool,
) -> List[Chunk]:
    decs = render_decorators(cls)
    sig = class_signature(cls)
    doc = get_docstring(cls)

    start_line = int(getattr(cls, "lineno", 1) or 1)
    end_line = int(getattr(cls, "end_lineno", start_line) or start_line)

    # Collect methods
    methods: List[ast.AST] = []
    for n in cls.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if skip_private and is_private_symbol(n.name):
                continue
            methods.append(n)

    # Small class chunk: header + method signatures only
    method_sig_lines: List[str] = []
    for m in methods:
        decs_m = render_decorators(m)
        sig_m = format_function_signature(m) + ": ..."
        for d in decs_m:
            method_sig_lines.append("    " + d)
        method_sig_lines.append("    " + sig_m)

    class_lines: List[str] = []
    class_lines.extend(decs)
    class_lines.append(sig)
    if doc:
        class_lines.append(f'    """{doc}"""')
    if method_sig_lines:
        class_lines.extend(method_sig_lines)
    else:
        class_lines.append("    ...")

    class_chunk_code = "\n".join(class_lines).rstrip() + "\n"
    qual_class = cls.name

    # If small enough or splitting disabled, emit single class chunk
    if (len(class_chunk_code) <= max_chars and not split_large_classes) or (len(class_chunk_code) <= max_chars and len(methods) <= 15):
        cid = stable_chunk_id(file_id, qual_class, start_line, class_chunk_code)
        return [
            Chunk(
                chunk_id=cid,
                file_id=file_id,
                repo=repo,
                rel_path=rel_path,
                symbol_type="class",
                symbol_name=qual_class,
                signature=sig,
                docstring=doc or "",
                code=class_chunk_code,
                line_start=start_line,
                line_end=end_line,
                tags=derive_tags(qual_class, rel_path, doc or ""),
            )
        ]

    # Otherwise: emit class header chunk + per-method chunks
    chunks: List[Chunk] = []
    header_code = "\n".join(class_lines[: (len(decs) + 1 + (1 if doc else 0))]).rstrip() + "\n"
    if not header_code.strip():
        header_code = sig + "\n"

    header_cid = stable_chunk_id(file_id, qual_class + ".__header__", start_line, header_code)
    chunks.append(
        Chunk(
            chunk_id=header_cid,
            file_id=file_id,
            repo=repo,
            rel_path=rel_path,
            symbol_type="class",
            symbol_name=qual_class,
            signature=sig,
            docstring=doc or "",
            code=header_code,
            line_start=start_line,
            line_end=end_line,
            tags=derive_tags(qual_class, rel_path, doc or ""),
        )
    )

    for m in methods:
        assert isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
        m_name = m.name
        qual = f"{qual_class}.{m_name}"
        # method code
        m_src = get_source_segment_fallback(source, m).rstrip() + "\n"
        if not m_src.strip():
            # fallback minimal
            decs_m = render_decorators(m)
            sig_m = format_function_signature(m) + ":"
            m_src_lines = []
            m_src_lines.extend(decs_m)
            m_src_lines.append(sig_m)
            dsm = get_docstring(m)
            if dsm:
                m_src_lines.append(f'    """{dsm}"""')
            m_src_lines.append("    ...")
            m_src = "\n".join(m_src_lines) + "\n"

        m_start = int(getattr(m, "lineno", start_line) or start_line)
        m_end = int(getattr(m, "end_lineno", m_start) or m_start)
        sig_m = format_function_signature(m)
        doc_m = get_docstring(m)

        # Split if too large
        if len(m_src) > max_chars:
            sig_lines = render_decorators(m)
            sig_lines.append(sig_m + ":")
            body = "\n".join(m_src.splitlines()[1:]) + "\n" if "\n" in m_src else ""
            parts = split_code_body(sig_lines, doc_m, body, max_chars)
            for i, part in enumerate(parts):
                cid = stable_chunk_id(file_id, f"{qual}#{i}", m_start, part)
                chunks.append(
                    Chunk(
                        chunk_id=cid,
                        file_id=file_id,
                        repo=repo,
                        rel_path=rel_path,
                        symbol_type="method",
                        symbol_name=qual,
                        signature=sig_m,
                        docstring=doc_m or "",
                        code=part,
                        line_start=m_start,
                        line_end=m_end,
                        tags=derive_tags(qual, rel_path, doc_m or ""),
                    )
                )
        else:
            cid = stable_chunk_id(file_id, qual, m_start, m_src)
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    file_id=file_id,
                    repo=repo,
                    rel_path=rel_path,
                    symbol_type="method",
                    symbol_name=qual,
                    signature=sig_m,
                    docstring=doc_m or "",
                    code=m_src,
                    line_start=m_start,
                    line_end=m_end,
                    tags=derive_tags(qual, rel_path, doc_m or ""),
                )
            )

    return chunks


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract AST-based symbol-level code chunks from LangChain/LangGraph python.")
    ap.add_argument("--files_index", required=True, help="files.jsonl from 01_scan_corpus.py")
    ap.add_argument("--corpus_dir", required=True, help="Corpus root (for reading files).")
    ap.add_argument("--out", required=True, help="Output JSONL path (code_chunks.jsonl).")

    ap.add_argument("--max_chars", type=int, default=7000)
    ap.add_argument("--include_examples", default="false", help="true|false (default false)")
    ap.add_argument("--include_tests", default="false", help="true|false (default false)")
    ap.add_argument("--split_large_classes", default="true", help="true|false (default true)")
    ap.add_argument("--skip_private", default="true", help="true|false (default true)")

    args = ap.parse_args()

    files_index = Path(args.files_index).resolve()
    corpus_dir = Path(args.corpus_dir).resolve()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    include_examples = is_truthy(args.include_examples)
    include_tests = is_truthy(args.include_tests)
    split_large_classes = is_truthy(args.split_large_classes)
    skip_private = is_truthy(args.skip_private)

    summary_path = out_path.parent / "code_chunks_summary.json"
    skipped_path = out_path.parent / "code_chunking_skipped.jsonl"
    warnings_path = out_path.parent / "code_chunking_warnings.jsonl"

    # Stats
    counts = Counter()
    chunks_by_repo = Counter()
    total_chunks = 0
    total_chars = 0
    largest: List[Tuple[int, str, str]] = []  # (chars, chunk_id, rel_path)
    seen_ids = set()

    def write_jsonl(fp: io.TextIOBase, obj: Dict[str, Any]) -> None:
        fp.write(json.dumps(obj, ensure_ascii=False) + "\n")

    with out_path.open("w", encoding="utf-8") as f_out, skipped_path.open("w", encoding="utf-8") as f_skip, warnings_path.open("w", encoding="utf-8") as f_warn:
        with files_index.open("r", encoding="utf-8", errors="replace") as f_idx:
            for line in f_idx:
                rec = safe_json_loads(line)
                if not rec:
                    continue

                skip, reason = should_skip_file(rec, include_examples, include_tests)
                if skip:
                    counts[f"skip_{reason}"] += 1
                    continue

                file_id = rec.get("file_id")
                repo = rec.get("repo")
                rel_path = rec.get("rel_path")
                abs_path = rec.get("abs_path")

                if not (isinstance(file_id, str) and isinstance(repo, str) and isinstance(rel_path, str)):
                    counts["skip_bad_record"] += 1
                    continue

                path = Path(abs_path) if isinstance(abs_path, str) and abs_path else (corpus_dir / rel_path)

                # Read
                try:
                    raw = path.read_bytes()
                except Exception as e:
                    counts["skipped_read_error"] += 1
                    write_jsonl(f_skip, {"file_id": file_id, "rel_path": rel_path, "reason": "read_error", "error": str(e)})
                    continue

                text, enc = decode_bytes(raw)
                if text is None:
                    counts["skipped_decode_error"] += 1
                    write_jsonl(f_skip, {"file_id": file_id, "rel_path": rel_path, "reason": "decode_error"})
                    continue

                source = text

                # Parse AST
                try:
                    tree = ast.parse(source)
                except SyntaxError as e:
                    counts["skipped_syntax_error"] += 1
                    write_jsonl(
                        f_skip,
                        {
                            "file_id": file_id,
                            "rel_path": rel_path,
                            "reason": "syntax_error",
                            "error": str(e),
                            "line": getattr(e, "lineno", None),
                        },
                    )
                    continue
                except Exception as e:
                    counts["skipped_parse_error"] += 1
                    write_jsonl(f_skip, {"file_id": file_id, "rel_path": rel_path, "reason": "parse_error", "error": str(e)})
                    continue

                file_chunks: List[Chunk] = []

                # Module chunk (optional but useful)
                mod_chunk = extract_module_chunk(tree, source, repo, rel_path, file_id, args.max_chars)
                if mod_chunk is not None:
                    file_chunks.append(mod_chunk)

                # Top-level symbols: classes and functions only (methods handled inside class)
                for node in tree.body:
                    if isinstance(node, ast.ClassDef):
                        if skip_private and is_private_symbol(node.name):
                            continue
                        file_chunks.extend(
                            extract_class_chunks(
                                node,
                                source,
                                repo,
                                rel_path,
                                file_id,
                                args.max_chars,
                                split_large_classes=split_large_classes,
                                skip_private=skip_private,
                            )
                        )
                    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if skip_private and is_private_symbol(node.name):
                            continue
                        qual = node.name
                        file_chunks.extend(
                            extract_function_chunk(
                                node, source, repo, rel_path, file_id, qualname=qual, max_chars=args.max_chars
                            )
                        )

                # Emit
                for ch in file_chunks:
                    if not ch.code or not ch.code.strip():
                        counts["skip_empty_code"] += 1
                        write_jsonl(
                            f_warn,
                            {"file_id": ch.file_id, "rel_path": ch.rel_path, "symbol_name": ch.symbol_name, "reason": "empty_code"},
                        )
                        continue

                    # dedupe
                    if ch.chunk_id in seen_ids:
                        counts["skip_duplicate_chunk_id"] += 1
                        continue
                    seen_ids.add(ch.chunk_id)

                    out_rec = {
                        "chunk_id": ch.chunk_id,
                        "file_id": ch.file_id,
                        "repo": ch.repo,
                        "rel_path": ch.rel_path,
                        "symbol_type": ch.symbol_type,
                        "symbol_name": ch.symbol_name,
                        "signature": ch.signature,
                        "docstring": ch.docstring,
                        "code": ch.code,
                        "line_start": ch.line_start,
                        "line_end": ch.line_end,
                        "content_type": "code_chunk",
                        "authority_level": "ground_truth",
                        "tags": ch.tags,
                    }
                    write_jsonl(f_out, out_rec)

                    total_chunks += 1
                    total_chars += len(ch.code)
                    chunks_by_repo[ch.repo] += 1
                    largest.append((len(ch.code), ch.chunk_id, ch.rel_path))
                    if len(largest) > 500:
                        largest.sort(reverse=True)
                        largest = largest[:150]

                counts["files_processed"] += 1

    largest.sort(reverse=True)
    top20 = [{"chunk_id": cid, "rel_path": rp, "chars": ln} for (ln, cid, rp) in largest[:20]]
    avg_len = (total_chars / total_chunks) if total_chunks else 0.0

    summary = {
        "generated_at_epoch": int(time.time()),
        "out": str(out_path),
        "inputs": {
            "files_index": str(files_index),
            "corpus_dir": str(corpus_dir),
        },
        "params": {
            "max_chars": args.max_chars,
            "include_examples": include_examples,
            "include_tests": include_tests,
            "split_large_classes": split_large_classes,
            "skip_private": skip_private,
        },
        "totals": {
            "chunks": total_chunks,
            "avg_chunk_len_chars": avg_len,
            "total_code_chars": total_chars,
            "unique_chunk_ids": len(seen_ids),
        },
        "chunks_by_repo": dict(chunks_by_repo),
        "top_20_largest_chunks": top20,
        "counters": dict(counts),
        "validation": {
            "no_empty_code": True,
            "no_duplicate_chunk_ids": True,
        },
        "notes": {
            "signature_rendering": "Uses ast.unparse where available; complex defaults collapsed to <DEFAULT>",
            "module_import_path": "Best-effort conversion from rel_path",
        },
    }

    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote: {out_path}")
    print(f"Wrote: {summary_path}")
    print(f"Wrote: {skipped_path}")
    print(f"Wrote: {warnings_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
