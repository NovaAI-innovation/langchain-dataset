#!/usr/bin/env python3
"""
02_extract_and_chunk_docs.py — Markdown/MDX chunking into “doc_chunks”

Goal
- Convert .md and .mdx documents into chunk records optimized for retrieval:
  - chunk boundaries respect headings
  - chunks are size-limited
  - each chunk traceable back to source file + location
  - code blocks preserved (inline/separate/drop)
  - optional MDX stripping (best-effort)

CLI
python 02_extract_and_chunk_docs.py \
  --corpus_dir ./corpus_out \
  --files_index ./build/scan/files.jsonl \
  --out ./build/chunks/docs_chunks.jsonl \
  --max_chars 3500 \
  --overlap_chars 250 \
  --min_chars 250 \
  --keep_code_blocks inline \
  --strip_mdx true
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import io
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Optional YAML frontmatter parsing
try:
    import yaml  # type: ignore
except Exception:
    yaml = None  # type: ignore


RE_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
RE_MDX_IMPORT = re.compile(r"^\s*import\s+.+?\s+from\s+['\"].+?['\"]\s*;?\s*$")
RE_MDX_EXPORT = re.compile(r"^\s*export\s+(const|function|class)\s+.+$")
RE_MDX_EXPORT2 = re.compile(r"^\s*export\s*{\s*.*\s*}\s*;?\s*$")

# "Single-line component tags" heuristic: <Tabs> or </Tabs> or <CodeBlock ... />
RE_MDX_TAGLINE = re.compile(r"^\s*<[^>]+>\s*$")

# Code fence detection: ``` or ~~~ (3+)
RE_FENCE_START = re.compile(r"^([`~]{3,})(\s*[\w.+-]+)?\s*$")
RE_FENCE_END = re.compile(r"^([`~]{3,})\s*$")

# Sentences (fallback)
RE_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

GENERIC_STOPWORDS = {
    "the", "and", "or", "to", "of", "in", "for", "with", "a", "an", "on", "at",
    "by", "from", "as", "is", "are", "be", "this", "that", "these", "those",
}

TAG_MAP = [
    (re.compile(r"\btool(s)?\b", re.I), "tools"),
    (re.compile(r"\bmemory\b", re.I), "memory"),
    (re.compile(r"\bstategraph\b", re.I), "langgraph"),
    (re.compile(r"\bagents?\b", re.I), "agents"),
    (re.compile(r"\blcel\b", re.I), "lcel"),
]


def sha256_hex(data: bytes) -> str:
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()


def stable_chunk_id(file_id: str, heading_path: List[str], char_start: int, chunk_text: str) -> str:
    heading_path_str = " / ".join(heading_path)
    chunk_hash = sha256_hex(chunk_text.encode("utf-8", errors="ignore"))
    base = f"{file_id}|{heading_path_str}|{char_start}|{chunk_hash}".encode("utf-8")
    return "dc_" + sha256_hex(base)[:24]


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
    """Try utf-8, utf-8-sig, latin-1. Returns (text, encoding_used)."""
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw.decode(enc), enc
        except Exception:
            continue
    return None, None


def extract_frontmatter(full_text: str) -> Tuple[Dict[str, Any], str, int, int]:
    """
    YAML frontmatter:
      begins with --- on first line
      ends with --- on a later line

    Returns:
      (frontmatter_dict_or_raw, body_text, fm_char_start, fm_char_end)
    fm_char_start/end are offsets in full_text for the entire frontmatter block (including delimiters).
    If not present, returns ({}, full_text, 0, 0).
    """
    lines = full_text.splitlines(True)  # keep ends
    if not lines:
        return {}, full_text, 0, 0
    if lines[0].strip() != "---":
        return {}, full_text, 0, 0

    # find closing ---
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return {}, full_text, 0, 0

    fm_block = "".join(lines[0 : end_idx + 1])
    body = "".join(lines[end_idx + 1 :])

    # parse yaml if available; else store raw
    fm_content = "".join(lines[1:end_idx])
    fm: Dict[str, Any] = {}
    if yaml is not None:
        try:
            parsed = yaml.safe_load(fm_content)
            if isinstance(parsed, dict):
                fm = parsed
            else:
                fm = {"_raw": fm_content.strip()}
        except Exception:
            fm = {"_raw": fm_content.strip()}
    else:
        fm = {"_raw": fm_content.strip()}

    fm_start = 0
    fm_end = len(fm_block)
    return fm, body, fm_start, fm_end


def strip_mdx_lines(text: str) -> Tuple[str, int]:
    """
    Best-effort MDX stripping:
    - remove import/export lines
    - remove single-line JSX tags/components (lines that look like <Tabs ...> or </Tabs> or <X />)
    - keep markdown headings/lists/paragraphs/code fences intact
    Returns (stripped_text, removed_line_count)
    """
    out_lines: List[str] = []
    removed = 0

    in_code = False
    fence = None

    for line in text.splitlines(True):
        # keep code fences untouched
        m_start = RE_FENCE_START.match(line.rstrip("\n\r"))
        if m_start and not in_code:
            in_code = True
            fence = m_start.group(1)[0]  # ` or ~
            out_lines.append(line)
            continue
        if in_code:
            m_end = RE_FENCE_END.match(line.rstrip("\n\r"))
            if m_end and (m_end.group(1)[0] == fence):
                in_code = False
                fence = None
            out_lines.append(line)
            continue

        # remove mdx imports/exports
        if RE_MDX_IMPORT.match(line) or RE_MDX_EXPORT.match(line) or RE_MDX_EXPORT2.match(line):
            removed += 1
            continue

        # remove tag-only lines (best-effort component wrappers)
        if RE_MDX_TAGLINE.match(line) and not line.lstrip().startswith(("#", "-", "*", "1.")):
            removed += 1
            continue

        out_lines.append(line)

    return "".join(out_lines), removed


@dataclasses.dataclass
class CodeBlock:
    fence: str            # ``` or ~~~ (actual fence sequence not strictly needed, but kept)
    language: str         # e.g. python
    code_text: str        # raw inside fences
    char_start: int       # in ORIGINAL full_text coordinates
    char_end: int         # in ORIGINAL full_text coordinates
    line_start: int       # 1-based
    line_end: int         # 1-based


def build_newline_index(full_text: str) -> List[int]:
    """Return list of indices where each line starts (0-based char offsets)."""
    starts = [0]
    for i, ch in enumerate(full_text):
        if ch == "\n":
            starts.append(i + 1)
    return starts


def char_to_line(newline_starts: List[int], char_pos: int) -> int:
    """
    Map char offset to 1-based line number using newline starts.
    """
    # binary search
    lo, hi = 0, len(newline_starts) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if newline_starts[mid] <= char_pos:
            lo = mid + 1
        else:
            hi = mid - 1
    return hi + 1  # 1-based


def find_code_blocks_in_body(full_text: str, body_start: int, body_text: str) -> List[CodeBlock]:
    """
    Detect fenced blocks in the BODY text (after frontmatter removal),
    and return offsets mapped into ORIGINAL full_text via body_start.
    """
    blocks: List[CodeBlock] = []
    lines = body_text.splitlines(True)

    in_code = False
    fence_seq = ""
    fence_char = ""
    lang = ""
    buf: List[str] = []
    block_start_body_char = 0
    cur_body_char = 0

    # build newline index for full_text
    nl = build_newline_index(full_text)

    for line in lines:
        line_no_newline = line.rstrip("\n\r")
        if not in_code:
            m = RE_FENCE_START.match(line_no_newline)
            if m:
                in_code = True
                fence_seq = m.group(1)
                fence_char = fence_seq[0]
                lang = (m.group(2) or "").strip()
                buf = []
                block_start_body_char = cur_body_char
                cur_body_char += len(line)
                continue
            cur_body_char += len(line)
        else:
            m_end = RE_FENCE_END.match(line_no_newline)
            if m_end and m_end.group(1)[0] == fence_char and len(m_end.group(1)) >= 3:
                # close
                block_end_body_char = cur_body_char + len(line)
                code_text = "".join(buf)
                # original coordinates:
                char_start = body_start + block_start_body_char
                char_end = body_start + block_end_body_char
                line_start = char_to_line(nl, char_start)
                line_end = char_to_line(nl, max(char_start, char_end - 1))
                blocks.append(
                    CodeBlock(
                        fence=fence_seq,
                        language=lang,
                        code_text=code_text,
                        char_start=char_start,
                        char_end=char_end,
                        line_start=line_start,
                        line_end=line_end,
                    )
                )
                in_code = False
                fence_seq = ""
                fence_char = ""
                lang = ""
                buf = []
                cur_body_char += len(line)
            else:
                buf.append(line)
                cur_body_char += len(line)

    return blocks


def segment_by_headings(body_text: str) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """
    Build heading-aware sections from body_text.
    Each section includes:
      - heading_path: list of headings to this point
      - level: int of current section's heading level
      - start: char offset in body_text
      - end: char offset in body_text
    Also returns top-level title if found.
    """
    lines = body_text.splitlines(True)
    sections: List[Dict[str, Any]] = []
    heading_stack: List[Tuple[int, str]] = []  # (level, text)
    title: Optional[str] = None

    cur_section_start = 0
    cur_section_heading_path: List[str] = []
    cur_section_level: int = 0
    cur_char = 0
    seen_any_heading = False

    def current_path() -> List[str]:
        return [t for (_, t) in heading_stack]

    for line in lines:
        m = RE_HEADING.match(line.rstrip("\n\r"))
        if m:
            seen_any_heading = True
            hashes, text = m.group(1), m.group(2).strip()
            level = len(hashes)
            if level == 1 and title is None:
                title = text

            # close previous section if it has content
            if cur_char > cur_section_start:
                sections.append(
                    {
                        "heading_path": cur_section_heading_path[:],
                        "level": cur_section_level,
                        "start": cur_section_start,
                        "end": cur_char,
                    }
                )

            # update stack
            # truncate to level-1
            heading_stack = [(lvl, t) for (lvl, t) in heading_stack if lvl < level]
            heading_stack.append((level, text))

            cur_section_start = cur_char
            cur_section_heading_path = current_path()
            cur_section_level = level

        cur_char += len(line)

    # final section
    if cur_char > cur_section_start:
        sections.append(
            {
                "heading_path": cur_section_heading_path[:] if seen_any_heading else [],
                "level": cur_section_level if seen_any_heading else 0,
                "start": cur_section_start,
                "end": cur_char,
            }
        )

    return sections, title


def split_into_blocks_preserving_code(text: str) -> List[str]:
    """
    Split into blocks primarily by blank lines, but keep fenced code blocks as atomic.
    Returns list of blocks (strings) in order.
    """
    lines = text.splitlines(True)
    blocks: List[str] = []

    in_code = False
    fence_char = ""
    buf: List[str] = []

    def flush():
        nonlocal buf
        if buf:
            blocks.append("".join(buf))
            buf = []

    i = 0
    while i < len(lines):
        line = lines[i]
        line_stripped = line.rstrip("\n\r")

        m_start = RE_FENCE_START.match(line_stripped)
        if m_start and not in_code:
            # flush any pending paragraph buffer
            flush()
            in_code = True
            fence_char = m_start.group(1)[0]
            buf.append(line)
            i += 1
            continue

        if in_code:
            buf.append(line)
            m_end = RE_FENCE_END.match(line_stripped)
            if m_end and m_end.group(1)[0] == fence_char and len(m_end.group(1)) >= 3:
                # end of code block
                flush()
                in_code = False
                fence_char = ""
            i += 1
            continue

        # paragraph splitting by blank line
        if line_stripped.strip() == "":
            buf.append(line)
            flush()
            i += 1
            continue

        buf.append(line)
        i += 1

    flush()
    # Remove blocks that are purely whitespace
    return [b for b in blocks if b.strip()]


def hard_split_with_overlap(text: str, max_chars: int, overlap_chars: int) -> List[str]:
    if max_chars <= 0:
        return [text]
    out: List[str] = []
    n = len(text)
    start = 0
    while start < n:
        end = min(n, start + max_chars)
        chunk = text[start:end]
        out.append(chunk)
        if end >= n:
            break
        # overlap
        start = max(0, end - overlap_chars)
        if start == end:
            start = end
    return out


def chunk_section_text(section_text: str, max_chars: int, overlap_chars: int) -> List[str]:
    """
    Split a section into <= max_chars chunks.
    Prefer block boundaries (paragraphs / code blocks).
    If still too large, fallback to sentence split, then hard split.
    """
    if len(section_text) <= max_chars:
        return [section_text]

    blocks = split_into_blocks_preserving_code(section_text)

    # Greedy pack blocks into chunks
    chunks: List[str] = []
    cur = ""
    for b in blocks:
        if not cur:
            cur = b
            continue
        if len(cur) + len(b) <= max_chars:
            cur += b
        else:
            chunks.append(cur)
            # start new chunk, with overlap from previous
            if overlap_chars > 0:
                ov = cur[-overlap_chars:]
                cur = ov + b
            else:
                cur = b
    if cur:
        chunks.append(cur)

    # If any chunk is still too big (e.g., giant code block), split further
    final: List[str] = []
    for ch in chunks:
        if len(ch) <= max_chars:
            final.append(ch)
            continue

        # sentence split (best-effort) if it's mostly prose
        parts = RE_SENT_SPLIT.split(ch)
        if len(parts) > 1:
            tmp = ""
            for p in parts:
                if not tmp:
                    tmp = p
                elif len(tmp) + 1 + len(p) <= max_chars:
                    tmp += " " + p
                else:
                    final.append(tmp)
                    if overlap_chars > 0:
                        ov = tmp[-overlap_chars:]
                        tmp = ov + p
                    else:
                        tmp = p
            if tmp:
                final.append(tmp)
        else:
            final.extend(hard_split_with_overlap(ch, max_chars, overlap_chars))

    return final


def remove_code_blocks(text: str) -> str:
    """Remove fenced code blocks entirely (best-effort)."""
    lines = text.splitlines(True)
    out: List[str] = []
    in_code = False
    fence_char = ""
    for line in lines:
        s = line.rstrip("\n\r")
        m_start = RE_FENCE_START.match(s)
        if m_start and not in_code:
            in_code = True
            fence_char = m_start.group(1)[0]
            continue
        if in_code:
            m_end = RE_FENCE_END.match(s)
            if m_end and m_end.group(1)[0] == fence_char:
                in_code = False
                fence_char = ""
            continue
        out.append(line)
    return "".join(out)


def extract_code_blocks_from_chunk(chunk_text: str) -> List[Tuple[str, str]]:
    """
    Return list of (language, code_text) for fenced blocks found in chunk_text.
    Note: this is per-chunk, used only for keep_code_blocks=separate emission.
    """
    lines = chunk_text.splitlines(True)
    blocks: List[Tuple[str, str]] = []
    in_code = False
    fence_char = ""
    lang = ""
    buf: List[str] = []
    for line in lines:
        s = line.rstrip("\n\r")
        if not in_code:
            m = RE_FENCE_START.match(s)
            if m:
                in_code = True
                fence_char = m.group(1)[0]
                lang = (m.group(2) or "").strip()
                buf = []
            # else ignore
        else:
            m_end = RE_FENCE_END.match(s)
            if m_end and m_end.group(1)[0] == fence_char:
                blocks.append((lang, "".join(buf)))
                in_code = False
                fence_char = ""
                lang = ""
                buf = []
            else:
                buf.append(line)
    return blocks


def remove_code_blocks_and_leave_placeholder(chunk_text: str) -> Tuple[str, List[Tuple[int, int]]]:
    """
    Remove code blocks but keep placeholders to retain readability.
    Returns (new_text, placeholder_spans in new_text).
    """
    lines = chunk_text.splitlines(True)
    out: List[str] = []
    in_code = False
    fence_char = ""
    block_idx = 0
    spans: List[Tuple[int, int]] = []
    for line in lines:
        s = line.rstrip("\n\r")
        if not in_code:
            m = RE_FENCE_START.match(s)
            if m:
                in_code = True
                fence_char = m.group(1)[0]
                placeholder = f"\n[CODE_BLOCK_{block_idx}]\n"
                start = sum(len(x) for x in out)
                out.append(placeholder)
                end = start + len(placeholder)
                spans.append((start, end))
                block_idx += 1
                continue
            out.append(line)
        else:
            m_end = RE_FENCE_END.match(s)
            if m_end and m_end.group(1)[0] == fence_char:
                in_code = False
                fence_char = ""
            continue
    return "".join(out), spans


def normalize_token(s: str) -> str:
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return s


def derive_tags(repo: str, rel_path: str, heading_path: List[str]) -> List[str]:
    tags = set()

    # path segments
    parts = [p for p in re.split(r"[\\/]+", rel_path) if p]
    for p in parts:
        p2 = normalize_token(p)
        for tok in p2.split():
            if tok and tok not in GENERIC_STOPWORDS and len(tok) >= 3:
                tags.add(tok)

    # headings keywords
    for h in heading_path:
        h2 = normalize_token(h)
        for tok in h2.split():
            if tok and tok not in GENERIC_STOPWORDS and len(tok) >= 3:
                tags.add(tok)

    # curated mapping
    hp_join = " ".join(heading_path)
    for rx, tag in TAG_MAP:
        if rx.search(hp_join):
            tags.add(tag)

    # repo hint
    if repo in ("langgraph", "langchain", "docs"):
        tags.add(repo)

    return sorted(tags)


def authority_level(repo: str, rel_path: str) -> str:
    p = rel_path.lower()
    if "/reference/" in p or "/api/" in p or p.endswith("/reference.md") or "/references/" in p:
        return "reference"
    # default conceptual
    return "conceptual"


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract and chunk markdown/MDX docs into retrieval chunks.")
    ap.add_argument("--corpus_dir", required=True, help="Corpus root (used to read via rel_path if needed).")
    ap.add_argument("--files_index", required=True, help="files.jsonl produced by 01_scan_corpus.py")
    ap.add_argument("--out", required=True, help="Output JSONL path (docs_chunks.jsonl).")

    ap.add_argument("--max_chars", type=int, default=3500)
    ap.add_argument("--overlap_chars", type=int, default=250)
    ap.add_argument("--min_chars", type=int, default=250)

    ap.add_argument("--keep_code_blocks", choices=("inline", "separate", "drop"), default="inline")
    ap.add_argument("--strip_mdx", type=str, default="true", help="true|false")

    ap.add_argument("--include_paths_regex", default=None)
    ap.add_argument("--exclude_paths_regex", default=None)

    args = ap.parse_args()

    corpus_dir = Path(args.corpus_dir).resolve()
    files_index_path = Path(args.files_index).resolve()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    strip_mdx_flag = str(args.strip_mdx).strip().lower() in ("1", "true", "yes", "y")

    include_rx = re.compile(args.include_paths_regex) if args.include_paths_regex else None
    exclude_rx = re.compile(args.exclude_paths_regex) if args.exclude_paths_regex else None

    # Side outputs
    summary_path = out_path.parent / "docs_chunks_summary.json"
    warnings_path = out_path.parent / "docs_chunking_warnings.jsonl"

    # Stats
    chunk_count = 0
    total_chars = 0
    chunks_by_repo = Counter()
    largest_chunks: List[Tuple[int, str, str]] = []  # (len, chunk_id, rel_path)
    skipped = Counter()
    warnings = Counter()

    def write_jsonl(fp: io.TextIOBase, obj: Dict[str, Any]) -> None:
        fp.write(json.dumps(obj, ensure_ascii=False) + "\n")

    # Stream output
    with out_path.open("w", encoding="utf-8") as f_out, warnings_path.open("w", encoding="utf-8") as f_warn:
        with files_index_path.open("r", encoding="utf-8", errors="replace") as f_idx:
            for line in f_idx:
                rec = safe_json_loads(line)
                if not rec:
                    continue

                # Selection logic
                if rec.get("language") != "markdown":
                    continue
                repo = rec.get("repo")
                if repo not in ("docs", "langchain", "langgraph"):
                    continue

                rel_path = rec.get("rel_path") or ""
                abs_path = rec.get("abs_path")
                file_id = rec.get("file_id")
                if not isinstance(rel_path, str) or not rel_path:
                    continue
                if not isinstance(file_id, str) or not file_id:
                    continue

                if include_rx and not include_rx.search(rel_path):
                    continue
                if exclude_rx and exclude_rx.search(rel_path):
                    continue

                # Read bytes
                path = Path(abs_path) if isinstance(abs_path, str) and abs_path else (corpus_dir / rel_path)
                try:
                    raw = path.read_bytes()
                except Exception as e:
                    skipped["read_error"] += 1
                    write_jsonl(f_warn, {"rel_path": rel_path, "reason": "read_error", "error": str(e)})
                    continue

                text, enc = decode_bytes(raw)
                if text is None:
                    skipped["decode_error"] += 1
                    write_jsonl(f_warn, {"rel_path": rel_path, "reason": "decode_error"})
                    continue

                full_text = text
                nl_index = build_newline_index(full_text)

                # Frontmatter
                fm, body_text, fm_start, fm_end = extract_frontmatter(full_text)
                body_start = fm_end  # body starts at fm_end in original full_text

                # MDX stripping
                removed_mdx_lines = 0
                if strip_mdx_flag and rel_path.lower().endswith(".mdx"):
                    body_text, removed_mdx_lines = strip_mdx_lines(body_text)
                    if removed_mdx_lines > 0:
                        write_jsonl(
                            f_warn,
                            {"rel_path": rel_path, "reason": "mdx_stripped_lines", "count": removed_mdx_lines},
                        )
                        warnings["mdx_stripped_lines"] += 1

                # Segment by headings
                sections, title_from_h1 = segment_by_headings(body_text)
                title = None
                if isinstance(fm, dict):
                    t = fm.get("title")
                    if isinstance(t, str) and t.strip():
                        title = t.strip()
                if title is None:
                    title = title_from_h1

                if not sections or (len(sections) == 1 and not sections[0].get("heading_path")):
                    write_jsonl(f_warn, {"rel_path": rel_path, "reason": "no_headings_detected"})
                    warnings["no_headings_detected"] += 1

                # Chunk each section
                doc_chunk_index = 0
                for sec_i, sec in enumerate(sections):
                    sec_start_body = int(sec["start"])
                    sec_end_body = int(sec["end"])
                    heading_path = sec.get("heading_path") or []
                    if not isinstance(heading_path, list):
                        heading_path = []

                    sec_text = body_text[sec_start_body:sec_end_body]

                    if len(sec_text) > args.max_chars * 6:
                        write_jsonl(
                            f_warn,
                            {"rel_path": rel_path, "reason": "huge_section", "section_index": sec_i, "chars": len(sec_text)},
                        )
                        warnings["huge_section"] += 1

                    chunks = chunk_section_text(sec_text, args.max_chars, args.overlap_chars)

                    # Post-process min_chars merges within section
                    # Keep small if it contains a heading line or a fence start.
                    merged: List[str] = []
                    for ch in chunks:
                        ch_stripped = ch.strip()
                        keep_small = False
                        if RE_HEADING.search(ch_stripped.splitlines()[0]) if ch_stripped else False:
                            keep_small = True
                        if "```" in ch or "~~~" in ch:
                            keep_small = True

                        if len(ch_stripped) < args.min_chars and not keep_small and merged:
                            merged[-1] = merged[-1].rstrip() + "\n\n" + ch.lstrip()
                        else:
                            merged.append(ch)
                    chunks = merged

                    # Emit chunks
                    # Track sec-local char position to compute chunk offsets in original text
                    # We find each chunk's first occurrence in sec_text sequentially (stable traversal).
                    cursor = 0
                    for local_idx, chunk_text in enumerate(chunks):
                        if not chunk_text.strip():
                            continue

                        # Locate chunk within sec_text starting at cursor (best-effort; if not found, approximate)
                        found_at = sec_text.find(chunk_text, cursor)
                        if found_at == -1:
                            # fallback: use cursor
                            found_at = cursor
                            write_jsonl(
                                f_warn,
                                {"rel_path": rel_path, "reason": "chunk_locator_fallback", "section_index": sec_i, "chunk_index": local_idx},
                            )
                            warnings["chunk_locator_fallback"] += 1

                        chunk_body_start = sec_start_body + found_at
                        chunk_body_end = chunk_body_start + len(chunk_text)

                        # Map to original full_text coords (frontmatter removed)
                        char_start = body_start + chunk_body_start
                        char_end = body_start + chunk_body_end
                        line_start = char_to_line(nl_index, char_start)
                        line_end = char_to_line(nl_index, max(char_start, char_end - 1))

                        # Code handling
                        emitted_code_blocks: List[Dict[str, Any]] = []
                        parent_text = chunk_text

                        if args.keep_code_blocks == "drop":
                            parent_text = remove_code_blocks(parent_text)
                        elif args.keep_code_blocks == "separate":
                            code_blocks = extract_code_blocks_from_chunk(parent_text)
                            # replace code blocks with placeholders in parent text for readability
                            parent_text, _ = remove_code_blocks_and_leave_placeholder(parent_text)

                        # Final cleanup: normalize excessive whitespace a bit (but keep structure)
                        parent_text_out = parent_text.strip("\n")

                        if not parent_text_out.strip():
                            cursor = max(cursor, found_at + len(chunk_text))
                            continue

                        # tags + authority
                        tags = derive_tags(repo, rel_path, heading_path)
                        auth = authority_level(repo, rel_path)

                        chunk_id = stable_chunk_id(file_id, heading_path, char_start, parent_text_out)

                        out_rec: Dict[str, Any] = {
                            "chunk_id": chunk_id,
                            "file_id": file_id,
                            "repo": repo,
                            "rel_path": rel_path,
                            "title": title,
                            "heading_path": heading_path,
                            "chunk_index": doc_chunk_index,
                            "text": parent_text_out,
                            "char_start": char_start,
                            "char_end": char_end,
                            "line_start": line_start,
                            "line_end": line_end,
                            "frontmatter": fm if isinstance(fm, dict) else {"_raw": str(fm)},
                            "tags": tags,
                            "content_type": "doc_chunk",
                            "authority_level": auth,
                            "source": {
                                "repo": repo,
                                "path": rel_path,
                                "locator": f"lines:{line_start}-{line_end}",
                            },
                        }

                        write_jsonl(f_out, out_rec)

                        # Emit separate code-block chunks if requested
                        if args.keep_code_blocks == "separate":
                            code_blocks = extract_code_blocks_from_chunk(chunk_text)
                            for cb_i, (lang, code) in enumerate(code_blocks):
                                code_text = code.rstrip("\n")
                                if not code_text.strip():
                                    continue
                                code_chunk_text = code_text
                                code_chunk_hash = sha256_hex(code_chunk_text.encode("utf-8", errors="ignore"))
                                code_id_base = f"{chunk_id}|code|{cb_i}|{code_chunk_hash}".encode("utf-8")
                                code_chunk_id = "dcb_" + sha256_hex(code_id_base)[:24]

                                code_rec = {
                                    "chunk_id": code_chunk_id,
                                    "file_id": file_id,
                                    "repo": repo,
                                    "rel_path": rel_path,
                                    "title": title,
                                    "heading_path": heading_path,
                                    "chunk_index": cb_i,
                                    "text": code_chunk_text,
                                    "language": lang or None,
                                    "content_type": "doc_code_block",
                                    "parent_chunk_id": chunk_id,
                                    "authority_level": auth,
                                    "source": {
                                        "repo": repo,
                                        "path": rel_path,
                                        "locator": f"lines:{line_start}-{line_end}",
                                    },
                                }
                                write_jsonl(f_out, code_rec)

                        # stats
                        chunk_len = len(parent_text_out)
                        chunk_count += 1
                        total_chars += chunk_len
                        chunks_by_repo[repo] += 1
                        largest_chunks.append((chunk_len, chunk_id, rel_path))
                        if len(largest_chunks) > 400:
                            largest_chunks.sort(reverse=True)
                            largest_chunks = largest_chunks[:100]

                        doc_chunk_index += 1
                        cursor = max(cursor, found_at + len(chunk_text))

    # Summary
    largest_chunks.sort(reverse=True)
    top20 = [{"chunk_id": cid, "rel_path": rp, "chars": ln} for (ln, cid, rp) in largest_chunks[:20]]
    avg_len = (total_chars / chunk_count) if chunk_count else 0.0

    summary = {
        "generated_at_epoch": int(time.time()),
        "out": str(out_path),
        "inputs": {
            "files_index": str(files_index_path),
            "corpus_dir": str(corpus_dir),
        },
        "params": {
            "max_chars": args.max_chars,
            "overlap_chars": args.overlap_chars,
            "min_chars": args.min_chars,
            "keep_code_blocks": args.keep_code_blocks,
            "strip_mdx": strip_mdx_flag,
            "include_paths_regex": args.include_paths_regex,
            "exclude_paths_regex": args.exclude_paths_regex,
        },
        "totals": {
            "chunks": chunk_count,
            "avg_chunk_len_chars": avg_len,
            "total_chunk_chars": total_chars,
        },
        "chunks_by_repo": dict(chunks_by_repo),
        "top_20_largest_chunks": top20,
        "skipped": dict(skipped),
        "warnings": dict(warnings),
        "notes": {
            "line_numbers": "1-based lines in original file text (including frontmatter if present)",
            "char_offsets": "0-based char offsets in original file text (including frontmatter if present)",
        },
    }

    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote: {out_path}")
    print(f"Wrote: {summary_path}")
    print(f"Wrote: {warnings_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
