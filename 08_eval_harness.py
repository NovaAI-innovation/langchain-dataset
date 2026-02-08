#!/usr/bin/env python3
"""
08_eval_harness.py

Retrieval evaluation + regression harness for your RAG system (script 07).

What it tests:
- "DB referencing correctness": are the returned hits coming from the right framework/repo/kind/path?
- Must-include / must-not-include constraints (hard pass/fail)
- Purity metrics (framework/repo/authority)
- Diversity (unique paths, max-per-path)
- Regression drift vs previous run (optional)

It does NOT do reasoning or generation. It only calls your retrieval API and scores results.

Expected setup:
- Script 07 API running locally (default: http://127.0.0.1:8000)

Files:
- tasks.jsonl: one JSON per line describing evaluation queries and constraints
- retrieval_profiles.json: named profiles providing default filters and scoring knobs

Outputs:
- eval/reports/<timestamp>/
  - results.jsonl (one line per task)
  - summary.json
  - diff.json (if previous results exist)
  - failures.jsonl (only failed tasks with details)
  - run_config.json

Usage:
  python 08_eval_harness.py \
    --api_base http://127.0.0.1:8000 \
    --tasks ./eval/tasks.jsonl \
    --profiles ./eval/retrieval_profiles.json \
    --out_dir ./eval/reports

Example tasks.jsonl line:
{"task_id":"lg_supervisor_001","query":"How do I build a supervisor agent in LangGraph?","retrieval_profile":"langgraph_supervisor","k":8,
 "must_include":[{"framework":"langgraph","min_hits":2},{"kind":"code_chunk","framework":"langgraph","min_hits":1}],
 "must_not_include":[{"path_contains":"docs/src/langsmith"}]}

Example retrieval_profiles.json:
{
  "langgraph_supervisor": {
    "kinds": ["doc_chunk","code_chunk"],
    "frameworks": ["langgraph"],
    "repos": ["docs","langgraph"],
    "authority": null,
    "diversity": {"max_per_path": 2}
  }
}
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests


# -----------------------------
# IO helpers
# -----------------------------
def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {i} of {path}: {e}") from e
    return out


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def now_epoch() -> int:
    return int(time.time())


# -----------------------------
# API client
# -----------------------------
def api_search(api_base: str, payload: Dict[str, Any], timeout: int = 60) -> Dict[str, Any]:
    url = api_base.rstrip("/") + "/search"
    r = requests.post(url, json=payload, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"API error {r.status_code}: {r.text}")
    return r.json()


# -----------------------------
# Constraint matching
# -----------------------------
def hit_matches_constraint(hit: Dict[str, Any], c: Dict[str, Any]) -> bool:
    """
    Supported constraint keys:
      - kind, framework, repo, authority_level
      - path_contains (substring)
      - path_startswith (prefix)
      - title_contains (substring)
    """
    if "kind" in c and hit.get("kind") != c["kind"]:
        return False
    if "framework" in c and hit.get("framework") != c["framework"]:
        return False
    if "repo" in c and hit.get("repo") != c["repo"]:
        return False
    if "authority_level" in c and hit.get("authority_level") != c["authority_level"]:
        return False

    path = hit.get("path") or ""
    title = hit.get("title") or ""

    if "path_contains" in c and c["path_contains"] not in path:
        return False
    if "path_startswith" in c and not path.startswith(c["path_startswith"]):
        return False
    if "title_contains" in c and c["title_contains"] not in title:
        return False

    return True


def count_matches(hits: List[Dict[str, Any]], constraint: Dict[str, Any]) -> int:
    return sum(1 for h in hits if hit_matches_constraint(h, constraint))


def evaluate_constraints(
    hits: List[Dict[str, Any]],
    must_include: List[Dict[str, Any]],
    must_not_include: List[Dict[str, Any]],
) -> Tuple[bool, Dict[str, Any]]:
    """
    must_include items support:
      - any match keys (as in hit_matches_constraint)
      - min_hits (default 1)
    must_not_include items support same match keys; any match is a failure unless max_hits is 0.
    """
    details: Dict[str, Any] = {"must_include": [], "must_not_include": []}
    ok = True

    for c in must_include or []:
        min_hits = int(c.get("min_hits", 1))
        c2 = {k: v for k, v in c.items() if k != "min_hits"}
        got = count_matches(hits, c2)
        pass_c = got >= min_hits
        details["must_include"].append({"constraint": c, "matches": got, "pass": pass_c})
        if not pass_c:
            ok = False

    for c in must_not_include or []:
        max_hits = int(c.get("max_hits", 0))
        c2 = {k: v for k, v in c.items() if k != "max_hits"}
        got = count_matches(hits, c2)
        pass_c = got <= max_hits
        details["must_not_include"].append({"constraint": c, "matches": got, "pass": pass_c})
        if not pass_c:
            ok = False

    return ok, details


# -----------------------------
# Metrics
# -----------------------------
def purity_ratio(hits: List[Dict[str, Any]], key: str, allowed: Optional[List[str]]) -> Optional[float]:
    if allowed is None:
        return None
    if not hits:
        return 0.0
    return sum(1 for h in hits if h.get(key) in allowed) / len(hits)


def diversity_unique_paths(hits: List[Dict[str, Any]]) -> int:
    return len({h.get("path") for h in hits if h.get("path")})


def enforce_diversity(hits: List[Dict[str, Any]], max_per_path: int) -> List[Dict[str, Any]]:
    """
    Enforce "at most N hits per unique path", preserving original order (already ranked).
    """
    if max_per_path <= 0:
        return hits
    counts: Dict[str, int] = {}
    out: List[Dict[str, Any]] = []
    for h in hits:
        p = h.get("path") or ""
        n = counts.get(p, 0)
        if n >= max_per_path:
            continue
        counts[p] = n + 1
        out.append(h)
    return out


# -----------------------------
# Regression diff
# -----------------------------
def load_latest_results(reports_dir: Path) -> Optional[Path]:
    if not reports_dir.exists():
        return None
    runs = sorted([p for p in reports_dir.iterdir() if p.is_dir()], key=lambda p: p.name)
    if not runs:
        return None
    latest = runs[-1] / "results.jsonl"
    return latest if latest.exists() else None


def extract_top_ids(results_jsonl: Path, top_n: int = 10) -> Dict[str, List[str]]:
    rows = read_jsonl(results_jsonl)
    out: Dict[str, List[str]] = {}
    for r in rows:
        task_id = r.get("task_id")
        top = [h["id"] for h in (r.get("hits") or [])[:top_n] if "id" in h]
        if task_id:
            out[task_id] = top
    return out


def diff_runs(prev: Dict[str, List[str]], cur: Dict[str, List[str]]) -> Dict[str, Any]:
    """
    For each task, show added/removed IDs in top-k.
    """
    all_tasks = sorted(set(prev) | set(cur))
    diffs: Dict[str, Any] = {}
    for t in all_tasks:
        p = prev.get(t, [])
        c = cur.get(t, [])
        diffs[t] = {
            "prev_top": p,
            "cur_top": c,
            "added": [x for x in c if x not in p],
            "removed": [x for x in p if x not in c],
        }
    return diffs


# -----------------------------
# Main eval loop
# -----------------------------
@dataclass
class Profile:
    kinds: Optional[List[str]]
    frameworks: Optional[List[str]]
    repos: Optional[List[str]]
    authority: Optional[List[str]]
    diversity_max_per_path: int


def parse_profile(profiles: Dict[str, Any], name: str) -> Profile:
    p = profiles.get(name)
    if p is None:
        raise KeyError(f"Missing retrieval_profile '{name}' in profiles file")
    div = p.get("diversity") or {}
    return Profile(
        kinds=p.get("kinds"),
        frameworks=p.get("frameworks"),
        repos=p.get("repos"),
        authority=p.get("authority"),
        diversity_max_per_path=int(div.get("max_per_path", 0)) if div else 0,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api_base", default="http://127.0.0.1:8000")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--profiles", required=True)
    ap.add_argument("--out_dir", default="./eval/reports")
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--topk_for_diff", type=int, default=10)
    ap.add_argument("--fail_fast", action="store_true", help="Stop on first failed task.")
    args = ap.parse_args()

    tasks_path = Path(args.tasks)
    profiles_path = Path(args.profiles)
    reports_dir = Path(args.out_dir)

    tasks = read_jsonl(tasks_path)
    profiles = json.loads(profiles_path.read_text(encoding="utf-8"))

    run_id = time.strftime("%Y%m%d_%H%M%S")
    run_dir = reports_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    write_json(run_dir / "run_config.json", {
        "generated_at_epoch": now_epoch(),
        "api_base": args.api_base,
        "tasks": str(tasks_path),
        "profiles": str(profiles_path),
        "timeout": args.timeout,
        "topk_for_diff": args.topk_for_diff,
        "task_count": len(tasks),
    })

    results_rows: List[Dict[str, Any]] = []
    failures_rows: List[Dict[str, Any]] = []

    passed = 0
    failed = 0

    for t in tasks:
        task_id = t.get("task_id")
        query = t.get("query")
        profile_name = t.get("retrieval_profile")
        k = int(t.get("k", 10))

        if not task_id or not query or not profile_name:
            raise ValueError(f"Task missing required fields: {t}")

        prof = parse_profile(profiles, profile_name)

        payload: Dict[str, Any] = {"query": query, "k": k}
        if prof.kinds is not None:
            payload["kinds"] = prof.kinds
        if prof.frameworks is not None:
            payload["frameworks"] = prof.frameworks
        if prof.repos is not None:
            payload["repos"] = prof.repos
        if prof.authority is not None:
            payload["authority"] = prof.authority

        t0 = time.time()
        resp = api_search(args.api_base, payload, timeout=args.timeout)
        hits = resp.get("hits") or []

        # diversity clamp (optional)
        if prof.diversity_max_per_path > 0:
            hits = enforce_diversity(hits, prof.diversity_max_per_path)

        # constraints
        ok, c_details = evaluate_constraints(
            hits,
            must_include=t.get("must_include") or [],
            must_not_include=t.get("must_not_include") or [],
        )

        # metrics
        metrics = {
            "must_constraints_pass": ok,
            "purity_framework": purity_ratio(hits, "framework", prof.frameworks),
            "purity_repo": purity_ratio(hits, "repo", prof.repos),
            "purity_kind": purity_ratio(hits, "kind", prof.kinds),
            "purity_authority": purity_ratio(hits, "authority_level", prof.authority),
            "diversity_unique_paths": diversity_unique_paths(hits),
            "returned": len(hits),
        }

        row = {
            "task_id": task_id,
            "query": query,
            "retrieval_profile": profile_name,
            "request": payload,
            "took_ms": int((time.time() - t0) * 1000),
            "passed": ok,
            "metrics": metrics,
            "constraints": c_details,
            "hits": hits,
        }

        results_rows.append(row)

        if ok:
            passed += 1
        else:
            failed += 1
            failures_rows.append(row)
            if args.fail_fast:
                break

    # Write outputs
    write_jsonl(run_dir / "results.jsonl", results_rows)
    if failures_rows:
        write_jsonl(run_dir / "failures.jsonl", failures_rows)

    summary = {
        "generated_at_epoch": now_epoch(),
        "run_id": run_id,
        "passed": passed,
        "failed": failed,
        "total": passed + failed,
        "pass_rate": (passed / (passed + failed)) if (passed + failed) else 0.0,
    }
    write_json(run_dir / "summary.json", summary)

    # Diff vs previous run (if exists)
    prev_results_path = load_latest_results(reports_dir)
    # Note: load_latest_results returns latest run including this one if it already exists,
    # so compute prev from runs excluding current.
    prev = None
    runs = sorted([p for p in reports_dir.iterdir() if p.is_dir()], key=lambda p: p.name)
    if len(runs) >= 2:
        prev_candidate = runs[-2] / "results.jsonl"
        if prev_candidate.exists():
            prev = prev_candidate

    if prev:
        prev_top = extract_top_ids(prev, top_n=args.topk_for_diff)
        cur_top = extract_top_ids(run_dir / "results.jsonl", top_n=args.topk_for_diff)
        d = diff_runs(prev_top, cur_top)
        write_json(run_dir / "diff.json", {
            "prev_run": prev.parent.name,
            "cur_run": run_id,
            "topk": args.topk_for_diff,
            "diff": d,
        })

    print("[done]")
    print(f"Run: {run_id}")
    print(f"Results: {run_dir / 'results.jsonl'}")
    print(f"Summary: {run_dir / 'summary.json'}")
    if failures_rows:
        print(f"Failures: {run_dir / 'failures.jsonl'}")
    if prev:
        print(f"Diff: {run_dir / 'diff.json'}")
    print(f"Pass rate: {summary['pass_rate']:.2%} ({passed}/{passed+failed})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
