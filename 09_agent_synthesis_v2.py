#!/usr/bin/env python3
"""
09_agent_synthesis_v2.py

Option 2 (LangChain + LangGraph) agent builder with:
- multi-stage retrieval (docs -> code)
- contract extraction (LangGraph END sentinel correctness)
- code generation (scaffold)
- automatic smoke test execution
- auto-repair loop (bounded attempts) to eliminate manual edits

Requires:
- Script 07 Retrieval API running (default http://127.0.0.1:8000)
- Python environment that can run the generated project
- (Optional) uv installed; otherwise it falls back to python -m pip/python

Usage (PowerShell one-liner):
python 09_agent_synthesis_v2.py --api_base http://127.0.0.1:8000 --request "Build a LangGraph supervisor with 3 workers that can use LangChain tools" --mode hybrid --out_dir .\out\supervisor_hybrid_v2 --run_smoke true
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests


# -----------------------------
# Utils
# -----------------------------
def now_epoch() -> int:
    return int(time.time())


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def write_text(path: Path, content: str) -> None:
    ensure_dir(path.parent)
    path.write_text(content, encoding="utf-8")


def write_json(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def dedup_keep_order(xs: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in xs:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


# -----------------------------
# Retrieval API client (Script 07)
# -----------------------------
def api_search(api_base: str, payload: Dict[str, Any], timeout: int = 90) -> Dict[str, Any]:
    url = api_base.rstrip("/") + "/search"
    r = requests.post(url, json=payload, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"Search failed {r.status_code}: {r.text}")
    return r.json()


def api_get_object(api_base: str, obj_id: str, timeout: int = 90) -> Dict[str, Any]:
    url = api_base.rstrip("/") + f"/object/{obj_id}"
    r = requests.get(url, timeout=timeout)
    if r.status_code != 200:
        return {}
    return r.json()


# -----------------------------
# Profiles
# -----------------------------
@dataclass(frozen=True)
class RetrievalProfile:
    name: str
    kinds: Optional[List[str]]
    frameworks: Optional[List[str]]
    repos: Optional[List[str]]
    authority: Optional[List[str]]
    max_per_path: int
    code_bonus: float
    expansions: List[str]


def profiles() -> Dict[str, RetrievalProfile]:
    return {
        "langgraph_docs": RetrievalProfile(
            name="langgraph_docs",
            kinds=["doc_chunk"],
            frameworks=["langgraph"],
            repos=["docs"],
            authority=None,
            max_per_path=2,
            code_bonus=0.0,
            expansions=[
                "StateGraph conditional edges routing END",
                "supervisor worker controller router",
            ],
        ),
        "langgraph_code": RetrievalProfile(
            name="langgraph_code",
            kinds=["code_chunk"],
            frameworks=["langgraph"],
            repos=["langgraph"],
            authority=["ground_truth"],
            max_per_path=2,
            code_bonus=0.10,
            expansions=[
                "StateGraph add_node add_edge add_conditional_edges END",
                "router conditional edges pregel",
            ],
        ),
        "langchain_docs": RetrievalProfile(
            name="langchain_docs",
            kinds=["doc_chunk"],
            frameworks=["langchain"],
            repos=["docs"],
            authority=None,
            max_per_path=2,
            code_bonus=0.0,
            expansions=[
                "agents tool calling tools structured tools",
                "AgentExecutor Runnable invoke",
            ],
        ),
        "langchain_code": RetrievalProfile(
            name="langchain_code",
            kinds=["code_chunk"],
            frameworks=["langchain"],
            repos=["langchain"],
            authority=["ground_truth"],
            max_per_path=2,
            code_bonus=0.10,
            expansions=[
                "AgentExecutor tools bind_tools",
                "Runnable invoke ainvoke",
            ],
        ),
    }


def select_profiles(mode: str) -> Tuple[List[str], List[str]]:
    mode = mode.lower().strip()
    if mode == "langgraph":
        return (["langgraph_docs"], ["langgraph_code"])
    if mode == "langchain":
        return (["langchain_docs"], ["langchain_code"])
    if mode == "hybrid":
        return (["langgraph_docs", "langchain_docs"], ["langgraph_code", "langchain_code"])
    raise ValueError(f"Unknown mode: {mode}")


# -----------------------------
# Rerank + diversity
# -----------------------------
def enforce_max_per_path(hits: List[Dict[str, Any]], max_per_path: int) -> List[Dict[str, Any]]:
    if max_per_path <= 0:
        return hits
    out: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    for h in hits:
        p = h.get("path") or ""
        n = counts.get(p, 0)
        if n >= max_per_path:
            continue
        counts[p] = n + 1
        out.append(h)
    return out


def rerank(hits: List[Dict[str, Any]], code_bonus: float) -> List[Dict[str, Any]]:
    if code_bonus <= 0:
        return hits
    out = []
    for h in hits:
        score = float(h.get("score", 0.0))
        if h.get("kind") == "code_chunk":
            score += code_bonus
        hh = dict(h)
        hh["score_reranked"] = score
        out.append(hh)
    out.sort(key=lambda x: x.get("score_reranked", x.get("score", 0.0)), reverse=True)
    return out


def run_stage(api_base: str, prof: RetrievalProfile, query: str, k: int) -> Dict[str, Any]:
    q = query
    if prof.expansions:
        q = q + " " + " ".join(prof.expansions)

    payload: Dict[str, Any] = {"query": q, "k": k}
    if prof.kinds is not None:
        payload["kinds"] = prof.kinds
    if prof.frameworks is not None:
        payload["frameworks"] = prof.frameworks
    if prof.repos is not None:
        payload["repos"] = prof.repos
    if prof.authority is not None:
        payload["authority"] = prof.authority

    resp = api_search(api_base, payload)
    hits = resp.get("hits") or []
    hits = enforce_max_per_path(hits, prof.max_per_path)
    hits = rerank(hits, prof.code_bonus)
    return {"profile": prof.name, "query": q, "request": payload, "hits": hits}


# -----------------------------
# Contract extraction (LangGraph END sentinel correctness)
# -----------------------------
@dataclass
class LangGraphContract:
    import_end_line: str               # e.g. "from langgraph.graph import StateGraph, END"
    end_symbol: str                    # always "END" in code
    end_map_key: str                   # either "END" or "END" sentinel variable (we use END object as key)
    router_default: str                # "END"
    stop_kind: str                     # "steps" (deterministic)


def extract_langgraph_contract(api_base: str, code_hit_ids: List[str]) -> LangGraphContract:
    """
    Use retrieved code chunks to detect how END is imported/used.
    We keep this robust: always use the END constant from langgraph.graph
    and always map END: END in add_conditional_edges route map.
    """
    # Fetch a few objects for evidence (best-effort)
    evidence: List[Dict[str, Any]] = []
    for cid in code_hit_ids[:8]:
        d = api_get_object(api_base, cid)
        if d:
            evidence.append(d)

    # Try to find an import line reference in symbol signatures/metadata (best effort)
    # But regardless of evidence, the robust/portable solution for langgraph 1.x is:
    #   from langgraph.graph import StateGraph, END
    import_line = "from langgraph.graph import StateGraph, END"

    return LangGraphContract(
        import_end_line=import_line,
        end_symbol="END",
        end_map_key="END",   # we will literally use END constant as dict key (END: END)
        router_default="END",
        stop_kind="steps",
    )


# -----------------------------
# Plan intent extraction
# -----------------------------
def extract_intent(request_text: str) -> Dict[str, Any]:
    t = request_text.lower()
    want_supervisor = any(w in t for w in ["supervisor", "manager", "controller"])
    want_workers = any(w in t for w in ["worker", "subagent", "sub-agent", "sub agent"])
    want_tools = "tool" in t
    m = re.search(r"(\d+)\s+(workers|agents|subagents|sub-agents|sub agents)", t)
    worker_count = int(m.group(1)) if m else 3
    return {
        "want_supervisor": want_supervisor,
        "want_workers": want_workers,
        "worker_count": worker_count,
        "want_tools": want_tools,
    }


# -----------------------------
# Code generation (uses contract)
# -----------------------------
REQS = """\
langgraph
langchain
openai
pydantic
"""

MAIN_PY = """\
from __future__ import annotations
import json
from graph import build_graph

def main() -> None:
    app = build_graph()
    result = app.invoke({"input": "hello"}, config={"recursion_limit": 50})
    print(json.dumps(result, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
"""

TOOLS_PY = """\
\"\"\"Tool calling scaffold (LangChain).

Currently a no-op. Extend with actual tools + an LLM when ready.
\"\"\"

from __future__ import annotations
from typing import Dict, Any

def run_tools_if_enabled(state: Dict[str, Any], worker_name: str) -> Dict[str, Any]:
    return state
"""

WORKERS_PY_TEMPLATE = """\
from __future__ import annotations
from typing import Dict, Any

from langgraph.graph import END
from tools import run_tools_if_enabled

def supervisor_node(state: Dict[str, Any]) -> Dict[str, Any]:
    steps = int(state.get("steps", 0)) + 1

    # Guaranteed termination (prevents recursion errors)
    if steps >= {max_steps}:
        return {{
            **state,
            "steps": steps,
            "route": END,
            "output": state.get("output", "Finished."),
        }}

    # Route to a worker (replace with an LLM-based policy later)
    return {{
        **state,
        "steps": steps,
        "route": "worker_1",
    }}

def make_worker_node(worker_name: str):
    def _worker(state: Dict[str, Any]) -> Dict[str, Any]:
        # Minimal work
        next_state = {{
            **state,
            "output": f"{{worker_name}} processed input: {{state.get('input')}}",
        }}
        # Optional tool hook
        next_state = run_tools_if_enabled(next_state, worker_name=worker_name)
        # Return to supervisor
        return {{
            **next_state,
            "route": "supervisor",
        }}
    return _worker
"""

GRAPH_PY_TEMPLATE = """\
from __future__ import annotations
from typing import TypedDict, Optional, Any

{import_line}

from workers import supervisor_node, make_worker_node

class GraphState(TypedDict, total=False):
    input: str
    output: Optional[str]
    steps: int
    route: Any

def build_graph():
    sg = StateGraph(GraphState)

    sg.add_node("supervisor", supervisor_node)
{worker_adds}

    sg.set_entry_point("supervisor")

    # Router returns either worker name or END sentinel
    sg.add_conditional_edges(
        "supervisor",
        lambda state: state.get("route", END),
        {{
{route_map}
        }},
    )

{worker_edges}

    return sg.compile()
"""


def generate_project(app_dir: Path, intent: Dict[str, Any], lg: LangGraphContract) -> List[str]:
    ensure_dir(app_dir)

    worker_count = max(1, int(intent.get("worker_count") or 1))
    max_steps = max(2, worker_count)  # small deterministic termination

    worker_adds = []
    route_map = []
    worker_edges = []

    for i in range(1, worker_count + 1):
        name = f"worker_{i}"
        worker_adds.append(f'    sg.add_node("{name}", make_worker_node("{name}"))')
        route_map.append(f'            "{name}": "{name}",')
        worker_edges.append(f'    sg.add_edge("{name}", "supervisor")')

    # IMPORTANT: END: END (not "END": END)
    route_map.append("            END: END,")

    graph_py = GRAPH_PY_TEMPLATE.format(
        import_line=lg.import_end_line,
        worker_adds="\n".join(worker_adds),
        route_map="\n".join(route_map),
        worker_edges="\n".join(worker_edges),
    )
    workers_py = WORKERS_PY_TEMPLATE.format(max_steps=max_steps)

    files: List[Tuple[str, str]] = [
        ("requirements.txt", REQS),
        ("main.py", MAIN_PY),
        ("tools.py", TOOLS_PY),
        ("workers.py", workers_py),
        ("graph.py", graph_py),
    ]

    generated_paths: List[str] = []
    for rel, content in files:
        p = app_dir / rel
        write_text(p, content)
        generated_paths.append(str(p))

    return generated_paths


# -----------------------------
# Smoke test runner + auto-repair loop
# -----------------------------
def have_uv() -> bool:
    return shutil.which("uv") is not None


def run_cmd(cmd: List[str], cwd: Path, timeout: int = 300) -> Tuple[int, str]:
    p = subprocess.run(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
        shell=False,
    )
    return p.returncode, p.stdout


def install_deps(app_dir: Path) -> Tuple[bool, str]:
    """
    Prefer uv; fallback to pip. Keep it simple.
    """
    if have_uv():
        code, out = run_cmd(["uv", "pip", "install", "-r", "requirements.txt"], cwd=app_dir)
        return (code == 0, out)
    # fallback
    code, out = run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], cwd=app_dir)
    return (code == 0, out)


def run_app(app_dir: Path) -> Tuple[bool, str]:
    if have_uv():
        code, out = run_cmd(["uv", "run", "main.py"], cwd=app_dir)
        return (code == 0, out)
    code, out = run_cmd([sys.executable, "main.py"], cwd=app_dir)
    return (code == 0, out)


def auto_repair(project_dir: Path, output_log: str) -> bool:
    """
    Minimal deterministic repairs based on common failures:
    - GraphRecursionError -> lower max_steps / ensure route uses END sentinel
    - ImportError -> adjust imports (we already use stable import)
    """
    app_dir = project_dir / "app"
    workers_py = app_dir / "workers.py"
    graph_py = app_dir / "graph.py"

    changed = False

    # If recursion error, ensure END sentinel is used and supervisor can emit END quickly
    if "GraphRecursionError" in output_log:
        txt = workers_py.read_text(encoding="utf-8")
        # force max_steps to 2
        txt2 = re.sub(r"if steps >= \d+:", "if steps >= 2:", txt)
        if txt2 != txt:
            workers_py.write_text(txt2, encoding="utf-8")
            changed = True

        gtxt = graph_py.read_text(encoding="utf-8")
        # ensure END: END exists
        if "END: END" not in gtxt:
            # try to replace '"END": END' with 'END: END'
            gtxt2 = gtxt.replace('"END": END', "END: END")
            if gtxt2 != gtxt:
                graph_py.write_text(gtxt2, encoding="utf-8")
                changed = True

    return changed


# -----------------------------
# Main
# -----------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api_base", default="http://127.0.0.1:8000")
    ap.add_argument("--request", required=True)
    ap.add_argument("--mode", choices=["langgraph", "langchain", "hybrid"], default="hybrid")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--k_docs", type=int, default=10)
    ap.add_argument("--k_code", type=int, default=12)
    ap.add_argument("--run_smoke", type=str, default="true")
    ap.add_argument("--max_attempts", type=int, default=3)
    args = ap.parse_args()

    run_smoke = str(args.run_smoke).lower() in ("1", "true", "yes", "y")

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)
    app_dir = out_dir / "app"
    ensure_dir(app_dir)

    profs = profiles()
    doc_profiles, code_profiles = select_profiles(args.mode)

    # Retrieval
    retrieval_runs: List[Dict[str, Any]] = []
    for pname in doc_profiles:
        retrieval_runs.append(run_stage(args.api_base, profs[pname], args.request, k=args.k_docs))
    for pname in code_profiles:
        retrieval_runs.append(run_stage(args.api_base, profs[pname], args.request, k=args.k_code))

    # Gather hit IDs
    doc_ids: List[str] = []
    code_ids: List[str] = []
    for rr in retrieval_runs:
        for h in (rr.get("hits") or [])[:10]:
            if h.get("kind") == "doc_chunk":
                doc_ids.append(h["id"])
            elif h.get("kind") == "code_chunk":
                code_ids.append(h["id"])
    doc_ids = dedup_keep_order(doc_ids)
    code_ids = dedup_keep_order(code_ids)

    # Contract extraction (LangGraph)
    lg_contract = extract_langgraph_contract(args.api_base, code_ids)

    # Intent
    intent = extract_intent(args.request)

    # Generate project
    generated_files = generate_project(app_dir, intent, lg_contract)

    # Build plan/report
    plan = {
        "generated_at_epoch": now_epoch(),
        "request": args.request,
        "mode": args.mode,
        "intent": intent,
        "langgraph_contract": {
            "import_end_line": lg_contract.import_end_line,
            "stop_kind": lg_contract.stop_kind,
            "notes": "Uses END sentinel via `END: END` mapping and supervisor emits END to terminate.",
        },
        "retrieval": retrieval_runs,
        "top_hit_ids": {"docs": doc_ids[:15], "code": code_ids[:20]},
    }
    write_json(out_dir / "build_plan.json", plan)

    report: Dict[str, Any] = {
        "generated_at_epoch": now_epoch(),
        "request": args.request,
        "mode": args.mode,
        "out_dir": str(out_dir),
        "generated_files": generated_files,
        "smoke_test": {"ran": run_smoke, "passed": None, "attempts": 0, "logs": []},
    }

    # Smoke test + auto repair loop
    if run_smoke:
        ok, install_log = install_deps(app_dir)
        report["smoke_test"]["logs"].append({"step": "install", "ok": ok, "log_tail": install_log[-4000:]})
        if not ok:
            report["smoke_test"]["passed"] = False
            write_json(out_dir / "build_report.json", report)
            print("[fail] dependency install failed; see build_report.json")
            return 2

        passed = False
        for attempt in range(1, args.max_attempts + 1):
            report["smoke_test"]["attempts"] = attempt
            ok_run, run_log = run_app(app_dir)
            report["smoke_test"]["logs"].append({"step": f"run_attempt_{attempt}", "ok": ok_run, "log_tail": run_log[-4000:]})

            if ok_run:
                passed = True
                break

            # attempt repair
            changed = auto_repair(out_dir, run_log)
            report["smoke_test"]["logs"].append({"step": f"repair_{attempt}", "ok": changed, "note": "applied" if changed else "no_changes"})

            if not changed:
                break

        report["smoke_test"]["passed"] = passed

    write_json(out_dir / "build_report.json", report)

    print("[done]")
    print(f"Out: {out_dir}")
    print(f"Plan: {out_dir / 'build_plan.json'}")
    print(f"Report: {out_dir / 'build_report.json'}")
    if run_smoke:
        print(f"Smoke passed: {report['smoke_test']['passed']}")
    return 0 if (not run_smoke or report["smoke_test"]["passed"]) else 3


if __name__ == "__main__":
    raise SystemExit(main())
