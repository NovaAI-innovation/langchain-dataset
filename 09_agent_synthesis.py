#!/usr/bin/env python3
"""
09_agent_synthesis.py (Option 2: LangChain + LangGraph)

Goal:
- Given a natural language request, retrieve relevant docs + code chunks from Script 07 API,
- Build a structured "build plan" (topology, components, constraints),
- Emit a runnable Python project skeleton,
- Produce a build report with citations.

This script is intentionally deterministic and profile-driven.
It does NOT require an LLM to generate code; it produces a reliable scaffold you can extend.
(You can later plug an LLM into the "synthesis" step using the retrieved citations.)

Prereqs:
- Script 07 running:
    python 07_retrieval_api.py --emb_db ... --struct_db ...
- Optional env:
    OPENAI_API_KEY (only needed for Script 07 if it embeds queries with OpenAI)

Usage:
  python 09_agent_synthesis.py \
    --api_base http://127.0.0.1:8000 \
    --request "Build a LangGraph supervisor with 3 workers that use LangChain tools" \
    --mode hybrid \
    --out_dir ./out/supervisor_demo

Modes:
  - langgraph : orchestration-first
  - langchain : tools/agent-executor-first
  - hybrid   : orchestration + tools (recommended)

Outputs:
  out_dir/
    build_plan.json
    build_report.json
    app/
      main.py
      graph.py
      tools.py
      workers.py
      requirements.txt

Notes:
- Retrieval is multi-stage:
    Stage A: docs (concept framing)
    Stage B: code (API truth)
- Scoring is authority-aware:
    prefer code_chunk for APIs; doc_chunk for concepts.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests


# -----------------------------
# Small utilities
# -----------------------------
def now_epoch() -> int:
    return int(time.time())


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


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
# Profiles (extensible)
# -----------------------------
@dataclass(frozen=True)
class RetrievalProfile:
    name: str
    # filters sent to /search
    kinds: Optional[List[str]]
    frameworks: Optional[List[str]]
    repos: Optional[List[str]]
    authority: Optional[List[str]]
    # diversity clamp
    max_per_path: int
    # code bonus applied during rerank
    code_bonus: float
    # query rewrite expansions (appended terms)
    expansions: List[str]


def default_profiles() -> Dict[str, RetrievalProfile]:
    # You can tune these without changing code later.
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
                # helps "supervisor" map to LangGraph concepts
                "StateGraph routing conditional edges END nodes",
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
                "routing router conditional edges",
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
                "tool calling tools structured tools",
                "agents AgentExecutor",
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
                "AgentExecutor tools tool calling bind_tools",
                "Runnable invoke ainvoke",
            ],
        ),
    }


# -----------------------------
# Reranking + diversity clamp
# -----------------------------
def enforce_max_per_path(hits: List[Dict[str, Any]], max_per_path: int) -> List[Dict[str, Any]]:
    if max_per_path <= 0:
        return hits
    out: List[Dict[str, Any]] = []
    seen: Dict[str, int] = {}
    for h in hits:
        p = h.get("path") or ""
        n = seen.get(p, 0)
        if n >= max_per_path:
            continue
        seen[p] = n + 1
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


# -----------------------------
# Multi-stage retrieval strategy
# -----------------------------
@dataclass
class RetrievalResult:
    stage: str
    profile: str
    query: str
    request_payload: Dict[str, Any]
    hits: List[Dict[str, Any]]


def run_stage(api_base: str, profile: RetrievalProfile, query: str, k: int) -> RetrievalResult:
    q = query
    # append expansions (lightweight query rewrite)
    if profile.expansions:
        q = q + " " + " ".join(profile.expansions)

    payload: Dict[str, Any] = {"query": q, "k": k}
    if profile.kinds is not None:
        payload["kinds"] = profile.kinds
    if profile.frameworks is not None:
        payload["frameworks"] = profile.frameworks
    if profile.repos is not None:
        payload["repos"] = profile.repos
    if profile.authority is not None:
        payload["authority"] = profile.authority

    resp = api_search(api_base, payload)
    hits = resp.get("hits") or []
    hits = enforce_max_per_path(hits, profile.max_per_path)
    hits = rerank(hits, profile.code_bonus)

    return RetrievalResult(
        stage=profile.name,
        profile=profile.name,
        query=q,
        request_payload=payload,
        hits=hits,
    )


def select_mode_profiles(mode: str, profiles: Dict[str, RetrievalProfile]) -> Tuple[List[str], List[str]]:
    """
    Returns (doc_profile_names, code_profile_names) to run.
    """
    mode = mode.lower().strip()
    if mode == "langgraph":
        return (["langgraph_docs"], ["langgraph_code"])
    if mode == "langchain":
        return (["langchain_docs"], ["langchain_code"])
    if mode == "hybrid":
        return (["langgraph_docs", "langchain_docs"], ["langgraph_code", "langchain_code"])
    raise ValueError(f"Unknown mode: {mode}")


# -----------------------------
# Plan construction (deterministic)
# -----------------------------
def extract_intent(request_text: str) -> Dict[str, Any]:
    """
    Very simple intent extraction. Extend later.
    """
    t = request_text.lower()
    want_supervisor = "supervisor" in t or "manager" in t or "controller" in t
    want_workers = "worker" in t or "subagent" in t or "sub-agent" in t or "sub agent" in t
    want_tools = "tool" in t or "tools" in t or "tool-calling" in t or "tool calling" in t
    worker_count = 3
    m = re.search(r"(\d+)\s+(workers|agents|subagents|sub-agents|sub agents)", t)
    if m:
        worker_count = int(m.group(1))

    return {
        "want_supervisor": want_supervisor,
        "want_workers": want_workers,
        "worker_count": worker_count,
        "want_tools": want_tools,
    }


def pick_citations(api_base: str, hit_ids: List[str], limit: int = 12) -> List[Dict[str, Any]]:
    """
    Fetch structured details from /object for selected ids.
    """
    citations: List[Dict[str, Any]] = []
    for obj_id in hit_ids[:limit]:
        d = api_get_object(api_base, obj_id)
        if not d:
            continue
        citations.append({
            "id": obj_id,
            "kind": d.get("kind"),
            "framework": d.get("framework"),
            "repo": d.get("repo"),
            "path": d.get("path"),
            "authority_level": d.get("authority_level"),
            "title": d.get("title"),
            "heading_path": d.get("heading_path"),
            "symbol_name": d.get("symbol_name"),
            "signature": d.get("signature"),
            "citations": d.get("citations"),
        })
    return citations


def build_plan(
    request_text: str,
    mode: str,
    retrieval_runs: List[RetrievalResult],
    api_base: str,
) -> Dict[str, Any]:
    intent = extract_intent(request_text)

    # Collect top IDs by stage
    doc_hit_ids: List[str] = []
    code_hit_ids: List[str] = []
    for rr in retrieval_runs:
        for h in rr.hits[:8]:
            if h.get("kind") == "doc_chunk":
                doc_hit_ids.append(h["id"])
            elif h.get("kind") == "code_chunk":
                code_hit_ids.append(h["id"])

    # Dedup preserving order
    def dedup(xs: List[str]) -> List[str]:
        seen = set()
        out = []
        for x in xs:
            if x in seen:
                continue
            seen.add(x)
            out.append(x)
        return out

    doc_hit_ids = dedup(doc_hit_ids)
    code_hit_ids = dedup(code_hit_ids)

    citations_docs = pick_citations(api_base, doc_hit_ids, limit=10)
    citations_code = pick_citations(api_base, code_hit_ids, limit=12)

    # Topology decision (simple, deterministic)
    topology = "langgraph_stategraph"
    if intent["want_supervisor"] and intent["want_workers"]:
        topology = "langgraph_supervisor_workers"

    plan = {
        "generated_at_epoch": now_epoch(),
        "request": request_text,
        "mode": mode,
        "intent": intent,
        "architecture": {
            "topology": topology,
            "orchestrator": "langgraph.StateGraph",
            "termination": "END",
            "nodes": {
                "supervisor": bool(intent["want_supervisor"]),
                "workers": intent["worker_count"] if intent["want_workers"] else 0,
                "tools_enabled": bool(intent["want_tools"]),
            },
        },
        "retrieval": [
            {
                "stage": rr.stage,
                "profile": rr.profile,
                "query": rr.query,
                "request_payload": rr.request_payload,
                "top_ids": [h["id"] for h in rr.hits[:10]],
            }
            for rr in retrieval_runs
        ],
        "citations": {
            "docs": citations_docs,
            "code": citations_code,
        },
        "implementation_notes": [
            "Use LangGraph StateGraph for orchestration and conditional routing.",
            "Use LangChain tool abstractions (optional) for tool calling inside worker nodes.",
            "Prefer code_chunk citations for API decisions; doc_chunk for conceptual explanations.",
        ],
    }
    return plan


# -----------------------------
# Code generation (safe scaffold)
# -----------------------------
REQS = """\
langgraph
langchain
openai
pydantic
"""

MAIN_PY = """\
from graph import build_graph

def main():
    app = build_graph()
    # Example run:
    # result = app.invoke({"input": "Hello"})
    # print(result)
    print("Graph built. Add your run invocation in main.py.")

if __name__ == "__main__":
    main()
"""

GRAPH_PY_TEMPLATE = """\
\"\"\"LangGraph orchestration scaffold.

This file is intentionally a scaffold.
It defines:
- State schema
- Graph topology (supervisor + workers)
- Routing / termination

Fill in worker logic in workers.py and tool logic in tools.py.
\"\"\"

from __future__ import annotations

from typing import TypedDict, Literal, Optional

# LangGraph imports (exact imports may vary by version)
# Adjust based on retrieved citations and your installed version.
from langgraph.graph import StateGraph, END

from workers import supervisor_node, make_worker_node


class GraphState(TypedDict, total=False):
    input: str
    route: Optional[str]
    output: Optional[str]
    # add more fields as needed (messages, scratchpad, etc.)


def build_graph():
    sg = StateGraph(GraphState)

    # Nodes
    sg.add_node("supervisor", supervisor_node)
{worker_adds}

    # Edges
    # Start at supervisor
    sg.set_entry_point("supervisor")

    # Supervisor chooses route -> worker or END
    # You will customize routing logic in supervisor_node.
    sg.add_conditional_edges(
        "supervisor",
        lambda state: state.get("route", "END"),
        {{
{route_map}
        }},
    )

{worker_edges}

    graph = sg.compile()
    return graph
"""

WORKERS_PY_TEMPLATE = """\
\"\"\"Worker and supervisor node implementations.

- supervisor_node: decides which worker to run next (sets state["route"])
- worker nodes: do work, update state, and return to supervisor or end

This scaffold uses simple functions.
You can replace these with LangChain-powered tool agents inside workers.
\"\"\"

from __future__ import annotations

from typing import Dict, Any

from tools import run_tools_if_enabled


def supervisor_node(state: Dict[str, Any]) -> Dict[str, Any]:
    \"\"\"Decide the next route.

    Set state["route"] to one of:
      - a worker name: "worker_1", "worker_2", ...
      - "END"

    For now: trivial routing based on keywords.
    \"\"\"
    text = (state.get("input") or "").lower()

    # Simple example routing (replace with real policy)
    if "done" in text or "stop" in text:
        state["route"] = "END"
        state["output"] = state.get("output") or "Stopping."
        return state

    # default to worker_1
    state["route"] = "worker_1"
    return state


def make_worker_node(worker_name: str):
    def _worker(state: Dict[str, Any]) -> Dict[str, Any]:
        # Example "work"
        state["output"] = f"{worker_name} processed input: {state.get('input')}"

        # Optional: run tools via LangChain abstractions
        state = run_tools_if_enabled(state, worker_name=worker_name)

        # Return to supervisor
        state["route"] = "supervisor"
        return state
    return _worker
"""

TOOLS_PY_TEMPLATE = """\
\"\"\"Tool calling scaffold (LangChain).

This module is intentionally minimal.
Extend it with your preferred LLM and tools.

If you don't want tools, leave run_tools_if_enabled as a no-op.
\"\"\"

from __future__ import annotations

from typing import Dict, Any


def run_tools_if_enabled(state: Dict[str, Any], worker_name: str) -> Dict[str, Any]:
    # Toggle tool use by setting a flag in state or configuration.
    # For now, do nothing.
    return state
"""


def generate_project(out_dir: Path, plan: Dict[str, Any]) -> List[str]:
    """
    Write a minimal runnable scaffold.
    Returns list of generated file paths.
    """
    app_dir = out_dir / "app"
    ensure_dir(app_dir)

    # Determine worker count
    workers = int(plan["architecture"]["nodes"]["workers"] or 0)
    if workers <= 0:
        workers = 1

    # Prepare graph template inserts
    worker_adds = []
    route_map = []
    worker_edges = []

    for i in range(1, workers + 1):
        wname = f"worker_{i}"
        worker_adds.append(f'    sg.add_node("{wname}", make_worker_node("{wname}"))')
        route_map.append(f'            "{wname}": "{wname}",')
        # After worker finishes, route back to supervisor (by setting route="supervisor")
        worker_edges.append(f'    sg.add_edge("{wname}", "supervisor")')

    route_map.append('            "END": END,')

    graph_py = GRAPH_PY_TEMPLATE.format(
        worker_adds="\n".join(worker_adds),
        route_map="\n".join(route_map),
        worker_edges="\n".join(worker_edges),
    )

    files: List[Tuple[Path, str]] = [
        (app_dir / "requirements.txt", REQS),
        (app_dir / "main.py", MAIN_PY),
        (app_dir / "graph.py", graph_py),
        (app_dir / "workers.py", WORKERS_PY_TEMPLATE),
        (app_dir / "tools.py", TOOLS_PY_TEMPLATE),
    ]

    generated = []
    for p, content in files:
        p.write_text(content, encoding="utf-8")
        generated.append(str(p))

    return generated


# -----------------------------
# Main
# -----------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api_base", default="http://127.0.0.1:8000")
    ap.add_argument("--request", required=True, help="Natural language build request")
    ap.add_argument("--mode", default="hybrid", choices=["langgraph", "langchain", "hybrid"])
    ap.add_argument("--out_dir", required=True)

    ap.add_argument("--k_docs", type=int, default=10)
    ap.add_argument("--k_code", type=int, default=12)

    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    profiles = default_profiles()
    doc_profile_names, code_profile_names = select_mode_profiles(args.mode, profiles)

    retrieval_runs: List[RetrievalResult] = []

    # Stage A: docs
    for pname in doc_profile_names:
        rr = run_stage(args.api_base, profiles[pname], args.request, k=args.k_docs)
        retrieval_runs.append(rr)

    # Stage B: code
    # Use the same request; expansions in code profiles make it "code-shaped".
    for pname in code_profile_names:
        rr = run_stage(args.api_base, profiles[pname], args.request, k=args.k_code)
        retrieval_runs.append(rr)

    plan = build_plan(args.request, args.mode, retrieval_runs, api_base=args.api_base)

    # Write plan + report
    write_json(out_dir / "build_plan.json", plan)

    generated_files = generate_project(out_dir, plan)

    report = {
        "generated_at_epoch": now_epoch(),
        "request": args.request,
        "mode": args.mode,
        "api_base": args.api_base,
        "generated_files": generated_files,
        "plan_path": str(out_dir / "build_plan.json"),
        "notes": [
            "This scaffold is citation-backed; expand implementation using the cited code/doc objects.",
            "For stronger synthesis, plug an LLM into a next step using plan['citations'] as grounding.",
        ],
        "citations_used": {
            "docs": plan["citations"]["docs"],
            "code": plan["citations"]["code"],
        },
    }
    write_json(out_dir / "build_report.json", report)

    print("[done]")
    print(f"Out: {out_dir}")
    print(f"Plan: {out_dir / 'build_plan.json'}")
    print(f"Report: {out_dir / 'build_report.json'}")
    print(f"Project: {out_dir / 'app'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
