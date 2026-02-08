from __future__ import annotations
from typing import Dict, Any

from langgraph.graph import END
from tools import run_tools_if_enabled

def supervisor_node(state: Dict[str, Any]) -> Dict[str, Any]:
    steps = int(state.get("steps", 0)) + 1

    # Guaranteed termination (prevents recursion errors)
    if steps >= 3:
        return {
            **state,
            "steps": steps,
            "route": END,
            "output": state.get("output", "Finished."),
        }

    # Route to a worker (replace with an LLM-based policy later)
    return {
        **state,
        "steps": steps,
        "route": "worker_1",
    }

def make_worker_node(worker_name: str):
    def _worker(state: Dict[str, Any]) -> Dict[str, Any]:
        # Minimal work
        next_state = {
            **state,
            "output": f"{worker_name} processed input: {state.get('input')}",
        }
        # Optional tool hook
        next_state = run_tools_if_enabled(next_state, worker_name=worker_name)
        # Return to supervisor
        return {
            **next_state,
            "route": "supervisor",
        }
    return _worker
