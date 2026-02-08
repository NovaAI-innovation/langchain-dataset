from __future__ import annotations
from typing import TypedDict, Optional, Any

from langgraph.graph import StateGraph, END

from workers import supervisor_node, make_worker_node

class GraphState(TypedDict, total=False):
    input: str
    output: Optional[str]
    steps: int
    route: Any

def build_graph():
    sg = StateGraph(GraphState)

    sg.add_node("supervisor", supervisor_node)
    sg.add_node("worker_1", make_worker_node("worker_1"))
    sg.add_node("worker_2", make_worker_node("worker_2"))
    sg.add_node("worker_3", make_worker_node("worker_3"))

    sg.set_entry_point("supervisor")

    # Router returns either worker name or END sentinel
    sg.add_conditional_edges(
        "supervisor",
        lambda state: state.get("route", END),
        {
            "worker_1": "worker_1",
            "worker_2": "worker_2",
            "worker_3": "worker_3",
            END: END,
        },
    )

    sg.add_edge("worker_1", "supervisor")
    sg.add_edge("worker_2", "supervisor")
    sg.add_edge("worker_3", "supervisor")

    return sg.compile()
