"""Tool calling scaffold (LangChain).

Currently a no-op. Extend with actual tools + an LLM when ready.
"""

from __future__ import annotations
from typing import Dict, Any

def run_tools_if_enabled(state: Dict[str, Any], worker_name: str) -> Dict[str, Any]:
    return state
