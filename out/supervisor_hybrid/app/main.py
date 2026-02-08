from __future__ import annotations
import json
from graph import build_graph

def main() -> None:
    app = build_graph()
    result = app.invoke({"input": "hello"}, config={"recursion_limit": 50})
    print(json.dumps(result, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
