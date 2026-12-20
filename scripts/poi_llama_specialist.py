#!/usr/bin/env python3
"""Generate a PoI graph answer and certificate using a local llama-server."""

import json
import os
import sys
from urllib.request import ProxyHandler, Request, build_opener


def main():
    graph = json.load(sys.stdin)
    port = int(os.environ.get("PRISM_LLAMA_PORT", "8080"))
    payload = {
        "temperature": 0,
        "max_tokens": 512,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": (
                    "Solve a directed weighted shortest path problem. Edges are triples "
                    "[from,to,weight]. Return JSON only: "
                    '{"answer":{"path":[vertices in order],"total_cost":integer},'
                    '"certificate":{"labels":[integer labels in vertex order]}}. '
                    "The source label must be zero, the target label must equal the cost, "
                    "and label[v] <= label[u] + weight on every edge. "
                    "Vertices are numbered 0 through n_vertices-1."
                ),
            },
            {"role": "user", "content": json.dumps(graph, separators=(",", ":"))},
        ],
    }
    request = Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with build_opener(ProxyHandler({})).open(request, timeout=60) as response:
        raw = response.read(262_145)
    if len(raw) > 262_144:
        raise ValueError("local model response is too large")
    result = json.loads(raw)["choices"][0]["message"]["content"]
    json.dump(json.loads(result), sys.stdout)


if __name__ == "__main__":
    main()
