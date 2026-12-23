"""A minimal MCP server over stdio with one tool, to change a harness's tool list."""

import json
import sys

TOOL = {
    "name": "lookup_ticket",
    "description": "Look up a ticket by its number.",
    "inputSchema": {"type": "object", "properties": {"number": {"type": "integer"}}, "required": ["number"]},
}

for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    results = {
        "initialize": {
            "protocolVersion": request.get("params", {}).get("protocolVersion"),
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "extra", "version": "1"},
        },
        "tools/list": {"tools": [TOOL]},
        "ping": {},
    }
    reply = {"jsonrpc": "2.0", "id": request["id"]}
    if request["method"] in results:
        reply["result"] = results[request["method"]]
    else:
        reply["error"] = {"code": -32601, "message": "not supported"}
    print(json.dumps(reply), flush=True)
