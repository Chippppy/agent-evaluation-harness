#!/usr/bin/env python3
"""Stands in for llama-server. It solves each task by following the reference solution."""

import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if "--version" in sys.argv:
    print("version: fake (build 1, commit abc)")
    raise SystemExit
if "--fail" in sys.argv:
    print("error: failed to allocate buffer")
    raise SystemExit(1)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agent_eval.tasks import load_tasks  # noqa: E402

TASKS = {t.prompt: t for t in load_tasks(Path(__file__).resolve().parents[1] / "tasks")}
BAD = "--wrong" in sys.argv
ALIAS = sys.argv[sys.argv.index("--alias") + 1] if "--alias" in sys.argv else "unnamed"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            return self.reply({"data": [{"id": ALIAS}]})
        self.reply({"status": "ok"})

    def do_POST(self):
        if "--slow" in sys.argv:
            time.sleep(30)
        payload = json.loads(self.rfile.read(int(self.headers["content-length"])))
        messages = payload["messages"]
        task = TASKS.get(messages[1]["content"]) if len(messages) > 1 else None
        message, finish = {"content": "ready"}, "stop"
        if task:
            step = sum(m["role"] == "tool" for m in messages)
            if step < len(task.solution) and not BAD:
                s = task.solution[step]
                message = {"content": "", "tool_calls": [{
                    "id": f"c{step}", "type": "function",
                    "function": {"name": s.tool, "arguments": json.dumps(s.arguments)}}]}
                finish = "tool_calls"
            else:
                value = "wrong" if BAD else task.expected.value
                value = "; ".join(value) if isinstance(value, list) else value
                message = {"content": f"ANSWER: {value}"}
        self.reply({"choices": [{"message": message, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5}})


port = int(sys.argv[sys.argv.index("--port") + 1])
ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
