"""A loopback OpenAI-compatible chat-completions server for offline tests.

The server speaks the real HTTP protocol so DSPy's own client stack (routing,
headers, timeouts, retries) is exercised end to end, without any network
inference. Each request is recorded; responses come from a ``responder``
callable or a queue of scripted actions so failures can be injected:

    ("ok", "text")         200 with one assistant message
    ("status", 500)        an error status with an OpenAI-shaped body
    ("sleep", 3.0)         hold the connection (to trigger client timeouts)
    ("garbage", None)      200 with a non-JSON body
"""

from __future__ import annotations

import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def completion(text: str, model: str = "fixture") -> dict:
    return {
        "id": "chatcmpl-fixture",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def response(text: str, model: str = "fixture") -> dict:
    """The same reply in the Responses dialect (``model_type`` auto on ``openai/*``)."""
    return {
        "id": "resp-fixture",
        "object": "response",
        "created_at": int(time.time()),
        "status": "completed",
        "model": model,
        "output": [{"type": "message", "id": "msg-fixture", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}]}],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }


def fields_answer(**fields) -> str:
    """Format output fields the way DSPy's default (XML-tag) adapter parses them."""
    return "\n\n".join(f"<{k}>\n{v}\n</{k}>" for k, v in fields.items())


def requested_fields(body: dict) -> list[str]:
    """Output field names the ChatAdapter asked for in the system prompt."""
    system = " ".join(m.get("content", "") for m in body.get("messages", [])
                      if m.get("role") == "system" and isinstance(m.get("content"), str))
    out = system.split("Your output fields are:", 1)[-1]
    out = re.split(r"Output format|All interactions", out, maxsplit=1)[0]
    return re.findall(r"^\d+\. `(\w+)`", out, flags=re.M)


class OpenAIFixture:
    def __init__(self, responder=None):
        self.requests: list[dict] = []
        self.script: list[tuple] = []
        self.responder = responder
        self._lock = threading.Lock()
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # keep test output quiet
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw or b"{}")
                except ValueError:
                    body = {}
                with fixture._lock:
                    fixture.requests.append({
                        "path": self.path,
                        "authorization": self.headers.get("Authorization"),
                        "body": body,
                    })
                    action = fixture.script.pop(0) if fixture.script else None
                if action is None:
                    action = ("ok", fixture.responder(body) if fixture.responder else "ok")
                kind, arg = action
                if kind == "sleep":
                    time.sleep(arg)
                    action = ("ok", fixture.responder(body) if fixture.responder else "late")
                    kind, arg = action
                if kind == "status":
                    payload = json.dumps({"error": {"message": f"fixture {arg}", "type": "server_error"}}).encode()
                    self.send_response(arg)
                elif kind == "garbage":
                    payload = b"<html>not json"
                    self.send_response(200)
                elif self.path.rstrip("/").endswith("/responses"):
                    payload = json.dumps(response(arg, body.get("model", "fixture"))).encode()
                    self.send_response(200)
                else:
                    payload = json.dumps(completion(arg, body.get("model", "fixture"))).encode()
                    self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                try:
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
