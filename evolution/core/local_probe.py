"""Explicit opt-in for local diagnostics. No automatic remote fallback."""
import http.client
import json
import os


LOCAL_MODELS = ("nemotron-3-super:latest", "qwen4:35b")


def local_probe_model() -> str:
    model = os.environ.get("EVOLUTION_LOCAL_MODEL")
    if model not in LOCAL_MODELS:
        raise ValueError(f"Set EVOLUTION_LOCAL_MODEL to a locally provisioned tag in {LOCAL_MODELS}")
    return model


def local_chat(packet: dict, *, timeout: int = 120) -> dict:
    """One loopback request. Only a complete single decision can be scored."""
    if packet.get("model") != local_probe_model() or packet.get("stream") is not False:
        raise ValueError("Expected the configured local model and a non-streaming request")
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=timeout)
    try:
        conn.request("POST", "/api/chat", json.dumps(packet).encode(), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"local Ollama returned HTTP {response.status}")
        data = json.loads(response.read())
    finally:
        conn.close()
    if not isinstance(data, dict) or data.get("model") != packet["model"]:
        raise ValueError("local probe returned a different or missing model")
    message = data.get("message")
    text = message.get("content") if isinstance(message, dict) else None
    if (data.get("done") is not True or data.get("done_reason") != "stop"
            or not isinstance(text, str) or not text.strip()):
        raise ValueError("incomplete model decision")
    return data
