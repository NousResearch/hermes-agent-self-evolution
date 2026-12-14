"""Explicit opt-in for local diagnostics. No automatic remote fallback."""
import os


LOCAL_MODELS = ("nemotron-3-super:latest", "qwen4:35b")


def local_probe_model() -> str:
    model = os.environ.get("EVOLUTION_LOCAL_MODEL")
    if model not in LOCAL_MODELS:
        raise ValueError(f"Set EVOLUTION_LOCAL_MODEL to a locally provisioned tag in {LOCAL_MODELS}")
    return model
