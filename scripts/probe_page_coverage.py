"""Trusted synthetic fixture only. Run in a fresh, isolated Linux Hermes worker."""
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading

from tools import code_execution_tool as execution, code_kernel as kernel
from tools.code_execution_rpc import dispatch_sandbox_call


def digest(text):
    return sha256(text.encode()).hexdigest()


def measure(root):
    # Common prefix longer than the host log preview; first pages also share bytes.
    sources = {"a": "same\ntext\nthird\nfourth", "b": "same\ntext\nfifth\nsixth"}
    paths = {key: str(root / ("x" * 90 + key)) for key in sources}
    ids = {v: k for k, v in paths.items()}
    for key, text in sources.items():
        Path(paths[key]).write_text(text, encoding="utf-8")
    snapshot = digest(json.dumps(sources, sort_keys=True))
    required = [[key, i + 1, digest("\n".join(text.splitlines()[i:i + 2]))]
                for key, text in sources.items() for i in (0, 2)]
    cells = []
    reads = []

    def record(frame, event, result):
        if event == "return" and frame.f_code is dispatch_sandbox_call.__code__:
            args = frame.f_locals["tool_args"]
            try:
                data = json.loads(result)
            except (TypeError, ValueError):
                data = {"error": True}
            if not isinstance(data, dict):
                data = {"error": True}
            payload = None if data.get("error") or "text" not in data else digest(data["text"])
            reads.append([ids[args["path"]], args["offset"], payload])

    if kernel._KERNELS or threading.getprofile() is not None:
        raise RuntimeError("requires fresh worker")
    threading.setprofile(record)
    try:
        for i, code in enumerate([
            f"from hermes_tools import read_file as read\npaths={paths!r}\n"
            "def get(k,n): return read(paths[k],offset=n,limit=2)\n"
            "get('b',3); get('a',1); get('a',1); get('b',1)",
            "get('a',3); raise ValueError('after delivery')",
        ]):
            reads.clear()
            result = json.loads(execution.execute_code(
                code, session_id="pages", task_id="pages", enabled_tools=["read_file"]))
            owner, = kernel._KERNELS.values()
            log = owner.tool_call_log[owner.cell_log_start:]
            if (result["status"] != ("error" if i else "success")
                    or result["kernel"]["reused"] != bool(i)
                    or [r["tool"] for r in log] != ["read_file"] * len(reads)
                    or len(reads) != result["tool_calls_made"]):
                raise RuntimeError("unexpected cell or incomplete capture")
            cells.append(dict(snapshot=snapshot, dispatched=len(log), reads=reads.copy()))
    finally:
        kernel.shutdown_all_kernels()
        threading.setprofile(None)
    return dict(snapshot=snapshot, required=required, cells=cells)


if __name__ == "__main__":
    if (os.getuid() == 0 or not os.statvfs("/").f_flag & os.ST_RDONLY
            or os.listdir("/sys/class/net") != ["lo"]):
        raise SystemExit("requires non-root read-only isolated worker without networking")
    with TemporaryDirectory(dir=Path.cwd()) as tmp:
        print(json.dumps(measure(Path(tmp))))
