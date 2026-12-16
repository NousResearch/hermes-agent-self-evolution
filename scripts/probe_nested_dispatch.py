"""Run only in a fresh isolated local worker with a trusted Hermes checkout."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tools import code_execution_tool as execution, code_kernel as kernel


def measure():
    if kernel._KERNELS:
        raise RuntimeError("requires an empty kernel registry")
    with TemporaryDirectory(dir=Path.cwd()) as work:
        path = Path(work) / "fixture.txt"
        path.write_text("lemon", encoding="utf-8")
        cells = [
            ("seed", f"from hermes_tools import read_file, search_files; f={str(path)!r}; "
                     "fetch=read_file; assert fetch(f)['text']=='lemon'"),
            ("define", "def view(): return read_file(f)['text']"),
            ("invoke", "assert [view() for i in range(2)]==['lemon','lemon']"),
            ("shadow", f"read_file=lambda _: None; read_file(f); search_files('lemon', path={work!r})"),
            ("late_error", "fetch(f); raise ValueError('after dispatch')"),
            ("reset", "print('fetch' in globals())"),
        ]
        rows = []
        try:
            for label, code in cells:
                result = json.loads(execution.execute_code(
                    code, session_id="probe", task_id="probe", reset=label == "reset",
                    enabled_tools=["read_file", "search_files"],
                ))
                if label == "reset" and result.get("output", "").strip() != "False":
                    raise RuntimeError("reset did not clear bindings")
                owner, = kernel._KERNELS.values()
                log = owner.tool_call_log[owner.cell_log_start:]
                rows.append([label, result["status"], result["kernel"]["reused"],
                             result["tool_calls_made"], [row["tool"] for row in log]])
        finally:
            kernel.shutdown_all_kernels()
    return rows


if __name__ == "__main__":
    print(json.dumps(measure()))
