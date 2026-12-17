"""Compare trusted pytest snapshots; a match does not authorize skipping tests."""
import re

from .order_equivalence import _check_inventory, _validate


def check(report, collection):
    failures = _validate(report)
    if report.get("collect_only") is not False or collection.get("collect_only") is not True:
        raise ValueError("expected a run followed by a collect-only snapshot")
    if (collection.get("source_unchanged") is not True or type(collection.get("exit")) is not int
            or collection["exit"] != 0 or collection.get("nodes") != {}
            or any(collection.get(k) != [] for k in ("covered", "failed", "execution_order"))):
        raise ValueError("expected successful collection without test calls")
    for row in (report, collection):
        if type(row["unbound_runtime_imports"]) is not int or row["unbound_runtime_imports"] < 0:
            raise ValueError("expected nonnegative runtime import count")
        for key in ("source_sha256", "source_path_sha256", "inputs_sha256", "invocation_sha256",
                    "conftest_sha256", "imports_sha256"):
            if not re.fullmatch("[0-9a-f]{64}", row[key]):
                raise ValueError("missing or malformed digest")
        order = row["collection_order"]
        if (not isinstance(order, list) or not order or not all(isinstance(n, str) and n.strip() for n in order)
                or len(set(order)) != len(order) or not row.get("runtime")):
            raise ValueError("expected complete ordered inventory")
        _check_inventory(dict(row, nodes=dict.fromkeys(order)))
    _check_inventory(report)
    fields = ("source_path_sha256", "source_sha256", "inputs_sha256", "runtime", "test_files",
              "collection_order", "invocation_sha256", "conftest_sha256", "imports_sha256")
    changed = [k for k in fields if report[k] != collection[k]]
    if report["execution_order"] != report["collection_order"]:
        changed.append("execution_order")
    unbound = report["unbound_runtime_imports"] + collection["unbound_runtime_imports"]
    hold = changed or failures or not report["covered"] or unbound
    return dict(decision="hold" if hold else "declared_match_only", unbound_runtime_imports=unbound,
                changed=changed, failed=len(failures), covered=len(report["covered"]))
