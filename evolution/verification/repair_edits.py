"""Collect existing agent Python edits from a stopped, isolated trial."""
from collections import Counter
from pathlib import Path
import stat


def _files(root):
    if not stat.S_ISDIR(root.lstat().st_mode):
        raise ValueError("expected a directory")
    result = {}
    pending = [root]
    while pending:
        for path in pending.pop().iterdir():
            if path == root / ".git":
                continue
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                pending.append(path)
            else:
                result[path.relative_to(root)] = mode
    return result


def collect(work: Path, snapshot: Path, *, allowed_files=None) -> dict:
    """Compare final files against a trusted snapshot, not worker Git state."""
    try:
        before, after = _files(snapshot), _files(work)
        if not before or not all(stat.S_ISREG(mode) for mode in before.values()):
            raise ValueError("expected regular source files")
    except (OSError, ValueError):
        return {"eligible": False, "count": None, "rejected": {"inventory": 1}}
    if allowed_files is not None:
        allowed_files = _scope(allowed_files, before)
    try:
        return _compare(work, snapshot, before, after, allowed_files)
    except OSError:
        return {"eligible": False, "count": None, "rejected": {"inventory": 1}}


def _scope(names, before):
    if not isinstance(names, (set, frozenset)) or not names:
        raise ValueError("allowed_files must be a nonempty set of source names")
    scope = frozenset(names)
    if not scope <= {p.as_posix() for p in before if p.suffix == ".py"}:
        raise ValueError("allowed_files must name existing Python files in the snapshot")
    return scope


def _compare(work, snapshot, before, after, allowed_files):
    rejected = Counter()
    patches = {}
    for path in sorted(before.keys() | after.keys()):
        allowed = (path.parts[0] == "agent" and path.suffix == ".py" if allowed_files is None
                   else path.as_posix() in allowed_files)
        if path in after and stat.S_ISLNK(after[path]):
            rejected["link"] += 1
        elif path in after and not stat.S_ISREG(after[path]):
            rejected["special"] += 1
        elif path not in after:
            rejected["deleted"] += 1
        elif path not in before and path.parent.name == "__pycache__" and path.suffix == ".pyc":
            rejected["cache_path"] += 1
        elif path not in before:
            rejected["new" if allowed else "outside"] += 1
        elif (after[path] ^ before[path]) & 0o111:
            rejected["mode"] += 1
        elif (work / path).stat().st_size > 1_000_000:
            rejected["oversize"] += 1
        else:
            data = (work / path).read_bytes()
            if data == (snapshot / path).read_bytes():
                continue
            if not allowed:
                rejected["outside"] += 1
            else:
                try:
                    patches[path.as_posix()] = data.decode("utf8")
                except UnicodeDecodeError:
                    rejected["encoding"] += 1
    if rejected:
        return {"eligible": False, "count": len(patches) + sum(rejected.values()),
                "rejected": dict(rejected)}
    if not patches:
        return {"eligible": False, "count": 0, "rejected": {"unchanged": 1}}
    return {"eligible": True, "count": len(patches), "patches": patches}