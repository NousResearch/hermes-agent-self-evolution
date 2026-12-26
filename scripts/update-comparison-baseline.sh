#!/usr/bin/env bash
#
# update-comparison-baseline.sh - refresh the recorded upstream tree metrics
# from a local Git commit, optionally replacing the recorded benchmark object
# or the two hardening counts. No network access and no wall-clock reads.
#
# With no optional arguments the security-hardening commit count, the
# supply-chain gate count, and the benchmark object are preserved exactly.
#
# Usage:
#   scripts/update-comparison-baseline.sh [UPSTREAM_REF]
#       [--bench-json PATH] [--benchmark-upstream-sha SHA]
#       [--security-commits N] [--supply-chain-gates N]
#
# UPSTREAM_REF defaults to the 40-hex SHA recorded in SYNC_STATE. The ref must
# already exist in this repository's object database; this script never
# fetches it. Without --bench-json the recorded benchmark object, including its
# upstream_measured_sha provenance, is preserved verbatim.

set -euo pipefail
export LC_ALL=C

PROGRAM="update-comparison-baseline.sh"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASELINE="docs/generated/upstream-baseline.json"
UPSTREAM_REF=""
BENCH_JSON=""
BENCHMARK_UPSTREAM_SHA=""
SECURITY_COMMITS=""
SUPPLY_CHAIN_GATES=""
ACTIVE_TMP=""

die() {
    printf '%s: error: %s\n' "$PROGRAM" "$*" >&2
    exit 1
}

refuse_symlink_components() {
    local rel="$1" part cur=""
    local old_ifs="$IFS"
    case "$rel" in
        /*) cur="/" ;;
    esac
    IFS='/'
    for part in $rel; do
        [ -n "$part" ] || continue
        if [ -z "$cur" ] || [ "$cur" = "/" ]; then
            cur="$cur$part"
        else
            cur="$cur/$part"
        fi
        if [ -L "$cur" ]; then
            IFS="$old_ifs"
            die "refusing symbolic link in path: $cur"
        fi
        [ -e "$cur" ] || break
    done
    IFS="$old_ifs"
}

atomic_write() {
    local src="$1" target="$2" dir tmp
    refuse_symlink_components "$target"
    dir="$(dirname "$target")"
    mkdir -p "$dir" || die "cannot create $dir"
    tmp="$(mktemp "$dir/.$(basename "$target").XXXXXX")" \
        || die "cannot create a temporary file in $dir"
    ACTIVE_TMP="$tmp"
    if ! cat "$src" >"$tmp"; then
        rm -f "$tmp"
        ACTIVE_TMP=""
        die "cannot stage $target"
    fi
    if ! chmod 0644 "$tmp"; then
        rm -f "$tmp"
        ACTIVE_TMP=""
        die "cannot set permissions on $target"
    fi
    if ! mv -f "$tmp" "$target"; then
        rm -f "$tmp"
        ACTIVE_TMP=""
        die "cannot replace $target"
    fi
    ACTIVE_TMP=""
}

usage() {
    local status="${1:-2}"
    cat >&2 <<USAGE
usage: scripts/${PROGRAM} [UPSTREAM_REF]
                          [--bench-json PATH]
                          [--benchmark-upstream-sha SHA]
                          [--security-commits N]
                          [--supply-chain-gates N]

  UPSTREAM_REF           local upstream commit (default: SYNC_STATE SHA)
  --bench-json PATH      anonymized benchmarks/bench_evolve.sh --output-json
                         result with the complete benchmark object
  --benchmark-upstream-sha SHA
                         upstream commit measured by --bench-json; required when
                         the capture lacks benchmark.upstream_measured_sha, and
                         rejected when it conflicts with the capture
  --security-commits N   replace the recorded security-hardening commit count
  --supply-chain-gates N replace the recorded supply-chain gate count
USAGE
    exit "$status"
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --bench-json)
            [ "$#" -ge 2 ] || die "--bench-json requires a path"
            BENCH_JSON="$2"
            shift 2
            ;;
        --benchmark-upstream-sha)
            [ "$#" -ge 2 ] || die "--benchmark-upstream-sha requires a SHA"
            BENCHMARK_UPSTREAM_SHA="$2"
            shift 2
            ;;
        --security-commits)
            [ "$#" -ge 2 ] || die "--security-commits requires a count"
            SECURITY_COMMITS="$2"
            shift 2
            ;;
        --supply-chain-gates)
            [ "$#" -ge 2 ] || die "--supply-chain-gates requires a count"
            SUPPLY_CHAIN_GATES="$2"
            shift 2
            ;;
        -h|--help)
            usage 0
            ;;
        -*)
            die "unknown option: $1"
            ;;
        *)
            [ -z "$UPSTREAM_REF" ] || die "only one UPSTREAM_REF may be supplied"
            UPSTREAM_REF="$1"
            shift
            ;;
    esac
done

cd "$REPO_ROOT" || die "cannot enter the repository root"
command -v git >/dev/null 2>&1 || die "git is required"
command -v python3 >/dev/null 2>&1 || die "python3 is required"
[ -f "$BASELINE" ] || die "$BASELINE is missing"
[ -f SYNC_STATE ] || die "SYNC_STATE is missing"
if [ -n "$BENCH_JSON" ]; then
    [ -f "$BENCH_JSON" ] || die "benchmark JSON not found: $BENCH_JSON"
    refuse_symlink_components "$BENCH_JSON"
fi
refuse_symlink_components "$BASELINE"
if [ -n "$BENCHMARK_UPSTREAM_SHA" ] && [ -z "$BENCH_JSON" ]; then
    die "--benchmark-upstream-sha requires --bench-json"
fi
if [ -n "$BENCHMARK_UPSTREAM_SHA" ]; then
    [[ "$BENCHMARK_UPSTREAM_SHA" =~ ^[0-9a-f]{40}$ ]] \
        || die "--benchmark-upstream-sha must be a 40-hex lowercase SHA"
fi
for pair in "security-commits:$SECURITY_COMMITS" "supply-chain-gates:$SUPPLY_CHAIN_GATES"; do
    name="${pair%%:*}"
    value="${pair#*:}"
    if [ -n "$value" ]; then
        case "$value" in
            ''|*[!0-9]*) die "--$name must be a non-negative integer" ;;
        esac
    fi
done

# SYNC_STATE is one whitespace-separated line:
#   <name> <owner/repo> <40-hex-sha> base=<owner/repo>:<branch>
[ "$(wc -l < SYNC_STATE)" -eq 1 ] || die "SYNC_STATE must be a single line"
sync_fields=()
read -r -a sync_fields < SYNC_STATE || die "SYNC_STATE is empty"
[ "${#sync_fields[@]}" -eq 4 ] \
    || die "SYNC_STATE must have 4 fields: name, repo, sha, base=repo:branch"
[ "${sync_fields[0]}" = "hermes-evolve" ] \
    || die "SYNC_STATE name must be hermes-evolve"
SYNC_REPO="${sync_fields[1]}"
SYNC_SHA="${sync_fields[2]}"
SYNC_BASE="${sync_fields[3]}"
[[ "$SYNC_REPO" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] \
    || die "SYNC_STATE must contain one valid owner/repo"
[[ "$SYNC_SHA" =~ ^[0-9a-f]{40}$ ]] \
    || die "SYNC_STATE must contain one 40-hex SHA"
case "$SYNC_BASE" in
    base=*) ;;
    *) die "SYNC_STATE field 4 must start with base= (got '$SYNC_BASE')" ;;
esac
SYNC_BASE="${SYNC_BASE#base=}"
case "$SYNC_BASE" in
    *:*) ;;
    *) die "SYNC_STATE base= value must be repo:branch (got '$SYNC_BASE')" ;;
esac
[ "${SYNC_BASE%%:*}" = "$SYNC_REPO" ] \
    || die "SYNC_STATE base repo disagrees with its owner/repo field"

if [ -z "$UPSTREAM_REF" ]; then
    UPSTREAM_REF="$SYNC_SHA"
fi

RESOLVED_SHA="$(git rev-parse --verify --end-of-options "${UPSTREAM_REF}^{commit}")" \
    || die "local upstream commit is unavailable: $UPSTREAM_REF"
[[ "$RESOLVED_SHA" =~ ^[0-9a-f]{40}$ ]] \
    || die "resolved upstream commit is not a 40-hex SHA"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/comparison-baseline.XXXXXX")"
cleanup() {
    [ -n "${ACTIVE_TMP:-}" ] && rm -f -- "$ACTIVE_TMP" || true
    rm -rf "$WORK"
}
trap cleanup EXIT INT TERM

python3 - "$RESOLVED_SHA" "$SYNC_REPO" "$BASELINE" "$BENCH_JSON" \
    "$BENCHMARK_UPSTREAM_SHA" "$SECURITY_COMMITS" "$SUPPLY_CHAIN_GATES" \
    "$WORK/upstream-baseline.json" <<'PY_BASELINE'
import json
import math
import re
import subprocess
import sys

(
    resolved_sha,
    sync_repo,
    baseline_path,
    bench_path,
    benchmark_upstream_sha,
    security_override,
    supply_override,
    output_path,
) = sys.argv[1:]


def fail(message):
    raise SystemExit(f"update-comparison-baseline.sh: error: {message}")


def load_json(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        fail(f"cannot read valid JSON from {path}: {error}")


def is_int(value):
    return type(value) is int


def is_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def line_count(data):
    if not data or b"\0" in data:
        return 0
    return data.count(b"\n") + (0 if data.endswith(b"\n") else 1)


def git_bytes(*args):
    completed = subprocess.run(
        ["git", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", "replace").strip().splitlines()
        suffix = f": {detail[0]}" if detail else ""
        fail(f"git {' '.join(args)} failed{suffix}")
    return completed.stdout


baseline = load_json(baseline_path)
if not isinstance(baseline, dict) or baseline.get("upstream_repo") != sync_repo:
    fail(f"{baseline_path} is not an object for {sync_repo}")

listing = git_bytes("ls-tree", "-r", "-z", "--long", resolved_sha)
entries = []
seen = set()
for record in listing.split(b"\0"):
    if not record:
        continue
    try:
        metadata, path = record.split(b"\t", 1)
        mode, object_type, object_sha, size = metadata.split()
    except ValueError:
        fail("git ls-tree returned a malformed record")
    if object_type != b"blob":
        continue
    if path in seen:
        fail("git ls-tree returned a duplicate path")
    seen.add(path)
    if not re.fullmatch(rb"[0-9a-f]{40}", object_sha) or not size.isdigit():
        fail("git ls-tree returned a malformed blob identity or size")
    entries.append((object_sha.decode("ascii"), int(size), path))
if not entries:
    fail("the upstream commit contains no blobs")

source_suffixes = {
    "bash", "c", "cc", "cjs", "cpp", "cs", "css", "cxx", "fish", "go",
    "h", "hpp", "html", "java", "js", "json", "jsonl", "jsx", "kt",
    "kts", "lua", "m", "mjs", "mm", "php", "pl", "pm", "py", "r", "rb",
    "rs", "scala", "scss", "sh", "sql", "svelte", "swift", "toml", "ts",
    "tsx", "vue", "yaml", "yml", "zsh",
}

tracked_lines = code_lines = tracked_bytes = 0
py_files = py_lines = runtime_py_files = 0
forbid_crates = 0
pyproject = None

reader = subprocess.Popen(
    ["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
)
try:
    for object_sha, expected_size, path in entries:
        reader.stdin.write(object_sha.encode("ascii") + b"\n")
        reader.stdin.flush()
        header = reader.stdout.readline().rstrip(b"\n").split(b" ")
        if len(header) != 3 or header[1] != b"blob":
            fail("git cat-file returned a malformed response")
        if header[0].decode("ascii", "strict") != object_sha or not header[2].isdigit():
            fail("git cat-file returned an unexpected blob")
        size = int(header[2])
        if size != expected_size:
            fail("blob size changed while reading the pinned upstream tree")
        data = reader.stdout.read(size)
        terminator = reader.stdout.read(1)
        if len(data) != size or terminator != b"\n":
            fail("truncated git cat-file response")
        tracked_bytes += size
        lines = line_count(data)
        tracked_lines += lines
        suffix = path.rsplit(b".", 1)[-1].decode("ascii", "ignore").lower() if b"." in path else ""
        if suffix in source_suffixes:
            code_lines += lines
        if suffix == "py":
            py_files += 1
            py_lines += lines
            if path.startswith(b"evolution/"):
                runtime_py_files += 1
        if (
            re.fullmatch(rb"crates/[^/]+/src/lib\.rs", path) or path == b"src/main.rs"
        ) and b"#![forbid(unsafe_code)]" in data:
            forbid_crates += 1
        if path == b"pyproject.toml":
            pyproject = data
finally:
    if reader.stdin:
        reader.stdin.close()
    if reader.stdout:
        reader.stdout.close()
    status = reader.wait()
if status != 0:
    fail(f"git cat-file exited with status {status}")

if pyproject is None:
    fail("the pinned upstream commit has no pyproject.toml")
try:
    import tomllib
except ImportError:
    fail("python3.11 or newer is required for stdlib tomllib")
try:
    document = tomllib.loads(pyproject.decode("utf-8"))
except (UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
    fail(f"cannot parse pyproject.toml at the pinned commit: {error}")
project = document.get("project")
dependencies = project.get("dependencies") if isinstance(project, dict) else None
if not isinstance(dependencies, list) or not all(
    isinstance(item, str) for item in dependencies
):
    fail("pyproject.toml [project] dependencies must be an array of strings")
py_runtime_deps = len(dependencies)

baseline.update(
    upstream_sha=resolved_sha,
    upstream_tracked_lines=tracked_lines,
    upstream_code_lines=code_lines,
    upstream_tracked_files=len(entries),
    upstream_tracked_bytes=tracked_bytes,
    upstream_py_files=py_files,
    upstream_runtime_py_files=runtime_py_files,
    upstream_py_lines=py_lines,
    upstream_py_runtime_deps=py_runtime_deps,
    upstream_forbid_unsafe_crates=forbid_crates,
)

if security_override:
    baseline["security_hardening_commits"] = int(security_override)
if supply_override:
    baseline["supply_chain_gates"] = int(supply_override)

benchmark_keys = [
    "measured_commit", "upstream_measured_sha", "os", "arch", "cpu_count",
    "runs", "warmup",
    "rust_binary_bytes", "rust_help_median_ms", "rust_help_min_ms",
    "rust_help_max_ms", "upstream_help_median_ms", "upstream_help_min_ms",
    "upstream_help_max_ms", "rust_patch_union_median_ms",
    "upstream_patch_union_median_ms", "rust_continuation_median_ms",
    "upstream_continuation_median_ms", "rust_peak_rss_kib",
    "upstream_peak_rss_kib",
]
capture_benchmark_keys = [
    key for key in benchmark_keys if key != "upstream_measured_sha"
]

if bench_path:
    capture = load_json(bench_path)
    if (
        not isinstance(capture, dict)
        or set(capture) != {"schema_version", "benchmark"}
        or not is_int(capture.get("schema_version"))
        or capture.get("schema_version") != 1
        or not isinstance(capture.get("benchmark"), dict)
    ):
        fail("benchmark JSON must be an anonymized schema_version 1 capture")
    benchmark = dict(capture["benchmark"])
    if set(benchmark) not in (
        set(capture_benchmark_keys),
        set(benchmark_keys),
    ):
        fail("benchmark JSON object does not carry the complete benchmark keys")
    capture_upstream_sha = benchmark.get("upstream_measured_sha")
    if capture_upstream_sha is not None:
        if not isinstance(capture_upstream_sha, str) or not re.fullmatch(
            r"[0-9a-f]{40}", capture_upstream_sha
        ):
            fail(
                "benchmark.upstream_measured_sha must be a 40-hex lowercase commit"
            )
        if benchmark_upstream_sha and benchmark_upstream_sha != capture_upstream_sha:
            fail(
                "capture upstream_measured_sha disagrees with "
                "--benchmark-upstream-sha"
            )
        effective_upstream_sha = capture_upstream_sha
    else:
        if not benchmark_upstream_sha:
            fail(
                "--bench-json lacks benchmark.upstream_measured_sha; pass "
                "--benchmark-upstream-sha SHA or recapture with "
                "bench_evolve.sh --upstream-sha"
            )
        effective_upstream_sha = benchmark_upstream_sha
    if not re.fullmatch(r"[0-9a-f]{40}", effective_upstream_sha):
        fail("benchmark upstream SHA must be a 40-hex lowercase commit")
    benchmark["upstream_measured_sha"] = effective_upstream_sha
else:
    benchmark = baseline.get("benchmark")
    if not isinstance(benchmark, dict):
        fail("the existing baseline has no benchmark object to preserve")
    benchmark = dict(benchmark)

if set(benchmark) != set(benchmark_keys):
    fail("benchmark object keys are missing or unknown")

for key in ("measured_commit", "upstream_measured_sha", "os", "arch"):
    if not isinstance(benchmark[key], str) or not benchmark[key]:
        fail(f"benchmark.{key} must be a non-empty string")
if not re.fullmatch(r"[0-9a-f]{40}", benchmark["measured_commit"]):
    fail("benchmark.measured_commit must be a 40-hex commit")
if not re.fullmatch(r"[0-9a-f]{40}", benchmark["upstream_measured_sha"]):
    fail("benchmark.upstream_measured_sha must be a 40-hex commit")
for key in ("cpu_count", "runs", "warmup", "rust_binary_bytes", "rust_peak_rss_kib", "upstream_peak_rss_kib"):
    if not is_int(benchmark[key]) or benchmark[key] < 0:
        fail(f"benchmark.{key} must be a non-negative integer")
for key in ("cpu_count", "runs", "rust_binary_bytes", "rust_peak_rss_kib", "upstream_peak_rss_kib"):
    if benchmark[key] < 1:
        fail(f"benchmark.{key} must be positive")
for key in (
    "rust_help_median_ms", "rust_help_min_ms", "rust_help_max_ms",
    "upstream_help_median_ms", "upstream_help_min_ms", "upstream_help_max_ms",
    "rust_patch_union_median_ms", "upstream_patch_union_median_ms",
    "rust_continuation_median_ms", "upstream_continuation_median_ms",
):
    if not is_number(benchmark[key]):
        fail(f"benchmark.{key} must be positive")
for prefix in ("rust", "upstream"):
    if not (
        benchmark[f"{prefix}_help_min_ms"]
        <= benchmark[f"{prefix}_help_median_ms"]
        <= benchmark[f"{prefix}_help_max_ms"]
    ):
        fail(f"benchmark {prefix} help min/median/max ordering is invalid")

ordered_root = [
    "schema_version", "upstream_repo", "upstream_sha", "upstream_tracked_lines",
    "upstream_code_lines", "upstream_tracked_files", "upstream_tracked_bytes",
    "upstream_py_files", "upstream_runtime_py_files", "upstream_py_lines",
    "upstream_py_runtime_deps", "upstream_forbid_unsafe_crates",
    "security_hardening_commits", "supply_chain_gates", "benchmark",
]
if set(baseline) != set(ordered_root):
    fail("the resulting baseline schema is incomplete or contains unknown fields")
if not is_int(baseline["schema_version"]) or baseline["schema_version"] != 1:
    fail("the resulting baseline schema_version must be the integer 1")
if baseline["upstream_sha"] != resolved_sha:
    fail("the resulting baseline identity is invalid")
if baseline["upstream_repo"] != sync_repo:
    fail("the resulting baseline upstream_repo is invalid")
for key in ordered_root:
    if key in {"schema_version", "upstream_repo", "upstream_sha", "benchmark"}:
        continue
    if not is_int(baseline[key]) or baseline[key] < 0:
        fail(f"the resulting {key} must be a non-negative integer")
for key in (
    "upstream_tracked_lines", "upstream_code_lines", "upstream_tracked_files",
    "upstream_tracked_bytes", "upstream_py_files", "upstream_runtime_py_files",
    "upstream_py_lines",
):
    if baseline[key] < 1:
        fail(f"the resulting {key} must be positive")
if baseline["upstream_code_lines"] > baseline["upstream_tracked_lines"]:
    fail("upstream code lines cannot exceed tracked text lines")

output = {key: baseline[key] for key in ordered_root}
output["benchmark"] = {key: benchmark[key] for key in benchmark_keys}
with open(output_path, "w", encoding="utf-8", newline="\n") as handle:
    json.dump(output, handle, ensure_ascii=False, indent=2)
    handle.write("\n")
PY_BASELINE

atomic_write "$WORK/upstream-baseline.json" "$BASELINE"
printf 'updated: %s (upstream %s)\n' "$BASELINE" "$RESOLVED_SHA"
