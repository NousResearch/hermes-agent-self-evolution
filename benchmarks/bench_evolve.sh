#!/usr/bin/env bash
#
# bench_evolve.sh - reproducible, same-host measurements for an evolve release
# binary and the pinned upstream Python toolkit.
#
# Measured back-to-back in one invocation on the same host:
#   - help:         <binary> --help
#                   python3 -m evolution.verification --help
#   - patch_union:  <binary> verify patch-union examples/patch-union/preserved.json
#                   python3 -m evolution.verification patch-union <dir>/examples/patch-union/preserved.json
#   - continuation: <binary> continuation verify
#                   python3 -m evolution.continuation verify
#
# Every target uses one fresh child process per sample, wall time from
# time.perf_counter, and per-child POSIX os.wait4 ru_maxrss (Linux KiB; macOS
# bytes converted to KiB). Peak RSS is recorded for the continuation runs of
# the Rust binary and the upstream toolkit separately.
#
# Usage:
#   benchmarks/bench_evolve.sh --binary PATH [--upstream-dir DIR]
#                              [--upstream-sha SHA] [--runs N] [--warmup N]
#                              [--output-json PATH]
#   benchmarks/bench_evolve.sh --self-test
#
# --upstream-dir is optional. When it is omitted, only the Rust primary
# measurements run and the JSON document omits the upstream fields; supply it
# to capture the complete benchmark object that refreshes the recorded
# baseline. --upstream-sha pins the measured upstream commit explicitly; when
# it is omitted and --upstream-dir is itself the top-level of a git checkout,
# the script records its HEAD instead. The resolved or explicit SHA is emitted
# as benchmark.upstream_measured_sha in --output-json.
#
# Requires python3 (stdlib time.perf_counter, shlex, statistics, and os.wait4
# on POSIX).

set -euo pipefail
export LC_ALL=C

PROGRAM="bench_evolve.sh"
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
REPO_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)"

BINARY=""
UPSTREAM_DIR=""
UPSTREAM_SHA=""
RUNS=25
WARMUP=3
OUTPUT_JSON=""
SELF_TEST=0

usage() {
    local code="${1:-2}"
    local fd=2
    if [ "$code" -eq 0 ]; then
        fd=1
    fi
    cat >&"$fd" <<USAGE
usage: ${PROGRAM} --binary <path> [--upstream-dir DIR] [--upstream-sha SHA]
                  [--runs N] [--warmup N] [--output-json PATH]
       ${PROGRAM} --self-test
  --binary PATH        evolve release binary to measure (required)
  --upstream-dir DIR   pinned upstream toolkit checkout for the matched
                       Python commands (optional; Rust-only when omitted)
  --upstream-sha SHA   explicit 40-hex lowercase upstream commit measured with
                       --upstream-dir (auto-detected from its git HEAD when
                       omitted; required with --upstream-dir for archives)
  --runs N             measured runs per target (default 25)
  --warmup N           unmeasured warm-up runs per target (default 3)
  --output-json PATH   write pretty-printed anonymized JSON results to PATH
  --self-test          run fast offline self-tests
  -h, --help           show this help and exit
USAGE
    exit "$code"
}

parse_args() {
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --binary)
                [ "$#" -ge 2 ] || { echo "${PROGRAM}: --binary requires a path" >&2; usage 2; }
                BINARY="$2"
                shift 2
                ;;
            --upstream-dir)
                [ "$#" -ge 2 ] || { echo "${PROGRAM}: --upstream-dir requires a path" >&2; usage 2; }
                UPSTREAM_DIR="$2"
                shift 2
                ;;
            --upstream-sha)
                [ "$#" -ge 2 ] || { echo "${PROGRAM}: --upstream-sha requires a SHA" >&2; usage 2; }
                UPSTREAM_SHA="$2"
                shift 2
                ;;
            --runs)
                [ "$#" -ge 2 ] || { echo "${PROGRAM}: --runs requires a value" >&2; usage 2; }
                RUNS="$2"
                shift 2
                ;;
            --warmup)
                [ "$#" -ge 2 ] || { echo "${PROGRAM}: --warmup requires a value" >&2; usage 2; }
                WARMUP="$2"
                shift 2
                ;;
            --output-json)
                [ "$#" -ge 2 ] || { echo "${PROGRAM}: --output-json requires a path" >&2; usage 2; }
                OUTPUT_JSON="$2"
                shift 2
                ;;
            --self-test)
                SELF_TEST=1
                shift
                ;;
            -h|--help)
                usage 0
                ;;
            *)
                echo "${PROGRAM}: unknown argument: $1" >&2
                usage 2
                ;;
        esac
    done
}

measure_all() {
    python3 - "$BINARY" "$UPSTREAM_DIR" "$RUNS" "$WARMUP" "$REPO_ROOT" \
        "$UPSTREAM_SHA" <<'PY_MEASURE'
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time

PROGRAM = "bench_evolve.sh"


def fail(message, code):
    print(f"{PROGRAM}: {message}", file=sys.stderr)
    raise SystemExit(code)


def exit_code_from_status(status):
    if hasattr(os, "waitstatus_to_exitcode"):
        return os.waitstatus_to_exitcode(status)
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status)
    if os.WIFSIGNALED(status):
        return -os.WTERMSIG(status)
    return 1


def rss_to_kib(raw_maxrss):
    if sys.platform == "darwin":
        return raw_maxrss / 1024.0
    return float(raw_maxrss)


def probe_once(argv, env, cwd, label):
    try:
        completed = subprocess.run(
            argv,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            cwd=cwd,
            shell=False,
        )
    except OSError as exc:
        fail(f"cannot execute {label} ({argv[0]!r}): {exc}", 1)
    if completed.returncode != 0:
        fail(f"{label} exited with status {completed.returncode}", 1)


def measure_once(argv, env, cwd):
    started = time.perf_counter()
    try:
        proc = subprocess.Popen(
            argv,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            cwd=cwd,
            shell=False,
        )
    except OSError as exc:
        fail(f"cannot execute {argv[0]!r}: {exc}", 1)

    if hasattr(os, "wait4"):
        try:
            _, status, usage = os.wait4(proc.pid, 0)
        except OSError as exc:
            try:
                proc.kill()
                proc.wait()
            except OSError:
                pass
            fail(f"wait4 failed for {argv[0]!r}: {exc}", 1)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        exit_code = exit_code_from_status(status)
        proc.returncode = exit_code
        if exit_code != 0:
            fail(f"child {argv[0]!r} exited with status {exit_code}", 1)
        rss_kib = rss_to_kib(usage.ru_maxrss)
    else:
        try:
            exit_code = proc.wait()
        except OSError as exc:
            fail(f"cannot wait for {argv[0]!r}: {exc}", 1)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if exit_code != 0:
            fail(f"child {argv[0]!r} exited with status {exit_code}", 1)
        import resource
        rss_kib = rss_to_kib(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)

    return elapsed_ms, rss_kib


def measure_series(label, argv, env, cwd, runs, warmup):
    probe_once(argv, env, cwd, label)
    samples = []
    peak_rss_kib = 0.0
    for iteration in range(warmup + runs):
        elapsed_ms, rss_kib = measure_once(argv, env, cwd)
        if iteration >= warmup:
            samples.append(elapsed_ms)
            if rss_kib > peak_rss_kib:
                peak_rss_kib = rss_kib
    return {
        "median": round(statistics.median(samples), 3),
        "min": round(min(samples), 3),
        "max": round(max(samples), 3),
        "runs": len(samples),
        "peak_rss_kib": int(round(peak_rss_kib)),
    }


def with_pythonpath(upstream_dir):
    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    if existing:
        env["PYTHONPATH"] = upstream_dir + os.pathsep + existing
    else:
        env["PYTHONPATH"] = upstream_dir
    return env


def collect_commit(repo_root):
    try:
        completed = subprocess.run(
            ["git", "-C", repo_root, "rev-parse", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            errors="replace",
            shell=False,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    sha = completed.stdout.strip()
    if re.fullmatch(r"[0-9a-f]{40,64}", sha):
        return sha
    return None


def main():
    binary = sys.argv[1]
    upstream_dir = sys.argv[2]
    try:
        runs = int(sys.argv[3])
        warmup = int(sys.argv[4])
    except ValueError:
        fail("--runs and --warmup must be integers", 2)
    repo_root = sys.argv[5]
    upstream_sha = sys.argv[6]

    if runs < 1:
        fail("--runs must be >= 1", 2)
    if warmup < 0:
        fail("--warmup must be >= 0", 2)

    try:
        binary_bytes = os.path.getsize(binary)
    except OSError as exc:
        fail(f"cannot stat binary {binary!r}: {exc}", 1)

    rust_env = dict(os.environ)
    upstream_env = with_pythonpath(upstream_dir) if upstream_dir else None

    help_argv = [binary, "--help"]
    patch_argv = [
        binary,
        "verify",
        "patch-union",
        "examples/patch-union/preserved.json",
    ]
    continuation_argv = [binary, "continuation", "verify"]

    rust_help = measure_series("rust help", help_argv, rust_env, repo_root, runs, warmup)
    rust_patch = measure_series("rust patch-union", patch_argv, rust_env, repo_root, runs, warmup)
    rust_continuation = measure_series(
        "rust continuation", continuation_argv, rust_env, repo_root, runs, warmup
    )

    benchmark = {
        "os": platform.system() or "unknown",
        "arch": platform.machine() or "unknown",
        "cpu_count": os.cpu_count() or 0,
        "runs": runs,
        "warmup": warmup,
        "rust_binary_bytes": binary_bytes,
        "rust_help_median_ms": rust_help["median"],
        "rust_help_min_ms": rust_help["min"],
        "rust_help_max_ms": rust_help["max"],
        "rust_patch_union_median_ms": rust_patch["median"],
        "rust_continuation_median_ms": rust_continuation["median"],
        "rust_peak_rss_kib": rust_continuation["peak_rss_kib"],
    }
    commit = collect_commit(repo_root)
    if commit is not None:
        benchmark["measured_commit"] = commit

    if upstream_dir:
        upstream_help_argv = ["python3", "-m", "evolution.verification", "--help"]
        upstream_patch_argv = [
            "python3",
            "-m",
            "evolution.verification",
            "patch-union",
            os.path.join(upstream_dir, "examples/patch-union/preserved.json"),
        ]
        upstream_continuation_argv = ["python3", "-m", "evolution.continuation", "verify"]
        upstream_help = measure_series(
            "upstream help",
            upstream_help_argv,
            upstream_env,
            upstream_dir,
            runs,
            warmup,
        )
        upstream_patch = measure_series(
            "upstream patch-union",
            upstream_patch_argv,
            upstream_env,
            upstream_dir,
            runs,
            warmup,
        )
        upstream_continuation = measure_series(
            "upstream continuation",
            upstream_continuation_argv,
            upstream_env,
            upstream_dir,
            runs,
            warmup,
        )
        benchmark.update(
            {
                "upstream_help_median_ms": upstream_help["median"],
                "upstream_help_min_ms": upstream_help["min"],
                "upstream_help_max_ms": upstream_help["max"],
                "upstream_patch_union_median_ms": upstream_patch["median"],
                "upstream_continuation_median_ms": upstream_continuation["median"],
                "upstream_peak_rss_kib": upstream_continuation["peak_rss_kib"],
            }
        )
        if upstream_sha:
            benchmark["upstream_measured_sha"] = upstream_sha

    document = {"schema_version": 1, "benchmark": benchmark}
    print(json.dumps(document, separators=(",", ":")))


if __name__ == "__main__":
    main()
PY_MEASURE
}

write_output_json() {
    local path="$1"
    local measurement="$2"
    python3 - "$path" "$measurement" <<'PY_OUTPUT'
import json
import sys

path = sys.argv[1]
try:
    document = json.loads(sys.argv[2])
except ValueError as exc:
    print(f"bench_evolve.sh: internal JSON error: {exc}", file=sys.stderr)
    raise SystemExit(1)
text = json.dumps(document, indent=2, sort_keys=True) + "\n"
try:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
except OSError as exc:
    print(f"bench_evolve.sh: cannot write --output-json {path}: {exc}", file=sys.stderr)
    raise SystemExit(1)
PY_OUTPUT
}

print_report() {
    local measurement="$1"
    python3 - "$measurement" <<'PY_REPORT'
import json
import sys

document = json.loads(sys.argv[1])
benchmark = document["benchmark"]

print(f"binary size:        {benchmark['rust_binary_bytes']} bytes")
print(
    "rust help:          median "
    f"{benchmark['rust_help_median_ms']} ms "
    f"(min {benchmark['rust_help_min_ms']} ms, "
    f"max {benchmark['rust_help_max_ms']} ms)"
)
print(f"rust patch-union:   median {benchmark['rust_patch_union_median_ms']} ms")
print(
    "rust continuation:  median "
    f"{benchmark['rust_continuation_median_ms']} ms, "
    f"peak RSS {benchmark['rust_peak_rss_kib']} KiB"
)
if "upstream_help_median_ms" in benchmark:
    print(
        "upstream help:      median "
        f"{benchmark['upstream_help_median_ms']} ms "
        f"(min {benchmark['upstream_help_min_ms']} ms, "
        f"max {benchmark['upstream_help_max_ms']} ms)"
    )
    print(
        f"upstream patch-union: median "
        f"{benchmark['upstream_patch_union_median_ms']} ms"
    )
    print(
        "upstream continuation: median "
        f"{benchmark['upstream_continuation_median_ms']} ms, "
        f"peak RSS {benchmark['upstream_peak_rss_kib']} KiB"
    )
print(f"runs / warmup:      {benchmark['runs']} / {benchmark['warmup']}")
PY_REPORT
}

SELF_TEST_TMP=""

cleanup_self_test() {
    if [ -n "${SELF_TEST_TMP:-}" ] && [ -d "$SELF_TEST_TMP" ]; then
        rm -rf "$SELF_TEST_TMP"
    fi
}

self_test() {
    SELF_TEST_TMP="$(mktemp -d "${TMPDIR:-/tmp}/bench-evolve.XXXXXX")"
    trap cleanup_self_test EXIT

    local tmp="$SELF_TEST_TMP"
    local failures=0
    local ran=0

    cat > "$tmp/evolve-stub" <<'STUB'
#!/usr/bin/env python3
import sys

args = sys.argv[1:]
if "--help" in args:
    print("evolve-stub 1.0.0")
    raise SystemExit(0)
if args[:2] == ["verify", "patch-union"]:
    print('{"hold": false}')
    raise SystemExit(0)
if args[:2] == ["continuation", "verify"]:
    print("continuation ok")
    raise SystemExit(0)
print("evolve-stub: unsupported arguments", file=sys.stderr)
raise SystemExit(2)
STUB

    mkdir -p \
        "$tmp/upstream/evolution/verification" \
        "$tmp/upstream/evolution/continuation" \
        "$tmp/upstream/examples/patch-union"
    : > "$tmp/upstream/evolution/__init__.py"
    : > "$tmp/upstream/evolution/verification/__init__.py"
    : > "$tmp/upstream/evolution/continuation/__init__.py"
    cat > "$tmp/upstream/evolution/verification/__main__.py" <<'STUB'
import sys

args = sys.argv[1:]
if "--help" in args:
    print("upstream-stub 2.0.0")
    raise SystemExit(0)
if args[:1] == ["patch-union"]:
    print('{"hold": false}')
    raise SystemExit(0)
print("upstream-stub: unsupported arguments", file=sys.stderr)
raise SystemExit(2)
STUB
    cat > "$tmp/upstream/evolution/continuation/__main__.py" <<'STUB'
import sys

if sys.argv[1:] == ["verify"]:
    size = 48 * 1024 * 1024
    buffer = bytearray(size)
    for offset in range(0, size, 4096):
        buffer[offset] = 1
    print("continuation ok")
    raise SystemExit(0)
print("upstream-stub: unsupported arguments", file=sys.stderr)
raise SystemExit(2)
STUB
    printf '{"base": {}, "left": {}, "right": {}, "joint": {}}\n' \
        > "$tmp/upstream/examples/patch-union/preserved.json"

    chmod 0755 "$tmp/evolve-stub"

    local help_rc=0
    set +e
    bash "$SCRIPT_PATH" --help >"$tmp/help.out" 2>"$tmp/help.err"
    help_rc=$?
    set -e
    ran=$((ran + 1))
    if [ "$help_rc" -eq 0 ] \
        && grep -q -- '--upstream-dir DIR' "$tmp/help.out" \
        && grep -q -- '--upstream-sha SHA' "$tmp/help.out" \
        && grep -q -- '--output-json PATH' "$tmp/help.out" \
        && grep -q -- '--self-test' "$tmp/help.out"; then
        printf 'self-test PASS (--help documents the flags and exits 0)\n'
    else
        printf 'self-test FAIL (--help): exit %s\n' "$help_rc" >&2
        failures=$((failures + 1))
    fi

    expect_usage_error() {
        local name="$1"
        shift
        local rc=0
        set +e
        bash "$SCRIPT_PATH" "$@" >"$tmp/case.out" 2>"$tmp/case.err"
        rc=$?
        set -e
        ran=$((ran + 1))
        if [ "$rc" -ne 2 ]; then
            printf 'self-test FAIL (%s): expected exit 2, got %s\n' "$name" "$rc" >&2
            failures=$((failures + 1))
        elif grep -q 'Traceback (most recent call last)' "$tmp/case.err"; then
            printf 'self-test FAIL (%s): unexpected traceback\n' "$name" >&2
            failures=$((failures + 1))
        else
            printf 'self-test PASS (%s)\n' "$name"
        fi
    }

    expect_usage_error "invalid --runs 0" \
        --binary "$tmp/evolve-stub" --runs 0
    expect_usage_error "invalid --runs non-integer" \
        --binary "$tmp/evolve-stub" --runs nope
    expect_usage_error "invalid --warmup negative" \
        --binary "$tmp/evolve-stub" --warmup -1
    expect_usage_error "invalid --warmup non-integer" \
        --binary "$tmp/evolve-stub" --warmup nope
    expect_usage_error "unknown flag" \
        --binary "$tmp/evolve-stub" --bogus
    expect_usage_error "missing --binary" --runs 1
    expect_usage_error "invalid --upstream-sha" \
        --binary "$tmp/evolve-stub" --upstream-dir "$tmp/upstream" \
        --upstream-sha NOT-A-REAL-SHA
    expect_usage_error "--upstream-sha without --upstream-dir" \
        --binary "$tmp/evolve-stub" \
        --upstream-sha 0123456789abcdef0123456789abcdef01234567

    local combined_rc=0
    set +e
    bash "$SCRIPT_PATH" \
        --binary "$tmp/evolve-stub" \
        --upstream-dir "$tmp/upstream" \
        --upstream-sha 0123456789abcdef0123456789abcdef01234567 \
        --runs 2 --warmup 1 \
        --output-json "$tmp/results.json" \
        >"$tmp/combined.out" 2>"$tmp/combined.err"
    combined_rc=$?
    set -e
    ran=$((ran + 1))
    if [ "$combined_rc" -ne 0 ]; then
        printf 'self-test FAIL (valid stub run): exit %s\n' "$combined_rc" >&2
        sed 's/^/  /' "$tmp/combined.err" >&2 || true
        failures=$((failures + 1))
    else
        printf 'self-test PASS (valid --binary + --upstream-dir + --output-json)\n'
    fi

    if [ "$combined_rc" -eq 0 ]; then
        local verify_rc=0
        set +e
        python3 - \
            "$tmp" \
            "$tmp/results.json" \
            "$tmp/combined.out" \
            "$tmp/evolve-stub" <<'PY_VERIFY'
import getpass
import json
import os
import re
import socket
import sys

tmp, result_path, out_path, evolve_stub = sys.argv[1:5]


def fail(message):
    print(f"self-test FAIL: {message}", file=sys.stderr)
    raise SystemExit(1)


try:
    with open(result_path, encoding="utf-8") as handle:
        raw = handle.read()
    document = json.loads(raw)
except (OSError, ValueError) as exc:
    fail(f"cannot read --output-json: {exc}")

if not isinstance(document, dict):
    fail("--output-json top level is not an object")
if set(document) != {"schema_version", "benchmark"}:
    fail(f"--output-json top-level keys mismatch: {sorted(document)}")
if document["schema_version"] != 1 or isinstance(document["schema_version"], bool):
    fail(f"schema_version must be 1, got {document['schema_version']!r}")

benchmark = document["benchmark"]
if not isinstance(benchmark, dict):
    fail("benchmark must be an object")

expected_keys = {
    "measured_commit",
    "upstream_measured_sha",
    "os",
    "arch",
    "cpu_count",
    "runs",
    "warmup",
    "rust_binary_bytes",
    "rust_help_median_ms",
    "rust_help_min_ms",
    "rust_help_max_ms",
    "upstream_help_median_ms",
    "upstream_help_min_ms",
    "upstream_help_max_ms",
    "rust_patch_union_median_ms",
    "upstream_patch_union_median_ms",
    "rust_continuation_median_ms",
    "upstream_continuation_median_ms",
    "rust_peak_rss_kib",
    "upstream_peak_rss_kib",
}
if set(benchmark) != expected_keys:
    fail(
        "benchmark keys mismatch: missing "
        f"{sorted(expected_keys - set(benchmark))}, extra "
        f"{sorted(set(benchmark) - expected_keys)}"
    )

if not isinstance(benchmark["measured_commit"], str) or not re.fullmatch(
    r"[0-9a-f]{40,64}", benchmark["measured_commit"]
):
    fail("measured_commit must be a 40-64 character lowercase hex commit id")
if benchmark["upstream_measured_sha"] != "0123456789abcdef0123456789abcdef01234567":
    fail(
        "upstream_measured_sha must match the explicit --upstream-sha, got "
        f"{benchmark['upstream_measured_sha']!r}"
    )
for key in ("os", "arch"):
    if not isinstance(benchmark[key], str) or not benchmark[key]:
        fail(f"benchmark.{key} must be a non-empty string")
if not isinstance(benchmark["cpu_count"], int) or isinstance(benchmark["cpu_count"], bool) or benchmark["cpu_count"] < 0:
    fail("benchmark.cpu_count must be a non-negative integer")
if benchmark["runs"] != 2:
    fail(f"expected runs=2, got {benchmark['runs']!r}")
if benchmark["warmup"] != 1:
    fail(f"expected warmup=1, got {benchmark['warmup']!r}")
if benchmark["rust_binary_bytes"] != os.path.getsize(evolve_stub):
    fail("rust_binary_bytes does not match the stub file size")

for key in (
    "rust_help_median_ms",
    "rust_help_min_ms",
    "rust_help_max_ms",
    "upstream_help_median_ms",
    "upstream_help_min_ms",
    "upstream_help_max_ms",
    "rust_patch_union_median_ms",
    "upstream_patch_union_median_ms",
    "rust_continuation_median_ms",
    "upstream_continuation_median_ms",
):
    value = benchmark[key]
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        fail(f"benchmark.{key} must be a positive number")

for prefix in ("rust", "upstream"):
    if not (
        benchmark[f"{prefix}_help_min_ms"]
        <= benchmark[f"{prefix}_help_median_ms"]
        <= benchmark[f"{prefix}_help_max_ms"]
    ):
        fail(f"benchmark.{prefix} help statistics are out of order")

for key in ("rust_peak_rss_kib", "upstream_peak_rss_kib"):
    value = benchmark[key]
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        fail(f"benchmark.{key} must be a positive integer")

if benchmark["upstream_peak_rss_kib"] - benchmark["rust_peak_rss_kib"] < 32768:
    fail(
        "continuation RSS isolation failed: rust="
        f"{benchmark['rust_peak_rss_kib']} KiB, upstream="
        f"{benchmark['upstream_peak_rss_kib']} KiB"
    )
print("self-test PASS (output JSON schema and independent per-child RSS)")

sensitive = [tmp, os.path.realpath(tmp), evolve_stub]
hostname = socket.gethostname()
if isinstance(hostname, str) and len(hostname) >= 4:
    sensitive.append(hostname)
for getter in (
    lambda: getpass.getuser(),
    lambda: os.environ.get("USER", ""),
    lambda: os.environ.get("LOGNAME", ""),
):
    try:
        value = getter()
    except Exception:
        value = ""
    if isinstance(value, str) and len(value) >= 4:
        sensitive.append(value)


def walk_strings(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from walk_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk_strings(child)
    elif isinstance(value, str):
        yield value


for item in sensitive:
    if item and item in raw:
        fail(f"--output-json leaks hostname, username, or path: {item!r}")
for text in walk_strings(document):
    if text.startswith("/"):
        fail(f"--output-json contains an absolute path: {text!r}")
    for item in sensitive:
        if item and item in text:
            fail(f"--output-json field leaks hostname, username, or path: {item!r}")
print("self-test PASS (zero hostname, username, or path leakage in --output-json)")

try:
    with open(out_path, encoding="utf-8") as handle:
        stdout_text = handle.read()
except OSError as exc:
    fail(f"cannot read combined stdout: {exc}")
if "rust patch-union:" not in stdout_text:
    fail("text report is missing the rust patch-union line")
if "upstream continuation:" not in stdout_text:
    fail("text report is missing the upstream continuation line")
print("self-test PASS (text report includes matched rust and upstream lines)")
PY_VERIFY
        verify_rc=$?
        set -e
        if [ "$verify_rc" -eq 0 ]; then
            ran=$((ran + 3))
        else
            ran=$((ran + 1))
            failures=$((failures + 1))
        fi
    fi

    local rust_only_rc=0
    set +e
    bash "$SCRIPT_PATH" \
        --binary "$tmp/evolve-stub" \
        --runs 1 --warmup 0 \
        --output-json "$tmp/rust-only.json" \
        >"$tmp/rust-only.out" 2>"$tmp/rust-only.err"
    rust_only_rc=$?
    set -e
    ran=$((ran + 1))
    if [ "$rust_only_rc" -ne 0 ]; then
        printf 'self-test FAIL (rust-only run): exit %s\n' "$rust_only_rc" >&2
        sed 's/^/  /' "$tmp/rust-only.err" >&2 || true
        failures=$((failures + 1))
    elif python3 - "$tmp/rust-only.json" <<'PY_RUST_ONLY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    document = json.load(handle)
benchmark = document["benchmark"]
if any(key.startswith("upstream_") for key in benchmark):
    print("self-test FAIL: rust-only run emitted upstream fields", file=sys.stderr)
    raise SystemExit(1)
if "upstream_measured_sha" in benchmark:
    print("self-test FAIL: rust-only run emitted upstream_measured_sha", file=sys.stderr)
    raise SystemExit(1)
if benchmark["runs"] != 1 or benchmark["warmup"] != 0:
    print("self-test FAIL: rust-only run counts are wrong", file=sys.stderr)
    raise SystemExit(1)
PY_RUST_ONLY
    then
        printf 'self-test PASS (rust-only run omits upstream fields)\n'
    else
        failures=$((failures + 1))
    fi

    if [ "$failures" -ne 0 ]; then
        echo "${PROGRAM}: self-test: ${failures} unexpected result(s)" >&2
        exit 1
    fi
    echo "${PROGRAM}: self-test: all ${ran} cases behaved as expected"
}

resolve_upstream_sha() {
    local dir="$1" toplevel canonical_dir canonical_toplevel sha
    command -v git >/dev/null 2>&1 || return 0
    toplevel="$(git -C "$dir" rev-parse --show-toplevel 2>/dev/null)" || return 0
    [ -n "$toplevel" ] || return 0
    canonical_dir="$(cd "$dir" 2>/dev/null && pwd)" || return 0
    canonical_toplevel="$(cd "$toplevel" 2>/dev/null && pwd)" || return 0
    [ "$canonical_dir" = "$canonical_toplevel" ] || return 0
    sha="$(git -C "$dir" rev-parse --verify HEAD 2>/dev/null)" || return 0
    [[ "$sha" =~ ^[0-9a-f]{40}$ ]] || return 0
    printf '%s\n' "$sha"
}

main() {
    parse_args "$@"

    if [ "$SELF_TEST" -eq 1 ]; then
        self_test
        return 0
    fi

    [ -n "$BINARY" ] || usage 2
    [ -f "$BINARY" ] || { echo "${PROGRAM}: no such file: ${BINARY}" >&2; exit 1; }
    if [ -n "$UPSTREAM_DIR" ] && [ ! -d "$UPSTREAM_DIR" ]; then
        echo "${PROGRAM}: no such directory: ${UPSTREAM_DIR}" >&2
        exit 1
    fi
    if [ -n "$UPSTREAM_SHA" ]; then
        [[ "$UPSTREAM_SHA" =~ ^[0-9a-f]{40}$ ]] \
            || { echo "${PROGRAM}: --upstream-sha must be a 40-hex lowercase SHA" >&2; exit 2; }
        [ -n "$UPSTREAM_DIR" ] \
            || { echo "${PROGRAM}: --upstream-sha requires --upstream-dir" >&2; exit 2; }
    fi

    case "$RUNS" in
        ''|*[!0-9]*) echo "${PROGRAM}: --runs must be a positive integer" >&2; exit 2 ;;
    esac
    case "$WARMUP" in
        ''|*[!0-9]*) echo "${PROGRAM}: --warmup must be a non-negative integer" >&2; exit 2 ;;
    esac
    [ "$RUNS" -ge 1 ] || { echo "${PROGRAM}: --runs must be >= 1" >&2; exit 2; }

    command -v python3 >/dev/null 2>&1 || {
        echo "${PROGRAM}: python3 is required (timing and RSS measurement)" >&2
        exit 2
    }

    if [ -n "$UPSTREAM_DIR" ]; then
        UPSTREAM_DIR="$(cd "$UPSTREAM_DIR" && pwd)"
        if [ -z "$UPSTREAM_SHA" ]; then
            UPSTREAM_SHA="$(resolve_upstream_sha "$UPSTREAM_DIR")"
        fi
    fi

    local measurement
    measurement="$(measure_all)"

    if [ -n "$OUTPUT_JSON" ]; then
        write_output_json "$OUTPUT_JSON" "$measurement"
    fi

    print_report "$measurement"
}

main "$@"
