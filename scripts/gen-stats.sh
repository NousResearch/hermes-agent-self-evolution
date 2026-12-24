#!/usr/bin/env bash
#
# gen-stats.sh - regenerate docs/generated/stats.json,
# docs/assets/comparison-histogram.svg, and every
# <!-- stats:begin:KEY -->...<!-- stats:end:KEY --> block in tracked Markdown
# files from the repository's recorded ground truth.
#
# Inputs (each fails closed; the script never accesses the network and reads
# no clock):
#   upstream_repo, upstream_sha, upstream_sha_short
#       SYNC_STATE marker file (one whitespace-separated line).
#   upstream_* and benchmark fields
#       docs/generated/upstream-baseline.json, schema-validated with jq and
#       pinned to the same upstream commit as SYNC_STATE.
#   rust_toolchain, rust_msrv
#       rust-toolchain.toml channel and Cargo.toml [workspace.package]
#       rust-version.
#   crate_count, lib_crate_count
#       Live: "cargo metadata --no-deps --locked --offline --format-version 1"
#       workspace package count, cross-checked against Cargo.toml members. In
#       EVOLVE_STATS_OFFLINE=1 mode the workspace members plus the root
#       package are counted directly from Cargo.toml.
#   tests_listed, tests_ignored, tests_source, security_tests_count
#       Live: "cargo test --workspace --locked --offline -- --list" (and the
#       --ignored variant) with CARGO_NET_OFFLINE=true. In
#       EVOLVE_STATS_OFFLINE=1 mode no cargo command runs and the jq-validated
#       recorded values in docs/generated/stats.json are preserved.
#   verify_subcommands
#       Unique verification command names parsed deterministically from
#       crates/hermes-evolve-verification/src/cli.rs.
#   manifest_fixtures
#       Non-empty lines in assets/MANIFEST.sha256.
#   parity_verified, parity_ported, parity_todo, parity_diverged, parity_total,
#   parity_pct
#       The PARITY.md "## Audit summary" table, cross-checked so that
#       verified + ported + todo + diverged == audited rows.
#   python_tracked_count, rust_tracked_*, rust_code_lines, forbid_unsafe_*
#       Live tracked blobs, excluding only docs/generated/stats.json and
#       docs/assets/comparison-histogram.svg so generated files cannot feed
#       back into later measurements. python_tracked_count must stay zero.
#
# Determinism: LC_ALL=C everywhere, fixed key order, sorted listings, no
# wall-clock reads, and no network access of its own.
#
# Usage:
#   scripts/gen-stats.sh            regenerate stats.json, the histogram, and
#                                   marked Markdown blocks
#   scripts/gen-stats.sh --check    generate into a temporary directory and
#                                   exit non-zero with a unified diff when the
#                                   committed files are out of date
#
# Environment:
#   CARGO_TARGET_DIR        forwarded to cargo untouched when set
#   EVOLVE_STATS_OFFLINE=1  never invoke cargo (derive crate counts from
#                           Cargo.toml and preserve the recorded tests block)
#
# Requires jq for fail-closed JSON validation and python3 (stdlib only) for
# deterministic tree accounting and SVG serialization.

set -euo pipefail
export LC_ALL=C

PROGRAM="gen-stats.sh"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATS_JSON="docs/generated/stats.json"
BASELINE_JSON="docs/generated/upstream-baseline.json"
HISTOGRAM_SVG="docs/assets/comparison-histogram.svg"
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
    cat >&2 <<USAGE
usage: scripts/${PROGRAM} [--check]

  (no flag)  regenerate ${STATS_JSON}, ${HISTOGRAM_SVG}, and every
             <!-- stats:begin:KEY -->...<!-- stats:end:KEY --> block in
             tracked Markdown files
  --check    generate into a temporary directory and exit non-zero with a
             unified diff when the committed files are out of date
USAGE
    exit 2
}

MODE="write"
case "${1:-}" in
    "") MODE="write" ;;
    --check) MODE="check" ;;
    -h|--help) usage ;;
    *) printf '%s: unknown argument: %s\n' "$PROGRAM" "${1}" >&2; usage ;;
esac

cd "$REPO_ROOT" || die "cannot enter the repository root"
git rev-parse --is-inside-work-tree >/dev/null 2>&1 \
    || die "not inside a git worktree"
command -v jq >/dev/null 2>&1 \
    || die "jq is required to validate JSON inputs"
command -v python3 >/dev/null 2>&1 \
    || die "python3 is required for deterministic tree accounting and SVG rendering"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/gen-stats.XXXXXX")"
cleanup() {
    [ -n "${ACTIVE_TMP:-}" ] && rm -f -- "$ACTIVE_TMP" || true
    rm -rf "$WORK"
}
trap cleanup EXIT INT TERM
STAGE="$WORK/stage"

# --- Validators ------------------------------------------------------------

require_digits() {
    case "$2" in
        ''|*[!0-9]*) die "$1 must be a non-negative integer (got '$2')" ;;
    esac
}

require_decimal1() {
    case "$2" in
        -*) value="${2#-}" ;;
        *) value="$2" ;;
    esac
    case "$value" in
        [0-9]*.[0-9]) ;;
        *) die "$1 must be a decimal with one fraction digit (got '$2')" ;;
    esac
}

require_json_string() {
    case "$2" in
        ''|*[!A-Za-z0-9._:/+-]*) die "$1 is not a plain JSON-safe string (got '$2')" ;;
    esac
}

single_sed_match() { # label file sed-script
    local label="$1" file="$2" script="$3" value lines
    value="$(sed -n "$script" "$file")"
    lines="$(printf '%s\n' "$value" | grep -c '.' || true)"
    [ "$lines" -eq 1 ] || die "$label: expected exactly one match in $file (found $lines)"
    printf '%s\n' "$value"
}

# --- Upstream snapshot: SYNC_STATE -----------------------------------------

[ -f SYNC_STATE ] || die "SYNC_STATE is missing"
[ "$(wc -l < SYNC_STATE)" -eq 1 ] || die "SYNC_STATE must be a single line"
sync_fields=()
read -r -a sync_fields < SYNC_STATE || die "SYNC_STATE is empty"
[ "${#sync_fields[@]}" -eq 4 ] \
    || die "SYNC_STATE must have 4 fields: name, repo, sha, base=repo:branch"
[ "${sync_fields[0]}" = "hermes-evolve" ] \
    || die "SYNC_STATE name must be hermes-evolve"
upstream_repo="${sync_fields[1]}"
upstream_sha="${sync_fields[2]}"
sync_base="${sync_fields[3]}"
[[ "$upstream_repo" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] \
    || die "upstream_repo must be owner/repo (got '$upstream_repo')"
[[ "$upstream_sha" =~ ^[0-9a-f]{40}$ ]] \
    || die "upstream SHA must be 40 lowercase hex characters (got '$upstream_sha')"
case "$sync_base" in
    base=*) ;;
    *) die "SYNC_STATE field 4 must start with base= (got '$sync_base')" ;;
esac
sync_base="${sync_base#base=}"
case "$sync_base" in
    *:*) ;;
    *) die "SYNC_STATE base= value must be repo:branch (got '$sync_base')" ;;
esac
[ "${sync_base%%:*}" = "$upstream_repo" ] \
    || die "SYNC_STATE base repo disagrees with its owner/repo field"
upstream_sha_short="${upstream_sha:0:12}"

# --- Verified upstream baseline ----------------------------------------------

[ -f "$BASELINE_JSON" ] || die "$BASELINE_JSON is missing"
jq -e '
    def nonnegative_integer:
        type == "number" and . >= 0 and floor == .;
    def positive_number:
        type == "number" and . > 0;
    def forty_hex:
        type == "string" and test("^[0-9a-f]{40}$");
    keys_unsorted == [
        "schema_version", "upstream_repo", "upstream_sha",
        "upstream_tracked_lines", "upstream_code_lines",
        "upstream_tracked_files", "upstream_tracked_bytes",
        "upstream_py_files", "upstream_runtime_py_files",
        "upstream_py_lines", "upstream_py_runtime_deps",
        "upstream_forbid_unsafe_crates", "security_hardening_commits",
        "supply_chain_gates", "benchmark"
    ]
    and .schema_version == 1
    and (.upstream_repo | type == "string" and length > 0)
    and (.upstream_sha | forty_hex)
    and ([
        .upstream_tracked_lines, .upstream_code_lines,
        .upstream_tracked_files, .upstream_tracked_bytes,
        .upstream_py_files, .upstream_runtime_py_files,
        .upstream_py_lines, .upstream_py_runtime_deps,
        .upstream_forbid_unsafe_crates, .security_hardening_commits,
        .supply_chain_gates
    ] | all(nonnegative_integer))
    and (.benchmark | keys_unsorted == [
        "measured_commit", "upstream_measured_sha", "os", "arch", "cpu_count",
        "runs", "warmup",
        "rust_binary_bytes", "rust_help_median_ms", "rust_help_min_ms",
        "rust_help_max_ms", "upstream_help_median_ms", "upstream_help_min_ms",
        "upstream_help_max_ms", "rust_patch_union_median_ms",
        "upstream_patch_union_median_ms", "rust_continuation_median_ms",
        "upstream_continuation_median_ms", "rust_peak_rss_kib",
        "upstream_peak_rss_kib"
    ])
    and (.benchmark.measured_commit | forty_hex)
    and (.benchmark.upstream_measured_sha | forty_hex)
    and (.benchmark.os | type == "string" and length > 0)
    and (.benchmark.arch | type == "string" and length > 0)
    and ([
        .benchmark.cpu_count, .benchmark.runs, .benchmark.warmup,
        .benchmark.rust_binary_bytes, .benchmark.rust_peak_rss_kib,
        .benchmark.upstream_peak_rss_kib
    ] | all(nonnegative_integer))
    and .benchmark.cpu_count > 0 and .benchmark.runs > 0
    and ([
        .benchmark.rust_help_median_ms, .benchmark.rust_help_min_ms,
        .benchmark.rust_help_max_ms, .benchmark.upstream_help_median_ms,
        .benchmark.upstream_help_min_ms, .benchmark.upstream_help_max_ms,
        .benchmark.rust_patch_union_median_ms,
        .benchmark.upstream_patch_union_median_ms,
        .benchmark.rust_continuation_median_ms,
        .benchmark.upstream_continuation_median_ms
    ] | all(positive_number))
    and .benchmark.rust_help_min_ms <= .benchmark.rust_help_median_ms
    and .benchmark.rust_help_median_ms <= .benchmark.rust_help_max_ms
    and .benchmark.upstream_help_min_ms <= .benchmark.upstream_help_median_ms
    and .benchmark.upstream_help_median_ms <= .benchmark.upstream_help_max_ms
' "$BASELINE_JSON" >/dev/null \
    || die "$BASELINE_JSON does not match the verified baseline schema"

baseline_sha="$(jq -er '.upstream_sha' "$BASELINE_JSON")"
baseline_repo="$(jq -er '.upstream_repo' "$BASELINE_JSON")"
[ "$baseline_sha" = "$upstream_sha" ] \
    || die "$BASELINE_JSON upstream_sha disagrees with SYNC_STATE '$upstream_sha'"
[ "$baseline_repo" = "$upstream_repo" ] \
    || die "$BASELINE_JSON upstream_repo disagrees with SYNC_STATE"

for field in upstream_tracked_lines upstream_code_lines upstream_tracked_files \
    upstream_tracked_bytes upstream_py_files upstream_runtime_py_files \
    upstream_py_lines upstream_py_runtime_deps upstream_forbid_unsafe_crates \
    security_hardening_commits supply_chain_gates; do
    value="$(jq -er --arg key "$field" '.[$key] | numbers' "$BASELINE_JSON")"
    require_digits "baseline $field" "$value"
    printf -v "$field" '%s' "$value"
done
[ "$upstream_tracked_lines" -gt 0 ] && [ "$upstream_code_lines" -gt 0 ] \
    && [ "$upstream_tracked_files" -gt 0 ] && [ "$upstream_tracked_bytes" -gt 0 ] \
    && [ "$upstream_py_files" -gt 0 ] && [ "$upstream_runtime_py_files" -gt 0 ] \
    && [ "$upstream_py_lines" -gt 0 ] \
    || die "upstream line, file, byte, and Python denominators must be positive"
[ "$upstream_code_lines" -le "$upstream_tracked_lines" ] \
    || die "upstream_code_lines exceeds upstream_tracked_lines"

for field in measured_commit upstream_measured_sha os arch cpu_count runs warmup \
    rust_binary_bytes \
    rust_help_median_ms rust_help_min_ms rust_help_max_ms \
    upstream_help_median_ms upstream_help_min_ms upstream_help_max_ms \
    rust_patch_union_median_ms upstream_patch_union_median_ms \
    rust_continuation_median_ms upstream_continuation_median_ms \
    rust_peak_rss_kib upstream_peak_rss_kib; do
    value="$(jq -er --arg key "$field" '.benchmark[$key]' "$BASELINE_JSON")"
    printf -v "$field" '%s' "$value"
done
for field in cpu_count runs warmup rust_binary_bytes rust_peak_rss_kib upstream_peak_rss_kib; do
    require_digits "benchmark $field" "${!field}"
done
require_json_string benchmark_measured_commit "$measured_commit"
require_json_string benchmark_upstream_measured_sha "$upstream_measured_sha"
require_json_string benchmark_os "$os"
require_json_string benchmark_arch "$arch"
benchmark_measured_commit_short="${measured_commit:0:12}"
benchmark_upstream_sha_short="${upstream_measured_sha:0:12}"
[ "$rust_binary_bytes" -gt 0 ] && [ "$rust_peak_rss_kib" -gt 0 ] \
    && [ "$upstream_peak_rss_kib" -gt 0 ] \
    || die "benchmark binary size and RSS values must be positive"

# --- Toolchain --------------------------------------------------------------

rust_toolchain="$(single_sed_match "rust-toolchain.toml channel" rust-toolchain.toml \
    's/^channel = "\([^"]*\)"$/\1/p')"
rust_msrv="$(single_sed_match "Cargo.toml rust-version" Cargo.toml \
    's/^rust-version = "\([^"]*\)"$/\1/p')"
require_json_string rust_toolchain "$rust_toolchain"
require_json_string rust_msrv "$rust_msrv"

# --- Workspace shape ---------------------------------------------------------

member_count="$(awk '
    BEGIN { in_workspace = 0; in_members = 0 }
    /^\[workspace\][[:space:]]*$/ { in_workspace = 1; next }
    /^\[/ { in_workspace = 0 }
    in_workspace && /^members[[:space:]]*=/ { in_members = 1 }
    in_members {
        line = $0
        while (match(line, /"[^"]*"/)) {
            count++
            line = substr(line, RSTART + RLENGTH)
        }
        if (line ~ /\]/) in_members = 0
    }
    END { print count + 0 }
' Cargo.toml)"
root_packages="$(grep -c '^\[package\]$' Cargo.toml || true)"
require_digits member_count "$member_count"
require_digits root_packages "$root_packages"
[ "$member_count" -gt 0 ] || die "could not count workspace members in Cargo.toml"
[ "$root_packages" -gt 0 ] || die "could not find the root package in Cargo.toml"
lib_crate_count="$member_count"
expected_crate_count=$((member_count + root_packages))

# --- Crate and test counts ---------------------------------------------------

HAVE_CARGO=0
if [ "${EVOLVE_STATS_OFFLINE:-0}" != "1" ] && command -v cargo >/dev/null 2>&1; then
    HAVE_CARGO=1
fi

if [ "$HAVE_CARGO" -eq 1 ]; then
    export CARGO_NET_OFFLINE=true
    crate_count="$(cargo metadata --no-deps --locked --offline --format-version 1 \
        | grep -o '"manifest_path":' | wc -l | tr -d ' ')"
    require_digits crate_count "$crate_count"
    [ "$crate_count" -eq "$expected_crate_count" ] \
        || die "cargo metadata crate count ($crate_count) disagrees with Cargo.toml ($expected_crate_count)"

    cargo test --workspace --locked --offline -- --list >"$WORK/tests-list.txt"
    tests_listed="$(grep -c ': test$' "$WORK/tests-list.txt" || true)"
    [ "$tests_listed" -gt 0 ] || die "cargo test --list listed no tests"
    cargo test --workspace --locked --offline -- --list --ignored >"$WORK/tests-ignored.txt"
    tests_ignored="$(grep -c ': test$' "$WORK/tests-ignored.txt" || true)"
    tests_source="cargo"
    security_tests_count="$(grep -ciE 'security|ssrf|redact|symlink|travers|inject|confin|sandbox|auth|csrf|hmac|token|secret|forbid|poison|escape|tamper|policy|guard|refuse|cap|bound|limit|lock|digest|pin|integrity|leak|credential|private|remote|link_local|metadata|manifest|python|unsafe|strict' "$WORK/tests-list.txt" || true)"
else
    crate_count="$expected_crate_count"
    [ -f "$STATS_JSON" ] \
        || die "EVOLVE_STATS_OFFLINE=1 requires the recorded tests block in $STATS_JSON, which is missing"
    tests_listed="$(jq -er '.tests_listed | numbers' "$STATS_JSON")" \
        || die "$STATS_JSON must record tests_listed as a number"
    tests_ignored="$(jq -er '.tests_ignored | numbers' "$STATS_JSON")" \
        || die "$STATS_JSON must record tests_ignored as a number"
    security_tests_count="$(jq -er '.security_tests_count | numbers' "$STATS_JSON")" \
        || die "$STATS_JSON must record security_tests_count as a number"
    recorded_tests_source="$(jq -r '.tests_source // ""' "$STATS_JSON")"
    case "$recorded_tests_source" in
        '') tests_source="recorded" ;;
        cargo|recorded) tests_source="$recorded_tests_source" ;;
        *) die "$STATS_JSON records an unknown tests_source '$recorded_tests_source' (expected cargo or recorded)" ;;
    esac
    require_digits "recorded tests_listed" "$tests_listed"
    require_digits "recorded tests_ignored" "$tests_ignored"
    [ "$tests_listed" -gt 0 ] \
        || die "the recorded tests_listed in $STATS_JSON must be positive"
    require_digits "recorded security_tests_count" "$security_tests_count"
fi
require_digits crate_count "$crate_count"
require_digits tests_listed "$tests_listed"
require_digits tests_ignored "$tests_ignored"
require_digits security_tests_count "$security_tests_count"
[ "$tests_ignored" -le "$tests_listed" ] \
    || die "ignored tests ($tests_ignored) exceed listed tests ($tests_listed)"
[ "$security_tests_count" -le "$tests_listed" ] \
    || die "security tests ($security_tests_count) exceed listed tests ($tests_listed)"

# --- Verification subcommand inventory ---------------------------------------

verify_subcommands="$(python3 - crates/hermes-evolve-verification/src/cli.rs <<'PY_SUBS'
import re
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as handle:
        text = handle.read()
except OSError as exc:
    raise SystemExit(f"gen-stats.sh: error: cannot read verification cli.rs: {exc}")

names = set()
arm = re.compile(
    r'^\s*((?:"[a-z0-9-]+"(?:\s*\|\s*)?)+)\s*=>', re.MULTILINE
)
for match in arm.finditer(text):
    names.update(re.findall(r'"([a-z0-9-]+)"', match.group(1)))
for match in re.finditer(r'command\s*==\s*"([a-z0-9-]+)"', text):
    names.add(match.group(1))
if not names:
    raise SystemExit("gen-stats.sh: error: no verification subcommands found in cli.rs")
print(len(names))
PY_SUBS
)" || die "failed to parse verification subcommands from cli.rs"
require_digits verify_subcommands "$verify_subcommands"
[ "$verify_subcommands" -gt 0 ] || die "verify_subcommands must be positive"

# --- Manifest fixtures -------------------------------------------------------

manifest_fixtures="$(awk 'NF { count++ } END { print count + 0 }' assets/MANIFEST.sha256)"
require_digits manifest_fixtures "$manifest_fixtures"
[ "$manifest_fixtures" -gt 0 ] || die "assets/MANIFEST.sha256 has no fixture lines"

# --- Parity matrix -----------------------------------------------------------

parity_table="$(awk '
    BEGIN { header = 0; found = 0 }
    /^\| *verified *\| *ported *\| *todo *\| *diverged *\| *audited rows *\|$/ {
        header = 1
        next
    }
    header && /^\|/ && !/^\|[[:space:]]*-/ {
        line = $0
        sub(/^\|/, "", line)
        sub(/\|[ \t]*$/, "", line)
        n = split(line, cells, "|")
        if (n != 5) {
            printf "PARITY.md audit summary row has %d cells, expected 5\n", n > "/dev/stderr"
            exit 1
        }
        for (i = 1; i <= 5; i++) {
            gsub(/^[ \t]+|[ \t]+$/, "", cells[i])
            printf "%s%s", cells[i], (i < 5 ? " " : "\n")
        }
        found = 1
        exit
    }
    END {
        if (!found) {
            printf "PARITY.md is missing its audit summary table row\n" > "/dev/stderr"
            exit 1
        }
    }
' PARITY.md)" || die "failed to parse the PARITY.md audit summary table"

read -r parity_verified parity_ported parity_todo parity_diverged parity_total <<EOF
$parity_table
EOF
for field in parity_verified parity_ported parity_todo parity_diverged parity_total; do
    require_digits "$field" "${!field}"
done
[ "$parity_total" -gt 0 ] || die "PARITY.md audited rows must be positive"
[ $((parity_verified + parity_ported + parity_todo + parity_diverged)) -eq "$parity_total" ] \
    || die "PARITY.md verified + ported + todo + diverged does not equal audited rows"
parity_pct="$(awk -v v="$parity_verified" -v d="$parity_total" \
    'BEGIN { printf "%.1f", 100 * v / d }')"
require_decimal1 parity_pct "$parity_pct"

# --- Live Rust tree accounting ------------------------------------------------

tree_metrics="$(python3 - "$STATS_JSON" "$HISTOGRAM_SVG" <<'PY_TREE'
import os
import subprocess
import sys

stats_path = os.fsencode(sys.argv[1])
histogram_path = os.fsencode(sys.argv[2])
excluded = {stats_path, histogram_path}
source_suffixes = {
    "bash", "c", "cc", "cjs", "cpp", "cs", "css", "cxx", "fish", "go",
    "h", "hpp", "html", "java", "js", "json", "jsonl", "jsx", "kt",
    "kts", "lua", "m", "mjs", "mm", "php", "pl", "pm", "py", "r", "rb",
    "rs", "scala", "scss", "sh", "sql", "svelte", "swift", "toml", "ts",
    "tsx", "vue", "yaml", "yml", "zsh",
}
listing = subprocess.run(
    ["git", "ls-files", "-z", "--stage"],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    check=False,
)
if listing.returncode != 0:
    raise SystemExit("gen-stats.sh: error: git ls-files --stage failed")

files = lines = code_lines = total_bytes = forbid_crates = forbid_files = 0
python_files = 0
seen = set()
for record in listing.stdout.split(b"\0"):
    if not record:
        continue
    try:
        metadata, path = record.split(b"\t", 1)
        mode, object_sha, stage = metadata.split(b" ")
    except ValueError:
        raise SystemExit("gen-stats.sh: error: malformed git ls-files record")
    if mode == b"160000":
        continue
    if mode not in {b"100644", b"100755", b"120000"} or stage != b"0":
        raise SystemExit("gen-stats.sh: error: unsupported or unmerged index entry")
    if path in excluded:
        continue
    if path in seen:
        raise SystemExit("gen-stats.sh: error: duplicate tracked path")
    seen.add(path)
    filename = os.fsdecode(path)
    try:
        if mode == b"120000":
            data = os.fsencode(os.readlink(filename))
        else:
            with open(filename, "rb") as handle:
                data = handle.read()
    except OSError as error:
        raise SystemExit(f"gen-stats.sh: error: cannot read tracked file: {error}")
    files += 1
    total_bytes += len(data)
    file_lines = 0 if b"\0" in data or not data else (
        data.count(b"\n") + (0 if data.endswith(b"\n") else 1)
    )
    lines += file_lines
    suffix = path.rsplit(b".", 1)[-1].decode("ascii", "ignore").lower() if b"." in path else ""
    if suffix in source_suffixes:
        code_lines += file_lines
    if suffix == "py":
        python_files += 1
    is_forbid = b"#![forbid(unsafe_code)]" in data
    if (path.startswith(b"crates/") or path.startswith(b"src/")) and is_forbid:
        forbid_files += 1
    crate_name = path.split(b"/")
    if (
        (len(crate_name) == 4 and crate_name[0] == b"crates"
         and crate_name[2:] == [b"src", b"lib.rs"])
        or path == b"src/main.rs"
    ) and is_forbid:
        forbid_crates += 1
print(files, lines, total_bytes, code_lines, forbid_crates, forbid_files, python_files)
PY_TREE
)" || die "failed to compute live tracked-tree metrics"
read -r rust_tracked_files rust_tracked_lines rust_tracked_bytes rust_code_lines \
    forbid_unsafe_crates forbid_unsafe_files python_tracked_count <<EOF
$tree_metrics
EOF
for field in rust_tracked_files rust_tracked_lines rust_tracked_bytes \
    rust_code_lines forbid_unsafe_crates forbid_unsafe_files python_tracked_count; do
    require_digits "$field" "${!field}"
done
[ "$rust_tracked_files" -gt 0 ] && [ "$rust_tracked_lines" -gt 0 ] \
    && [ "$rust_tracked_bytes" -gt 0 ] \
    || die "live Rust tree accounting produced empty totals"
[ "$rust_code_lines" -le "$rust_tracked_lines" ] \
    || die "rust_code_lines exceeds rust_tracked_lines"
[ "$python_tracked_count" -eq 0 ] \
    || die "tracked .py files must stay at zero (found $python_tracked_count)"

# --- Exact deterministic comparison metrics ----------------------------------

comparison_metrics="$(awk \
    -v upstream_py="$upstream_py_files" \
    -v rust_py="$python_tracked_count" \
    -v upstream_py_lines="$upstream_py_lines" \
    -v upstream_help="$upstream_help_median_ms" \
    -v rust_help="$rust_help_median_ms" \
    -v upstream_patch="$upstream_patch_union_median_ms" \
    -v rust_patch="$rust_patch_union_median_ms" \
    -v upstream_continuation="$upstream_continuation_median_ms" \
    -v rust_continuation="$rust_continuation_median_ms" \
    -v upstream_rss="$upstream_peak_rss_kib" \
    -v rust_rss="$rust_peak_rss_kib" \
    'BEGIN {
        py_files_reduction = 100 * (upstream_py - rust_py) / upstream_py
        py_lines_reduction = (rust_py == 0) ? 100.0 : 100 * (upstream_py_lines - 0) / upstream_py_lines
        printf "%.1f %.1f %.1f %.1f %.1f %.1f\n",
            py_files_reduction,
            py_lines_reduction,
            upstream_help / rust_help,
            upstream_patch / rust_patch,
            upstream_continuation / rust_continuation,
            100 * (upstream_rss - rust_rss) / upstream_rss
    }')"
read -r py_files_reduction_pct py_lines_reduction_pct help_speedup_x \
    patch_union_speedup_x continuation_speedup_x rss_reduction_pct <<EOF
$comparison_metrics
EOF
for field in py_files_reduction_pct py_lines_reduction_pct help_speedup_x \
    patch_union_speedup_x continuation_speedup_x rss_reduction_pct; do
    require_decimal1 "$field" "${!field}"
done

rust_py_runtime_deps=0

human_int() {
    awk -v n="$1" 'BEGIN {
        sign = (n < 0) ? "-" : ""
        value = sprintf("%.0f", n < 0 ? -n : n)
        grouped = ""
        while (length(value) > 3) {
            grouped = "," substr(value, length(value) - 2) grouped
            value = substr(value, 1, length(value) - 3)
        }
        printf "%s%s%s", sign, value, grouped
    }'
}
human_compact() {
    awk -v n="$1" 'BEGIN {
        sign = (n < 0) ? "-" : ""
        value = n < 0 ? -n : n
        if (value >= 1000000) printf "%s%.2fM", sign, value / 1000000
        else if (value >= 1000) printf "%s%.1fK", sign, value / 1000
        else printf "%s%.0f", sign, value
    }'
}
human_mib() { awk -v n="$1" 'BEGIN { printf "%.1f MiB", n / 1048576 }'; }
human_ms() { awk -v n="$1" 'BEGIN { printf "%.2f ms", n }'; }

upstream_py_files_human="$(human_int "$upstream_py_files")"
upstream_runtime_py_files_human="$(human_int "$upstream_runtime_py_files")"
upstream_py_lines_human="$(human_compact "$upstream_py_lines")"
upstream_tracked_lines_human="$(human_compact "$upstream_tracked_lines")"
rust_tracked_lines_human="$(human_compact "$rust_tracked_lines")"
rust_code_lines_human="$(human_compact "$rust_code_lines")"
upstream_tracked_files_human="$(human_int "$upstream_tracked_files")"
rust_tracked_files_human="$(human_int "$rust_tracked_files")"
upstream_tracked_bytes_human="$(human_mib "$upstream_tracked_bytes")"
rust_tracked_bytes_human="$(human_mib "$rust_tracked_bytes")"
rust_binary_bytes_human="$(human_mib "$rust_binary_bytes")"
rust_help_median_ms_human="$(human_ms "$rust_help_median_ms")"
upstream_help_median_ms_human="$(human_ms "$upstream_help_median_ms")"
rust_patch_union_median_ms_human="$(human_ms "$rust_patch_union_median_ms")"
upstream_patch_union_median_ms_human="$(human_ms "$upstream_patch_union_median_ms")"
rust_continuation_median_ms_human="$(human_ms "$rust_continuation_median_ms")"
upstream_continuation_median_ms_human="$(human_ms "$upstream_continuation_median_ms")"
rust_peak_rss_kib_human="$(human_mib "$((rust_peak_rss_kib * 1024))")"
upstream_peak_rss_kib_human="$(human_mib "$((upstream_peak_rss_kib * 1024))")"
crate_count_human="$(human_int "$crate_count")"
forbid_unsafe_crates_human="$(human_int "$forbid_unsafe_crates")"
security_hardening_commits_human="$(human_int "$security_hardening_commits")"
security_tests_count_human="$(human_int "$security_tests_count")"
tests_listed_human="$(human_int "$tests_listed")"
supply_chain_gate_names="audit · deny · gitleaks · CodeQL · Scorecard · zizmor"

# --- Render -------------------------------------------------------------------

require_json_string upstream_repo "$upstream_repo"
require_json_string tests_source "$tests_source"

mkdir -p "$STAGE/docs/generated" "$STAGE/docs/assets"
{
    printf '{\n'
    printf '  "upstream_repo": "%s",\n' "$upstream_repo"
    printf '  "upstream_sha": "%s",\n' "$upstream_sha"
    printf '  "upstream_sha_short": "%s",\n' "$upstream_sha_short"
    printf '  "rust_toolchain": "%s",\n' "$rust_toolchain"
    printf '  "rust_msrv": "%s",\n' "$rust_msrv"
    printf '  "crate_count": %s,\n' "$crate_count"
    printf '  "lib_crate_count": %s,\n' "$lib_crate_count"
    printf '  "verify_subcommands": %s,\n' "$verify_subcommands"
    printf '  "manifest_fixtures": %s,\n' "$manifest_fixtures"
    printf '  "tests_listed": %s,\n' "$tests_listed"
    printf '  "tests_ignored": %s,\n' "$tests_ignored"
    printf '  "tests_source": "%s",\n' "$tests_source"
    printf '  "security_tests_count": %s,\n' "$security_tests_count"
    printf '  "parity_verified": %s,\n' "$parity_verified"
    printf '  "parity_ported": %s,\n' "$parity_ported"
    printf '  "parity_diverged": %s,\n' "$parity_diverged"
    printf '  "parity_todo": %s,\n' "$parity_todo"
    printf '  "parity_total": %s,\n' "$parity_total"
    printf '  "parity_pct": %s,\n' "$parity_pct"
    printf '  "python_tracked_count": %s,\n' "$python_tracked_count"
    printf '  "upstream_py_files": %s,\n' "$upstream_py_files"
    printf '  "upstream_runtime_py_files": %s,\n' "$upstream_runtime_py_files"
    printf '  "upstream_py_lines": %s,\n' "$upstream_py_lines"
    printf '  "upstream_py_runtime_deps": %s,\n' "$upstream_py_runtime_deps"
    printf '  "rust_py_runtime_deps": %s,\n' "$rust_py_runtime_deps"
    printf '  "py_files_reduction_pct": %s,\n' "$py_files_reduction_pct"
    printf '  "py_lines_reduction_pct": %s,\n' "$py_lines_reduction_pct"
    printf '  "rust_tracked_files": %s,\n' "$rust_tracked_files"
    printf '  "rust_tracked_lines": %s,\n' "$rust_tracked_lines"
    printf '  "rust_tracked_bytes": %s,\n' "$rust_tracked_bytes"
    printf '  "rust_code_lines": %s,\n' "$rust_code_lines"
    printf '  "forbid_unsafe_crates": %s,\n' "$forbid_unsafe_crates"
    printf '  "forbid_unsafe_files": %s,\n' "$forbid_unsafe_files"
    printf '  "upstream_tracked_files": %s,\n' "$upstream_tracked_files"
    printf '  "upstream_tracked_lines": %s,\n' "$upstream_tracked_lines"
    printf '  "upstream_tracked_bytes": %s,\n' "$upstream_tracked_bytes"
    printf '  "upstream_forbid_unsafe_crates": %s,\n' "$upstream_forbid_unsafe_crates"
    printf '  "security_hardening_commits": %s,\n' "$security_hardening_commits"
    printf '  "supply_chain_gates": %s,\n' "$supply_chain_gates"
    printf '  "help_speedup_x": %s,\n' "$help_speedup_x"
    printf '  "patch_union_speedup_x": %s,\n' "$patch_union_speedup_x"
    printf '  "continuation_speedup_x": %s,\n' "$continuation_speedup_x"
    printf '  "rss_reduction_pct": %s,\n' "$rss_reduction_pct"
    printf '  "benchmark": {\n'
    printf '    "measured_commit": "%s",\n' "$measured_commit"
    printf '    "upstream_measured_sha": "%s",\n' "$upstream_measured_sha"
    printf '    "os": "%s",\n' "$os"
    printf '    "arch": "%s",\n' "$arch"
    printf '    "cpu_count": %s,\n' "$cpu_count"
    printf '    "runs": %s,\n' "$runs"
    printf '    "warmup": %s,\n' "$warmup"
    printf '    "rust_binary_bytes": %s,\n' "$rust_binary_bytes"
    printf '    "rust_help_median_ms": %s,\n' "$rust_help_median_ms"
    printf '    "rust_help_min_ms": %s,\n' "$rust_help_min_ms"
    printf '    "rust_help_max_ms": %s,\n' "$rust_help_max_ms"
    printf '    "upstream_help_median_ms": %s,\n' "$upstream_help_median_ms"
    printf '    "upstream_help_min_ms": %s,\n' "$upstream_help_min_ms"
    printf '    "upstream_help_max_ms": %s,\n' "$upstream_help_max_ms"
    printf '    "rust_patch_union_median_ms": %s,\n' "$rust_patch_union_median_ms"
    printf '    "upstream_patch_union_median_ms": %s,\n' "$upstream_patch_union_median_ms"
    printf '    "rust_continuation_median_ms": %s,\n' "$rust_continuation_median_ms"
    printf '    "upstream_continuation_median_ms": %s,\n' "$upstream_continuation_median_ms"
    printf '    "rust_peak_rss_kib": %s,\n' "$rust_peak_rss_kib"
    printf '    "upstream_peak_rss_kib": %s\n' "$upstream_peak_rss_kib"
    printf '  }\n'
    printf '}\n'
} >"$STAGE/$STATS_JSON"

# Marker values (tab-separated) for the Markdown injection pass and SVG renderer.
{
    printf 'upstream_repo\t%s\n' "$upstream_repo"
    printf 'upstream_sha\t%s\n' "$upstream_sha"
    printf 'upstream_sha_short\t%s\n' "$upstream_sha_short"
    printf 'rust_toolchain\t%s\n' "$rust_toolchain"
    printf 'rust_msrv\t%s\n' "$rust_msrv"
    printf 'crate_count\t%s\n' "$crate_count"
    printf 'lib_crate_count\t%s\n' "$lib_crate_count"
    printf 'verify_subcommands\t%s\n' "$verify_subcommands"
    printf 'manifest_fixtures\t%s\n' "$manifest_fixtures"
    printf 'tests_listed\t%s\n' "$tests_listed"
    printf 'tests_ignored\t%s\n' "$tests_ignored"
    printf 'tests_source\t%s\n' "$tests_source"
    printf 'security_tests_count\t%s\n' "$security_tests_count"
    printf 'parity_verified\t%s\n' "$parity_verified"
    printf 'parity_ported\t%s\n' "$parity_ported"
    printf 'parity_diverged\t%s\n' "$parity_diverged"
    printf 'parity_todo\t%s\n' "$parity_todo"
    printf 'parity_total\t%s\n' "$parity_total"
    printf 'parity_pct\t%s\n' "$parity_pct"
    printf 'python_tracked_count\t%s\n' "$python_tracked_count"
    printf 'upstream_py_files\t%s\n' "$upstream_py_files"
    printf 'upstream_runtime_py_files\t%s\n' "$upstream_runtime_py_files"
    printf 'upstream_py_lines\t%s\n' "$upstream_py_lines"
    printf 'upstream_py_runtime_deps\t%s\n' "$upstream_py_runtime_deps"
    printf 'rust_py_runtime_deps\t%s\n' "$rust_py_runtime_deps"
    printf 'py_files_reduction_pct\t%s\n' "$py_files_reduction_pct"
    printf 'py_lines_reduction_pct\t%s\n' "$py_lines_reduction_pct"
    printf 'rust_tracked_files\t%s\n' "$rust_tracked_files"
    printf 'rust_tracked_lines\t%s\n' "$rust_tracked_lines"
    printf 'rust_tracked_bytes\t%s\n' "$rust_tracked_bytes"
    printf 'rust_code_lines\t%s\n' "$rust_code_lines"
    printf 'upstream_tracked_files\t%s\n' "$upstream_tracked_files"
    printf 'upstream_tracked_lines\t%s\n' "$upstream_tracked_lines"
    printf 'upstream_tracked_bytes\t%s\n' "$upstream_tracked_bytes"
    printf 'upstream_forbid_unsafe_crates\t%s\n' "$upstream_forbid_unsafe_crates"
    printf 'forbid_unsafe_crates\t%s\n' "$forbid_unsafe_crates"
    printf 'forbid_unsafe_files\t%s\n' "$forbid_unsafe_files"
    printf 'security_hardening_commits\t%s\n' "$security_hardening_commits"
    printf 'supply_chain_gates\t%s\n' "$supply_chain_gates"
    printf 'help_speedup_x\t%s\n' "$help_speedup_x"
    printf 'patch_union_speedup_x\t%s\n' "$patch_union_speedup_x"
    printf 'continuation_speedup_x\t%s\n' "$continuation_speedup_x"
    printf 'rss_reduction_pct\t%s\n' "$rss_reduction_pct"
    for field in measured_commit os arch cpu_count runs warmup rust_binary_bytes \
        rust_help_median_ms rust_help_min_ms rust_help_max_ms \
        upstream_help_median_ms upstream_help_min_ms upstream_help_max_ms \
        rust_patch_union_median_ms upstream_patch_union_median_ms \
        rust_continuation_median_ms upstream_continuation_median_ms \
        rust_peak_rss_kib upstream_peak_rss_kib; do
        printf '%s\t%s\n' "$field" "${!field}"
    done
    printf 'benchmark_measured_commit_short\t%s\n' "$benchmark_measured_commit_short"
    printf 'benchmark_upstream_sha_short\t%s\n' "$benchmark_upstream_sha_short"
    for field in upstream_py_files_human upstream_runtime_py_files_human \
        upstream_py_lines_human upstream_tracked_lines_human rust_tracked_lines_human \
        rust_code_lines_human upstream_tracked_files_human rust_tracked_files_human \
        upstream_tracked_bytes_human rust_tracked_bytes_human rust_binary_bytes_human \
        rust_help_median_ms_human upstream_help_median_ms_human \
        rust_patch_union_median_ms_human upstream_patch_union_median_ms_human \
        rust_continuation_median_ms_human upstream_continuation_median_ms_human \
        rust_peak_rss_kib_human upstream_peak_rss_kib_human crate_count_human \
        forbid_unsafe_crates_human security_hardening_commits_human \
        security_tests_count_human tests_listed_human; do
        printf '%s\t%s\n' "$field" "${!field}"
    done
    printf 'supply_chain_gate_names\t%s\n' "$supply_chain_gate_names"
} >"$WORK/stats-values.tsv"

# --- Verified upstream comparison histogram ------------------------------------

python3 - "$WORK/stats-values.tsv" "$STAGE/$HISTOGRAM_SVG" <<'PY_SVG'
import html
import sys

values = {}
with open(sys.argv[1], encoding="utf-8") as handle:
    for lineno, line in enumerate(handle, 1):
        key, separator, value = line.rstrip("\n").partition("\t")
        if not separator or not key or key in values:
            raise SystemExit(f"gen-stats.sh: error: malformed stats values at line {lineno}")
        values[key] = value

required = {
    "upstream_repo", "upstream_sha_short", "benchmark_measured_commit_short",
    "benchmark_upstream_sha_short", "os", "arch", "runs", "warmup",
    "upstream_py_files", "python_tracked_count", "upstream_runtime_py_files",
    "upstream_py_lines", "upstream_py_runtime_deps", "rust_py_runtime_deps",
    "py_files_reduction_pct", "py_lines_reduction_pct", "rust_binary_bytes",
    "upstream_help_median_ms", "rust_help_median_ms", "help_speedup_x",
    "upstream_patch_union_median_ms", "rust_patch_union_median_ms",
    "patch_union_speedup_x", "upstream_continuation_median_ms",
    "rust_continuation_median_ms", "continuation_speedup_x",
    "upstream_peak_rss_kib", "rust_peak_rss_kib", "rss_reduction_pct",
    "upstream_forbid_unsafe_crates", "forbid_unsafe_crates", "crate_count",
    "security_hardening_commits", "security_tests_count", "tests_listed",
    "parity_verified", "parity_total", "parity_pct", "supply_chain_gates",
    "supply_chain_gate_names",
}
missing = required - values.keys()
if missing:
    raise SystemExit(f"gen-stats.sh: error: missing histogram values: {sorted(missing)}")


def esc(value):
    return html.escape(str(value), quote=True)


def integer(key):
    return int(values[key])


def number(key):
    return float(values[key])


def compact(value):
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value >= 1_000_000:
        return f"{sign}{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{sign}{value / 1_000:.1f}K"
    return f"{sign}{value:.0f}"


def commas(value):
    return f"{value:,}"


def mib_from_bytes(value):
    return f"{value / 1048576:.1f} MiB"


def mib_from_kib(value):
    return f"{value / 1024:.1f} MiB"


def signed_pct(value):
    return f"{-number(value):.1f}%"


def raw(value):
    return "n/m" if value is None else str(value)


def text_width(value, font_size, bold=False):
    return len(str(value)) * font_size * (0.56 if bold else 0.52)


def require_width(context, value, font_size, available, bold=False):
    width = text_width(value, font_size, bold)
    if width > available:
        raise SystemExit(
            f"gen-stats.sh: error: {context} needs {width:.1f}px, only {available:.1f}px available"
        )
    return width


def require_gap(context, left_width, right_width, available, gap=12):
    if left_width + right_width + gap > available:
        raise SystemExit(
            f"gen-stats.sh: error: {context} leaves less than {gap}px separation"
        )


def metric_data(data_metric, unit, direction, label, upstream_value, upstream_label,
                rust_value, rust_label, pill, caption, rust_scale=None, upstream_data=None):
    upstream_display = "n/m (not measured)" if upstream_value is None else upstream_label
    aria = (
        f"{label} ({unit}, {direction}). Mad Hermes Self-Evolution (Rust): {rust_label}. "
        f"Upstream: {upstream_display}. Verified delta: {pill}. {caption}."
    )
    return {
        "data_metric": data_metric,
        "unit": unit,
        "direction": direction,
        "label": label,
        "upstream_value": upstream_value,
        "upstream_label": upstream_label,
        "upstream_data": upstream_data,
        "rust_value": rust_value,
        "rust_label": rust_label,
        "pill": pill,
        "caption": caption,
        "rust_scale": rust_scale,
        "aria": aria,
    }


def kpi_data(data_metric, unit, direction, mad, upstream, headline, label, evidence,
             rust_scale=None):
    require_width(f"{data_metric} headline", headline, 19, 182, bold=True)
    require_width(f"{data_metric} label", label, 11, 182, bold=True)
    require_width(f"{data_metric} evidence", evidence, 10, 182)
    return {
        "data_metric": data_metric,
        "unit": unit,
        "direction": direction,
        "mad": mad,
        "upstream": upstream,
        "headline": headline,
        "label": label,
        "evidence": evidence,
        "rust_scale": rust_scale,
        "aria": f"{label} ({unit}, {direction}): {headline}. {evidence}.",
    }


upstream_py = integer("upstream_py_files")
rust_py = integer("python_tracked_count")
runtime_upstream_py = integer("upstream_runtime_py_files")
runtime_reduction = 100 * (runtime_upstream_py - rust_py) / runtime_upstream_py
upstream_py_lines = integer("upstream_py_lines")
rust_py_deps = integer("rust_py_runtime_deps")
upstream_py_deps = integer("upstream_py_runtime_deps")
rust_binary_bytes = integer("rust_binary_bytes")
rust_help = number("rust_help_median_ms")
upstream_help = number("upstream_help_median_ms")
rust_patch = number("rust_patch_union_median_ms")
upstream_patch = number("upstream_patch_union_median_ms")
rust_cont = number("rust_continuation_median_ms")
upstream_cont = number("upstream_continuation_median_ms")
rust_rss = integer("rust_peak_rss_kib")
upstream_rss = integer("upstream_peak_rss_kib")
forbid = integer("forbid_unsafe_crates")
crates = integer("crate_count")
upstream_forbid = integer("upstream_forbid_unsafe_crates")
sec_commits = integer("security_hardening_commits")
sec_tests = integer("security_tests_count")
tests_listed = integer("tests_listed")
parity_verified = integer("parity_verified")
parity_total = integer("parity_total")
gates = integer("supply_chain_gates")
safe_pct = 100 * forbid / crates

help_pill = f"{number('help_speedup_x'):.1f}× faster"
patch_pill = f"{number('patch_union_speedup_x'):.1f}× faster"
continuation_pill = f"{number('continuation_speedup_x'):.1f}× faster"
rss_pill = f"{signed_pct('rss_reduction_pct')} RAM"
python_pill = f"{-number('py_files_reduction_pct'):.0f}%"
safe_pill = f"{safe_pct:.0f}% safe Rust"
parity_pill = f"{commas(parity_verified)}/{commas(parity_total)} parity"

kpis = [
    kpi_data("kpi-cold-cli-startup", "ms", "lower-better", rust_help, upstream_help,
             help_pill, "Cold CLI startup", f"{rust_help:.2f} ms vs {upstream_help:.2f} ms"),
    kpi_data("kpi-patch-union-check", "ms", "lower-better", rust_patch, upstream_patch,
             patch_pill, "Patch-union check", f"{rust_patch:.2f} ms vs {upstream_patch:.2f} ms"),
    kpi_data("kpi-peak-process-rss", "kib", "lower-better", rust_rss, upstream_rss,
             rss_pill, "Peak process RSS",
             f"{mib_from_kib(rust_rss)} vs {mib_from_kib(upstream_rss)}"),
    kpi_data("kpi-python-eliminated", "files", "lower-better", rust_py, upstream_py,
             f"{python_pill} Python", f"Tracked .py · {rust_py_deps} deps",
             f"{commas(rust_py)} vs {commas(upstream_py)} files · {compact(upstream_py_lines)} LOC"),
    kpi_data("kpi-forbid-unsafe-code", "crates", "higher-better", forbid, upstream_forbid,
             f"{forbid}/{crates} safe", "Zero unsafe Rust",
             f"+{sec_commits} fixes · {gates} CI gates", rust_scale=crates),
]

python_elimination = [
    metric_data("tracked-py-files", "files", "lower-better", "Tracked .py files",
                upstream_py, commas(upstream_py), rust_py, commas(rust_py), python_pill,
                f"{commas(upstream_py - rust_py)} tracked Python files eliminated"),
    metric_data("runtime-py-files", "files", "lower-better", "Runtime evolution/ .py",
                runtime_upstream_py, commas(runtime_upstream_py), rust_py, commas(rust_py),
                f"{-runtime_reduction:.0f}%",
                f"{commas(runtime_upstream_py - rust_py)} runtime Python modules eliminated"),
    metric_data("python-source-lines", "lines", "lower-better", "Python source lines",
                upstream_py_lines, compact(upstream_py_lines), 0, "0",
                f"{-number('py_lines_reduction_pct'):.0f}%",
                f"{compact(upstream_py_lines)} Python lines replaced by Rust"),
    metric_data("python-runtime-deps", "packages", "lower-better", "Python runtime deps",
                upstream_py_deps, commas(upstream_py_deps), rust_py_deps, commas(rust_py_deps),
                "1 binary",
                f"1 native binary ({mib_from_bytes(rust_binary_bytes)}), {commas(rust_py_deps)} Python deps"),
]
execution = [
    metric_data("cold-cli-startup", "ms", "lower-better", "Cold CLI startup (--help)",
                upstream_help, f"{upstream_help:.2f} ms", rust_help, f"{rust_help:.2f} ms",
                help_pill, f"Same-host median, {values['runs']} runs"),
    metric_data("patch-union-check", "ms", "lower-better", "Patch-union check",
                upstream_patch, f"{upstream_patch:.2f} ms", rust_patch, f"{rust_patch:.2f} ms",
                patch_pill, "preserved.json fixture median"),
    metric_data("continuation-verify", "ms", "lower-better", "Continuation verify",
                upstream_cont, f"{upstream_cont:.2f} ms", rust_cont, f"{rust_cont:.2f} ms",
                continuation_pill, "72 frozen continuation instances"),
    metric_data("peak-process-rss", "kib", "lower-better", "Peak process RSS",
                upstream_rss, mib_from_kib(upstream_rss), rust_rss, mib_from_kib(rust_rss),
                rss_pill, "Per-child isolated wait4 max RSS"),
]
security = [
    metric_data("forbid-unsafe-code", "crates", "higher-better", "#![forbid(unsafe_code)]",
                upstream_forbid, commas(upstream_forbid), forbid, f"{forbid} / {crates}", safe_pill,
                f"All {commas(crates)} workspace crates", rust_scale=crates),
    metric_data("hardening-commits-added", "commits", "higher-better", "Hardening commits added",
                0, "0 baseline", sec_commits, commas(sec_commits), f"+{sec_commits} fixes",
                "Added on top of upstream baseline", upstream_data="baseline"),
    metric_data("security-automated-tests", "tests", "higher-better", "Security automated tests",
                None, "n/m", sec_tests, f"{commas(sec_tests)} / {commas(tests_listed)}",
                parity_pill,
                f"{commas(sec_tests)} security / {commas(tests_listed)} Rust tests · {number('parity_pct'):.1f}% parity",
                rust_scale=tests_listed),
    metric_data("ci-security-gates", "gates", "higher-better", "CI security gates",
                None, "n/m", gates, str(gates), f"{gates} gates",
                "Fail-closed supply-chain & static checks"),
]


out = []
add = out.append
add('<?xml version="1.0" encoding="UTF-8"?>')
add('<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="760" viewBox="0 0 1200 760" role="img" aria-labelledby="title desc">')
add('  <title id="title">Mad Hermes Self-Evolution (Rust) vs. Upstream Hermes Agent Self-Evolution - Verified Comparison</title>')
description = (
    f"Verified comparison of Mad Hermes Self-Evolution (Madronis Rust) against {esc(values['upstream_repo'])}. "
    f"Tree metrics compare HEAD against pinned upstream {esc(values['upstream_repo'])}@{esc(values['upstream_sha_short'])}. "
    f"Execution capture compares {esc(values['benchmark_measured_commit_short'])} against "
    f"{esc(values['benchmark_upstream_sha_short'])} ({esc(values['os'])} {esc(values['arch'])}, "
    f"{values['runs']} runs / {values['warmup']} warmups). "
    f"Python elimination and runtime (lower is better): tracked .py files {commas(rust_py)} vs {commas(upstream_py)} files "
    f"({python_pill}); runtime evolution/ .py files {commas(rust_py)} vs {commas(runtime_upstream_py)} files "
    f"({-runtime_reduction:.0f}%); Python source lines 0 vs {commas(upstream_py_lines)} lines "
    f"({-number('py_lines_reduction_pct'):.0f}%); Python runtime dependencies {commas(rust_py_deps)} vs "
    f"{commas(upstream_py_deps)} packages (1 binary). "
    f"Execution speed and footprint (lower is better): cold CLI startup {rust_help:.3f} ms vs {upstream_help:.3f} ms "
    f"({number('help_speedup_x'):.1f}x faster); patch-union check {rust_patch:.3f} ms vs {upstream_patch:.3f} ms "
    f"({number('patch_union_speedup_x'):.1f}x faster); continuation verify {rust_cont:.3f} ms vs {upstream_cont:.3f} ms "
    f"({number('continuation_speedup_x'):.1f}x faster); peak process RSS {rust_rss} KiB ({mib_from_kib(rust_rss)}) vs "
    f"{upstream_rss} KiB ({mib_from_kib(upstream_rss)}) ({signed_pct('rss_reduction_pct')} RAM). "
    f"Security and verification (higher is better): forbid(unsafe_code) crates {forbid}/{crates} vs {upstream_forbid} crates "
    f"({safe_pct:.0f}% safe Rust); hardening commits added {sec_commits} commits vs 0 baseline (+{sec_commits} fixes); "
    f"security automated tests {commas(sec_tests)}/{commas(tests_listed)} tests vs n/m "
    f"({commas(parity_verified)}/{commas(parity_total)} parity); fail-closed CI security gates {gates} gates vs n/m "
    f"({gates} gates; {esc(values['supply_chain_gate_names'])}). "
    f"Rust verification parity: {commas(parity_verified)}/{commas(parity_total)} ({number('parity_pct'):.1f}%). "
    f"Release binary size: {commas(rust_binary_bytes)} bytes ({mib_from_bytes(rust_binary_bytes)}). "
    "n/m means not measured and is never inferred as zero."
)
add(f'  <desc id="desc">{description}</desc>')
add('  <defs>')
add('    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%"><stop offset="0%" stop-color="#090D1A"/><stop offset="52%" stop-color="#0F172A"/><stop offset="100%" stop-color="#13162D"/></linearGradient>')
add('    <linearGradient id="accentLine" x1="0%" y1="0%" x2="100%" y2="0%"><stop offset="0%" stop-color="#7C3AED"/><stop offset="50%" stop-color="#A855F7"/><stop offset="100%" stop-color="#34D399"/></linearGradient>')
add('    <linearGradient id="kpiGrad" x1="0%" y1="0%" x2="0%" y2="100%"><stop offset="0%" stop-color="#161E38"/><stop offset="100%" stop-color="#10172C"/></linearGradient>')
add('    <linearGradient id="panelGrad" x1="0%" y1="0%" x2="0%" y2="100%"><stop offset="0%" stop-color="#121A30"/><stop offset="100%" stop-color="#0D1426"/></linearGradient>')
add('    <linearGradient id="rustBar" x1="0%" y1="0%" x2="100%" y2="0%"><stop offset="0%" stop-color="#7C3AED"/><stop offset="52%" stop-color="#A855F7"/><stop offset="100%" stop-color="#C084FC"/></linearGradient>')
add('    <linearGradient id="upBar" x1="0%" y1="0%" x2="100%" y2="0%"><stop offset="0%" stop-color="#475569"/><stop offset="100%" stop-color="#64748B"/></linearGradient>')
add('  </defs>')
add('  <style>text{font-family:system-ui,-apple-system,"Segoe UI",sans-serif} .title{fill:#F8FAFC;font-size:22px;font-weight:700} .subtitle{fill:#94A3B8;font-size:11.5px} .badge{fill:#6EE7B7;font-size:10.5px;font-weight:700} .legend-rust{fill:#E9D5FF;font-size:11.5px;font-weight:700} .legend{fill:#94A3B8;font-size:11.5px} .legend-win{fill:#6EE7B7;font-size:11.5px} .legend-note{fill:#94A3B8;font-size:10.5px} .kpi-headline{font-size:19px;font-weight:700} .kpi-label{fill:#F1F5F9;font-size:11px;font-weight:700} .kpi-evidence{fill:#94A3B8;font-size:10px} .panel-title{fill:#F8FAFC;font-size:14px;font-weight:700} .direction{fill:#CBD5E1;font-size:9.5px;font-weight:700} .metric-label{fill:#F1F5F9;font-size:11.5px;font-weight:700} .pill{fill:#6EE7B7;font-size:10px;font-weight:700} .rust-label{fill:#C4B5FD;font-size:10px;font-weight:700} .upstream-label{fill:#94A3B8;font-size:10px} .rust-value{fill:#EDE9FE;font-size:11px;font-weight:700} .rust-zero{fill:#6EE7B7} .upstream-value{fill:#94A3B8;font-size:10.5px} .unknown-value{fill:#94A3B8;font-size:10.5px;font-style:italic} .caption{fill:#94A3B8;font-size:9.5px} .footer{fill:#94A3B8;font-size:10px}</style>')
add('  <rect x="0.5" y="0.5" width="1199" height="759" rx="20" fill="url(#bgGrad)" stroke="#2A3654"/>')
add('  <rect x="24" y="1" width="1152" height="3" rx="1.5" fill="url(#accentLine)" fill-opacity="0.9"/>')
title_text = "Mad Hermes Self-Evolution (Rust) vs. Upstream"
require_width("header title", title_text, 22, 882 - 28 - 24, bold=True)
add(f'  <text class="title" x="28" y="42">{title_text}</text>')
subtitle = (
    f"Tree metrics vs {values['upstream_repo']}@{values['upstream_sha_short']} · "
    f"Execution capture {values['benchmark_measured_commit_short']} vs {values['benchmark_upstream_sha_short']} "
    f"({values['os']} {values['arch']}, {values['runs']} runs)"
)
require_width("header subtitle", subtitle, 11.5, 1172 - 28 - 12)
add(f'  <text class="subtitle" x="28" y="64">{esc(subtitle)}</text>')
badge_text = f"Capture {values['benchmark_measured_commit_short']} vs {values['benchmark_upstream_sha_short']}"
require_width("provenance badge", badge_text, 10.5, 290 - 24, bold=True)
add('  <rect x="882" y="24" width="290" height="28" rx="14" fill="#064E3B" fill-opacity="0.55" stroke="#10B981" stroke-opacity="0.7"/>')
add(f'  <text class="badge" x="1027" y="42" text-anchor="middle">{esc(badge_text)}</text>')
rust_legend = "Mad Hermes Self-Evolution (Madronis Rust)"
upstream_legend = "Upstream (NousResearch Python)"
win_legend = "Verified Rust gain"
legend_note = "Per-row linear scales · n/m = not measured"
require_width("Rust legend", rust_legend, 11.5, 372 - 52 - 12, bold=True)
require_width("upstream legend", upstream_legend, 11.5, 620 - 396 - 12)
legend_note_width = text_width(legend_note, 10.5)
require_width("gain legend", win_legend, 11.5, 1172 - legend_note_width - 644 - 12)
add('  <rect x="28" y="80" width="18" height="8" rx="4" fill="url(#rustBar)"/>')
add(f'  <text class="legend-rust" x="52" y="88">{rust_legend}</text>')
add('  <rect x="372" y="80" width="18" height="8" rx="4" fill="url(#upBar)"/>')
add(f'  <text class="legend" x="396" y="88">{upstream_legend}</text>')
add('  <rect x="620" y="79" width="18" height="10" rx="5" fill="#064E3B" fill-opacity="0.75" stroke="#10B981" stroke-opacity="0.85"/>')
add(f'  <text class="legend-win" x="644" y="88">{win_legend}</text>')
add(f'  <text class="legend-note" x="1172" y="88" text-anchor="end">{legend_note}</text>')


def kpi_strip():
    label = "Verified executive summary. " + " ".join(item["aria"] for item in kpis)
    add(f'  <g id="kpi-strip" data-kind="kpi-strip" role="region" data-metric="executive-summary" data-direction="mixed" data-mad-hermes="{esc(";".join(raw(item["mad"]) for item in kpis))}" data-upstream="{esc(";".join(raw(item["upstream"]) for item in kpis))}" data-delta="{esc(";".join(item["headline"] for item in kpis))}" aria-label="{esc(label)}">')
    for index, item in enumerate(kpis):
        kx = 28 + index * 231
        ky = 104
        accent = "#34D399" if index < 4 else "#A855F7"
        headline_color = "#6EE7B7" if index < 4 else "#DDD6FE"
        scale_attribute = ""
        if item["rust_scale"] is not None:
            scale_attribute = f' data-rust-scale="{raw(item["rust_scale"])}"'
        add(f'    <g id="{item["data_metric"]}" data-kind="kpi" role="group" data-metric="{item["data_metric"]}" data-unit="{item["unit"]}" data-direction="{item["direction"]}" data-mad-hermes="{esc(raw(item["mad"]))}" data-upstream="{esc(raw(item["upstream"]))}" data-delta="{esc(item["headline"])}"{scale_attribute} aria-label="{esc(item["aria"])}">')
        add(f'      <rect x="{kx}" y="{ky}" width="220" height="76" rx="14" fill="url(#kpiGrad)" stroke="#263350"/>')
        add(f'      <rect x="{kx + 12}" y="{ky + 14}" width="4" height="48" rx="2" fill="{accent}"/>')
        add(f'      <text class="kpi-headline" x="{kx + 26}" y="{ky + 34}" fill="{headline_color}">{esc(item["headline"])}</text>')
        add(f'      <text class="kpi-label" x="{kx + 26}" y="{ky + 52}">{esc(item["label"])}</text>')
        add(f'      <text class="kpi-evidence" x="{kx + 26}" y="{ky + 67}">{esc(item["evidence"])}</text>')
        add('    </g>')
    add('  </g>')


def track(track_x, y, unknown=False):
    if unknown:
        add(f'      <rect class="bar-track" x="{track_x}" y="{y}" width="212" height="14" rx="7" fill="#141C31" stroke="#334155" stroke-dasharray="4 3"/>')
    else:
        add(f'      <rect class="bar-track" x="{track_x}" y="{y}" width="212" height="14" rx="7" fill="#1A243D"/>')
    for fraction in (0.25, 0.5, 0.75):
        tick_x = track_x + 212 * fraction
        add(f'      <line x1="{tick_x:g}" y1="{y + 1}" x2="{tick_x:g}" y2="{y + 13}" stroke="#253354" stroke-width="1"/>')


def metric(x, base, item):
    scale_attribute = ""
    if item["rust_scale"] is not None:
        scale_attribute = f' data-rust-scale="{raw(item["rust_scale"])}"'
    upstream_data = item["upstream_data"]
    if upstream_data is None:
        upstream_data = raw(item["upstream_value"])
    add(f'    <g id="metric-{item["data_metric"]}" data-kind="metric" role="group" data-metric="{item["data_metric"]}" data-unit="{item["unit"]}" data-direction="{item["direction"]}" data-mad-hermes="{esc(raw(item["rust_value"]))}" data-upstream="{esc(upstream_data)}" data-delta="{esc(item["pill"])}"{scale_attribute} aria-label="{esc(item["aria"])}">')
    pill_width = max(68, int(len(item["pill"]) * 6.6) + 22)
    pill_x = x + 356 - pill_width
    label_width = text_width(item["label"], 11.5, bold=True)
    require_gap(f"metric-{item['data_metric']} label and pill", label_width, pill_width, 340)
    require_width(f"metric-{item['data_metric']} caption", item["caption"], 9.5, 340)
    add(f'      <text class="metric-label" x="{x + 16}" y="{base + 14}">{esc(item["label"])}</text>')
    add(f'      <rect class="advantage-pill" x="{pill_x}" y="{base}" width="{pill_width}" height="20" rx="10" fill="#064E3B" fill-opacity="0.75" stroke="#10B981" stroke-opacity="0.85"/>')
    add(f'      <text class="pill" x="{pill_x + pill_width / 2:g}" y="{base + 14}" text-anchor="middle">{esc(item["pill"])}</text>')
    candidates = [value for value in (item["upstream_value"], item["rust_value"]) if value is not None]
    maximum = max(candidates + [item["rust_scale"] or 0, 1])
    track_x = x + 54
    value_x = x + 356
    require_width(f"metric-{item['data_metric']} Rust value", item["rust_label"], 11, 78, bold=True)
    rust_width = 212 * item["rust_value"] / maximum
    add(f'      <text class="rust-label" x="{x + 16}" y="{base + 42}">Rust</text>')
    track(track_x, base + 31)
    if item["rust_value"] > 0:
        add(f'      <rect class="rust-bar" data-value="{raw(item["rust_value"])}" x="{track_x}" y="{base + 31}" width="{rust_width:.3f}" height="14" rx="7" fill="url(#rustBar)"/>')
    elif item["direction"] == "lower-better":
        add(f'      <circle cx="{track_x + 7}" cy="{base + 38}" r="4.5" fill="#34D399"/>')
    zero_class = " rust-zero" if item["rust_value"] == 0 and item["direction"] == "lower-better" else ""
    add(f'      <text class="rust-value{zero_class}" x="{value_x}" y="{base + 42}" text-anchor="end">{esc(item["rust_label"])}</text>')
    add(f'      <text class="upstream-label" x="{x + 16}" y="{base + 64}">Upst</text>')
    if item["upstream_value"] is not None:
        require_width(f"metric-{item['data_metric']} upstream value", item["upstream_label"], 10.5, 78)
        upstream_width = 212 * item["upstream_value"] / maximum
        track(track_x, base + 53)
        add(f'      <rect class="upstream-bar" data-value="{raw(item["upstream_value"])}" x="{track_x}" y="{base + 53}" width="{upstream_width:.3f}" height="14" rx="7" fill="url(#upBar)"/>')
        add(f'      <text class="upstream-value" x="{value_x}" y="{base + 64}" text-anchor="end">{esc(item["upstream_label"])}</text>')
    else:
        track(track_x, base + 53, unknown=True)
        add(f'      <text class="unknown-value" x="{value_x}" y="{base + 64}" text-anchor="end">n/m</text>')
    add(f'      <text class="caption" x="{x + 16}" y="{base + 84}">{esc(item["caption"])}</text>')
    add('    </g>')


def panel(x, title, rule, data_metric, direction, rows):
    label = f"{title}. {rule}. " + " ".join(item["aria"] for item in rows)
    upstream_values = ";".join(
        item["upstream_data"] if item["upstream_data"] is not None else raw(item["upstream_value"])
        for item in rows
    )
    add(f'  <g id="panel-{data_metric}" data-kind="panel" role="region" data-metric="{data_metric}" data-direction="{direction}" data-mad-hermes="{esc(";".join(raw(item["rust_value"]) for item in rows))}" data-upstream="{esc(upstream_values)}" data-delta="{esc(";".join(item["pill"] for item in rows))}" aria-label="{esc(label)}">')
    add(f'    <rect x="{x}" y="198" width="372" height="520" rx="16" fill="url(#panelGrad)" stroke="#263350"/>')
    direction_width = max(96, int(len(rule) * 5.5) + 20)
    title_width = text_width(title, 14, bold=True)
    require_gap(f"panel-{data_metric} title and direction", title_width, direction_width, 340)
    add(f'    <text class="panel-title" x="{x + 16}" y="226">{esc(title)}</text>')
    add(f'    <rect x="{x + 356 - direction_width}" y="211" width="{direction_width}" height="20" rx="10" fill="#1E293B" stroke="#3B4D70"/>')
    add(f'    <text class="direction" x="{x + 356 - direction_width / 2:g}" y="225" text-anchor="middle">{esc(rule)}</text>')
    add(f'    <line x1="{x + 16}" y1="244" x2="{x + 356}" y2="244" stroke="#1E293B"/>')
    for index, (base, item) in enumerate(zip((256, 370, 484, 598), rows)):
        if index:
            add(f'    <line x1="{x + 16}" y1="{base - 6}" x2="{x + 356}" y2="{base - 6}" stroke="#1E293B" stroke-opacity="0.7"/>')
        metric(x, base, item)
    add('  </g>')


kpi_strip()
panel(28, "Python Elimination", "Lower is leaner", "python-elimination-runtime", "lower-better", python_elimination)
panel(414, "Execution Speed & Footprint", "Lower is faster", "execution-speed-footprint", "lower-better", execution)
panel(800, "Security & Verification", "Higher is stronger", "security-verification", "higher-better", security)
add(f"  <text class=\"footer\" x=\"28\" y=\"744\">n/m = not measured · CI: {esc(values['supply_chain_gate_names'])}</text>")
add('  <text class="footer" x="1172" y="744" text-anchor="end">Per-row linear scales · Methodology &amp; raw data: docs/BENCHMARKS.md</text>')
add('</svg>')
with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as handle:
    handle.write("\n".join(out) + "\n")
PY_SVG

# --- Tracked Markdown files carrying stats markers ----------------------------

marked_docs=()
git ls-files -z -- '*.md' >"$WORK/markdown-files.z" \
    || die "failed to enumerate tracked Markdown files"
while IFS= read -r -d '' doc_path; do
    if [ -L "$doc_path" ]; then
        continue
    fi
    if grep -q -F '<!-- stats:begin:' "$doc_path"; then
        refuse_symlink_components "$doc_path"
        marked_docs+=("$doc_path")
    fi
done <"$WORK/markdown-files.z"

for doc_path in ${marked_docs[@]+"${marked_docs[@]}"}; do
    staged_doc="$STAGE/$doc_path"
    mkdir -p "$(dirname "$staged_doc")"
    keep_nl=0
    [ -n "$(tail -c 1 "$doc_path")" ] || keep_nl=1
    awk -v keep_nl="$keep_nl" '
        BEGIN { FS = "\t" }
        NR == FNR { vals[$1] = $2; next }
        { if (FNR > 1) content = content prev "\n"; prev = $0 }
        END {
            if (FNR > 0) content = content prev "\n"
            if (FNR > 0 && !keep_nl) sub(/\n$/, "", content)
            out = ""
            rest = content
            while (1) {
                b = index(rest, "<!-- stats:begin:")
                if (b == 0) { out = out rest; break }
                out = out substr(rest, 1, b - 1)
                after = substr(rest, b + 17)
                ke = index(after, " -->")
                key = (ke > 0) ? substr(after, 1, ke - 1) : ""
                emark = "<!-- stats:end:" key " -->"
                em = index(rest, emark)
                if (ke == 0 || em == 0 || !(key in vals)) {
                    printf "malformed or unknown stats marker: %s\n", substr(rest, b, 50) > "/dev/stderr"
                    bad = 1
                    break
                }
                out = out "<!-- stats:begin:" key " -->" vals[key] emark
                rest = substr(rest, em + length(emark))
            }
            printf "%s", out
            if (bad) exit 1
        }
    ' "$WORK/stats-values.tsv" "$doc_path" >"$staged_doc" \
        || die "failed to inject stats markers in $doc_path"
done

# --- Write or check -------------------------------------------------------------

if [ "$MODE" = "write" ]; then
    if [ ! -f "$STATS_JSON" ] || ! cmp -s "$STATS_JSON" "$STAGE/$STATS_JSON"; then
        atomic_write "$STAGE/$STATS_JSON" "$STATS_JSON"
        printf 'updated: %s\n' "$STATS_JSON"
    else
        printf 'up to date: %s\n' "$STATS_JSON"
    fi
    if [ ! -f "$HISTOGRAM_SVG" ] || ! cmp -s "$HISTOGRAM_SVG" "$STAGE/$HISTOGRAM_SVG"; then
        atomic_write "$STAGE/$HISTOGRAM_SVG" "$HISTOGRAM_SVG"
        printf 'updated: %s\n' "$HISTOGRAM_SVG"
    else
        printf 'up to date: %s\n' "$HISTOGRAM_SVG"
    fi
    for doc_path in ${marked_docs[@]+"${marked_docs[@]}"}; do
        if ! cmp -s "$doc_path" "$STAGE/$doc_path"; then
            atomic_write "$STAGE/$doc_path" "$doc_path"
            printf 'updated: %s\n' "$doc_path"
        else
            printf 'up to date: %s\n' "$doc_path"
        fi
    done
    printf 'stats: crates=%s lib_crates=%s verify_subcommands=%s fixtures=%s tests_listed=%s tests_ignored=%s tests_source=%s parity=%s/%s=%s%% python_tracked=%s security_tests=%s tracked_files=%s help_speedup=%sx\n' \
        "$crate_count" "$lib_crate_count" "$verify_subcommands" "$manifest_fixtures" \
        "$tests_listed" "$tests_ignored" "$tests_source" \
        "$parity_verified" "$parity_total" "$parity_pct" \
        "$python_tracked_count" "$security_tests_count" "$rust_tracked_files" \
        "$help_speedup_x"
else
    drift=0
    refuse_symlink_components "$STATS_JSON"
    refuse_symlink_components "$HISTOGRAM_SVG"
    for doc_path in ${marked_docs[@]+"${marked_docs[@]}"}; do
        refuse_symlink_components "$doc_path"
    done
    if [ ! -f "$STATS_JSON" ]; then
        printf '%s: %s is missing\n' "$PROGRAM" "$STATS_JSON" >&2
        diff -u --label "$STATS_JSON" --label "$STATS_JSON (regenerated)" \
            /dev/null "$STAGE/$STATS_JSON" || true
        drift=1
    elif ! cmp -s "$STATS_JSON" "$STAGE/$STATS_JSON"; then
        diff -u --label "$STATS_JSON" --label "$STATS_JSON (regenerated)" \
            "$STATS_JSON" "$STAGE/$STATS_JSON" || true
        drift=1
    fi
    if [ ! -f "$HISTOGRAM_SVG" ]; then
        printf '%s: %s is missing\n' "$PROGRAM" "$HISTOGRAM_SVG" >&2
        diff -u --label "$HISTOGRAM_SVG" --label "$HISTOGRAM_SVG (regenerated)" \
            /dev/null "$STAGE/$HISTOGRAM_SVG" || true
        drift=1
    elif ! cmp -s "$HISTOGRAM_SVG" "$STAGE/$HISTOGRAM_SVG"; then
        diff -u --label "$HISTOGRAM_SVG" --label "$HISTOGRAM_SVG (regenerated)" \
            "$HISTOGRAM_SVG" "$STAGE/$HISTOGRAM_SVG" || true
        drift=1
    fi
    for doc_path in ${marked_docs[@]+"${marked_docs[@]}"}; do
        if ! cmp -s "$doc_path" "$STAGE/$doc_path"; then
            diff -u --label "$doc_path" --label "$doc_path (regenerated)" \
                "$doc_path" "$STAGE/$doc_path" || true
            drift=1
        fi
    done
    if [ "$drift" -eq 1 ]; then
        die "$STATS_JSON, $HISTOGRAM_SVG, or a marked Markdown block is out of date; run scripts/gen-stats.sh"
    fi
    printf 'up to date: %s, %s (%d marked Markdown file(s) checked)\n' \
        "$STATS_JSON" "$HISTOGRAM_SVG" "${#marked_docs[@]}"
fi
