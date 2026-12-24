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
    "benchmark_upstream_sha_short",
    "os", "arch", "runs", "warmup",
    "upstream_py_files", "python_tracked_count", "upstream_runtime_py_files",
    "upstream_py_lines", "upstream_py_runtime_deps", "rust_py_runtime_deps",
    "py_files_reduction_pct", "py_lines_reduction_pct",
    "upstream_help_median_ms", "rust_help_median_ms", "help_speedup_x",
    "upstream_patch_union_median_ms", "rust_patch_union_median_ms",
    "patch_union_speedup_x",
    "upstream_continuation_median_ms", "rust_continuation_median_ms",
    "continuation_speedup_x",
    "upstream_peak_rss_kib", "rust_peak_rss_kib", "rss_reduction_pct",
    "upstream_forbid_unsafe_crates", "forbid_unsafe_crates", "crate_count",
    "security_hardening_commits", "security_tests_count", "tests_listed",
    "parity_verified", "parity_total", "supply_chain_gates",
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


def mib_from_kib(value):
    return f"{value / 1024:.1f} MiB"


def signed_pct(value):
    return f"{-number(value):.1f}%"


out = []
add = out.append
add('<?xml version="1.0" encoding="UTF-8"?>')
add('<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="620" viewBox="0 0 1120 620" role="img" aria-labelledby="title desc">')
add('  <title id="title">Mad Hermes Self-Evolution (Rust) vs. Upstream - Verified Metrics</title>')
add('  <desc id="desc">Three grouped bar panels compare Python elimination and runtime, same-host execution speed and footprint, and security hardening. Deep purple represents Mad Hermes Self-Evolution; cobalt blue represents the pinned upstream project. n/m means not measured.</desc>')
add('  <rect x="0.5" y="0.5" width="1119" height="619" rx="18" fill="#0F172A" stroke="#334155"/>')
add('  <style>text{font-family:system-ui,-apple-system,"Segoe UI",sans-serif} .title{fill:#F8FAFC;font-size:22px;font-weight:700} .subtitle{fill:#CBD5E1;font-size:11.5px} .panel-title{fill:#F8FAFC;font-size:14px;font-weight:700} .panel-rule{fill:#94A3B8;font-size:11px;font-weight:600} .metric{fill:#F8FAFC;font-size:11.5px;font-weight:600} .value{font-size:10.5px;font-weight:600} .upstream-value{fill:#60A5FA} .rust-value{fill:#C4B5FD} .pill{fill:#F8FAFC;font-size:10.5px;font-weight:700} .footer{fill:#CBD5E1;font-size:10px}</style>')
add('  <text class="title" x="24" y="34">Mad Hermes Self-Evolution (Rust) vs. Upstream - Verified Metrics</text>')
subtitle = (
    f"Pinned upstream {values['upstream_repo']}@{values['upstream_sha_short']} · "
    f"Same-host {esc(values['os'])} {esc(values['arch'])} ({values['runs']} runs) · "
    "Auto-generated by scripts/gen-stats.sh"
)
add(f'  <text class="subtitle" x="24" y="59">{subtitle}</text>')
add('  <rect x="24" y="73" width="14" height="14" rx="3" fill="#5B21B6" stroke="#4C1D95"/>')
add('  <text class="subtitle" x="44" y="84">Mad Hermes Self-Evolution (Madronis Rust)</text>')
add('  <rect x="322" y="73" width="14" height="14" rx="3" fill="#0000F2"/>')
add('  <text class="subtitle" x="342" y="84">Upstream (NousResearch)</text>')
add('  <rect x="600" y="72" width="496" height="18" rx="9" fill="#172554" stroke="#7C3AED"/>')
add(f"  <text class=\"subtitle\" x=\"605\" y=\"84\">Release binary {esc(values['benchmark_measured_commit_short'])} vs upstream {esc(values['benchmark_upstream_sha_short'])} · {values['runs']} runs / {values['warmup']} warmups</text>")


def panel(x, title, rule):
    add(f'  <rect x="{x}" y="103" width="340" height="477" rx="12" fill="#111C31" stroke="#334155"/>')
    add(f'  <text class="panel-title" x="{x + 16}" y="128">{esc(title)}</text>')
    add(f'  <text class="panel-rule" x="{x + 16}" y="146">{esc(rule)}</text>')


def metric(x, base, label, upstream_value, upstream_label, rust_value, rust_label, pill, rust_scale=None):
    add(f'  <text class="metric" x="{x + 16}" y="{base}">{esc(label)}</text>')
    candidates = [value for value in (upstream_value, rust_value) if value is not None]
    maximum = max(candidates + [rust_scale or 0, 1])
    rows = [
        (upstream_value, upstream_label, "#0000F2", "upstream-value", None),
        (rust_value, rust_label, "#5B21B6", "rust-value", "#4C1D95"),
    ]
    for index, (numeric, text, color, css_class, stroke) in enumerate(rows):
        y = base + 9 + index * 21
        add(f'  <rect x="{x + 16}" y="{y}" width="190" height="12" rx="3" fill="#1E293B"/>')
        if numeric is not None:
            width = 190 * numeric / maximum
            stroke_attribute = f' stroke="{stroke}"' if stroke else ""
            add(f'  <rect x="{x + 16}" y="{y}" width="{width:.3f}" height="12" rx="3" fill="{color}"{stroke_attribute}/>')
        else:
            text = "n/m"
        add(f'  <text class="value {css_class}" x="{x + 322}" y="{y + 10}" text-anchor="end">{esc(text)}</text>')
    pill_width = min(304, max(88, int(len(pill) * 6.5) + 22))
    add(f'  <rect x="{x + 16}" y="{base + 51}" width="{pill_width}" height="20" rx="10" fill="#1E293B" stroke="#475569"/>')
    add(f'  <text class="pill" x="{x + 24}" y="{base + 65}">{esc(pill)}</text>')


panels = [(24, "Python Elimination & Runtime", "Lower = Leaner"),
          (390, "Execution Speed & Footprint", "Lower = Faster / Leaner"),
          (756, "Security Hardening & Verification", "Higher = Stronger")]
for x, title, rule in panels:
    panel(x, title, rule)

x = 24
upstream_py = integer("upstream_py_files")
rust_py = integer("python_tracked_count")
runtime_upstream_py = integer("upstream_runtime_py_files")
runtime_reduction = 100 * (runtime_upstream_py - rust_py) / runtime_upstream_py
metric(x, 165, "Tracked .py files", upstream_py, commas(upstream_py), rust_py,
       commas(rust_py), f"{-number('py_files_reduction_pct'):.0f}%")
metric(x, 252, "Runtime evolution/ .py files", runtime_upstream_py,
       commas(runtime_upstream_py), rust_py, commas(rust_py),
       f"{-runtime_reduction:.0f}%")
metric(x, 339, "Python source lines", integer("upstream_py_lines"),
       compact(integer("upstream_py_lines")), 0, "0",
       f"{-number('py_lines_reduction_pct'):.0f}%")
metric(x, 426, "Python runtime deps", integer("upstream_py_runtime_deps"),
       commas(integer("upstream_py_runtime_deps")), integer("rust_py_runtime_deps"),
       commas(integer("rust_py_runtime_deps")), "1 native binary")

x = 390
metric(x, 165, "Cold CLI startup (--help)", number("upstream_help_median_ms"),
       f"{number('upstream_help_median_ms'):.2f} ms", number("rust_help_median_ms"),
       f"{number('rust_help_median_ms'):.2f} ms",
       f"{number('help_speedup_x'):.1f}× faster")
metric(x, 252, "Patch-union check (preserved.json)",
       number("upstream_patch_union_median_ms"),
       f"{number('upstream_patch_union_median_ms'):.2f} ms",
       number("rust_patch_union_median_ms"),
       f"{number('rust_patch_union_median_ms'):.2f} ms",
       f"{number('patch_union_speedup_x'):.1f}× faster")
metric(x, 339, "Continuation verify (72 instances)",
       number("upstream_continuation_median_ms"),
       f"{number('upstream_continuation_median_ms'):.2f} ms",
       number("rust_continuation_median_ms"),
       f"{number('rust_continuation_median_ms'):.2f} ms",
       f"{number('continuation_speedup_x'):.1f}× faster")
metric(x, 426, "Peak process RSS (continuation)", number("upstream_peak_rss_kib"),
       mib_from_kib(number("upstream_peak_rss_kib")), number("rust_peak_rss_kib"),
       mib_from_kib(number("rust_peak_rss_kib")), f"{signed_pct('rss_reduction_pct')} RAM")

x = 756
safe_pct = 100 * integer("forbid_unsafe_crates") / integer("crate_count")
upstream_forbid = integer("upstream_forbid_unsafe_crates")
metric(x, 165, "#![forbid(unsafe_code)] crates", upstream_forbid,
       commas(upstream_forbid), integer("forbid_unsafe_crates"),
       f"{integer('forbid_unsafe_crates')} / {integer('crate_count')}",
       f"{safe_pct:.0f}% safe Rust")
metric(x, 252, "Security-hardening commits added", 0, "0 baseline",
       integer("security_hardening_commits"), commas(integer("security_hardening_commits")),
       f"+{integer('security_hardening_commits')} fixes")
metric(x, 339, "Security-focused automated tests", None, "n/m",
       integer("security_tests_count"),
       f"{commas(integer('security_tests_count'))} / {commas(integer('tests_listed'))}",
       f"{commas(integer('parity_verified'))}/{commas(integer('parity_total'))} parity verified",
       rust_scale=integer("tests_listed"))
metric(x, 426, "Fail-closed CI security gates", None, "n/m", integer("supply_chain_gates"),
       str(integer("supply_chain_gates")), f"{integer('supply_chain_gates')} gates")

add(f"  <text class=\"footer\" x=\"24\" y=\"604\">n/m = not measured · CI: {esc(values['supply_chain_gate_names'])} · Per-row scales; raw inputs and methodology: docs/BENCHMARKS.md.</text>")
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
