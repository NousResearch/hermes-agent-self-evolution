#!/usr/bin/env bash
# gen-architecture.sh - generate docs/ARCHITECTURE.md from the workspace graph.
#
# The generated document contains a mermaid flowchart TD crate dependency DAG
# across every workspace crate (the root binary plus the crates/ members), the
# feature-gated edge list, and a per-crate inventory table. Only regular
# build dependencies count; development dependencies are excluded.
#
# Two graph sources are supported and must produce byte-identical output:
#   - default: live `cargo metadata --no-deps --locked --offline
#     --format-version 1` (requires cargo and python3 on PATH);
#   - EVOLVE_ARCH_OFFLINE=1: parse Cargo.toml and crates/*/Cargo.toml
#     directly, with no Rust toolchain.
#
# Usage:
#   scripts/gen-architecture.sh            regenerate docs/ARCHITECTURE.md
#   scripts/gen-architecture.sh --check    exit non-zero with a unified diff
#                                          when docs/ARCHITECTURE.md is stale

set -euo pipefail

LC_ALL=C
export LC_ALL

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_FILE="$REPO_ROOT/docs/ARCHITECTURE.md"
OFFLINE="${EVOLVE_ARCH_OFFLINE:-0}"
ACTIVE_TMP=""

MODE="write"

usage() {
    cat <<'USAGE'
gen-architecture.sh - generate docs/ARCHITECTURE.md from the workspace graph.

Usage:
  scripts/gen-architecture.sh            regenerate docs/ARCHITECTURE.md
  scripts/gen-architecture.sh --check    fail with a diff when it is stale

Environment:
  EVOLVE_ARCH_OFFLINE=1   parse Cargo.toml and crates/*/Cargo.toml directly
                          instead of calling cargo metadata (no Rust
                          toolchain needed; byte-identical output)
USAGE
}

die() {
    printf 'gen-architecture.sh: %s\n' "$*" >&2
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

while [ "$#" -gt 0 ]; do
    case "$1" in
        --check)
            MODE="check"
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf 'gen-architecture.sh: unknown argument: %s\n\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

TAB="$(printf '\t')"
WORK="$(mktemp -d)"
cleanup() {
    [ -n "${ACTIVE_TMP:-}" ] && rm -f -- "$ACTIVE_TMP" || true
    rm -rf "$WORK"
}
trap cleanup EXIT INT TERM

NAMES="$WORK/names.txt"          # every workspace package name, sorted
ROOT_NAME_FILE="$WORK/root-name.txt"
DEPS_RAW="$WORK/deps.raw"        # pkg <TAB> dep <TAB> optional(0/1)
FEATS_RAW="$WORK/feats.raw"      # pkg <TAB> feature <TAB> item
EDGES="$WORK/edges.tsv"          # pkg <TAB> dep <TAB> optional(0/1), deduped
: >"$DEPS_RAW"
: >"$FEATS_RAW"

package_name_of() {
    # package_name_of <manifest> - print the [package] name declared in a manifest.
    awk '
        /^\[package\][[:space:]]*$/ { in_package = 1; next }
        /^\[/ { in_package = 0 }
        in_package && /^name[[:space:]]*=[[:space:]]*"[^"]*"[[:space:]]*$/ {
            line = $0
            sub(/^name[[:space:]]*=[[:space:]]*"/, "", line)
            sub(/"[[:space:]]*$/, "", line)
            print line
            exit
        }
    ' "$1"
}

scan_deps() {
    # scan_deps <manifest> <pkg> - emit "pkg dep optional" for every dependency
    # declared in [dependencies] or a target-specific [dependencies] section.
    # Workspace dependencies are declared as "name.workspace = true", so the
    # key is stripped at the first dot.
    awk -v pkg="$2" '
        BEGIN { section = "" }
        /^[[:space:]]*#/ { next }
        /^[[:space:]]*$/ { next }
        /^\[/ { section = $0; next }
        {
            line = $0
            sub(/^[[:space:]]+/, "", line)
            if (line !~ /=/) next
            eq = index(line, "=")
            left = substr(line, 1, eq - 1)
            sub(/[[:space:]]+$/, "", left)
            key = left
            sub(/\..*$/, "", key)
            if (section != "[dependencies]" && section !~ /^\[target\..*\.dependencies\]$/) next
            value = substr(line, eq + 1)
            optional = (value ~ /optional[[:space:]]*=[[:space:]]*true/) ? 1 : 0
            printf "%s\t%s\t%d\n", pkg, key, optional
        }
    ' "$1"
}

scan_features() {
    # scan_features <manifest> <pkg> - emit "pkg feature item" for every item
    # of every [features] entry (arrays may span lines).
    awk -v pkg="$2" '
        BEGIN { section = "" }
        /^[[:space:]]*#/ { next }
        /^[[:space:]]*$/ { next }
        /^\[/ { section = $0; next }
        section != "[features]" { next }
        {
            line = $0
            sub(/^[[:space:]]+/, "", line)
            if (line !~ /=/) next
            eq = index(line, "=")
            key = substr(line, 1, eq - 1)
            sub(/[[:space:]]+$/, "", key)
            buf = substr(line, eq + 1)
            if (buf !~ /\[/) next
            while (buf !~ /\]/ && (getline next_line) > 0) {
                buf = buf " " next_line
            }
            while (match(buf, /"[^"]*"/)) {
                printf "%s\t%s\t%s\n", pkg, key, substr(buf, RSTART + 1, RLENGTH - 2)
                buf = substr(buf, RSTART + RLENGTH)
            }
        }
    ' "$1"
}

collect_offline() {
    local root_manifest="$REPO_ROOT/Cargo.toml"
    local member_list="$WORK/members.txt"
    local names_raw="$WORK/names.raw"
    local root_name member name member_manifest

    [ -f "$root_manifest" ] || die "Cargo.toml not found at the repository root"
    root_name="$(package_name_of "$root_manifest")"
    [ -n "$root_name" ] || die "could not parse the root package name from Cargo.toml"
    printf '%s\n' "$root_name" >"$ROOT_NAME_FILE"

    awk '
        BEGIN { in_workspace = 0; in_members = 0 }
        /^\[workspace\][[:space:]]*$/ { in_workspace = 1; next }
        /^\[/ { in_workspace = 0 }
        in_workspace && /^members[[:space:]]*=/ { in_members = 1 }
        in_members {
            line = $0
            while (match(line, /"[^"]*"/)) {
                print substr(line, RSTART + 1, RLENGTH - 2)
                line = substr(line, RSTART + RLENGTH)
            }
            if (line ~ /\]/) in_members = 0
        }
    ' "$root_manifest" >"$member_list"
    [ -s "$member_list" ] || die "could not parse workspace members from Cargo.toml"

    : >"$names_raw"
    while IFS= read -r member; do
        [ -n "$member" ] || continue
        member_manifest="$REPO_ROOT/$member/Cargo.toml"
        [ -f "$member_manifest" ] || die "workspace member manifest missing: ${member}/Cargo.toml"
        name="$(package_name_of "$member_manifest")"
        [ -n "$name" ] || die "could not parse the package name from ${member}/Cargo.toml"
        printf '%s\n' "$name" >>"$names_raw"
        scan_deps "$member_manifest" "$name" >>"$DEPS_RAW"
        scan_features "$member_manifest" "$name" >>"$FEATS_RAW"
    done <"$member_list"

    printf '%s\n' "$root_name" >>"$names_raw"
    scan_deps "$root_manifest" "$root_name" >>"$DEPS_RAW"
    scan_features "$root_manifest" "$root_name" >>"$FEATS_RAW"
    sort -u "$names_raw" >"$NAMES"
}

collect_live() {
    command -v cargo >/dev/null 2>&1 \
        || die "cargo not found on PATH; set EVOLVE_ARCH_OFFLINE=1 to parse the manifests directly"
    command -v python3 >/dev/null 2>&1 \
        || die "python3 not found on PATH; set EVOLVE_ARCH_OFFLINE=1 to parse the manifests directly"

    (cd "$REPO_ROOT" && cargo metadata --no-deps --locked --offline --format-version 1) \
        >"$WORK/metadata.json" || die "cargo metadata failed"

    python3 - "$WORK/metadata.json" "$DEPS_RAW" "$FEATS_RAW" "$NAMES" "$ROOT_NAME_FILE" <<'PYEOF'
import json
import os
import sys

metadata_path, deps_path, feats_path, names_path, root_path = sys.argv[1:6]
with open(metadata_path, encoding="utf-8") as fh:
    meta = json.load(fh)

packages = meta["packages"]
names = sorted({package["name"] for package in packages})
root_manifest = os.path.join(meta["workspace_root"], "Cargo.toml")
root_name = ""
for package in packages:
    if package["manifest_path"] == root_manifest:
        root_name = package["name"]
        break
if not root_name:
    sys.exit("cargo metadata: could not identify the root workspace package")

with open(names_path, "w", encoding="utf-8") as fh:
    fh.write("\n".join(names) + "\n")
with open(root_path, "w", encoding="utf-8") as fh:
    fh.write(root_name + "\n")

with open(deps_path, "w", encoding="utf-8") as dep_fh, \
     open(feats_path, "w", encoding="utf-8") as feat_fh:
    for package in packages:
        for dep in package.get("dependencies", []):
            kind = dep.get("kind") or "normal"
            if kind != "normal" or dep["name"] not in names:
                continue
            optional = 1 if dep.get("optional") else 0
            dep_fh.write(f"{package['name']}\t{dep['name']}\t{optional}\n")
        for feature, items in sorted((package.get("features") or {}).items()):
            for item in items:
                feat_fh.write(f"{package['name']}\t{feature}\t{item}\n")
PYEOF
}

if [ "$OFFLINE" = "1" ]; then
    collect_offline
else
    collect_live
fi

[ -s "$NAMES" ] || die "no workspace packages were discovered"
ROOT_NAME="$(cat "$ROOT_NAME_FILE")"

# Keep only edges between workspace packages; when the same (dependent,
# dependency) pair is declared more than once, the unconditional form wins.
awk -F'\t' 'NR == FNR { names[$1] = 1; next } names[$2] && $1 != $2 { print }' \
    "$NAMES" "$DEPS_RAW" >"$WORK/edges.all"
sort -t"$TAB" -k1,1 -k2,2 -k3,3 "$WORK/edges.all" \
    | awk -F'\t' '!seen[$1 SUBSEP $2]++ { print }' >"$EDGES"

# Longest-path layering: layer(dependent) = max(layer(dependency)) + 1.
declare -A LAYER
while IFS= read -r node; do
    LAYER["$node"]=0
done <"$NAMES"

node_count="$(wc -l <"$NAMES" | tr -d '[:space:]')"
pass=0
changed=1
while [ "$changed" -eq 1 ]; do
    pass=$((pass + 1))
    if [ "$pass" -gt "$node_count" ]; then
        die "dependency cycle detected in the workspace graph"
    fi
    changed=0
    while IFS="$TAB" read -r src dst _opt; do
        want=$(( ${LAYER["$dst"]:-0} + 1 ))
        if [ "${LAYER["$src"]:-0}" -lt "$want" ]; then
            LAYER["$src"]="$want"
            changed=1
        fi
    done <"$EDGES"
done

NODES_SORTED="$WORK/nodes.sorted"
EDGES_SORTED="$WORK/edges.sorted"
: >"$WORK/nodes.tsv"
: >"$WORK/edges.ordered"
while IFS= read -r node; do
    printf '%d\t%s\n' "${LAYER["$node"]}" "$node" >>"$WORK/nodes.tsv"
done <"$NAMES"
sort -t"$TAB" -k1,1n -k2,2 "$WORK/nodes.tsv" >"$NODES_SORTED"
while IFS="$TAB" read -r src dst opt; do
    printf '%d\t%s\t%s\t%s\n' "${LAYER["$src"]}" "$src" "$dst" "$opt" >>"$WORK/edges.ordered"
done <"$EDGES"
sort -t"$TAB" -k1,1n -k2,2 -k3,3 "$WORK/edges.ordered" >"$EDGES_SORTED"

total_nodes="$(wc -l <"$NODES_SORTED" | tr -d '[:space:]')"
total_edges="$(wc -l <"$EDGES" | tr -d '[:space:]')"
optional_edges="$(awk -F'\t' '$3 == 1' "$EDGES" | wc -l | tr -d '[:space:]')"
unconditional_edges=$((total_edges - optional_edges))

features_for() {
    # features_for <pkg> <dep> - features of <pkg> whose item list references <dep>.
    awk -F'\t' -v pkg="$1" -v dep="$2" \
        '$1 == pkg && ($3 == "dep:" dep || $3 == dep) { print $2 }' "$FEATS_RAW" \
        | sort -u | awk 'NR > 1 { printf " or " } { printf "`%s`", $0 }'
}

deps_of() {
    # deps_of <pkg> - comma-separated direct workspace dependencies of <pkg>.
    awk -F'\t' -v pkg="$1" '$1 == pkg { print $2 }' "$EDGES" \
        | sort | awk 'NR > 1 { printf ", " } { printf "%s", $0 }'
}

OUT="$WORK/architecture.md"
{
    cat <<'HEADER'
# Architecture

Generated by `scripts/gen-architecture.sh`; do not edit this file by hand.
Regenerate it after any workspace dependency change and commit the result,
and verify freshness with `scripts/gen-architecture.sh --check`. The
generator reads the graph either from live `cargo metadata` output or,
with `EVOLVE_ARCH_OFFLINE=1`, directly from `Cargo.toml` and
`crates/*/Cargo.toml`; both modes produce byte-identical output.

## Overview

The workspace is a pure-Rust, acyclic crate graph: the `hermes-evolve` binary
at the repository root plus library crates under `crates/`. In the diagram an
edge points from a crate to each workspace crate it directly depends on, so
every edge points downward toward the leaf dependencies. Development
dependencies are excluded. Layers are longest-path levels over the graph
(feature-gated edges included); crates with no workspace dependencies sit
at layer 0.

## Crate dependency graph

```mermaid
flowchart TD
HEADER
    while IFS="$TAB" read -r _layer node; do
        printf '    %s\n' "$node"
    done <"$NODES_SORTED"
    while IFS="$TAB" read -r _srclayer src dst opt; do
        if [ "$opt" = "1" ]; then
            printf '    %s -.-> %s\n' "$src" "$dst"
        else
            printf '    %s --> %s\n' "$src" "$dst"
        fi
    done <"$EDGES_SORTED"
    printf '```\n'
    if [ "$optional_edges" -eq 0 ]; then
        cat <<'NOGATED'

### Feature-gated edges

Every edge in the diagram is unconditional.
NOGATED
    else
        cat <<'GATED'

### Feature-gated edges

Dashed edges are only compiled when their enabling feature is turned on:

GATED
        while IFS="$TAB" read -r _srclayer src dst opt; do
            [ "$opt" = "1" ] || continue
            gate="$(features_for "$src" "$dst")"
            if [ -n "$gate" ]; then
                # shellcheck disable=SC2016  # backticks are literal Markdown code spans
                printf -- '- `%s` → `%s` - enabled by the %s feature.\n' "$src" "$dst" "$gate"
            else
                # shellcheck disable=SC2016  # backticks are literal Markdown code spans
                printf -- '- `%s` → `%s` - optional dependency with no enabling feature declared.\n' "$src" "$dst"
            fi
        done <"$EDGES_SORTED"
    fi
    cat <<'TABLE'

## Crate inventory

| Crate | Kind | Layer | Direct workspace dependencies |
|---|---|---|---|
TABLE
    while IFS="$TAB" read -r layer node; do
        if [ "$node" = "$ROOT_NAME" ]; then
            kind="binary"
        else
            kind="library"
        fi
        deps="$(deps_of "$node")"
        [ -n "$deps" ] || deps="(none)"
        # shellcheck disable=SC2016  # backticks are literal Markdown code spans
        printf '| `%s` | %s | %d | %s |\n' "$node" "$kind" "$layer" "$deps"
    done <"$NODES_SORTED"
    printf '\nTotals: %d crates, %d edges (%d unconditional, %d feature-gated).\n' \
        "$total_nodes" "$total_edges" "$unconditional_edges" "$optional_edges"
} >"$OUT"

if [ "$MODE" = "check" ]; then
    refuse_symlink_components "$OUT_FILE"
    if [ ! -f "$OUT_FILE" ]; then
        die "docs/ARCHITECTURE.md is missing; run scripts/gen-architecture.sh to generate it"
    fi
    if ! diff -u "$OUT_FILE" "$OUT"; then
        printf 'docs/ARCHITECTURE.md is stale; regenerate it with scripts/gen-architecture.sh\n' >&2
        exit 1
    fi
    printf 'docs/ARCHITECTURE.md is up to date\n'
else
    atomic_write "$OUT" "$OUT_FILE"
    printf 'wrote docs/ARCHITECTURE.md (%d crates, %d edges)\n' "$total_nodes" "$total_edges"
fi
