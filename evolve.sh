#!/bin/sh
# Keep relative skill, dataset and output paths relative to the caller.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
binary=${HERMES_EVOLVE_BIN:-}
if [ -z "$binary" ]; then
    for candidate in "$root/target/release/evolve" "$root/target/debug/evolve"; do
        if [ -x "$candidate" ]; then
            binary=$candidate
            break
        fi
    done
fi
if [ -z "$binary" ]; then
    binary=$(command -v evolve 2>/dev/null) || binary=
fi
if [ -z "$binary" ]; then
    printf '%s\n' 'evolve binary not found; build with cargo build --release' >&2
    exit 127
fi
case ${1:-} in
    '') set -- --help ;;
    -*) ;;
    *) skill=$1; shift
       case ${1:-} in
           ''|-*) ;;
           *[!0-9]*) printf '%s\n' 'Expected an iteration count or a flag' >&2; exit 2 ;;
           *) count=$1; shift; set -- --max-iterations "$count" "$@" ;;
       esac
       set -- skill --skill "$skill" "$@"
       ;;
esac
exec "$binary" "$@"
