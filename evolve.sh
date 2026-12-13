#!/bin/sh
# Keep relative skill, dataset and output paths relative to the caller.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
python=${PYTHON:-python3}
if [ -z "${PYTHON:-}" ]; then
    for exe in "$root/.venv/bin/python" "$root/.venv/Scripts/python.exe"; do
        if [ -x "$exe" ]; then python=$exe; break; fi
    done
fi
case ${1:-} in
    '') set -- --help ;;
    -*) ;;
    *) skill=$1; shift
       case ${1:-} in
           ''|-*) ;;
           *[!0-9]*) printf '%s\n' 'Expected an iteration count or a flag' >&2; exit 2 ;;
           *) count=$1; shift; set -- --iterations "$count" "$@" ;;
       esac
       set -- --skill "$skill" "$@" ;;
esac
exec "$python" -I -c 'import sys; sys.path.insert(0,sys.argv.pop(1)); from evolution.skills.evolve_skill import main; main(prog_name="evolve.sh")' "$root" "$@"
