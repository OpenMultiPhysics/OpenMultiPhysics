#!/usr/bin/env bash
# Runs a command in an environment that cannot hide a missing library: no library search path variables, none of the
# OMP_* / MKLROOT / CMAKE_PREFIX_PATH variables the build sets, and on Windows only the system folders (and the folders
# in CLEAN_RUN_PATH, ':'-separated, MSYS form) on PATH. Used by CI to test the pyomp wheel and the exported FMUs.
#
#   CLEAN_RUN_PATH="$VENV/Scripts" scripts/clean_run.sh python -c "import pyomp"
set -euo pipefail
unset_args=()
while IFS= read -r v; do unset_args+=(-u "$v"); done < <(compgen -e | grep -E '^(OMP_|MKLROOT$|CMAKE_PREFIX_PATH$|LD_LIBRARY_PATH$|DYLD_|CHRONO_)' || true)
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    WIN="${SYSTEMROOT:-C:\\Windows}"
    WINU="$(cygpath -u "$WIN")"
    exec env -i "SYSTEMROOT=$WIN" "PATH=${CLEAN_RUN_PATH:+$CLEAN_RUN_PATH:}$WINU/System32:$WINU" "TEMP=${TEMP:-$WIN\\Temp}" "TMP=${TEMP:-$WIN\\Temp}" \
      "USERPROFILE=${USERPROFILE:-$WIN}" "$@" ;;
  *)
    exec env ${unset_args[@]+"${unset_args[@]}"} ${CLEAN_RUN_PATH:+"PATH=$CLEAN_RUN_PATH:$PATH"} "$@" ;;
esac
