#!/usr/bin/env bash
# Remakes the models of the "Tests" page of the app (omp-demos/src/test_models.json.gz) from the integration tests:
# scripts/update_test_models.sh [module ...]  (default: all modules; the file then has the models of these modules only)
# The tests are started in a mode in which they save their model where they would run it and then stop, so the harness
# reports them as failed. Parts of these test files that need no model run do run.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -gt 0 ] || set -- $(cd omp/tests && ls -- */main.rs | sed 's|/main.rs||')
# the functions of omp/tests/common and of the main.rs files that run a model
RUNS='\b(run|run_cases?|run_life(_case)?|beam_tip|bst_square_plate)\('
export RUNS
OMP_SAVE_TEST_MODELS="$(mktemp -d)"
export OMP_SAVE_TEST_MODELS
trap 'rm -rf "$OMP_SAVE_TEST_MODELS"' EXIT

# shellcheck disable=SC2046
cargo test --release -p omp $(printf -- '--test %s ' "$@") --no-run

save_module() {
  files="$(grep -lE "$RUNS" omp/tests/"$1"/*.rs | sed 's|.*/||; s|\.rs$|::|' | grep -v '^main::$' || true)"
  [ -n "$files" ] || return 0
  # shellcheck disable=SC2086
  cargo test --release -p omp --test "$1" -- --include-ignored --test-threads 4 $files >/dev/null 2>&1 || true
  echo "$1: $(find "$OMP_SAVE_TEST_MODELS/$1" -name '*.json' 2>/dev/null | wc -l | tr -d ' ') models"
}
export -f save_module
printf '%s\n' "$@" | xargs -P 4 -I{} bash -c 'save_module {}'

cargo run --release -p omp --example update_test_models -- "$OMP_SAVE_TEST_MODELS"
