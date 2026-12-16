# OpenMultiPhysics Git Hooks

Optional, fast client-side git hooks that catch common contribution mistakes before pushing:

* **`commit-msg`** — verifies the Developer Certificate of Origin trailer (`Signed-off-by: Name <email>`, added by `git commit -s`) and Conventional Commits subject format (`type(scope): summary`, at most 72 characters).
* **`pre-commit`** — blocks force-staged gitignored files, checks that staged integration tests (`omp/tests/<module>/*.rs`) are declared in `main.rs`, checks that staged demos (`omp-demos/src/*.rs`) are registered in `omp-demos/src/lib.rs`, and reminds about license notices when `Cargo.toml` changes.

## Enable / Disable

```bash
python3 scripts/dev.py hooks install
python3 scripts/dev.py hooks status
python3 scripts/dev.py hooks uninstall
```

## Environment Flags

* `OMP_SKIP_HOOKS=1` — bypass hooks for a single git command.
* `OMP_HOOK_RUSTFMT=1` — additionally run `rustfmt --check` on staged `.rs` files during `pre-commit`.
