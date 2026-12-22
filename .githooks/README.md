# OpenMultiPhysics Git Hooks

Optional, fast client-side git hooks that delegate directly to `scripts/dev.py audit` to catch common contribution mistakes before pushing:

* **`commit-msg`** — runs `python3 scripts/dev.py audit --commit-msg <file>` to verify the Developer Certificate of Origin trailer (`Signed-off-by: Name <email>`, added by `git commit -s`) and Conventional Commits subject format (`type(scope): summary`, at most 72 characters, no trailing period).
* **`pre-commit`** — runs `python3 scripts/dev.py audit --staged` to block force-staged gitignored files, check that staged integration tests (`omp/tests/<module>/*.rs`) are declared in `main.rs`, check that staged demos (`omp-demos/src/<domain>/*.rs`) are registered in `omp-demos/src/<domain>/mod.rs`, and remind about license notices when `Cargo.toml` changes.

## Enable / Disable

```bash
python3 scripts/dev.py hooks install
python3 scripts/dev.py hooks status
python3 scripts/dev.py hooks uninstall
```

## Environment Flags

* `OMP_SKIP_HOOKS=1` — bypass hooks for a single git command.
* `OMP_HOOK_RUSTFMT=1` — additionally run `rustfmt --check` on staged `.rs` files during `pre-commit`.
