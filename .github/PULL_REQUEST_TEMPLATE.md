## Summary

<!-- Briefly describe what changed and why. Link related issues (`Fixes #123`). -->

## Physics, Governing Equations & Literature Sources

<!-- For physics, solver, material, or correlation changes:
     - State the governing equation / numerical method used.
     - Cite the open peer-reviewed paper, textbook, or public report (Author, Year, Journal/Title)
       and note whether `BIBLIOGRAPHY.md` was updated.
     - For non-physics changes (UI, tooling, docs), write "N/A". -->

## Verification

<!-- Run `python3 scripts/dev.py impact` or `python3 scripts/dev.py check` and report what you checked. -->

- **Affected test module(s) run:** `cargo test --release -p omp --test ...`
- **Scorecard check:** `omp-cli scorecard --md` (or `--domain "..."`) — _pass / N/A_
- **Analytic / baseline comparison:** <!-- numbers vs closed-form theory or `scripts/dev.py baseline diff` -->
- **Platform tested:** <!-- macOS arm64 / Linux x86_64 / Windows x86_64 -->

## Checklist

- [ ] Commits are signed off with DCO (`git commit -s`) and follow Conventional Commits (`type(scope): summary`).
- [ ] All physics, correlations, and parameters are derived clean-room from open literature (no vendor manuals, copyrighted standards tables, or GPL/non-permissive code).
- [ ] New or changed behavior is covered by a test in `omp/tests/<module>/` (registered in `main.rs`) with numerically justified tolerances.
- [ ] `python3 scripts/dev.py audit` passes cleanly.
- [ ] Any new dependency uses a permissive license and is recorded in `THIRD_PARTY_NOTICES.md` and `licenses/` (or N/A).
