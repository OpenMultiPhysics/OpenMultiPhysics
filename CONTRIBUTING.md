# Contributing to OpenMultiPhysics

Thank you for helping. This page lists what a contribution needs. The architecture and the manual are in
[omp/README.md](omp/README.md).

## License of contributions

OpenMultiPhysics is licensed under `MIT OR Apache-2.0`. Unless you state otherwise, a contribution that you
submit is licensed under the same terms, without additional conditions (inbound = outbound, as in section 5 of
the Apache License 2.0). Do not submit anything you cannot license that way.

## Sign off your commits

Every commit carries a Developer Certificate of Origin sign-off, which says that you wrote the change or have the
right to submit it under the project license (<https://developercertificate.org>):

```
git commit -s
```

This adds a `Signed-off-by: Your Name <you@example.com>` line.

## What not to submit

* Code, text, figures, tables, meshes, models or data copied from vendor manuals, tutorials or verification
  manuals, from standards (ISO, IPC, ASME, JEDEC, IEC, VDI, ...), or from software under a non-permissive license
  (GPL, AGPL, non-commercial, research-only or no license). Write the physics from the governing equations in
  your own words. An equation from a standard may be implemented; its tables and text may not be reproduced.
* Material, fluid and device data from commercial databases or restrictively licensed datasheets. Use generic
  values or open sources and cite them.
* Reverse-engineered proprietary software or file formats.

Cite your sources: the textbook, peer-reviewed paper or public report that a model, correlation or coefficient
comes from (author, year, journal), in a code comment and in the documentation. A new dependency is reported
with its license, and a permissive one (MIT, Apache-2.0, BSD, ISC, Zlib, BSL-1.0) needs its notice in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and a license text in `licenses/`.

Check results against analytic solutions, textbooks, open papers, experiments or public benchmarks.

## Commits and pull requests

Commit titles follow Conventional Commits: `type(scope): summary`, with the type one of `feat`, `fix`, `perf`,
`refactor`, `docs`, `test`, `build`, `ci`, `chore` (add `!` after the scope for a breaking change). The scope is
the area that changes (`solver`, `fea`, `thermal`, `circuit`, `gui`, `mcp`, `examples`, ...). The summary is
imperative, lower case, without a final period, at most 72 characters. The body says what was wrong or new, the
cause, the fix and how it was checked. One topic per commit; commit a test with the change it checks.

The `chrono/` submodule is a fork of Project Chrono and follows the upstream pull request guidelines of
`chrono/AGENTS.md` instead.

## Tests

Tests are grouped by physics module in `omp/tests/<module>/`. Compile and run the module that your change
touches:

```
cargo test --release -p omp --test <module>
cargo test --release -p omp --test <module> -- <test_name>
```

For example `--test thermal` or `--test circuit`. Add a test for a new component, solver change or fix, with a
tolerance that the numerics justify. Unit tests inside the library run with
`cargo test --release -p omp --lib -- <filter>`.
