# Third-party license texts

One folder per component; what each component is and how it is used is described in
`THIRD_PARTY_NOTICES.md`. OpenMultiPhysics' own license is the `LICENSE` file one level up.

`scripts/package.sh` copies this folder into every portable package and then runs
`scripts/collect_licenses.py`, which adds `bundled/` (license files of the exact libraries shipped),
`rust/` (all Rust crates) and `INVENTORY.txt`, and checks that every bundled library is covered.

`spdx/` holds standard license texts, used for Rust crates that ship no license file.

When a library is added or updated, add or refresh its folder here, its entry in
`THIRD_PARTY_NOTICES.md` and its name pattern in `scripts/collect_licenses.py`.
