#!/usr/bin/env python3
"""Restore deterministic mtimes for unchanged git-tracked files across CI runs.

Fresh `actions/checkout` and submodule checkouts assign the current wall-clock time to
every file, which invalidates Cargo's `.fingerprint` mtime checks for all untouched
workspace crates and path dependencies (such as `solidcraft/`).

This script stores a manifest of `(key, git_blob_sha, mtime_ns)` inside the cached
Cargo target directory (`--state target/dist/.ci-mtimes.tsv`):

  - Cold run (no prior manifest): stamps every tracked file with a deterministic past
    timestamp (`min(HEAD commit time, now - 60s)`) so all outputs produced by the
    upcoming build are strictly newer than the sources.
  - Warm run (prior manifest restored from cache):
      * Unchanged files (`cur_blob_sha == prev_blob_sha`) get their exact previous
        `mtime_ns` back, so Cargo `.fingerprint`, `build.rs`, and CMake/Ninja treat
        them as fresh.
      * Modified or newly added files (`cur_blob_sha != prev_blob_sha` or absent)
        get `now_ns` (strictly newer than everything in the restored cache), so
        reverts, rebases, cherry-picks, and clock skew can never cause a stale build.

Works with shallow (`fetch-depth: 1`) clones without unshallowing git history.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path


def git_stdout(repo: Path, args: list[str]) -> bytes:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return proc.stdout


def ls_tree_blobs(repo: Path, prefix: str = "") -> list[tuple[str, Path, str]]:
    """Return `(key, fs_path, blob_sha)` for regular git-tracked files in `repo`."""
    raw = git_stdout(repo, ["ls-tree", "-r", "-z", "HEAD"])
    entries: list[tuple[str, Path, str]] = []
    for rec in raw.split(b"\0"):
        if not rec:
            continue
        meta, sep, path_bytes = rec.partition(b"\t")
        if not sep:
            continue
        parts = meta.decode("ascii").split()
        if len(parts) < 3:
            continue
        mode, obj_type, sha = parts[0], parts[1], parts[2]
        # Skip submodules (160000) and symlinks (120000); only regular files (100644 / 100755).
        if obj_type != "blob" or mode == "120000":
            continue
        rel = path_bytes.decode("utf-8", errors="surrogateescape")
        key = f"{prefix}{rel}" if prefix else rel
        fs_path = repo.joinpath(*rel.split("/"))
        entries.append((key, fs_path, sha))
    return entries


def head_commit_ns(repo: Path) -> int:
    ts_str = git_stdout(repo, ["show", "-s", "--format=%ct", "HEAD"]).decode("ascii").strip()
    return int(ts_str) * 1_000_000_000


def load_state(state_path: Path) -> dict[str, tuple[str, int]]:
    prev: dict[str, tuple[str, int]] = {}
    if not state_path.is_file():
        return prev
    try:
        with state_path.open("r", encoding="utf-8", errors="surrogateescape") as fh:
            for line in fh:
                line = line.rstrip("\r\n")
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) != 3:
                    continue
                key, sha, ns_str = parts
                prev[key] = (sha, int(ns_str))
    except OSError as exc:
        print(f"warning: could not read mtime state {state_path}: {exc}", file=sys.stderr)
        return {}
    return prev


def save_state(state_path: Path, rows: list[tuple[str, str, int]]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_suffix(state_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", errors="surrogateescape", newline="\n") as fh:
        for key, sha, ns in rows:
            fh.write(f"{key}\t{sha}\t{ns}\n")
    os.replace(tmp_path, state_path)


def apply_mtime(path: Path, ns: int) -> bool:
    if path.is_symlink() or not path.exists():
        return False
    try:
        os.utime(path, ns=(ns, ns))
        return True
    except OSError as exc:
        print(f"warning: could not set mtime on {path}: {exc}", file=sys.stderr)
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Restore deterministic git-based mtimes for CI caching.")
    parser.add_argument("--root", default=".", help="Repository root directory (default: .)")
    parser.add_argument("--state", required=True, help="Path to the cached mtime manifest TSV")
    parser.add_argument(
        "--submodules",
        nargs="*",
        default=[],
        help="Submodule paths whose tracked files should also have deterministic mtimes",
    )
    parser.add_argument(
        "--git-head-submodules",
        nargs="*",
        default=[],
        help="Submodule paths whose git HEAD file is watched by build scripts (e.g. chrono)",
    )
    parser.add_argument(
        "--dirs",
        nargs="*",
        default=[],
        help="Tracked directories watched directly by cargo:rerun-if-changed (e.g. omp/bridge)",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    state_path = Path(args.state)
    if not state_path.is_absolute():
        state_path = root / state_path

    prev = load_state(state_path)
    cold = len(prev) == 0
    now_ns = time.time_ns()
    # Keep cold-init strictly in the past so build outputs written immediately afterward are newer.
    cold_ns = min(head_commit_ns(root), now_ns - 60_000_000_000)

    items: list[tuple[str, Path, str]] = ls_tree_blobs(root)

    for sub in args.submodules:
        sub_dir = root.joinpath(*sub.split("/"))
        if not (sub_dir / ".git").exists():
            continue
        items.extend(ls_tree_blobs(sub_dir, prefix=f"{sub.rstrip('/')}/"))

    for sub in args.git_head_submodules:
        sub_dir = root.joinpath(*sub.split("/"))
        if not (sub_dir / ".git").exists():
            continue
        try:
            head_rel = git_stdout(sub_dir, ["rev-parse", "--git-path", "HEAD"]).decode("utf-8").strip()
            head_sha = git_stdout(sub_dir, ["rev-parse", "HEAD"]).decode("ascii").strip()
            head_path = (sub_dir / head_rel).resolve()
            items.append((f"@git-head:{sub}", head_path, head_sha))
        except subprocess.CalledProcessError as exc:
            print(f"warning: could not inspect git HEAD for submodule {sub}: {exc}", file=sys.stderr)

    # Track directories last so their mtime is applied after any child updates.
    for rel_dir in args.dirs:
        norm_dir = rel_dir.strip("/")
        dir_path = root.joinpath(*norm_dir.split("/"))
        if not dir_path.is_dir():
            continue
        try:
            listing = git_stdout(root, ["ls-tree", "-r", "HEAD", "--", norm_dir])
            dir_hash = hashlib.sha256(listing).hexdigest()
            items.append((f"@dir:{norm_dir}", dir_path, dir_hash))
        except subprocess.CalledProcessError as exc:
            print(f"warning: could not hash tracked dir {norm_dir}: {exc}", file=sys.stderr)

    restored = 0
    bumped = 0
    cold_init = 0
    skipped = 0
    new_rows: list[tuple[str, str, int]] = []

    for key, fs_path, cur_sha in items:
        if cold:
            target_ns = cold_ns
            if apply_mtime(fs_path, target_ns):
                cold_init += 1
                new_rows.append((key, cur_sha, target_ns))
            else:
                skipped += 1
        else:
            old = prev.get(key)
            if old is not None and old[0] == cur_sha:
                target_ns = old[1]
                if apply_mtime(fs_path, target_ns):
                    restored += 1
                    new_rows.append((key, cur_sha, target_ns))
                else:
                    skipped += 1
            else:
                target_ns = now_ns
                if apply_mtime(fs_path, target_ns):
                    bumped += 1
                    new_rows.append((key, cur_sha, target_ns))
                else:
                    skipped += 1

    save_state(state_path, new_rows)
    mode = "cold" if cold else "warm"
    print(
        f"== restore_git_mtimes ({mode}): {restored} restored, {bumped} bumped-to-now, "
        f"{cold_init} cold-init, {skipped} skipped ({len(new_rows)} tracked -> {state_path})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
