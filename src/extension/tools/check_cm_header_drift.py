#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Drift check for the CM headers the extension forked from the intel_gpu plugin.

A forked header carries a provenance block near the top of the file:

    // UPSTREAM-FORK-BEGIN
    // ... free text: reason, list of local changes ...
    // UPSTREAM-FORK: <upstream path relative to the OV root> <pinned sha> local-diff=+N/-M
    // UPSTREAM-FORK-END

Rules of the marker:
  * The block spans from the UPSTREAM-FORK-BEGIN line to the UPSTREAM-FORK-END line, plus the single blank line that
    follows the END line. This block is excluded when the local diff is computed, so recording the marker does not change
    the number it records (no circular dependency). Everything else in the file counts as a local change.
  * N / M are the added / removed line counts of `git diff --no-index --numstat` (myers) between the pinned upstream blob
    (`git show <sha>:<path>`) and the header with the provenance block stripped.

Checks per marker:
  1. the pinned blob resolves in the OV git repository,
  2. the recomputed local diff equals the recorded one (catches edits that were not recorded in the marker),
  3. the pinned blob is compared with the upstream file at HEAD; when it moved on, `git log <sha>..HEAD -- <path>` is
     printed as a warning (a re-sync candidate). The exit code stays 0 unless --strict is given.

Exit codes: 0 ok, 1 failure, 77 skipped (ctest SKIP_RETURN_CODE): the OV tree has no .git (standalone build) or a pinned
SHA / blob is not available (shallow clone, unrelated repository).
"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

EXT_DIR = Path(__file__).resolve().parents[1]
OV_ROOT = EXT_DIR.parents[1]
HEADER_DIR = EXT_DIR / "src" / "gpu" / "ve1" / "kernels" / "cm" / "include"
SKIP_RETURN_CODE = 77
BEGIN = "UPSTREAM-FORK-BEGIN"
END = "UPSTREAM-FORK-END"
MARKER_RE = re.compile(r"^//\s*UPSTREAM-FORK:\s+(\S+)\s+([0-9a-f]{7,40})\s+local-diff=\+(\d+)/-(\d+)\s*$", re.MULTILINE)


def git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)


def strip_provenance(text: str) -> str:
    """Removes the BEGIN..END block and the blank line after it; raises ValueError if the block is malformed."""
    lines = text.splitlines(keepends=True)
    begin = [i for i, line in enumerate(lines) if BEGIN in line]
    end = [i for i, line in enumerate(lines) if END in line]
    if len(begin) != 1 or len(end) != 1 or end[0] < begin[0]:
        raise ValueError(f"expected exactly one {BEGIN} line followed by one {END} line")
    last = end[0] + 1 if end[0] + 1 < len(lines) and not lines[end[0] + 1].strip() else end[0]
    return "".join(lines[:begin[0]] + lines[last + 1:])


def numstat(root: Path, old: str, new: str) -> tuple:
    """Added / removed line counts of new relative to old."""
    with tempfile.TemporaryDirectory() as tmp:
        old_path, new_path = Path(tmp) / "old", Path(tmp) / "new"
        old_path.write_text(old, encoding="utf-8")
        new_path.write_text(new, encoding="utf-8")
        out = git(root, "diff", "--no-index", "--no-renames", "--diff-algorithm=myers", "--numstat",
                  str(old_path), str(new_path)).stdout.split()
    return (int(out[0]), int(out[1])) if len(out) >= 2 else (0, 0)


def find_headers(explicit):
    if explicit:
        return [Path(h).resolve() for h in explicit]
    return sorted(p for p in HEADER_DIR.rglob("*.hpp") if BEGIN in p.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ov-root", type=Path, default=OV_ROOT, help="OpenVINO git checkout holding the upstream headers")
    parser.add_argument("--header", action="append", help="forked header to check (default: every marked header in the CM include dir)")
    parser.add_argument("--strict", action="store_true", help="fail when the upstream file changed since the pinned SHA")
    args = parser.parse_args()
    root = args.ov_root.resolve()

    # `.git` is a directory in a normal clone but a file ("gitdir: ...") in a git worktree: accept both,
    # otherwise a worktree build would silently skip the gate.
    if not (root / ".git").exists():
        print("check_cm_header_drift: SKIPPED (the OpenVINO tree has no .git, standalone build)")
        return SKIP_RETURN_CODE

    headers = find_headers(args.header)
    errors, warnings, checks = [], [], []
    for header in headers:
        name = header.name
        text = header.read_text(encoding="utf-8")
        markers = MARKER_RE.findall(text)
        if len(markers) != 1:
            errors.append(f"{name}: expected exactly one 'UPSTREAM-FORK: <path> <sha> local-diff=+N/-M' marker, found {len(markers)}")
            continue
        try:
            stripped = strip_provenance(text)
        except ValueError as e:
            errors.append(f"{name}: {e}")
            continue
        path, sha, added, removed = markers[0][0], markers[0][1], int(markers[0][2]), int(markers[0][3])
        pinned = git(root, "show", f"{sha}:{path}")
        if pinned.returncode != 0:
            print(f"check_cm_header_drift: SKIPPED ({sha}:{path} is not available in {root}, shallow or unrelated repository)")
            return SKIP_RETURN_CODE
        checks.append((name, path, sha, added, removed, pinned.stdout, stripped))

    for name, path, sha, added, removed, pinned_text, stripped in checks:
        actual = numstat(root, pinned_text, stripped)
        print(f"{name}: upstream {path} @ {sha}, recorded local-diff=+{added}/-{removed}, actual +{actual[0]}/-{actual[1]}")
        if actual != (added, removed):
            errors.append(f"{name}: local diff is +{actual[0]}/-{actual[1]} but the marker records +{added}/-{removed}: the header "
                          "was edited without updating the marker (update the local-change list and the marker, or revert the edit)")
        pinned_blob = git(root, "rev-parse", f"{sha}:{path}").stdout.strip()
        head_blob = git(root, "rev-parse", "--verify", "-q", f"HEAD:{path}").stdout.strip()
        if not head_blob:
            warnings.append(f"{name}: upstream file {path} no longer exists at HEAD (moved or removed); the fork needs a new origin")
        elif head_blob != pinned_blob:
            log = git(root, "log", "--format=  %h %ad %s", "--date=short", f"{sha}..HEAD", "--", path).stdout.rstrip()
            warnings.append(f"{name}: upstream {path} changed since {sha}; review the commits for a re-sync:\n{log}\n"
                            f"  (git log {sha}..HEAD -- {path})")

    for w in warnings:
        print("WARNING: " + w)
    for e in errors:
        print("ERROR: " + e)
    failed = bool(errors) or (args.strict and bool(warnings))
    print(f"check_cm_header_drift: {len(checks)} forked header(s), {len(warnings)} drift warning(s), " + ("FAILED" if failed else "OK"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
