#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""N1-e / R9: guards the SPI snapshots of the extension (tests/mocks/sdk_prev, tests/mocks/sdk_synthetic_v0).

Two kinds of snapshot exist:

  sdk_synthetic_v0/  the synthetic SPI 0 contract. It exists to keep the two-release adaptation mechanism exercised
                     (ov_runtime_extension_prev_spi_tests), and it retires when the first real N-1 snapshot lands or
                     when the real SPI moves (see its README).
  sdk_prev/          the real N-1 snapshot. Before the Baseline B release branch is cut it holds its README only; the
                     first real snapshot is the gpu_extension_api.hpp of that branch, whose SPI then equals the one of
                     master at the moment it is taken.

Executable rules, applied to every snapshot include/ directory that exists:

  1. pure header contract: the directory contains openvino/runtime/extension/gpu_extension_api.hpp and nothing else.
     No header with an out-of-line definition may be copied into a snapshot (the test binaries link libopenvino, so an
     out-of-line definition would be a cross-DSO ODR risk).
  2. the snapshot defines OV_GPU_EXTENSION_SPI_VERSION and its value is not newer than the one of master.
  3. every `OV_GPU_EXTENSION_SPI_VERSION <op> k` literal in the sources that the snapshot is compiled with (the sample
     extension) satisfies `snap < k <= master`.
  4. when `snap == master`, no version conditional may exist at all: the code path selected for master is the only one,
     a branch would be dead (dead-branch detector).

Exits with 77 (ctest skip) if the OpenVINO SPI header is not in the tree (standalone build).
"""

import re
import sys
from pathlib import Path

EXT_DIR = Path(__file__).resolve().parents[1]
OV_ROOT = EXT_DIR.parents[1]
SKIP_RETURN_CODE = 77
SPI_HEADER = "openvino/runtime/extension/gpu_extension_api.hpp"
MASTER_HEADER = OV_ROOT / "src" / "inference" / "dev_api" / SPI_HEADER
SNAPSHOTS = (
    # (directory, the sources the snapshot is compiled with)
    (EXT_DIR / "tests" / "mocks" / "sdk_synthetic_v0",
     (EXT_DIR / "tests" / "mocks" / "sample" / "sample_extension.cpp",
      EXT_DIR / "tests" / "test_prev_spi.cpp")),
    (EXT_DIR / "tests" / "mocks" / "sdk_prev",
     (EXT_DIR / "tests" / "mocks" / "sample" / "sample_extension.cpp",)),
)
SPI_VERSION_RE = re.compile(r"^\s*#\s*define\s+OV_GPU_EXTENSION_SPI_VERSION\s+(\d+)", re.MULTILINE)
CONDITIONAL_RE = re.compile(r"^\s*#\s*(if|elif|ifdef|ifndef)\b.*OV_GPU_EXTENSION_SPI_VERSION", re.MULTILINE)
LITERAL_RE = re.compile(r"OV_GPU_EXTENSION_SPI_VERSION\s*(>=|>|<=|<|==)\s*(\d+)")
OPERATORS = {
    ">=": lambda snap, k: snap >= k,
    ">": lambda snap, k: snap > k,
    "<=": lambda snap, k: snap <= k,
    "<": lambda snap, k: snap < k,
    "==": lambda snap, k: snap == k,
}


def spi_version(path: Path):
    match = SPI_VERSION_RE.search(path.read_text(encoding="utf-8"))
    return int(match.group(1)) if match else None


def check_snapshot(snapshot: Path, sources, master_version: int) -> tuple:
    """Returns (errors, note)."""
    errors = []
    include = snapshot / "include"
    if not include.is_dir():
        return errors, "no include/ (README only: the first real snapshot lands with the Baseline B release branch)"
    api = include / SPI_HEADER
    if not api.is_file():
        return [f"{snapshot.name}: include/ exists but has no {SPI_HEADER}"], ""
    extra = sorted(p.relative_to(include).as_posix() for p in include.rglob("*") if p.is_file() and p != api)
    if extra:
        errors.append(f"{snapshot.name}: a snapshot holds {SPI_HEADER} only (pure header, no out-of-line definition), "
                      f"found: {', '.join(extra)}")
    snap_version = spi_version(api)
    if snap_version is None:
        return [f"{snapshot.name}/{SPI_HEADER} does not define OV_GPU_EXTENSION_SPI_VERSION"], ""
    if snap_version > master_version:
        errors.append(f"{snapshot.name}: SPI {snap_version} is newer than master {master_version}")

    for source in sources:
        if not source.is_file():
            errors.append(f"{snapshot.name}: source {source.relative_to(EXT_DIR).as_posix()} does not exist")
            continue
        rel = source.relative_to(EXT_DIR).as_posix()
        text = source.read_text(encoding="utf-8")
        for match in LITERAL_RE.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            op, k = match.group(1), int(match.group(2))
            literal = f"`{match.group(0)}`"
            if op in (">=", ">"):
                # The idiom `#if VERSION >= k` selects the code of SPI k and newer. The snapshot must be older than k
                # and master must have reached k: for the snapshot the branch is not taken, for master it is.
                if OPERATORS[op](snap_version, k):
                    errors.append(f"{rel}:{line}: {literal} holds for snapshot SPI {snap_version}: the snapshot would "
                                  "compile the master branch")
                if not OPERATORS[op](master_version, k):
                    errors.append(f"{rel}:{line}: {literal} does not hold for master SPI {master_version}: dead branch")
            elif op == "<":
                if not OPERATORS[op](snap_version, k) or not OPERATORS[op](master_version, k):
                    errors.append(f"{rel}:{line}: {literal} must hold for both snapshot SPI {snap_version} and master "
                                  f"SPI {master_version} (the snap < k <= master relation)")
            elif op == "==":
                if snap_version == master_version:
                    errors.append(f"{rel}:{line}: {literal} is an equality branch while the snapshot SPI equals master")
            elif OPERATORS[op](snap_version, k):
                errors.append(f"{rel}:{line}: {literal} holds for snapshot SPI {snap_version}: the snapshot would "
                              "compile the master branch")
        if snap_version == master_version:
            for match in CONDITIONAL_RE.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                errors.append(f"{rel}:{line}: the snapshot SPI equals master ({master_version}), so no version "
                              "conditional may remain (dead branch)")
    note = f"{snapshot.name}: SPI {snap_version}"
    if snap_version < master_version:
        note += f" < master {master_version} (mechanism snapshot)"
    elif snap_version == master_version:
        note += f" == master {master_version} (zero conditionals enforced)"
    return errors, note


def main() -> int:
    if not MASTER_HEADER.is_file():
        print("check_spi_snapshot: SKIPPED (OpenVINO tree headers are not available)")
        return SKIP_RETURN_CODE
    master_version = spi_version(MASTER_HEADER)
    if master_version is None:
        print(f"check_spi_snapshot: {MASTER_HEADER.relative_to(OV_ROOT)} does not define OV_GPU_EXTENSION_SPI_VERSION")
        return 1

    errors, notes = [], []
    for snapshot, sources in SNAPSHOTS:
        if not snapshot.is_dir():
            errors.append(f"{snapshot.relative_to(EXT_DIR).as_posix()} does not exist")
            continue
        snapshot_errors, note = check_snapshot(snapshot, sources, master_version)
        errors += snapshot_errors
        notes.append(note or f"{snapshot.name}: README only")

    for e in errors:
        print(e)
    print(f"check_spi_snapshot: master SPI {master_version}; " + "; ".join(notes) + "; " + ("FAILED" if errors else "OK"))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
