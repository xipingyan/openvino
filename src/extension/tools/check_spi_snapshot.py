#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""N1-e: guards the frozen SPI snapshot of the previous release (tests/mocks/sdk_prev).

Compares the SPI headers of the OpenVINO tree with the snapshot. If OV_GPU_EXTENSION_SPI_VERSION is the same in both but a
header differs, the SPI changed without a version increment: the check fails. If the versions differ, the snapshot
is older than master, which is the expected state after an SPI change. A snapshot newer than master is an error.
Exits with 77 (ctest skip) if the OpenVINO headers are not in the tree (standalone build).
"""

import re
import sys
from pathlib import Path

EXT_DIR = Path(__file__).resolve().parents[1]
OV_ROOT = EXT_DIR.parents[1]
SNAPSHOT = EXT_DIR / "tests" / "mocks" / "sdk_prev" / "include"
SKIP_RETURN_CODE = 77
SPI_VERSION_RE = re.compile(r"^\s*#\s*define\s+OV_GPU_EXTENSION_SPI_VERSION\s+(\d+)", re.MULTILINE)

# snapshot-relative header -> location in the OpenVINO tree
SPI_HEADERS = {
    "openvino/runtime/extension/kernel_provider_extension.hpp": "src/inference/dev_api",
    "openvino/runtime/extension/gpu_extension_api.hpp": "src/inference/dev_api",
    "openvino/runtime/extension/op_attributes.hpp": "src/inference/dev_api",
    "openvino/runtime/extension/op_factory.hpp": "src/inference/dev_api",
    "openvino/core/extension_abi.h": "src/core/dev_api",
    "openvino/core/runtime_extension.hpp": "src/core/dev_api",
}


def spi_version(path: Path):
    match = SPI_VERSION_RE.search(path.read_text(encoding="utf-8"))
    return int(match.group(1)) if match else None


def main() -> int:
    master = {rel: OV_ROOT / base / rel for rel, base in SPI_HEADERS.items()}
    if not all(p.is_file() for p in master.values()):
        print("check_spi_snapshot: SKIPPED (OpenVINO tree headers are not available)")
        return SKIP_RETURN_CODE

    errors = []
    api = "openvino/runtime/extension/gpu_extension_api.hpp"
    snap_version = spi_version(SNAPSHOT / api)
    master_version = spi_version(master[api])
    if snap_version is None or master_version is None:
        errors.append("OV_GPU_EXTENSION_SPI_VERSION is not defined in " + api)
    elif snap_version > master_version:
        errors.append(f"snapshot SPI version {snap_version} is newer than master {master_version}")
    elif snap_version == master_version:
        for rel, path in master.items():
            snap = SNAPSHOT / rel
            if not snap.is_file():
                errors.append(f"snapshot misses {rel}")
            elif snap.read_bytes() != path.read_bytes():
                errors.append(f"{rel} differs from the snapshot but OV_GPU_EXTENSION_SPI_VERSION is still {master_version}: "
                              "increment it (or the SPI change must be reverted)")
    for e in errors:
        print(e)
    print(f"check_spi_snapshot: snapshot SPI {snap_version}, master SPI {master_version}, " + ("FAILED" if errors else "OK"))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
