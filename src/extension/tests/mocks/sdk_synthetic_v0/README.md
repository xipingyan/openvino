# Synthetic SPI 0 snapshot (test mechanism only)

This directory holds a **synthetic** snapshot of a GPU extension SPI older than the one of this tree
(`OV_GPU_EXTENSION_SPI_VERSION 0`: one binder interface with a separate version argument, no `ArgKind::INOUT`, no
`IGpuPassBinder_v1`, no pass content hash). It is not the SPI of any release; it exists to keep the two-release
adaptation mechanism *executed*, not just documented:

- the same [sample extension source](../sample/sample_extension.cpp) is compiled against this snapshot
  (`ov_runtime_extension_prev_spi_tests`) and against the SPI of this tree (`ov_runtime_extension_tests`,
  `ov_runtime_extension_unit_tests`);
- under this snapshot the test asserts what the mechanism is for: there is no pass slot
  (`query_interface(IGpuPassBinder_v1) == nullptr`) and a provider that needs `ArgKind::INOUT` **fails fast in
  `validate()`** instead of silently degrading the input to `ArgKind::INPUT` (the `R31-5` mechanism).

| | |
|---|---|
| Files | `include/openvino/runtime/extension/gpu_extension_api.hpp` (pure header, no out-of-line definition) |
| `OV_GPU_EXTENSION_SPI_VERSION` | `0` |
| Compiled by | `ov_runtime_extension_prev_spi_tests` (`src/extension/tests/test_prev_spi.cpp`) |
| Guarded by | `tools/check_spi_snapshot.py` (`snap < k <= master`), `tools/check_purity.py --no-version-ifs` |

## Rules

- Test artifact only: it is never installed and the production binder (`src/extension/src/gpu/binder/`) is never
  compiled against it. The production binder has no `#if OV_GPU_EXTENSION_SPI_VERSION` at all: the first released SPI
  already carries `ArgKind::INOUT` and `GpuExtension::bind`, so the shipped source is built for exactly one SPI.
- The snapshot defines its SPI and must not branch on it (`check_purity.py --no-version-ifs`).
- Do not edit it to match a release: that is what [../sdk_prev](../sdk_prev/README.md) is for.

## Retirement

This directory retires, together with the synthetic branch of the sample extension, when either of these happens:

1. the first real N-1 snapshot lands in [../sdk_prev](../sdk_prev/README.md) (the Baseline B release branch is cut) and
   the mechanism is then exercised by the real `snap < k` difference; or
2. the real SPI of master moves by a version jump (`OV_GPU_EXTENSION_SPI_VERSION` 1 → 2), at which point the synthetic
   snapshot is replaced by a snapshot of the SPI 1 layout (`sdk_synthetic_v1`), so that the mechanism keeps spanning two
   SPIs that actually exist in the tree.

Until then it is the only place where the "an older SPI cannot express this" path runs in CI.
