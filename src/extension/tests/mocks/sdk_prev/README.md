# Frozen SPI of the previous OpenVINO release (N-1)

This directory is the "mock SDK" that stands for the runtime extension SPI of the previous release (N-1). The same
extension sources are compiled against it (`openvino_runtime_extension_prev_objs`) and exercised by a mock host
(`ov_runtime_extension_prev_spi_tests`), so that the adapter layer `src/gpu/binder/` keeps working for both SPIs.

| | |
|---|---|
| Source | OpenVINO commit `a2cbeed7e5398c0f23a76e490afbfc6e476bfb2d` (master of the framework branch, before the `content_id()` change) |
| Standing in for release | N-1 = **2026.3.0 (placeholder, the release this tree is developed on top of)**: no 2026 tag exists in this clone and no released package contains the SPI. Replace it with the real tag when the baseline is released |
| `OV_GPU_EXTENSION_SPI_VERSION` | `0` (synthetic: pre-SPI-v1 layout, no `ArgKind::INOUT` and no `IGpuPassBinder_v1`) |
| Files | `openvino/runtime/extension/{kernel_provider_extension,gpu_extension_api,op_attributes,op_factory}.hpp`, `openvino/core/{extension_abi.h,runtime_extension.hpp}` |

Rules:

- Never edit the headers by hand. Replace the whole directory (and the table above) when OpenVINO publishes a new release:
  the new release's SPI becomes N-1 and the adapter branches for the old N-1 are deleted (`#if OV_GPU_EXTENSION_SPI_VERSION`).
- `tools/check_spi_snapshot.py` fails when the SPI headers of master differ from this snapshot while
  `OV_GPU_EXTENSION_SPI_VERSION` is the same (the SPI changed without a version increment).
- Limits: only the SPI layer is simulated. libopenvino itself (`ov::Node`, `ov::Extension`, plugin behaviour) is still the
  one of master, so the C++ ABI and the SONAME of a real N-1 are not verified. When released packages that contain the SPI
  exist, add a CI job that builds against the real N-1 package; this mock stays as the fast gate.
