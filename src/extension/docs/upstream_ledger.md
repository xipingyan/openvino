# Upstream ledger

Changes outside `src/extension/` required by the runtime extension. Each entry
is an independent, extension-agnostic upstream candidate.

## B — upstream bug fixes

| Id | Change | Files | Test | Status |
|---|---|---|---|---|
| — | — | — | — | — |

## O — infrastructure (extension SPI)

| Id | Change | Files |
|---|---|---|
| O1 | Pin a shared object for the process lifetime | `src/common/util/include/openvino/util/shared_object.hpp`, `src/common/util/src/os/{lin,win}/*shared_object_loader.cpp` |
| O2 | Runtime extension C ABI + export macro | `src/core/include/openvino/core/extension_abi.h`, `runtime_extension.hpp`, `public_headers.cmake` |
| O3 | Handshake, validation, legacy fallback | `src/core/dev_api/openvino/core/so_extension.hpp`, `src/core/src/so_extension.cpp` |
| O4 | Discovery + device extensions in Core | `src/inference/src/dev/runtime_extension_discovery.*`, `core_impl.*`, `src/inference/src/cpp/core.cpp`, `icore.hpp` |
| O5 | Device extension dev API | `src/inference/dev_api/openvino/runtime/extension/{kernel_provider_extension,gpu_extension_api}.hpp` |
| O6 | GPU: registry, `external_op` primitive + ocl_v2 impl, ProgramBuilder fallback, PRE/POST passes | `src/plugins/intel_gpu/**` (`extension_registry.*`, `external_op*`, `plugin.cpp`, `program_builder.*`, `transformations_pipeline.cpp`, `execution_config.*`); execution graph reports the extension op type, provider, attributes and fused names (`graph.cpp`, `external_op.hpp` `fused_names`) |
| O7 | Build option | `cmake/features.cmake` (`ENABLE_OV_RUNTIME_EXTENSION`), `src/CMakeLists.txt` |

## Released extensions

| OV release | Extension branch | Notes |
|---|---|---|
| — | — | — |
