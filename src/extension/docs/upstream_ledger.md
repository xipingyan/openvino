# Upstream ledger

Changes outside `src/extension/` required by the runtime extension. Each entry
is an independent, extension-agnostic upstream candidate.

## B — upstream bug fixes

| Id | Change | Files | Test | Status |
|---|---|---|---|---|
| B1 | `RoPE::visit_attributes` misses `cos_sin_ndims` (silently lost on IR round trip) | `src/common/transformations/src/ov_ops/rotary_positional_embeddings.cpp` | `src/common/transformations/tests/ov_ops/rope_attributes_test.cpp` | local |
| B2 | GPU: `Assign` state layout not synchronized after shape update | `src/plugins/intel_gpu/src/graph/primitive_inst.cpp`, `include/primitive_inst.h` | `src/plugins/intel_gpu/tests/functional/behavior/infer_request.cpp` | local |
| B3 | MarkRMS fp32 | — | — | candidate, not in this branch (pending A/B) |
| B4 | MVN SIMD32 | — | — | candidate, not in this branch (pending A/B) |

FlashVSR IRs contain `RoPE` serialized with `cos_sin_ndims` and therefore depend on B1: on a released
OpenVINO without B1 the extension loads but such IRs lose that attribute on read. B2 is a GPU state fix
carried by this branch for streaming models. Both must be upstreamed and released before FlashVSR can run
on an unmodified OpenVINO release.

## O — infrastructure (extension SPI)

| Id | Change | Files |
|---|---|---|
| O1 | Pin a shared object for the process lifetime | `src/common/util/include/openvino/util/shared_object.hpp`, `src/common/util/src/os/{lin,win}/*shared_object_loader.cpp` |
| O2 | Runtime extension C ABI + export macro | `src/core/include/openvino/core/extension_abi.h`, `runtime_extension.hpp`, `public_headers.cmake` |
| O3 | Handshake, validation, legacy fallback | `src/core/dev_api/openvino/core/so_extension.hpp`, `src/core/src/so_extension.cpp` |
| O4 | Discovery + device extensions in Core | `src/inference/src/dev/runtime_extension_discovery.*`, `core_impl.*`, `src/inference/src/cpp/core.cpp`, `icore.hpp` |
| O5 | Device extension dev API | `src/inference/dev_api/openvino/runtime/extension/{kernel_provider_extension,gpu_extension_api}.hpp` |
| O6 | GPU: registry, `external_op` primitive + ocl_v2 impl, ProgramBuilder fallback, PRE/POST passes | `src/plugins/intel_gpu/**` (`extension_registry.*`, `external_op*`, `plugin.cpp`, `program_builder.*`, `transformations_pipeline.cpp`, `execution_config.*`) |
| O7 | Build option | `cmake/features.cmake` (`ENABLE_OV_RUNTIME_EXTENSION`), `src/CMakeLists.txt` |

## Released extensions

| OV release | Extension branch | Notes |
|---|---|---|
| — | — | — |
