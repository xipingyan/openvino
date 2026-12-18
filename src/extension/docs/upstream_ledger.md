# Upstream ledger

Changes outside `src/extension/` required by the runtime extension. Each entry
is an independent, extension-agnostic upstream candidate.

## B — upstream bug fixes

| Id | Change | Files | Test | Status |
|---|---|---|---|---|
| B1 | GPU program import: `If` / `Loop` body programs are created with the configuration of the outermost imported program instead of a default `ExecutionConfig` | `intel_gpu/graph/serialization/binary_buffer.hpp`, `primitives/{condition,loop}.hpp`, `src/graph/program.cpp` (`program::load`) | `PairExtensionGpu.{If,Loop}BodyModelCacheRoundTrip` | open, no upstream PR yet |
| B2 | `program::apply_needed_padding`: for `input_layout` / `mutable_data` producers the reorder reads the output port the consumer is connected to and its layout (wrong result for output port >= 1) | `src/graph/program.cpp` | `PairExtensionGpu.SecondOutputFeedsPaddedConvolution` | open, no upstream PR yet |

## O — infrastructure (extension SPI)

| Id | Change | Files |
|---|---|---|
| O1 | Pin a shared object for the process lifetime | `src/common/util/include/openvino/util/shared_object.hpp`, `src/common/util/src/os/{lin,win}/*shared_object_loader.cpp` |
| O2 | Runtime extension two-phase C ABI 1.0 (`ov_query_runtime_extension` + `ov_create_runtime_extensions`) + entry macro (core dev API; the 24-byte manifest prefix is frozen, enforced by `static_assert` in `so_extension.cpp`) | `src/core/dev_api/openvino/core/extension_abi.h`, `runtime_extension.hpp`, `dev_headers.cmake` |
| O3 | Handshake, validation, legacy fallback | `src/core/dev_api/openvino/core/so_extension.hpp`, `src/core/src/so_extension.cpp` |
| O4 | Device extensions in Core; extensions are loaded only through `Core::add_extension` (no implicit loading) | `core_impl.*`, `src/inference/src/cpp/core.cpp`, `icore.hpp` |
| O5 | Device extension dev API | `src/inference/dev_api/openvino/runtime/extension/{kernel_provider_extension,gpu_extension_api}.hpp` |
| O6 | GPU: immutable `GpuExtensionRegistry` built through a private staging transaction, `external_op` primitive + ocl_v2 impl, ProgramBuilder fallback, PRE-only passes (`IGpuPassBinder_v1`) | `src/plugins/intel_gpu/**` (`extension_registry.*`, `external_op*`, `plugin.cpp`, `program_builder.*`, `transformations_pipeline.cpp`, `execution_config.*`); execution graph reports the extension op type, provider, attributes and fused names (`graph.cpp`, `external_op.hpp` `fused_names`) |
| O7 | Build option | `cmake/features.cmake` (`ENABLE_OV_RUNTIME_EXTENSION`), `src/CMakeLists.txt` |
| O9 | Opt-in property for extension passes `ov::internal::enable_runtime_extension_passes` (`ENABLE_RUNTIME_EXTENSION_PASSES`), GPU option and caching property. It is the only caching property the framework adds: the pass fingerprint (pass content hashes and pass names, in execution order) is a private field of the exported compiled model, checked on import, not a cache-key property | `internal_properties.hpp`, `intel_gpu/runtime/options.inl`, `plugin.cpp` (`get_caching_properties`, `compiled_model.cpp`), `transformations_pipeline.cpp` |
| O10 | `program_node::requires_dense_io()` trait (replaces `is_type<external_op>` checks) | `src/graph/include/program_node.h`, `add_required_reorders.cpp`, `prepare_buffer_fusing.cpp`, `remove_redundant_reorders.cpp`, `program.cpp` |
| O11 | Registry binding failures are recorded, not thrown: a broken extension does not affect compilations that do not use extensions | `intel_gpu/runtime/extension_registry.*`, `program_builder.cpp`, `transformations_pipeline.cpp`, `graph/external_op.cpp` |
| O12 | Dev API `ov::read_attributes(const ov::Node&)`: the one canonical attribute type set (`bool`, `int64_t`, `double`, `std::string`, `std::vector` of `int64_t` / `double` / `std::string`); the GPU `external_op` (attribute blob, model cache) uses it, `IGpuKernelProvider::capture_attrs` is removed | `src/inference/dev_api/openvino/runtime/extension/op_attributes.hpp`, `src/inference/src/dev/op_attributes.cpp`, `src/inference/sources.cmake`, `core_impl.cpp`, `intel_gpu/src/plugin/ops/external_op.cpp`, `intel_gpu/src/graph/external_op.cpp` |
| O13 | `OV_GPU_EXTENSION_SPI_VERSION`: version of the GPU extension SPI, incremented with every SPI change. SPI 1 is the first released layout (orthogonal `IGpuKernelBinder_v1` / `IGpuPassBinder_v1`, `query_interface(interface_id)`, `ArgKind::INOUT`, PRE only); the production binder has no version conditional, only the synthetic test snapshot of the extension does | `src/inference/dev_api/openvino/runtime/extension/gpu_extension_api.hpp` |

## Released extensions

| OV release | Extension branch | Notes |
|---|---|---|
| — | — | — |
