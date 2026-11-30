# Upstream ledger

Changes outside `src/extension/` required by the runtime extension. Each entry
is an independent, extension-agnostic upstream candidate.

## B — upstream bug fixes

| Id | Change | Files | Test | Status |
|---|---|---|---|---|
| B1 | GPU program import: `If` / `Loop` body programs are created with the configuration of the outermost imported program instead of a default `ExecutionConfig` | `intel_gpu/graph/serialization/binary_buffer.hpp`, `primitives/{condition,loop}.hpp`, `src/graph/program.cpp` (`program::load`) | `PairExtensionGpu.{If,Loop}BodyModelCacheRoundTrip` | open, no upstream PR yet |
| B2 | `program::apply_needed_padding`: for `input_layout` / `mutable_data` producers the reorder reads the output port the consumer is connected to and its layout (wrong result for output port >= 1) | `src/graph/program.cpp` | `PairExtensionGpu.SecondOutputFeedsPaddedConvolution` | open, no upstream PR yet |
| B3 | `RoPE::visit_attributes` misses `cos_sin_ndims` (silently lost on IR round trip) | `src/common/transformations/src/ov_ops/rotary_positional_embeddings.cpp` | `src/common/transformations/tests/ov_ops/rope_attributes_test.cpp` | local |
| B4 | GPU: `Assign` state layout not synchronized after shape update | `src/plugins/intel_gpu/src/graph/primitive_inst.cpp`, `include/primitive_inst.h` | `src/plugins/intel_gpu/tests/functional/behavior/infer_request.cpp` | local |

FlashVSR IRs contain `RoPE` serialized with `cos_sin_ndims` and therefore depend on B3: on a released
OpenVINO without B3 the extension loads but such IRs lose that attribute on read. B4 is a GPU state fix
carried by this branch for streaming models. Both must be upstreamed and released before FlashVSR can run
on an unmodified OpenVINO release.

## O — infrastructure (extension SPI)

| Id | Change | Files |
|---|---|---|
| O1 | Pin a shared object for the process lifetime | `src/common/util/include/openvino/util/shared_object.hpp`, `src/common/util/src/os/{lin,win}/*shared_object_loader.cpp` |
| O2 | Runtime extension C ABI + export macro (core dev API; the first six manifest fields are frozen, enforced by `static_assert` in `so_extension.cpp`) | `src/core/dev_api/openvino/core/extension_abi.h`, `runtime_extension.hpp`, `dev_headers.cmake` |
| O3 | Handshake, validation, legacy fallback | `src/core/dev_api/openvino/core/so_extension.hpp`, `src/core/src/so_extension.cpp` |
| O4 | Device extensions in Core; extensions are loaded only through `Core::add_extension` (no implicit loading) | `core_impl.*`, `src/inference/src/cpp/core.cpp`, `icore.hpp` |
| O5 | Device extension dev API | `src/inference/dev_api/openvino/runtime/extension/{kernel_provider_extension,gpu_extension_api}.hpp` |
| O6 | GPU: registry, `external_op` primitive + ocl_v2 impl, ProgramBuilder fallback, PRE/POST passes | `src/plugins/intel_gpu/**` (`extension_registry.*`, `external_op*`, `plugin.cpp`, `program_builder.*`, `transformations_pipeline.cpp`, `execution_config.*`); execution graph reports the extension op type, provider, attributes and fused names (`graph.cpp`, `external_op.hpp` `fused_names`) |
| O7 | Build option | `cmake/features.cmake` (`ENABLE_OV_RUNTIME_EXTENSION`), `src/CMakeLists.txt` |
| O9 | Opt-in property for extension passes `ov::internal::enable_runtime_extension_passes` (`ENABLE_RUNTIME_EXTENSION_PASSES`), GPU option and caching property; plus the read-only `GPU_EXTENSION_FINGERPRINT` caching property (providers' content hashes and pass names), so the model cache key changes with the extension logic | `internal_properties.hpp`, `intel_gpu/runtime/options.inl`, `plugin.cpp` (`get_caching_properties`), `transformations_pipeline.cpp` |
| O10 | `program_node::requires_dense_io()` trait (replaces `is_type<external_op>` checks) | `src/graph/include/program_node.h`, `add_required_reorders.cpp`, `prepare_buffer_fusing.cpp`, `remove_redundant_reorders.cpp`, `program.cpp` |
| O11 | Registry binding failures are recorded, not thrown: a broken extension does not affect compilations that do not use extensions | `intel_gpu/runtime/extension_registry.*`, `program_builder.cpp`, `transformations_pipeline.cpp`, `graph/external_op.cpp` |
| O12 | Dev API `ov::read_attributes(const ov::Node&)`: the one canonical attribute type set (`bool`, `int64_t`, `double`, `std::string`, `std::vector` of `int64_t` / `double` / `std::string`); the GPU `external_op` (attribute blob, model cache) uses it, `IGpuKernelProvider::capture_attrs` is removed | `src/inference/dev_api/openvino/runtime/extension/op_attributes.hpp`, `src/inference/src/dev/op_attributes.cpp`, `src/inference/sources.cmake`, `core_impl.cpp`, `intel_gpu/src/plugin/ops/external_op.cpp`, `intel_gpu/src/graph/external_op.cpp` |
| O13 | `OV_GPU_EXTENSION_SPI_VERSION`: version of the GPU extension SPI, incremented with every SPI change; lets an extension adapt to the SPI of the previous release | `src/inference/dev_api/openvino/runtime/extension/gpu_extension_api.hpp` |
| O15 | GPU SPI `IGpuKernelProvider::mutated_inputs()`: inputs written in place by a provider (e.g. a KV cache); the plugin checks they are connected to `Parameter`s and stores them in the `external_op` primitive (hash, compare, serialization) | `gpu_extension_api.hpp`, `intel_gpu/primitives/external_op.hpp`, `src/plugin/ops/external_op.cpp` |

## Released extensions

| OV release | Extension branch | Notes |
|---|---|---|
| — | — | — |
