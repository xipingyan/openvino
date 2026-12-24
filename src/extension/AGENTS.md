# AGENTS.md — `src/extension` (OpenVINO runtime extension)

Scope: everything under `src/extension/`. Read [README.md](README.md) and
[docs/architecture.md](docs/architecture.md) before editing.

## Red lines

| Rule | Content | Check |
|---|---|---|
| R1 | OpenVINO code and binaries never reference the extension. Outside `src/extension/` only `cmake/features.cmake` (option) and `src/CMakeLists.txt` (gated `add_subdirectory(extension)`) may mention it. | `python3 src/extension/tools/check_purity.py --ov-tree` |
| R2 | `ENABLE_OV_RUNTIME_EXTENSION` only controls building this directory; the infrastructure outside it (handshake, GPU `external_op`) is always built and has no effect on a model that does not use an extension; extensions are loaded only through `core.add_extension()` (no implicit loading: no default directory, no environment variable). With ON, no OpenVINO binary has the extension in `NEEDED`; the library exports only the entry points and the developer API (R13); its SONAME follows `libopenvino` (same `libopenvino[.so.<soversion>]` suffix). | `readelf -d`, `ctest -R "ov_ext_exports\|ov_ext_purity_interface_libs"` |
| R3 | The extension includes only public `openvino/**` headers and the `openvino::core::dev` / `openvino::runtime::dev` dev API (incl. `openvino/runtime/extension/*`). Never plugin internal headers. | `check_purity.py --ext-includes` |
| R4 | GPU providers work only on `NodeView` / `RuntimeView` and never see `ov::Node`. The plugin reads the operation attributes through `visit_attributes` (`ov::read_attributes`), never `dynamic_cast`; their canonical types are defined once in `openvino/runtime/extension/op_attributes.hpp`. | review + cache round-trip test |
| R5 | Shared op helpers (attributes, shape inference) are header-only and depend on `openvino/core/**` only. | `check_purity.py --ext-includes` |
| R6 | Every op registered in [ops.yaml](ops.yaml) has a header, sources, a public-op test and, if it has a GPU provider, provider logic and GPU tests. The registry may be empty (`ops: []`): the library then ships the framework only, which is the state of PR #30. `compat_bridge:` entries are the POC bridge of [docs/upstream_ledger.md](docs/upstream_ledger.md) (`RMS`, `RoPE`): they need `status: deprecated` and a non-empty `retire_target`, are only required to be registered with `OpExtension<>` in `src/extension_entry.cpp`, and are exempt from the `ve<N>` / `OPENVINO_OP` and provider checks. An entry with `legacy_aliases:` (the legacy IR versions it reads) must also declare `legacy_retire_in: MAJOR.MINOR[.PATCH]`, the first OpenVINO release in which those readers are removed: the check compares it with the release under test (`--ov-version`, default the version of the tree) and fails once it is reached, so the aliases are removed in that release instead of being rescheduled silently. | `python3 src/extension/tools/check_op_completeness.py [--ov-version X.Y.Z]` |
| R7 | Never change semantics of existing OpenVINO ops or core passes. Use a new `ve<N>` op, a plugin-side pass, or an upstream PR. | review |
| R8 | Kernel sources handed to the plugin are self-contained after embedding and name the kernel `KERNEL_NAME`. Quoted `#include "..."` directives are resolved against the including file's directory, then the `--include-dir` directories (private headers live in `src/gpu/<ve>/kernels/<lang>/include/`, e.g. `rtext_*.hpp`), and inlined once per file; an unresolved quoted include fails the build. System includes (`<cm/cm.h>`) are kept. | `cmake/embed_kernels.py` fails the build; `tools/test_embed_kernels.py` |
| R9 | No OpenVINO version conditionals (`#if OPENVINO_VERSION...`, `OV_EXT_SDK_AT_LEAST`), and **no `#if OV_GPU_EXTENSION_SPI_VERSION` in the production sources `src/`** — the binder `src/gpu/binder/` and `src/gpu/ve1/` included: the first released SPI already carries `ArgKind::INOUT` and `GpuExtension::bind`, so the shipped source is built for exactly one SPI. The macro appears only in the synthetic branch of the test mock `tests/mocks/sample/sample_extension.cpp` (marked `// synthetic`), where the mechanism that adapts one source to an older release is executed by `ov_runtime_extension_prev_spi_tests` against `tests/mocks/sdk_synthetic_v0`. The real N-1 snapshot is `tests/mocks/sdk_prev` (README only until the Baseline B release branch is cut). See skill `ov-runtime-extension-release`. | `check_purity.py --no-version-ifs` (a separate `ov_ext_purity_no_version_ifs` ctest gate), `ctest -R "ov_ext_prev_spi_tests\|ov_ext_spi_snapshot"` |
| R10 | Providers and passes hold no global mutable state (several `ov::Core` objects may coexist). | review + lifecycle tests |
| R12 | Developer API headers (`include/openvino/extension/dev/**`) include only OpenVINO public `openvino/**` headers and other developer API headers of the extension; their signatures show only `openvino/**` types. Experimental: guaranteed for the current OpenVINO release and N-1 only. | `check_purity.py --dev-api`, `UT-HDR` |
| R13 | Export whitelist of `libopenvino_runtime_extension`: `ov_query_runtime_extension` **and** `ov_create_runtime_extensions` — the two phases of the C ABI handshake, which is the only entry point pair every loader uses through `ov::Core::add_extension(path)` (the single-phase `create_extensions` of the pre-release ABI is not exported) — and `ov::op::extension::ve<N>::*` (members, vtable, typeinfo). Linux: [cmake/version_script.map](cmake/version_script.map) (GNU ld matches quoted patterns literally: data symbols use unquoted mangled patterns); Windows: `OV_RUNTIME_EXTENSION_API`. | `ctest -R "ov_ext_exports\|ov_ext_version_script"` |
| R14 | The extension never depends on GenAI: no `openvino/genai/**` include. | `check_purity.py --ext-includes` |
| R11 | OpenVINO public API is unchanged: no diff in `src/core/include`, `src/inference/include`, `src/bindings/c/include`, `src/bindings/python/src/openvino` relative to the merge-base. New interfaces go to `src/core/dev_api`, `src/inference/dev_api`, `openvino::util` or plugin internals (the C ABI handshake headers are core dev API). | `check_purity.py --public-api <base>` |

## Changes outside `src/extension/`

They are infrastructure (O) or upstream bug fixes (B). Keep each in a separate
commit with no extension-specific code and record it in
[docs/upstream_ledger.md](docs/upstream_ledger.md).

## Adding or changing an op

The library ships the FlashVSR operations (`ops.yaml`: `BlockSparseAttention`, `DualSourceBlockSparseAttention`,
`BlockSparseAttentionWithCacheWrite`, `DraftBlockMask`) plus legacy-`"extension"`-IR readers; the sample operation used by the framework tests lives in
`tests/mocks/sample/` and is never installed. Adding an op to the library means adding it to `ops.yaml`, to
`src/extension_entry.cpp` and to the binder, as described below.

Follow [docs/add_new_op.md](docs/add_new_op.md); the full step by step workflow
(op class, GPU provider, OCL kernel, tests) is the skill
[.agents/skills/ov-runtime-extension-add-op](.agents/skills/ov-runtime-extension-add-op/SKILL.md). Changing the semantics of an
existing op requires a new `ve<N>` namespace and IR version. Transformations are
plugin-side passes registered through `GpuExtension::bind()` (`IGpuPassRegistry::register_pass()`), PRE
(`PRE_GPU_TRANSFORMATIONS`) only; they run only for a compilation that sets
`ov::internal::enable_runtime_extension_passes`. The test-only sample extension
(`tests/mocks/sample/sample_extension.cpp`) is the reference for the whole path: op, provider, PRE passes, tests.

## GPU

- Use only `openvino/runtime/extension/gpu_extension_api.hpp`.
- A kernel provider only serves extension (`ve<N>`) ops: the GPU plugin looks up
  built-in factories first, so a provider registered for an OpenVINO op type is
  never called. To execute an existing op with an extension kernel, rewrite it
  into a `ve<N>` op with a plugin pass.
- Extension ops must derive **directly** from `ov::op::Op` (mandatory). An op derived from a built-in op would be
  matched as its ancestor by built-in passes and bound to the ancestor's GPU factory. It is enforced by
  `check_op_completeness.py` (R6: `base: ov::op::Op` in `ops.yaml` and the header) and, at compile time, by a
  `ProgramBuilder` diagnostic that throws "derives from built-in operation" when a provider exists for such an op
  (`query_model` then reports it as unsupported).
- `content_hash()` of a provider of the library must come from the generated hash constants
  (`kernels::sources_hash` + `kernels::<kernel>_hash`), never written by hand. With 0 kernel files the generated header
  still defines `sources_hash`, and `GpuExtension` returns it, so an empty library has a valid hash too.
  A test mock is not part of the library and uses a literal hash.
- Sources, kernels and headers are found by `file(GLOB_RECURSE ... CONFIGURE_DEPENDS)` in `CMakeLists.txt`; nothing is
  listed by hand. Every file under `src/` and `include/` feeds `kernels::sources_hash` (`embed_kernels.py --hash-dir`),
  which invalidates cached GPU compiled models that contain an operation of the extension when its passes or providers
  change.
- Passes run only for a compilation with `ov::internal::enable_runtime_extension_passes`: match only what you fully recognize.
- `internal_buffers()` depends on shapes / attributes only (no host values).
- Global work size must be a multiple of the local work size.
- Kernels must not write their inputs **unless the argument is declared `ArgKind::INOUT`**. `INOUT` is an input the
  kernel also writes in place (KV cache); only an argument declared `INOUT` may be written, and it is enforced in three
  layers inside the GPU plugin: (1) compile time, `ops/external_op.cpp` — the producer must be a `Parameter` whose other
  consumers are ancestors of the op, or a `ReadValueBase` whose only non-`ShapeOf` consumer is the op, and it must be
  bound to **one** input of the op: two inputs bound to the same buffer are one kernel argument, so the declared
  `INOUT` index and the index actually written would diverge (whether the other index is declared `INOUT` or not); (2) the final
  graph, `external_op_inst` constructor — the dependency is an `input_layout` or a `can_be_optimized()` `read_value`
  and `check_dense()` holds; (3) inference, `prepare_input()` / `prepare_batched_input()` — a tensor the plugin would
  copy or convert is rejected. A provider that needs `INOUT` must reject a node in `validate()` when the SPI it is built
  against cannot express it; it must never degrade the input to `ArgKind::INPUT`.

## Validation

```bash
cmake -S . -B build -DENABLE_OV_RUNTIME_EXTENSION=ON
cmake --build build --target openvino_runtime_extension ov_ext_sample_extension ov_runtime_extension_tests \
      ov_runtime_extension_unit_tests ov_runtime_extension_prev_spi_tests openvino_intel_gpu_plugin -j
bin/intel64/Release/ov_runtime_extension_tests
bin/intel64/Release/ov_runtime_extension_unit_tests
bin/intel64/Release/ov_runtime_extension_prev_spi_tests   # same sources, SPI 0 snapshot
python3 src/extension/tools/check_purity.py --all
python3 src/extension/tools/check_op_completeness.py
(cd build && ctest -L OV_EXT --output-on-failure)   # all of the above + exports, SONAME, snapshot and hash gates
```

`ov_runtime_extension_devapi_tests` (UT-DEVAPI) and the header compile tests (UT-HDR) are built only when a developer
API operation header exists under `include/openvino/extension/dev/` (`visibility.hpp` is not an operation header).
`ov_runtime_extension_flashvsr_tests` (`ov_ext_flashvsr_tests`) covers the ve1 operations without a device and on GPU.

Release work (new OV release, backports, handshake failures): skill
[.agents/skills/ov-runtime-extension-release](.agents/skills/ov-runtime-extension-release/SKILL.md).
