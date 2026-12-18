# AGENTS.md — `src/extension` (OpenVINO runtime extension)

Scope: everything under `src/extension/`. Read [README.md](README.md) and
[docs/architecture.md](docs/architecture.md) before editing.

## Red lines

| Rule | Content | Check |
|---|---|---|
| R1 | OpenVINO code and binaries never reference the extension. Outside `src/extension/` only `cmake/features.cmake` (option) and `src/CMakeLists.txt` (gated `add_subdirectory(extension)`) may mention it. | `python3 src/extension/tools/check_purity.py --ov-tree` |
| R2 | `ENABLE_OV_RUNTIME_EXTENSION` only controls building this directory; the infrastructure outside it (handshake, GPU `external_op`) is always built and has no effect on a model that does not use an extension; extensions are loaded only through `core.add_extension()` (no implicit loading: no default directory, no environment variable). With ON, no OpenVINO binary has the extension in `NEEDED`; the library exports only the entry points and the developer API (R13). | `readelf -d`, `ctest -R ov_ext_exports` |
| R3 | The extension includes only public `openvino/**` headers and the `openvino::core::dev` / `openvino::runtime::dev` dev API (incl. `openvino/runtime/extension/*`). Never plugin internal headers. | `check_purity.py --ext-includes` |
| R4 | GPU providers work only on `NodeView` / `RuntimeView` and never see `ov::Node`. The plugin reads the operation attributes through `visit_attributes` (`ov::read_attributes`), never `dynamic_cast`; their canonical types are defined once in `openvino/runtime/extension/op_attributes.hpp`. | review + cache round-trip test |
| R5 | Shared op helpers (attributes, shape inference) are header-only and depend on `openvino/core/**` only. | `check_purity.py --ext-includes` |
| R6 | Every op registered in [ops.yaml](ops.yaml) has a header, sources, a public-op test and, if it has a GPU provider, provider logic and GPU tests. | `python3 src/extension/tools/check_op_completeness.py` |
| R7 | Never change semantics of existing OpenVINO ops or core passes. Use a new `ve<N>` op, a plugin-side pass, or an upstream PR. | review |
| R8 | Kernel sources handed to the plugin are self-contained after embedding and name the kernel `KERNEL_NAME`. Quoted `#include "..."` directives are resolved against the including file's directory, then the `--include-dir` directories (private headers live in `src/gpu/<ve>/kernels/<lang>/include/`, e.g. `rtext_*.hpp`), and inlined once per file; an unresolved quoted include fails the build. System includes (`<cm/cm.h>`) are kept. | `cmake/embed_kernels.py` fails the build; `tools/test_embed_kernels.py` |
| R9 | No OpenVINO version conditionals (`#if OPENVINO_VERSION...`, `OV_EXT_SDK_AT_LEAST`). The only allowed conditional is on `OV_GPU_EXTENSION_SPI_VERSION`, and only in the adapter layer `src/gpu/binder/`: it keeps one source working with the SPI of master and of the previous release (N-1), each branch commented with the N-1 release and removed when N-1 leaves the window. Operation, provider and pass code never contain it. The SPI of N-1 is frozen in `tests/mocks/sdk_prev` and verified by `ov_runtime_extension_prev_spi_tests`. See skill `ov-runtime-extension-release`. | `check_purity.py --no-version-ifs`, `ctest -R "ov_ext_prev_spi_tests\|ov_ext_spi_snapshot"` |
| R10 | Providers and passes hold no global mutable state (several `ov::Core` objects may coexist). | review + lifecycle tests |
| R12 | Developer API headers (`include/openvino/extension/dev/**`) include only OpenVINO public `openvino/**` headers and other developer API headers of the extension; their signatures show only `openvino/**` types. Experimental: guaranteed for the current OpenVINO release and N-1 only. | `check_purity.py --dev-api`, `UT-HDR` |
| R13 | Export whitelist of `libopenvino_runtime_extension`: `ov_create_runtime_extensions` (the only entry point: every loader uses `ov::Core::add_extension(path)`; `create_extensions` is not exported) and `ov::op::extension::ve<N>::*` (members, vtable, typeinfo). Linux: [cmake/version_script.map](cmake/version_script.map) (GNU ld matches quoted patterns literally: data symbols use unquoted mangled patterns); Windows: `OV_RUNTIME_EXTENSION_API`. | `ctest -R "ov_ext_exports\|ov_ext_version_script"` |
| R14 | The extension never depends on GenAI: no `openvino/genai/**` include. | `check_purity.py --ext-includes` |
| R11 | OpenVINO public API is unchanged: no diff in `src/core/include`, `src/inference/include`, `src/bindings/c/include`, `src/bindings/python/src/openvino` relative to the merge-base. New interfaces go to `src/core/dev_api`, `src/inference/dev_api`, `openvino::util` or plugin internals (the C ABI handshake headers are core dev API). | `check_purity.py --public-api <base>` |

## Changes outside `src/extension/`

They are infrastructure (O) or upstream bug fixes (B). Keep each in a separate
commit with no extension-specific code and record it in
[docs/upstream_ledger.md](docs/upstream_ledger.md).

## Adding or changing an op

Follow [docs/add_new_op.md](docs/add_new_op.md); the full step by step workflow
(op class, GPU provider, OCL kernel, tests) is the skill
[.agents/skills/ov-runtime-extension-add-op](.agents/skills/ov-runtime-extension-add-op/SKILL.md). Changing the semantics of an
existing op requires a new `ve<N>` namespace and IR version. Transformations are
plugin-side passes registered through `IGpuPassRegistry`; they run only for a compilation that sets
`ov::internal::enable_runtime_extension_passes`.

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
- `content_hash()` must come from the generated hash constants (`kernels::sources_hash` + `kernels::<kernel>_hash`), never written by hand.
- Sources, kernels and headers are found by `file(GLOB_RECURSE ... CONFIGURE_DEPENDS)` in `CMakeLists.txt`; nothing is
  listed by hand. Every file under `src/` and `include/` feeds `kernels::sources_hash` (`embed_kernels.py --hash-dir`),
  which invalidates cached GPU compiled models that contain an operation of the extension when its passes or providers
  change.
- Passes run only for a compilation with `ov::internal::enable_runtime_extension_passes`: match only what you fully recognize.
- `internal_buffers()` depends on shapes / attributes only (no host values).
- Global work size must be a multiple of the local work size.
- Kernels must not write their inputs, except an argument the stage declares `ArgKind::INOUT` (SPI version 3): only
  that argument may be written in place. The GPU plugin enforces the conditions at compile time (the input is produced
  directly by a `Parameter` / `ReadValue` with the exact element type, no padding, and every other reader of it runs
  before the operation) and, at inference, rejects a bound tensor that the plugin has to copy (the tensor must be used
  directly: a remote tensor, or a USM host tensor of the same context). On the SPI of the previous
  release `ArgKind::INOUT` does not exist: use `inout_arg_kind()` of `src/gpu/binder/` (R9), which falls back to `INPUT`.

## Validation

```bash
cmake --build build --target openvino_runtime_extension ov_runtime_extension_tests ov_runtime_extension_unit_tests openvino_intel_gpu_plugin -j
bin/intel64/Release/ov_runtime_extension_tests
bin/intel64/Release/ov_runtime_extension_unit_tests
python3 src/extension/tools/check_purity.py --all
python3 src/extension/tools/check_op_completeness.py
(cd build && ctest -L OV_EXT)   # check_op_completeness, check_purity, sources_hash coverage test
```

Release work (new OV release, backports, handshake failures): skill
[.agents/skills/ov-runtime-extension-release](.agents/skills/ov-runtime-extension-release/SKILL.md).
