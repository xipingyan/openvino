# AGENTS.md — `src/extension` (OpenVINO runtime extension)

Scope: everything under `src/extension/`. Read [README.md](README.md) and
[docs/architecture.md](docs/architecture.md) before editing.

## Red lines

| Rule | Content | Check |
|---|---|---|
| R1 | OpenVINO code and binaries never reference the extension. Outside `src/extension/` only `cmake/features.cmake` (option) and `src/CMakeLists.txt` (gated `add_subdirectory(extension)`) may mention it. | `python3 src/extension/tools/check_purity.py --ov-tree` |
| R2 | `ENABLE_OV_RUNTIME_EXTENSION` only controls building this directory; the infrastructure outside it (handshake, discovery, GPU `external_op`) is always built and has no effect on a model that does not use an extension. With ON, no OpenVINO binary has the extension in `NEEDED`; the extension exports exactly one symbol (`ov_create_runtime_extensions`). | `readelf -d`, `nm -D --defined-only` |
| R3 | The extension includes only public `openvino/**` headers and the `openvino::core::dev` / `openvino::runtime::dev` dev API (incl. `openvino/runtime/extension/*`). Never plugin internal headers. | `check_purity.py --ext-includes` |
| R4 | GPU providers work only on `NodeView` / `RuntimeView`. Only `capture_attrs(const ov::Node&)` sees `ov::Node` (compile time only) and reads it through `visit_attributes` (`collect_attributes`), never `dynamic_cast`. | review + cache round-trip test |
| R5 | Shared op helpers (attributes, shape inference) are header-only and depend on `openvino/core/**` only. | `check_purity.py --ext-includes` |
| R6 | Every op registered in [ops.yaml](ops.yaml) has a header, sources, a public-op test and, if it has a GPU provider, provider logic and GPU tests. | `python3 src/extension/tools/check_op_completeness.py` |
| R7 | Never change semantics of existing OpenVINO ops or core passes. Use a new `ve<N>` op, a plugin-side pass, or an upstream PR. | review |
| R8 | Kernel sources handed to the plugin are self-contained (a quoted `#include` fails the build) and name the kernel `KERNEL_NAME`. | `cmake/embed_kernels.py` fails the build |
| R9 | No OpenVINO version conditionals on master (`#if OPENVINO_VERSION...`). Release adaptation happens only on release branches, see skill `ov-runtime-extension-release`. | grep |
| R10 | Providers and passes hold no global mutable state (several `ov::Core` objects may coexist). | review + lifecycle tests |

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
`ov::internal::enable_runtime_extension`.

## GPU

- Use only `openvino/runtime/extension/gpu_extension_api.hpp`.
- A kernel provider only serves extension (`ve<N>`) ops: the GPU plugin looks up
  built-in factories first, so a provider registered for an OpenVINO op type is
  never called. To execute an existing op with an extension kernel, rewrite it
  into a `ve<N>` op with a plugin pass.
- `content_hash()` must come from the generated hash constants (`kernels::sources_hash` + `kernels::<kernel>_hash`), never written by hand.
- New sources / headers must be listed in `OV_EXT_SOURCES` / `OV_EXT_HEADERS`: they feed `kernels::sources_hash`,
  which invalidates cached GPU compiled models that contain an operation of the extension when its passes or providers
  change.
- Passes run only for a compilation with `ov::internal::enable_runtime_extension`: match only what you fully recognize.
- `internal_buffers()` depends on shapes / attributes only (no host values).
- Global work size must be a multiple of the local work size.
- Kernels must not write their inputs: in-place input mutation is not part of the GPU SPI v1.

## Validation

```bash
cmake --build build --target openvino_runtime_extension ov_runtime_extension_tests ov_runtime_extension_unit_tests openvino_intel_gpu_plugin -j
bin/intel64/Release/ov_runtime_extension_tests
bin/intel64/Release/ov_runtime_extension_unit_tests
python3 src/extension/tools/check_purity.py --all
python3 src/extension/tools/check_op_completeness.py
```

Release work (new OV release, backports, handshake failures): skill
[.agents/skills/ov-runtime-extension-release](.agents/skills/ov-runtime-extension-release/SKILL.md).
