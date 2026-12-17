# OpenVINO Runtime Extension

`libopenvino_runtime_extension.so` ships new operations, plugin-side
transformations and GPU kernels on top of an **unmodified, released**
OpenVINO. OpenVINO never depends on this directory.

## Layout

```text
src/extension/
├── AGENTS.md, README.md, ops.yaml
├── cmake/                 embed_kernels.py (kernels -> C++ strings + hash), version_script.map
├── docs/                  architecture, add_new_op, release_maintenance, upstream_ledger, ops/
├── include/openvino/extension/dev/   developer API: visibility.hpp, ops/ve<N>/<op>.hpp (installed, linkable)
├── src/
│   ├── extension_entry.cpp                OPENVINO_CREATE_RUNTIME_EXTENSIONS + OPENVINO_CREATE_EXTENSIONS
│   ├── ops/ve<N>/                         op implementations
│   └── gpu/                               binder/ (framework), ve<N>/ (providers, passes, kernels, registrations.hpp)
├── tests/                 handshake, loading, lifecycle, public op, provider logic, GPU
├── tools/                 check_purity.py, check_op_completeness.py, check_exports.py, test_version_script.py
└── .agents/skills/ov-runtime-extension-release/SKILL.md
```

## Build

In-tree (the library is built into the directory of `libopenvino`; it is never loaded implicitly, see [Use](#use)):

```bash
cmake -S . -B build -DENABLE_OV_RUNTIME_EXTENSION=ON
cmake --build build --target openvino_runtime_extension ov_runtime_extension_tests -j
```

Standalone against an OpenVINO developer package of the **same** version (this is how the extension package is built for
a released OpenVINO; the release must already contain the OpenVINO-side support, see [docs/upstream_ledger.md](docs/upstream_ledger.md)):

```bash
cmake -S src/extension -B build_ext -DOpenVINODeveloperPackage_DIR=<ov>/developer_package/cmake
cmake --build build_ext -j
cmake --install build_ext --prefix <extension package dir> --component runtime_extension
```

The install uses the layout of the OpenVINO archive (`runtime/lib/<arch>`, `runtime/include`, `runtime/cmake`), so the extension
package is two packages in use: install the OpenVINO package, then unpack the extension package over it. The library lands next to
`libopenvino`; `find_package(OpenVINORuntimeExtension)` (exact OpenVINO version) provides `openvino::runtime::extension`.
Verified on Linux: OpenVINO package + separately built extension package, a consumer that links the library, loads it by path and
runs `ExtScaleAdd` on GPU.

## Use

Extensions are loaded only through `ov::Core::add_extension()`. Nothing is loaded implicitly: the directory next to
`libopenvino` is not scanned and no environment variable selects a library.

- `core.add_extension("<path>/libopenvino_runtime_extension.so")`
  (e.g. `benchmark_app -extensions <path>`). The library is registered in that
  `ov::Core` object only; other `ov::Core` objects in the process are not affected.

Loading performs an ABI handshake (OpenVINO version, C ABI version, toolchain).
A mismatch is reported as an `ov::Exception` with the reason.

The library is a `SHARED` library with a SONAME, installed next to `libopenvino` (component `runtime_extension`, CMake
package `OpenVINORuntimeExtension`, target `openvino::runtime::extension`, the OpenVINO version must match exactly). It exports
the two entry points (`ov_create_runtime_extensions`, `create_extensions`) and the developer API classes
`ov::op::extension::ve<N>::*` (headers in `openvino/extension/dev/ops/ve<N>/`, EXPERIMENTAL: guaranteed for the current
OpenVINO release and N-1 only). Everything else is hidden. Extension operations can be obtained in these ways:

- C++ graph construction with the class: `#include "openvino/extension/dev/ops/ve1/ext_scale_add.hpp"` and link
  `openvino::runtime::extension`. The consumer's own RPATH (or `LD_LIBRARY_PATH`) must point to the OpenVINO library
  directory; the RPATH of this library only locates `libopenvino`;
- loaders that open the library themselves (for example the GenAI extension loader): `dlopen(path)` + `create_extensions` +
  `ov::Core::add_extension(vector)`; the loader never `dlclose`s the library. A loader may call `ov_create_runtime_extensions`
  only to read the manifest (version check) and release the payload with `destroy_payload`;

- IR: `core.read_model(...)` of an IR with `version="ve<N>"` operations;
- C++ graph construction: the dev API `ov::create_op` from
  `openvino/runtime/extension/op_factory.hpp`:

  ```cpp
  auto y = ov::create_op(core, "ExtScaleAdd", "ve1", {x}, {{"alpha", 2.0f}, {"beta", 1.0f}});
  ```

Both fail with an `ov::Exception` naming the operation when the extension is not
loaded in that core. Adding an operation to the extension needs no OpenVINO change.

## Operations

See [ops.yaml](ops.yaml) and [docs/ops](docs/ops). Ops live in the
`ov::op::extension::ve<N>` namespace and use IR version `ve<N>`.

## GPU

Kernel providers implement `ov::intel_gpu::ext::IGpuKernelProvider`. The GPU
plugin executes them through its generic `external_op` primitive (the exec graph
reports the extension op type, e.g. `ExtScaleAdd`, with `ext_provider`,
`ext_attr.*` and the fused op names), supports static and dynamic shapes, and stores
`provider_id` + `content_hash` in exported blobs so cached models are rebuilt
when the kernels change.

## Tests

```bash
bin/intel64/Release/ov_runtime_extension_tests       # functional: OpenVINO API only (IR, ov::create_op, GPU)
bin/intel64/Release/ov_runtime_extension_unit_tests  # white-box: provider logic and passes
```

GPU tests are skipped when no GPU device is available.
