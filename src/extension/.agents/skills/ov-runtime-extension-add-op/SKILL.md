---
name: ov-runtime-extension-add-op
description: Add a new public operation (ve<N>) with a GPU OpenCL (ocl) kernel to the OpenVINO runtime extension (src/extension) end to end - ops.yaml, spec, op class, entry registration, CMake, GPU provider, kernel, binder, tests and checks. Use when asked to add, implement, or scaffold a new extension op / kernel / provider, or to understand which files an extension op touches. Do NOT use for OpenVINO release or backport work (see ov-runtime-extension-release), for changing semantics of an existing op (needs a new ve<N>), or for ops inside the OpenVINO core/plugin (outside src/extension).
---

# Add a public op with a GPU OCL kernel to the runtime extension

Scope: everything happens under `src/extension/`. **OpenVINO needs no change**
for a new op: `ov::create_op`, `OpExtension`, the GPU `external_op` path and the
IR reader are generic (red lines R1, R7 in [AGENTS.md](../../../AGENTS.md)).
Reference implementation: **`ExtScaleAdd` (`ve1`)** - copy its files and adapt.
Short checklist: [docs/add_new_op.md](../../../docs/add_new_op.md).

Paths below are relative to `src/extension/`. `<Op>` = CamelCase type
(`ExtScaleAdd`), `<op>` = snake_case (`ext_scale_add`), `<N>` = IR version.

## Steps overview

| # | Step | Required |
|---|---|---|
| 0 | Define the contract (inputs, outputs, attributes, dtypes, devices) | yes |
| 1 | Register in `ops.yaml` | yes |
| 2 | Write the spec `docs/ops/<op>.md` | yes |
| 3 | Op class (header + source) | yes |
| 4 | Add files to `CMakeLists.txt` (sources, headers) | yes |
| 5 | Register `OpExtension<Op>` in `extension_entry.cpp` | yes |
| 6 | GPU provider (`providers/<op>_provider.{hpp,cpp}`) | if GPU |
| 7 | OCL kernel (`kernels/ocl/<op>.cl`) + `OV_EXT_KERNELS` | if GPU |
| 8 | Bind provider in `GpuExtensionBinder::bind_kernels` | if GPU |
| 9 | Plugin-side pass (`passes/`, `bind_passes`) | optional |
| 10 | Tests (public op, provider logic, GPU) + test CMake | yes |
| 11 | Build and run checks | yes |

Order matters only loosely; the build breaks between steps 4 and 6-8 if
CMake lists a file that does not exist yet, so create the files first.

## Step 0 - Define the contract

Decide before coding: input order and dtypes, output shapes/dtypes, attribute
names and types (`bool`, `int64_t`, `double`/`float`, `std::string` - only these
are readable by `collect_attributes`, see step 6), supported devices, and the
IR version `ve<N>`. This is the interface seen by IR, `ov::create_op` and the
GPU provider. Changing it later requires a new `ve<N>`.

## Step 1 - `ops.yaml`

Add an entry (flat format, see the `ExtScaleAdd` entry):

```yaml
  - type: <Op>
    ve: <N>
    base: ov::op::Op
    min_ov: <release>
    legacy_aliases: []
    devices: [GPU]
    status: experimental
    header: include/openvino/op/extension/ve<N>/<op>.hpp
    source: src/ops/ve<N>/<op>.cpp
    gpu_provider: src/gpu/providers/<op>_provider.cpp
    spec: docs/ops/<op>.md
    tests: [tests/test_public_op.cpp, tests/test_provider_logic.cpp, tests/test_<op>_gpu.cpp]
```

Meaning: source of truth for R6. `tools/check_op_completeness.py` verifies that
every listed file exists, the header declares `OPENVINO_OP("<Op>", "ve<N>")` in
`namespace ov::op::extension::ve<N>`, the op is in `extension_entry.cpp`, and
the type name is referenced by its tests.

## Step 2 - Spec `docs/ops/<op>.md`

Inputs, outputs, attributes (type, default), shape/dtype rules, devices, the
kernel path and its JIT constants. Meaning: the human-readable contract that
callers (who cannot include the op class, V2 in the design) rely on. Model on
`docs/ops/ext_scale_add.md`.

## Step 3 - Op class

Files:
- `include/openvino/op/extension/ve<N>/<op>.hpp` (internal header: not
  installed, not linkable from outside)
- `src/ops/ve<N>/<op>.cpp`

Requirements (see `ext_scale_add.{hpp,cpp}`):
- `class <Op> : public ov::op::Op`, `OPENVINO_OP("<Op>", "ve<N>");`
- default constructor (required by the IR reader / `create_op`) plus a
  constructor that calls `constructor_validate_and_infer_types()`
- `validate_and_infer_types()`: validate input count/dtypes with
  `NODE_VALIDATION_CHECK` (allow `is_dynamic()` element types), call
  `set_output_type`. This is the shape inference and the only place where
  required attributes are validated (`ov::create_op` does not know which are
  required).
- `visit_attributes()`: `visitor.on_attribute("name", m_member)` for **all**
  attributes. It drives IR (de)serialization, `ov::create_op` attribute setting
  and the GPU `capture_attrs`. A missing attribute is silently lost everywhere.
- `clone_with_new_inputs()`: `check_new_args_count` then copy attributes.
- `has_evaluate()` returns `false` for GPU-only ops (CPU then reports the op
  as unsupported).
- Optional: read-only legacy IR alias via `make_legacy_alias`
  (`src/ops/legacy_alias.hpp`).

## Step 4 - `CMakeLists.txt`

Add the `.cpp` files to `OV_EXT_SOURCES` and the `.hpp` files to
`OV_EXT_HEADERS` (op source, op header, provider cpp/hpp, pass cpp/hpp).
Meaning: both lists feed `kernels::sources_hash` - the binder hash that
invalidates cached GPU compiled models when providers/passes change (the
kernel hash covers only `.cl` content). Forgetting a file means stale caches.
No GLOB: lists are explicit.

## Step 5 - `src/extension_entry.cpp`

Include the op header and add
`std::make_shared<ov::OpExtension<ov::op::extension::ve<N>::<Op>>>(),`
to `OPENVINO_CREATE_RUNTIME_EXTENSIONS(...)`, before the
`GpuRuntimeKernelExtension` entry. Meaning: makes the op known to the IR
frontend and to `ov::create_op(core, "<Op>", "ve<N>", ...)`; without it the op
is not public. `check_op_completeness.py` greps for it.

## Step 6 - GPU provider

Files `src/gpu/providers/<op>_provider.{hpp,cpp}`; class `<Op>Provider final :
ov::intel_gpu::ext::IGpuKernelProvider` (API:
`openvino/runtime/extension/gpu_extension_api.hpp`, the only GPU header you may
use, R3). Copy `ext_scale_add_provider.*`. Methods and their meaning:

| Method | What to do |
|---|---|
| `provider_id()` | `"<Op>@ve<N>"`; stored in exported compiled models, must be stable |
| `content_hash()` | return the **generated** `kernels::<op>_cl_hash` (combine with `+` for several kernels). Never hand written (name rule: file `<op>.cl` -> `<op>_cl`) |
| `capture_attrs(const ov::Node&)` | `return collect_attributes(node);` (`attribute_collector.hpp`, uses `visit_attributes`, no `dynamic_cast`, R4). float attributes arrive as `double` |
| `validate(NodeView)` | dtype/rank/device checks (`view.device.supports_fp16`); `false` = op unsupported on this device |
| `infer_outputs(NodeView)` | output `TensorDesc`s from inputs only, no values |
| `make_stages(NodeView)` | one `StageSpec` per kernel: name, `KernelLanguage::OCL`, `source = kernels::<op>_cl`, JIT `defines`, `build_options`, `args` |
| `dispatch(stage, RuntimeView, DispatchSpec&)` | `gws`, `lws`, `scalars` (all shapes static here) |
| optional `internal_buffers`, `execution_order`, `host_read_inputs`, `dispatch_depends_on_values` | scratch buffers (shape/attr dependent only), multi-stage order, small host-read inputs |

Rules (R4, R10): providers only see `NodeView`/`RuntimeView` (serializable, so
the impl can be rebuilt on cache import); no global mutable state; keep
geometry/dispatch math in pure functions so it is testable without a GPU.

`ArgBinding` order in `StageSpec::args` **must equal the kernel parameter
order**. `{ArgKind::INPUT, i}`, `{ArgKind::OUTPUT, i}`,
`{ArgKind::INTERNAL, i}` (index into `internal_buffers`), `{ArgKind::SCALAR, i}`
(index into `DispatchSpec::scalars`).

## Step 7 - OCL kernel (v2 example: `ext_scale_add.cl`)

Location: `src/gpu/kernels/ocl/<op>.cl`; add its absolute path to
`OV_EXT_KERNELS` in `CMakeLists.txt`.
`cmake/embed_kernels.py` turns it into the C++ string
`kernels::<op>_cl` and constant `kernels::<op>_cl_hash`
(from `embedded_kernels.hpp`, generated in the build dir; include it in the
provider as `"embedded_kernels.hpp"`).

Template, modeled on `ext_scale_add.cl`:

```c
// y = x * ALPHA + BETA. T, ALPHA, BETA are JIT constants set by <Op>Provider.
__kernel void KERNEL_NAME(const __global T* restrict x, __global T* restrict y, uint n) {
    const uint i = get_global_id(0);
    if (i < n) {
        y[i] = (T)((float)x[i] * (float)(ALPHA) + (float)(BETA));
    }
}
```

Corresponding provider parts (from `ext_scale_add_provider.cpp`):

```cpp
StageSpec stage;
stage.name = "main";
stage.language = KernelLanguage::OCL;
stage.source = kernels::<op>_cl;
stage.defines = {{"T", f16 ? "half" : "float"}, {"ALPHA", format_float(...)}};
if (f16) stage.source = "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n" + stage.source;
stage.build_options = "-cl-mad-enable";
stage.args = {{ArgKind::INPUT, 0}, {ArgKind::OUTPUT, 0}, {ArgKind::SCALAR, 0}};  // x, y, n
// dispatch:
out.gws = {round_up(n, 64), 1, 1};  out.lws = {64, 1, 1};
out.scalars = {Scalar::make_u32(n)};
```

Kernel rules:
- The kernel function must be named `KERNEL_NAME` (the plugin defines it as a
  unique entry point; the embed script fails the build otherwise, R8).
- Self-contained: no unresolved `#include "..."`. Private headers go to
  `src/gpu/kernels/cm/include/rtext_*.hpp`, add the dir to
  `OV_EXT_KERNEL_INCLUDE_DIRS` and the file to `OV_EXT_KERNEL_HEADERS`; they
  are inlined at build time. Unresolved quoted include = build error.
- Tensors are dense, planar (bfyx-like); no padding, no layout reorders to
  handle.
- Constants (dtype, attributes, tile sizes) are JIT `defines`; format floats
  with the classic locale and enough precision (`format_float`). A different
  define set = a different kernel compile.
- `gws` must be a multiple of `lws`; guard with `if (i < n)`.
- Never write to inputs (no in-place mutation in GPU SPI v1).
- Different dtype needs `half` pragma (`cl_khr_fp16`) and `validate()` must check
  `device.supports_fp16`.
- CM kernels (`kernels/cm/*.cpp`, `KernelLanguage::CM`) follow the same flow;
  check `device.cm_jit_supported`/`use_cm` in `validate()`.

## Step 8 - Bind the provider

`src/gpu/gpu_runtime_kernel_extension.cpp`: include the op and provider
headers and add to `GpuExtensionBinder::bind_kernels`:

```cpp
ok &= registry.register_provider(ve<N>::<Op>::get_type_info_static(),
                                 std::make_shared<<Op>Provider>());
```

Meaning: this maps the op type to the provider; the GPU plugin lowers every
`<Op>` node to a generic `external_op` primitive driven by the provider. The
plugin needs no change.

## Step 9 - Optional plugin-side pass

Only if the op is produced by a fusion/decomposition: `src/gpu/passes/<pass>.{hpp,cpp}`
(example `fuse_scale_add`), registered in `GpuExtensionBinder::bind_passes` at
`PRE_GPU_TRANSFORMATIONS` / `POST_GPU_TRANSFORMATIONS`. The pass runs on every
model compiled with the extension: match only what you fully recognize
(gate with an rt_info flag if in doubt). Add to `OV_EXT_SOURCES`/`HEADERS` and
to the unit test target.

## Step 10 - Tests

| File | Purpose | Notes |
|---|---|---|
| `tests/test_utils.hpp` | add a `make_<op>_model(core, ...)` helper using `ov::create_op(core, "<Op>", "ve<N>", {x}, {{"attr", v}})` | tests of `ov_runtime_extension_tests` use OpenVINO API only (no extension sources) |
| `tests/test_public_op.cpp` | IR round trip (`type="<Op>" version="ve<N>"`), `read_model` fails without the extension and works with explicit/auto-discovered one, `create_op` vs `read_model` equivalence, bad attribute rejected, CPU reports unsupported | model on the `ExtScaleAdd` cases |
| `tests/test_provider_logic.cpp` | provider unit tests without a GPU: `CaptureAttrs`, `Validate`, `StagesAndDispatch` (defines, args, gws/lws, scalars), `infer_outputs`; pass tests if any | built into `ov_runtime_extension_unit_tests` |
| `tests/test_<op>_gpu.cpp` | GPU vs reference: static, dynamic shape, default precision, f16, `query_model`, cache round trip (`ov::loaded_from_cache == true`), pass isolation | skip with `GTEST_SKIP` when no GPU; use `EnvGuard("OV_DISABLE_AUTO_RUNTIME_EXTENSIONS")` + `add_extension(extension_library())` as in `test_ext_scale_add_gpu.cpp` |
| `tests/CMakeLists.txt` | add `test_<op>_gpu.cpp` to `ov_runtime_extension_tests`; add op `.cpp`, provider `.cpp` (and pass `.cpp`) to `ov_runtime_extension_unit_tests` | unit tests compile the sources directly |

## Step 11 - Build and validate

```bash
cmake --build build --target openvino_runtime_extension ov_runtime_extension_tests \
      ov_runtime_extension_unit_tests openvino_intel_gpu_plugin -j
bin/intel64/Release/ov_runtime_extension_tests
bin/intel64/Release/ov_runtime_extension_unit_tests
python3 src/extension/tools/check_purity.py --all
python3 src/extension/tools/check_op_completeness.py
```

Also check `git diff --stat`: only `src/extension/**` should change (R1). If a
change outside is truly needed, make it a separate commit and record it in
[docs/upstream_ledger.md](../../../docs/upstream_ledger.md).

## File map (ExtScaleAdd as reference)

| Layer | File |
|---|---|
| Registry | `ops.yaml` |
| Spec | `docs/ops/ext_scale_add.md` |
| Op class | `include/openvino/op/extension/ve1/ext_scale_add.hpp`, `src/ops/ve1/ext_scale_add.cpp` |
| Entry | `src/extension_entry.cpp` |
| Provider | `src/gpu/providers/ext_scale_add_provider.{hpp,cpp}` |
| Kernel | `src/gpu/kernels/ocl/ext_scale_add.cl` |
| Binder | `src/gpu/gpu_runtime_kernel_extension.cpp` |
| Pass (optional) | `src/gpu/passes/fuse_scale_add.{hpp,cpp}` |
| Build | `CMakeLists.txt` (`OV_EXT_SOURCES`, `OV_EXT_HEADERS`, `OV_EXT_KERNELS`), `tests/CMakeLists.txt` |
| Tests | `tests/test_public_op.cpp`, `tests/test_provider_logic.cpp`, `tests/test_ext_scale_add_gpu.cpp`, `tests/test_utils.hpp` |

## Common mistakes

- Attribute missing in `visit_attributes()`: lost in IR, `create_op` and GPU.
- `StageSpec::args` order differs from the kernel parameter order.
- Kernel not named `KERNEL_NAME` or source file not in `OV_EXT_KERNELS`.
- Provider/pass file not in `OV_EXT_SOURCES`/`HEADERS`: stale compiled-model cache.
- Hand written `content_hash()`.
- `internal_buffers()` or `infer_outputs()` depending on tensor values.
- `gws` not a multiple of `lws`.
- Tests that include the op class in `ov_runtime_extension_tests` (belongs in the unit target).
- Changing an existing op's semantics instead of adding a new `ve<N>`.
