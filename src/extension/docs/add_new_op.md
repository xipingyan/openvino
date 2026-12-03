# Adding a new operation

1. **Register** the op in [../ops.yaml](../ops.yaml): `type`, `ve`, `base`,
   `min_ov`, `devices`, file paths, tests.
2. **Spec**: `docs/ops/<op>.md` (inputs, outputs, attributes, shape rules,
   devices).
3. **Op class**: `include/openvino/op/extension/ve<N>/<op>.hpp` and
   `src/ops/ve<N>/<op>.cpp`; `OPENVINO_OP("<Type>", "ve<N>")`, derive from
   `ov::op::Op`, implement `visit_attributes` for **all** attributes.
   For IR produced by older tools with version `extension`, add a read-only
   alias with `make_legacy_alias` (`src/ops/legacy_alias.hpp`).
4. **Entry**: add `std::make_shared<ov::OpExtension<...>>()` to
   `src/extension_entry.cpp`.
5. **Tests**: public op tests (IR round trip through `ov::Core::read_model` and
   creation through `ov::create_op`) in `tests/test_public_op.cpp`. Functional
   tests use the OpenVINO API only; tests that need the op class belong to
   `ov_runtime_extension_unit_tests`.
6. **GPU provider** (`src/gpu/ve1/providers/<op>_provider.{hpp,cpp}`):
   - `provider_id()` = `"<Type>@ve<N>"`;
   - `content_hash()` = `kernels::sources_hash` + generated
     `kernels::<kernel>_hash` (provider logic + kernel source; add every
     further kernel hash);
   - `capture_attrs()` returns `collect_attributes(node)`
     (`src/gpu/binder/attribute_collector.hpp`, through `visit_attributes`;
     float attributes become `double`);
   - keep geometry / dispatch math in pure functions testable without GPU;
   - register it in `bind_ve<N>_kernels` of `src/gpu/ve<N>/registrations.hpp` (the binder in `src/gpu/binder/` is
     framework code and does not change).
7. **Kernels**: `src/gpu/ve1/kernels/ocl/...`, add the file to
   `OV_EXT_KERNELS` in `CMakeLists.txt`. Name the kernel `KERNEL_NAME`. A kernel
   source is self-contained (a quoted `#include` fails the build); only OpenCL C
   is supported.
8. **GPU tests**: provider logic test + GPU vs reference test (static, dynamic,
   cache round trip with `ov::loaded_from_cache == true`).
9. Run `tools/check_op_completeness.py` and `tools/check_purity.py --all`.
