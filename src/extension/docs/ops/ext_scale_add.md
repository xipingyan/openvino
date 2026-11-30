# ExtScaleAdd (ve1)

Demonstration operation (milestone M1) used to validate the runtime extension
infrastructure end to end.

| Item | Value |
|---|---|
| Type / IR version | `ExtScaleAdd` / `ve1` |
| C++ | `ov::op::extension::ve1::ExtScaleAdd` |
| Semantics | `y = x * alpha + beta`, element-wise |
| Inputs | `x`: f16 or f32, any static or dynamic shape (static rank) |
| Outputs | `y`: same type and shape as `x` |
| Attributes | `alpha` (float, default 1), `beta` (float, default 0) |
| Devices | GPU (`ExtScaleAdd@ve1` provider, 1 OpenCL stage). No CPU evaluate. |

## GPU plugin pass

`ov_ext.FuseScaleAdd` (PRE_GPU_TRANSFORMATIONS) replaces
`Add(Multiply(x, scalar_const), scalar_const)` with `ExtScaleAdd` when the `Add`
has rt_info `ov_ext_enable_scale_add_fusion = true`, `x` is f16/f32 and the
constants do not broadcast `x`. The pass only runs inside the GPU plugin.

## Kernel

`src/gpu/kernels/ocl/ext_scale_add.cl`; `T`, `ALPHA`, `BETA` are JIT constants;
scalar argument `n` is the element count; `lws = 64`.
