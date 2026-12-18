# ExtScaleAdd (ve1)

Demonstration operation used to validate the runtime extension
infrastructure end to end.

| Item | Value |
|---|---|
| Type / IR version | `ExtScaleAdd` / `ve1` |
| C++ | `ov::op::extension::ve1::ExtScaleAdd` |
| Semantics | `y = x * alpha + beta`, element-wise; followed by `max(y, 0)` when `relu` is true |
| Inputs | `x`: f16 or f32, any static or dynamic shape (static rank) |
| Outputs | `y`: same type and shape as `x` |
| Attributes | `alpha` (float, default 1), `beta` (float, default 0), `relu` (bool, default false; IR without it reads as false) |
| Devices | GPU (`ExtScaleAdd@ve1` provider, 1 OpenCL stage). No CPU evaluate. |

## GPU plugin pass

The passes run only for a compilation that sets `ov::internal::enable_runtime_extension_passes`
(`ENABLE_RUNTIME_EXTENSION_PASSES`) to `true`; without it the model is compiled as written.

`ov_ext.FuseScaleAdd` (PRE_GPU_TRANSFORMATIONS) replaces
`Add(Multiply(x, scalar_const), scalar_const)` with `ExtScaleAdd` when `x` is
f16/f32 and the constants do not broadcast `x`. The pass only runs inside the
GPU plugin.

`ov_ext.FuseScaleAddRelu` (POST_GPU_TRANSFORMATIONS) replaces `Relu(ExtScaleAdd)` with
`ExtScaleAdd(relu=true)` when the `ExtScaleAdd` has the `Relu` as its only consumer. Running after the core GPU
transformations it also fuses the `ExtScaleAdd` produced by `FuseScaleAdd`.

## Kernel

`src/gpu/ve1/kernels/ocl/ext_scale_add.cl`; `T`, `ALPHA`, `BETA`, `RELU` are JIT constants;
scalar argument `n` is the element count; `lws = 64`.
