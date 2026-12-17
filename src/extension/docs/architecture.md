# Architecture

```mermaid
flowchart LR
    subgraph EXT[libopenvino_runtime_extension.so]
        E[ov_create_runtime_extensions] --> OPS[OpExtension ve&lt;N&gt; ops]
        E --> KPE[KernelProviderExtension GPU]
        KPE --> B[IGpuExtensionBinder_v1]
        B --> P[IGpuKernelProvider]
        B --> PS[plugin passes]
    end
    subgraph OV[OpenVINO]
        C[ov::Core] -- handshake + pin --> E
        C -- get_extensions_for_device --> GPU[GPU plugin]
        GPU --> R[GpuExtensionRegistry]
        R --> T[TransformationsPipeline PRE/POST]
        R --> PB[ProgramBuilder fallback -> external_op]
        PB --> I[ocl_v2 ExternalImpl stages]
    end
```

## Loading

1. Extensions are loaded only through `core.add_extension(path)` (e.g.
   `benchmark_app -extensions <path>`). Nothing is loaded implicitly: no default
   directory is scanned and no environment variable selects a library. The
   library is registered in that `ov::Core` object only. A failure is reported
   as an `ov::Exception` from `add_extension`.
2. `ov_create_runtime_extensions` returns a manifest
   (`openvino/core/extension_abi.h`, core dev API). The loader validates struct size, C ABI
   version, toolchain flags, OpenVINO version window and payload, then pins the
   library (`RTLD_NODELETE`) so objects created by it stay valid for the process
   lifetime.
3. Op extensions are registered in the Core (IR reader, `read_model`). Other
   components build graphs with them through the dev API
   `ov::create_op(core, type, version, inputs, attributes)`
   (`openvino/runtime/extension/op_factory.hpp`), which looks the operation up in
   the extensions of that core; the op classes are never linked. Device
   extensions (`ov::KernelProviderExtension`) are exposed to plugins through
   `ICore::get_extensions_for_device()`; `ICore::get_extensions_epoch()` lets
   plugins cache what they built from them.

## GPU plugin

- `Plugin::get_config_for_device()` attaches a frozen `GpuExtensionRegistry`
  (providers by op type / id, passes, content hash) to every
  `ExecutionConfig` used for compile / import / query.
- The registry is idempotent: a binder reports `content_id()` (binder interface
  version 2; version 1 binders are still bound, without deduplication) and a
  binder whose id is already bound is skipped. The same library reaching one
  `ov::Core` through `add_extension(path)` and through a loader that injects the
  extension objects is therefore bound once. Different content that registers the same
  provider id or pass name is still an error; two different library files with
  the same content give a warning.
- Transformations: PRE passes run before the GPU pipeline, POST passes just
  before `ResolveNameCollisions`. They run only for a compilation that sets
  `ov::internal::enable_runtime_extension` (`ENABLE_RUNTIME_EXTENSION`, default
  `false`), so loading an extension does not change other compilations, even in
  the same `ov::Core`. Operations of a loaded extension compile without it. The
  passes must only rewrite subgraphs they fully recognize. Extensions cannot
  reconfigure built-in GPU passes.
- Ops without a built-in factory whose type has a provider become
  `cldnn::external_op` (provider id, typed attribute blob, host-read
  inputs). Built-in factories are looked up first, so a provider registered for
  an OpenVINO op type is never called (known limitation): to run an existing
  op with an extension kernel, rewrite it into a `ve<N>` extension op with a
  plugin pass (see `FuseScaleAdd`). Extension ops derive directly from
  `ov::op::Op`: when an op found only through the parent chain of a built-in
  factory also has a provider for its exact type, `ProgramBuilder` throws
  ("derives from built-in operation") instead of silently using the built-in
  implementation, and `check_op_completeness.py` rejects such a base class. The provider's `validate()` is checked when the program is built, so
  `query_model` reports unsupported nodes. New shape inference is forced for
  such models.
- `ocl_v2::ExternalImpl` builds one stage per `StageSpec` (OpenCL C or CM,
  compiled as separate programs), calls `dispatch()` when shapes (or host-read
  values) change, allocates `internal_buffers()` (shape dependent only, host
  values are not available there) and follows `execution_order()`.
- Export stores `provider_id`, `content_hash` and the stage count; import fails
  (and Core recompiles) if the provider is missing or its hash changed.
- Model cache compatibility: models that contain extension operations are
  protected by the provider hash stored in the blob (see above).
  `ENABLE_RUNTIME_EXTENSION` is a caching property, so a model compiled with
  and without the passes is cached separately. The provider hash covers every
  source of the extension, pass sources included, so a cached model that
  contains an extension operation is recompiled when a pass changes. Known
  limit: a model compiled with the passes that did not get an extension
  operation is not recompiled when a pass changes (the cached result stays
  correct, it only misses the new optimization). Compilations that do not ask
  for the passes are never invalidated by an extension.

## Lifetime

The extension library is pinned after a successful handshake and is never
unloaded: nodes, models and compiled models may outlive the `ov::Core` that
loaded it. A new extension version requires a new process.
