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

1. `ov::Core` discovers libraries (`OV_RUNTIME_EXTENSIONS_DIR` or
   `<libopenvino dir>/openvino_extensions`; disabled by
   `OV_DISABLE_AUTO_RUNTIME_EXTENSIONS=1`). Paths writable by other users are
   rejected; paths owned by another user (not root) produce a warning.
   - `OV_RUNTIME_EXTENSIONS_DIR` (explicit): any failure throws from the
     `ov::Core` constructor.
   - Default directory: a library that cannot be used (e.g. a stale extension
     built for another OpenVINO release) is skipped with a warning on stderr,
     so that it does not prevent every `ov::Core` from being created.
   - `core.add_extension(path)` always reports failures.
2. `ov_create_runtime_extensions` returns a manifest
   (`openvino/core/extension_abi.h`). The loader validates struct size, C ABI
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
- Transformations: PRE passes run before the GPU pipeline, POST passes just
  before `ResolveNameCollisions`. Passes run on every model compiled by a core
  that loaded the extension, so they must only rewrite subgraphs they fully
  recognize. Extensions cannot reconfigure built-in GPU passes.
- Ops without a built-in factory whose type has a provider become
  `cldnn::external_op` (provider id, typed attribute blob, host-read
  inputs). Built-in factories are looked up first, so a provider registered for
  an OpenVINO op type is never called (known limitation): to run an existing
  op with an extension kernel, rewrite it into a `ve<N>` extension op with a
  plugin pass (see `FuseScaleAdd`). The provider's `validate()` is checked when the program is built, so
  `query_model` reports unsupported nodes. New shape inference is forced for
  such models.
- `ocl_v2::ExternalImpl` builds one stage per `StageSpec` (OpenCL C or CM,
  compiled as separate programs), calls `dispatch()` when shapes (or host-read
  values) change, allocates `internal_buffers()` (shape dependent only, host
  values are not available there) and follows `execution_order()`.
- Export stores `provider_id`, `content_hash` and the stage count; import fails
  (and Core recompiles) if the provider is missing or its hash changed.
- Model cache compatibility: models that contain extension operations are
  protected by the provider hash stored in the blob (see above). In addition,
  the hash of the registered plugin passes (names, stages and the hash of the
  binders that registered them) is part of the GPU
  `compiled_model_runtime_properties` (`GPU_RUNTIME_EXTENSIONS`, `none` without
  passes), because passes may rewrite any model. Adding, removing or changing
  an extension that registers passes recompiles cached models, even if they
  contain no extension operation; an extension without passes (operations and
  kernels only) never invalidates other models.

## Lifetime

The extension library is pinned after a successful handshake and is never
unloaded: nodes, models and compiled models may outlive the `ov::Core` that
loaded it. A new extension version requires a new process.
