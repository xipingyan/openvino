# Architecture

```mermaid
flowchart LR
    subgraph EXT[libopenvino_runtime_extension.so]
        E[ov_create_runtime_extensions] --> OPS[OpExtension ve&lt;N&gt; ops]
        E --> KPE[KernelProviderExtension GPU]
        KPE --> B[IGpuExtensionBinder_v1]
        B --> P[IGpuKernelProvider]
        B --> PS[plugin passes / pass configs]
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
   `OV_DISABLE_AUTO_RUNTIME_EXTENSIONS=1`). Directories that are world-writable
   or owned by another user are skipped.
2. `ov_create_runtime_extensions` returns a manifest
   (`openvino/core/extension_abi.h`). The loader validates struct size, C ABI
   version, toolchain flags, OpenVINO version window and payload, then pins the
   library (`RTLD_NODELETE`) so objects created by it stay valid for the process
   lifetime.
3. Op extensions are registered in the Core (IR reader, `read_model`). Device
   extensions (`ov::KernelProviderExtension`) are exposed to plugins through
   `ICore::get_extensions_for_device()`; `ICore::get_extensions_epoch()` lets
   plugins cache what they built from them.

## GPU plugin

- `Plugin::get_config_for_device()` attaches a frozen `GpuExtensionRegistry`
  (providers by op type / id, passes, pass configs, content hash) to every
  `ExecutionConfig` used for compile / import / query.
- Transformations: pass configs are applied to the `Plugin:GPU` and
  `GPU:PostLPT` managers; PRE passes run before the GPU pipeline, POST passes
  just before `ResolveNameCollisions`.
- Ops without a built-in factory whose type has a provider become
  `cldnn::external_op` (provider id, typed attribute blob, mutated / host-read
  inputs). New shape inference is forced for such models.
- `ocl_v2::ExternalImpl` builds one stage per `StageSpec` (OpenCL C or CM,
  compiled as separate programs), calls `dispatch()` when shapes (or host-read
  values) change, allocates `internal_buffers()` and follows
  `execution_order()`.
- Export stores `provider_id`, `content_hash` and the stage count; import fails
  (and Core recompiles) if the provider is missing or its hash changed.

## Lifetime

The extension library is pinned after a successful handshake; compiled models
may outlive the `ov::Core` that loaded it.
