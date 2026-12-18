# Architecture

```mermaid
flowchart LR
    subgraph EXT[libopenvino_runtime_extension.so]
        Q[ov_query_runtime_extension] --> E[ov_create_runtime_extensions]
        E --> OPS[OpExtension ve&lt;N&gt; ops]
        E --> KPE[KernelProviderExtension GPU]
        KPE --> B[IGpuExtensionBinder_v1]
        B --> P[IGpuKernelProvider]
        B --> PS[plugin passes]
    end
    subgraph OV[OpenVINO]
        C[ov::Core] -- phase 1 query + pin + phase 2 create --> Q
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
2. `ov_query_runtime_extension` returns an info struct, `ov_create_runtime_extensions`
   returns the extension objects (`openvino/core/extension_abi.h`, core dev API). The loader
   validates the frozen prefix of the info, the C ABI version, the toolchain flags, the
   OpenVINO version, the info/payload size and the extension name/version, then pins the
   library (`RTLD_NODELETE`) so objects created by it stay valid for the process lifetime.
   A process-wide registry keyed by the canonical module base runs the second phase once
   per module, so several `ov::Core` objects share the same extension objects and the same
   library loaded twice through different paths is refused.
3. Op extensions are registered in the Core (IR reader, `read_model`). C++ consumers build graphs with the op
   classes of the developer API (`openvino/extension/dev/ops/`, linked against the shared library), Python with
   `NodeFactory`; OpenVINO has no operation factory of its own. Device
   extensions (`ov::KernelProviderExtension`) are exposed to plugins through
   `ICore::get_extensions_for_device()`; `ICore::get_extensions_epoch()` lets
   plugins cache what they built from them.

## GPU plugin

- `Plugin::get_config_for_device()` attaches a frozen `GpuExtensionRegistry`
  (providers by op type / id, passes, content hash) to every
  `ExecutionConfig` used for compile / import / query.
- Every load of the library goes through `ov::Core::add_extension(path)`, which deduplicates by library handle, so the
  registry binds an extension once per `ov::Core`. A binder that registers a provider id or pass name that is already
  bound (two different extensions, or two different copies of the library) is an error that is reported by the
  compilations that need the extension.
- Transformations: PRE passes run before the GPU pipeline, POST passes just
  before `ResolveNameCollisions`. They run only for a compilation that sets
  `ov::internal::enable_runtime_extension_passes` (`ENABLE_RUNTIME_EXTENSION_PASSES`, default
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
  `ENABLE_RUNTIME_EXTENSION_PASSES` is a caching property, so a model compiled with
  and without the passes is cached separately. The read-only caching property
  `GPU_EXTENSION_FINGERPRINT` (`GpuExtensionRegistry::fingerprint()`: the provider ids with their content hashes and
  the pass names) changes the cache key of every GPU model whenever the bound extension logic changes, so a cached model
  that the passes did not rewrite is recompiled as well. The provider hash covers every source of the extension, pass
  sources included. The property is empty when no extension is bound, so the cache key of a run without extensions is
  the one of a build without the extension framework. The cache of a Core that loaded an extension is invalidated once
  per extension change, for all models of that Core, also for those compiled without the passes (the cache key is
  computed without the compile properties of the user).

## Lifetime

The extension library is pinned after a successful handshake and is never
unloaded: nodes, models and compiled models may outlive the `ov::Core` that
loaded it. A new extension version requires a new process.
