# Release maintenance

One extension binary and one source snapshot correspond to exactly one
OpenVINO release. The contract between the extension and OpenVINO is a
per-release source-level contract, not a cross-release binary freeze: the
extension is rebuilt for every release, so the types of `gpu_extension_api.hpp`
may change between releases. The only persistent surfaces are `extension_abi.h`
(the C ABI handshake) and the `ve<N>` operation versions (IR). The `external_op`
attribute encoding is not persistent: it exists only inside GPU compiled models,
which are bound to the runtime build.

| Dimension | Rule | Enforced by |
|---|---|---|
| OV major.minor | Same as the host | handshake |
| OV patch | Same on Linux (SONAME `libopenvino.so.<major><minor><patch>`) | loader |
| Compatibility window (`OV_RUNTIME_EXTENSION_COMPAT_PREV_*`) | Disabled (0). Enabling requires a platform without SONAME pinning and CI proof of C++ ABI compatibility | macro defaults + tests |
| C ABI | Incompatible manifest change → MAJOR; tail-only append → MINOR | handshake |
| GPU binder | Versioned by interface id: an incompatible change of `gpu_extension_api.hpp` types → new interface id (`IGpuExtensionBinder_v2`); several binders can coexist within one release | `query_interface` |
| Toolchain | C++ ABI flags fingerprint must match | handshake |
| Op semantics | `ve<N>`, independent from all of the above | `ops.yaml` |

## Branches

| Branch | Content | Build | Support |
|---|---|---|---|
| `master` | `src/extension/` for master OV | in-tree, `ENABLE_OV_RUNTIME_EXTENSION=ON` | features, new ops |
| `extension/releases/<N>` (fork) | snapshot at the release tag + backports | standalone against official N SDK | fixes, approved new ops |
| `extension/releases/<N-1>` | same | standalone against official N-1 SDK | fixes only |
| older | frozen | — | EOL |

Backports only touch `src/extension/**`, use `git cherry-pick -x`, keep
adaptations in a separate `[ext-backport-adapt]` commit and never add OpenVINO
version conditionals. See the skill
[ov-runtime-extension-release](../.agents/skills/ov-runtime-extension-release/SKILL.md).
