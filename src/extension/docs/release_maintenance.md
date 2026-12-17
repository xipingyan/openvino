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

## N-1 support: same source, adapter layer

The same `master` source is built twice, each time against the SDK of the release it is meant for (never one binary for two
releases: the rules above stay strict). The difference between the SPI of master and the SPI of the previous release (N-1) is
absorbed by the adapter layer `src/gpu/binder/` with `#if OV_GPU_EXTENSION_SPI_VERSION >= <n>` (R9). Each branch carries a
comment naming the N-1 release and is deleted when N-1 leaves the {master, N-1} window.

- `tests/mocks/sdk_prev/` freezes the SPI headers of N-1 (see its README for the source, the release it stands for and the
  limits). `openvino_runtime_extension_prev_objs` compiles all extension sources against it and
  `ov_runtime_extension_prev_spi_tests` runs the white-box and binding tests with a mock GPU host.
- `tools/check_spi_snapshot.py` fails when the SPI of master differs from the snapshot while `OV_GPU_EXTENSION_SPI_VERSION`
  is unchanged: **increment the macro with every SPI change** (binder, providers, registries, data description).
- When OpenVINO publishes a release, replace the snapshot by that release's SPI, delete the adapter branches written for the
  old N-1, and replace the mock by a CI job that builds against the real N-1 package (the mock stays as the fast gate).
- The mock simulates the SPI layer only; libopenvino itself (C++ ABI, SONAME, plugin behaviour) is the one of master.

The release branches below are the fallback for changes the adapter layer cannot absorb (for example a new operation that
needs a new OpenVINO-side change).

## Branches

| Branch | Content | Build | Support |
|---|---|---|---|
| `master` | `src/extension/` for master OV | in-tree, `ENABLE_OV_RUNTIME_EXTENSION=ON` | features, new ops |
| `extension/releases/<N>` (fork) | snapshot at the release tag + backports | standalone against official N SDK | fixes, approved new ops |
| `extension/releases/<N-1>` | same | standalone against official N-1 SDK | fixes only |
| older | frozen | — | EOL |

Backports only touch `src/extension/**`, use `git cherry-pick -x`, keep
adaptations in a separate `[ext-backport-adapt]` commit and never add OpenVINO
version conditionals (on a release branch the SPI is the release's own). See the skill
[ov-runtime-extension-release](../.agents/skills/ov-runtime-extension-release/SKILL.md).
