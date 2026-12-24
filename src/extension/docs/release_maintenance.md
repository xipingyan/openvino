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
| OV patch | Same on Linux (SONAME `libopenvino.so.<soversion>`; the extension library has the same suffix, `ov_add_library_version` is called unconditionally and `ENABLE_LIBRARY_VERSIONING` decides) | loader, `check_exports.py` |
| Cross-release compatibility window | None: no compatibility mode. A library built for another release is refused (SONAME, OpenVINO version, C ABI, toolchain) instead of being half-supported | handshake + `check_exports.py` |
| C ABI | Incompatible manifest change → MAJOR; tail-only append → MINOR | handshake |
| GPU SPI | `OV_GPU_EXTENSION_SPI_VERSION`, incremented with every change. Within one release the types are versioned by `GpuExtension::bind()`, which receives one `IGpuExtensionRegistry` holding both registries (`IGpuKernelRegistry`, `IGpuPassRegistry`): an incompatible change of the types requires a new SPI version, and an extension built for another version is refused | handshake, `GpuExtension::bind()` |
| Toolchain | C++ ABI flags fingerprint must match | handshake |
| Op semantics | `ve<N>`, independent from all of the above | `ops.yaml` |

## N-1 support: one source, built per release

The same `master` source is built twice, each time against the SDK of the release it is meant for (never one binary for two
releases: the rules above stay strict). The production sources are written against **exactly one SPI**: SPI 1 is the
first released layout and already carries `ArgKind::INOUT` and `GpuExtension::bind()`, so `src/gpu/binder/` contains no
`#if OV_GPU_EXTENSION_SPI_VERSION` at all (R9, enforced by `check_purity.py --no-version-ifs`, which is a separate
ctest gate).

- `tests/mocks/sdk_prev/` is the **real** N-1 snapshot: the `gpu_extension_api.hpp` of the previous release, verbatim,
  pure header. Before the Baseline B release branch is cut it holds its README only.
  `ov_runtime_extension_prev_spi_tests` builds the sample extension against it.
- `tests/mocks/sdk_synthetic_v0/` is the **synthetic** SPI 0 contract. It keeps the two-release mechanism executed: the
  same `tests/mocks/sample/sample_extension.cpp` is compiled against it, and the test asserts no pass slot under SPI 0
  and that a provider needing `ArgKind::INOUT` fails fast in `validate()` instead of degrading to `ArgKind::INPUT`.
  The synthetic branch of that file is the only place of the repository with `#if OV_GPU_EXTENSION_SPI_VERSION`.
- `tools/check_spi_snapshot.py` enforces, per snapshot: pure header only, `snap <= master`, every
  `OV_GPU_EXTENSION_SPI_VERSION <op> k` literal of the sources compiled with the snapshot satisfies `snap < k <= master`,
  and **zero** version conditionals when `snap == master` (dead-branch detector).
- When a release is cut, copy its `gpu_extension_api.hpp` into `sdk_prev/include/`, delete the branches written for an
  older N-1 in the sample extension and add the ones for the new snapshot, then retire `sdk_synthetic_v0` (see its
  README) once the real snapshot spans two SPIs. Replace the mock by a CI job that builds against the real N-1 package
  (the mock stays as the fast gate).
- The snapshots simulate the SPI layer only; libopenvino itself (C++ ABI, SONAME, plugin behaviour) is the one of master.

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
version conditionals (on a release branch the SPI is the release's own; the only `OV_GPU_EXTENSION_SPI_VERSION` branch of
the tree is the synthetic one of the test mock and it never reaches the library). See the skill
[ov-runtime-extension-release](../.agents/skills/ov-runtime-extension-release/SKILL.md).
