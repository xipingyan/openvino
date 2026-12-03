---
name: ov-runtime-extension-release
description: Maintain the OpenVINO runtime extension (src/extension) across OpenVINO releases. Use when a new OpenVINO release is cut, when an extension fix or new op must be made available for an already released OpenVINO (backport), when a user reports that the runtime extension fails to load (OV version / ABI / toolchain mismatch, dlopen SONAME errors), or when someone proposes enabling OV_RUNTIME_EXTENSION_COMPAT_PREV_*. Do NOT use for writing new ops or kernels on master (see src/extension/AGENTS.md and docs/add_new_op.md).
---

# Runtime extension release maintenance

## Concepts

- One extension **binary** ↔ one OpenVINO release. One **source snapshot** ↔ one
  OpenVINO release. Op semantics are versioned separately (`ve<N>`).
- On Linux `libopenvino.so` SONAME contains major.minor.patch: a binary built
  for another release does not even `dlopen` (`libopenvino.so.XXXX: cannot open
  shared object file`).
- Rules table: [docs/release_maintenance.md](../../../docs/release_maintenance.md).

## Can this change be backported?

| Change | Backport? |
|---|---|
| Only `src/extension/**`, uses SPI available in the target release | Yes |
| Needs OpenVINO changes (SPI, plugin, core) introduced after the release | No — set `min_ov` of the op in `ops.yaml` to the next release and say so in the PR |
| Needs `#if OPENVINO_VERSION...` on master | Never (R9). Adapt on the release branch only |

## Checklist: OpenVINO N+1 is released

1. Create `extension/releases/<N+1>` from the N+1 release tag (fork).
2. Build `src/extension` standalone against the official N+1 developer package;
   run `ov_runtime_extension_tests` (incl. GPU); record it in
   `docs/upstream_ledger.md` ("Released extensions").
3. Branch N becomes N-1: fixes only.
4. Branch N-1 becomes N-2: EOL, archive binaries, no more PRs.
5. If `extension_abi.h` (C ABI) or the GPU binder interface changed during the
   N+1 cycle, confirm older branches are unaffected (they pair only with their
   own OpenVINO).
6. Verify `OV_RUNTIME_EXTENSION_COMPAT_PREV_*` are still 0.
7. Update `min_ov` in `ops.yaml`.

## Backport PR procedure

1. `git checkout extension/releases/<N>`; `git cherry-pick -x <master commit>`.
2. Adaptations go into a separate commit prefixed `[ext-backport-adapt]`.
3. Only `src/extension/**` may change (`git diff --stat` must show nothing else).
4. Standalone build against the **official** N SDK:
   ```bash
   cmake -S src/extension -B build_ext -DOpenVINODeveloperPackage_DIR=<ovN>/developer_package/cmake
   cmake --build build_ext -j && build_ext/.../ov_runtime_extension_tests
   ```
5. PR title `[RuntimeExtension][backport <N>] ...`, label
   `runtime-extension-backport`; description: source commit(s), adaptations,
   test results.

## Diagnosing load failures

| Symptom | Meaning | Action |
|---|---|---|
| `dlopen` error mentioning `libopenvino.so.<ver>` | Built for another OpenVINO release (SONAME) | Use the extension built for this release |
| OV version mismatch | `ov_version_major/minor` differ from the host | Same as above |
| ABI mismatch | `abi_major` differs, or manifest too small | Rebuild against the host `extension_abi.h` |
| Toolchain mismatch | `toolchain_abi_flags` differ (C++11 ABI, debug CRT, stdlib, 64-bit) | Rebuild with the host toolchain settings |
| `Cannot find entry point` | Not an OpenVINO extension library | Check the path |
| Extension not loaded, `[ WARNING ] OpenVINO runtime extension: ... skipped` on stderr | Library in the default directory failed (version / ABI / toolchain mismatch, path writable by other users) and was skipped | Install the extension built for this release, fix permissions, or set `OV_RUNTIME_EXTENSIONS_DIR` to get a hard error |
| Extension silently not loaded | `OV_DISABLE_AUTO_RUNTIME_EXTENSIONS=1` | Unset it or use `core.add_extension(path)` |
| Cached GPU model recompiled once | Model with extension ops: provider hash differs (extension or its passes rebuilt) | Expected |
| Extension pass does not fire | The compilation did not set `ov::internal::enable_runtime_extension` (`ENABLE_RUNTIME_EXTENSION`) to `true` | Set it in the `compile_model` config |

## Never

- Add OpenVINO version macros on master.
- Enable the compatibility window without CI evidence of C++ ABI compatibility
  and a platform without SONAME pinning.
- Change anything outside `src/extension/**` on an extension release branch.
