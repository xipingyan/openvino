#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""R6: every op registered in src/extension/ops.yaml is complete (files, IR version, entry registration, tests).

An empty registry (`ops:` with no entries, or the flow form `ops: []`) is valid: the library then ships the framework
only and has no operation of its own. The check prints `0 op(s), OK`.

`compat_bridge:` entries are the POC compatibility bridge: op types whose classes live in libopenvino (ie_internal_opset)
and which the library only reregisters for the read side. They must be `status: deprecated` and carry a non-empty
`retire_target`, they must be registered with `ov::OpExtension<...>` in src/extension_entry.cpp, and they are exempt from
the `ve<N>` / `OPENVINO_OP` header and the GPU provider checks. The `ops:` entries keep the full check.

An op that declares `legacy_aliases` (the legacy IR versions it reads through create_from_legacy) must also declare
`legacy_retire_in: MAJOR.MINOR[.PATCH]`, the first OpenVINO release in which the aliases are removed. The release the
check compares against is `--ov-version`, defaulting to the version of this tree (src/core/include/openvino/core/
version.hpp, else cmake/developer_package/version.cmake), so a plain `python3 tools/check_op_completeness.py` works in
the source tree, in the installed package (<ov package>/tests/tests, where the version is passed by the build) and in a
standalone checkout of the extension. Once the release reaches `legacy_retire_in` the entry is expired and the check
fails: the aliases have to be removed in that release, not rescheduled silently.
"""

import argparse
import re
import sys
from pathlib import Path

EXT_DIR = Path(__file__).resolve().parents[1]
# The OpenVINO tree of this checkout (empty in the installed package: <ov package>/tests/tests).
OV_ROOT = EXT_DIR.parents[1]
BASE_CLASS = "ov::op::Op"
# Where the version of the tree is read from, in order: the C++ header, then the CMake module.
OV_VERSION_SOURCES = ("src/core/include/openvino/core/version.hpp", "cmake/developer_package/version.cmake")


def class_bases(header: str, name: str) -> list | None:
    """Returns the base classes of `class|struct name` declared in the header, or None if it is not found."""
    match = re.search(rf"\b(?:class|struct)\s+(?:[A-Z][A-Z0-9_]*\s+)?{re.escape(name)}\b\s*(?:final\s*)?:\s*([^{{;]+)\{{", header)
    if not match:
        return None
    return [re.sub(r"^(?:public|protected|private)\s+", "", base.strip()).lstrip(":")
            for base in match.group(1).split(",")]


def parse_value(raw: str) -> str | list[str]:
    raw = raw.strip()
    if raw.startswith("[") and raw.endswith("]"):
        return [item.strip() for item in raw[1:-1].split(",") if item.strip()]
    if len(raw) > 1 and raw[0] == raw[-1] and raw[0] in "\"'":
        return raw[1:-1]
    return raw


# The registry keys, with an empty registry in the block form (`ops:`) or in the flow form (`ops: []`).
OPS_KEY = "ops"
BRIDGE_KEY = "compat_bridge"
EMPTY_SECTIONS = {f"{OPS_KEY}:", f"{OPS_KEY}: []", f"{BRIDGE_KEY}: []"}

# Every key an op entry may carry: the required ones plus the optional ones the checkers read (`gpu_provider` here and
# in the GPU check below, `dev_api` in check_exports.py). `status` and `gpu_passes` are documentation: an unknown key is
# silently ignored by every checker, so it is reported as a typo instead. `legacy_aliases` and `legacy_retire_in` are
# checked against each other and against the OpenVINO version (see check_legacy_retirement).
REQUIRED_KEYS = ("type", "ve", "base", "min_ov", "devices", "header", "source", "spec", "tests")
OPTIONAL_KEYS = ("gpu_provider", "dev_api", "status", "gpu_passes", "legacy_aliases", "legacy_retire_in")

# A compat_bridge entry has no header of its own (the class lives in libopenvino), has no GPU provider (the classes are
# not ours) and may carry the retirement contract: `retire_target` and `legacy_aliases` are the only optional keys it may
# use, so `gpu_provider`, `dev_api` and `gpu_passes` are reported as typos instead of being silently accepted.
BRIDGE_REQUIRED_KEYS = ("type", "ve", "base", "min_ov", "devices", "source", "spec", "tests")
BRIDGE_OPTIONAL_KEYS = ("status", "retire_target", "legacy_aliases", "legacy_retire_in")
BRIDGE_REQUIRED_STATUS = "deprecated"

# `legacy_retire_in`: MAJOR.MINOR or MAJOR.MINOR.PATCH (a bare `2028` has no meaning against OpenVINO releases).
LEGACY_RETIRE_IN_RE = re.compile(r"^\d+\.\d+(?:\.\d+)?$")


def parse_version(raw: str) -> tuple[int, ...] | None:
    """Parses `MAJOR.MINOR[.PATCH[.TWEAK]]`; a shorter tuple compares as the prefix rule needs (2028.0 == 2028.0.0)."""
    raw = raw.strip()
    if not re.fullmatch(r"\d+(?:\.\d+)*", raw):
        return None
    return tuple(int(part) for part in raw.split("."))


def detect_ov_version() -> tuple[int, ...] | None:
    """The OpenVINO version of this checkout, or None when neither the header nor the CMake module is present."""
    header = OV_ROOT / OV_VERSION_SOURCES[0]
    if header.is_file():
        text = header.read_text(encoding="utf-8")
        parts = [re.search(rf"#define\s+OPENVINO_VERSION_{name}\s+(\d+)", text) for name in ("MAJOR", "MINOR", "PATCH")]
        if all(parts):
            return tuple(int(m.group(1)) for m in parts)
    cmake = OV_ROOT / OV_VERSION_SOURCES[1]
    if cmake.is_file():
        text = cmake.read_text(encoding="utf-8")
        parts = [re.search(rf"set\(OpenVINO_VERSION_{name}\s+(\d+)\)", text) for name in ("MAJOR", "MINOR", "PATCH")]
        if all(parts):
            return tuple(int(m.group(1)) for m in parts)
    return None


def check_legacy_retirement(op: dict, ov_version: tuple[int, ...] | None) -> list[str]:
    """`legacy_aliases` and `legacy_retire_in` must be declared together, and the retirement must still be ahead."""
    errors = []
    name = op.get("type", "<unnamed>")
    aliases = op.get("legacy_aliases", [])
    retire_in = op.get("legacy_retire_in")

    if not aliases and retire_in is None:
        return errors
    if not aliases:
        return [f"R6 {name}: has legacy_retire_in '{retire_in}' but no legacy_aliases (remove the retirement date)"]
    # `parse_value` keeps a one-item flow list (`legacy_aliases: [extension]`) as a list and a block item (`- extension`)
    # as one too: a bare string is the flow form without brackets (`legacy_aliases: extension`), which is not a list.
    if isinstance(aliases, str):
        return [f"R6 {name}: legacy_aliases must be a non-empty list, got '{aliases}'"]
    if retire_in is None:
        return [f"R6 {name}: declares legacy_aliases but no legacy_retire_in "
                f"(the first OpenVINO release MAJOR.MINOR[.PATCH] in which the legacy readers are removed)"]
    if isinstance(retire_in, list) or not LEGACY_RETIRE_IN_RE.match(str(retire_in)):
        return [f"R6 {name}: legacy_retire_in must be MAJOR.MINOR or MAJOR.MINOR.PATCH, got '{retire_in}'"]
    if ov_version is None:
        return [f"R6 {name}: declares legacy_aliases with legacy_retire_in '{retire_in}', "
                f"but OpenVINO version is unknown (pass --ov-version MAJOR.MINOR[.PATCH])"]

    target = parse_version(str(retire_in))
    # Compare on the PATCH level at most: (2028, 0) < (2028, 0, 0) would compare the prefixes as "not expired", which is
    # exactly the intent (2028.0 is the 2028.0.0 release).
    width = max(len(target), len(ov_version), 3)
    expired = tuple(ov_version) + (0,) * (width - len(ov_version)) >= tuple(target) + (0,) * (width - len(target))
    if expired:
        errors.append(f"R6 {name}: legacy readers are expired: legacy_retire_in '{retire_in}' is reached by OpenVINO "
                      f"{'.'.join(map(str, ov_version))} (remove the legacy_aliases {aliases} in this release)")
    return errors


def parse_ops(path: Path) -> tuple[list, list]:
    """Parses the restricted flat YAML format used by ops.yaml (no external dependency).

    Returns the `ops:` and the `compat_bridge:` entries as two lists.
    """
    sections = {OPS_KEY: [], BRIDGE_KEY: []}
    current = OPS_KEY
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.split("#", 1)[0].rstrip()
        item = stripped.strip()
        if not item or item in EMPTY_SECTIONS:
            continue
        # A section header is a bare key line (`ops:` / `compat_bridge:`), never a `key: value` line.
        header = item[:-1].strip()
        if not item.startswith("- ") and item.endswith(":") and header in sections:
            current = header
            continue
        if item.startswith("- "):
            sections[current].append({})
            item = item[2:]
        if not sections[current]:
            raise ValueError(f"unexpected line in {path.name}: {line}")
        key, sep, value = item.partition(":")
        if not sep:
            raise ValueError(f"expected 'key: value' in {path.name}: {line}")
        sections[current][-1][key.strip()] = parse_value(value)
    return sections[OPS_KEY], sections[BRIDGE_KEY]


def check_op(op: dict, ov_version: tuple[int, ...] | None = None) -> list[str]:
    errors = []
    name = op.get("type", "<unnamed>")

    def err(msg):
        errors.append(f"R6 {name}: {msg}")

    for key in REQUIRED_KEYS:
        if key not in op:
            err(f"missing key '{key}'")
    for key in op:
        if key not in REQUIRED_KEYS and key not in OPTIONAL_KEYS:
            err(f"unknown key '{key}'")
    if errors:
        return errors

    files = [op["header"], op["source"], op["spec"]] + list(op["tests"])
    if "GPU" in op["devices"]:
        if "gpu_provider" not in op:
            err("GPU listed in devices but no gpu_provider")
        else:
            files.append(op["gpu_provider"])
    for rel in files:
        if not (EXT_DIR / rel).is_file():
            err(f"missing file {rel}")
    if errors:
        return errors

    header = (EXT_DIR / op["header"]).read_text(encoding="utf-8")
    if not re.search(rf'OPENVINO_OP\(\s*"{re.escape(name)}"\s*,\s*"ve{op["ve"]}"', header):
        err(f'{op["header"]} does not declare OPENVINO_OP("{name}", "ve{op["ve"]}")')
    if f"namespace ov::op::extension::ve{op['ve']}" not in header:
        err(f"{op['header']} is not in namespace ov::op::extension::ve{op['ve']}")

    # Extension ops derive directly from ov::op::Op: the GPU plugin binds an operation that derives from a built-in
    # operation to the built-in implementation (and rejects it when a provider exists), see AGENTS.md.
    if op["base"] != BASE_CLASS:
        err(f"base must be {BASE_CLASS} (extension ops derive directly from it), got '{op['base']}'")
    bases = class_bases(header, name)
    if bases is None:
        err(f"{op['header']} does not declare class {name} with a base class")
    elif bases != [BASE_CLASS]:
        err(f"{name} must derive directly from {BASE_CLASS} (only), got: {', '.join(bases)}")

    entry = (EXT_DIR / "src" / "extension_entry.cpp").read_text(encoding="utf-8")
    if not re.search(rf"OpExtension<[^>]*\b{re.escape(name)}\b", entry):
        err("not registered with ov::OpExtension in src/extension_entry.cpp")

    if "GPU" in op["devices"]:
        # The binder itself or the ve<N> registrations header it delegates to.
        binder_rel = "src/gpu/binder/gpu_runtime_kernel_extension.cpp"
        registrations_rel = f"src/gpu/ve{op['ve']}/registrations.hpp"
        registered = re.compile(rf"\b{re.escape(name)}::get_type_info_static\s*\(\)")
        candidates = [EXT_DIR / rel for rel in (binder_rel, registrations_rel) if (EXT_DIR / rel).is_file()]
        if not candidates:
            err(f"missing file {binder_rel}")
        elif not any(registered.search(p.read_text(encoding="utf-8")) for p in candidates):
            err(f"GPU provider is not registered: {binder_rel} / {registrations_rel} do not use {name}::get_type_info_static()")

    tests = "".join((EXT_DIR / t).read_text(encoding="utf-8") for t in op["tests"])
    if name not in tests:
        err("not referenced by its tests")
    errors += check_legacy_retirement(op, ov_version)
    return errors


def check_bridge_op(op: dict, ov_version: tuple[int, ...] | None = None) -> list[str]:
    """The compat_bridge contract: a deprecated reregistration of an op whose class lives in libopenvino.

    No header / OPENVINO_OP / ve<N> namespace / GPU provider is checked: the op belongs to ie_internal_opset. The
    registration in src/extension_entry.cpp and the retirement contract are checked.
    """
    errors = []
    name = op.get("type", "<unnamed>")

    def err(msg):
        errors.append(f"R6 {name} (compat_bridge): {msg}")

    for key in BRIDGE_REQUIRED_KEYS:
        if key not in op:
            err(f"missing key '{key}'")
    for key in op:
        if key not in BRIDGE_REQUIRED_KEYS and key not in BRIDGE_OPTIONAL_KEYS:
            err(f"unknown key '{key}'")
    if errors:
        return errors

    if op.get("status") != BRIDGE_REQUIRED_STATUS:
        err(f"status must be '{BRIDGE_REQUIRED_STATUS}' (a compat_bridge entry is a retirement candidate), got '{op.get('status', '<none>')}'")
    if not op.get("retire_target", "").strip():
        err("missing key 'retire_target' (non-empty condition under which the bridge is removed)")
    for rel in [op["source"], op["spec"]] + list(op["tests"]):
        if not (EXT_DIR / rel).is_file():
            err(f"missing file {rel}")
    if errors:
        return errors

    # The op name must appear in its tests: a test file that only shares a header with the op does not cover it.
    tests = "".join((EXT_DIR / t).read_text(encoding="utf-8") for t in op["tests"])
    if name not in tests:
        err("not referenced by its tests")

    entry = (EXT_DIR / "src" / "extension_entry.cpp").read_text(encoding="utf-8")
    if not re.search(rf"OpExtension<[^>]*\b{re.escape(name)}>", entry):
        err("not registered with ov::OpExtension in src/extension_entry.cpp")
    errors += check_legacy_retirement(op, ov_version)
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ov-version",
                        default=None,
                        help="OpenVINO release the legacy_retire_in dates are compared with, MAJOR.MINOR[.PATCH] "
                             "(default: the version of this tree, read from " + " or ".join(OV_VERSION_SOURCES) + ")")
    args = parser.parse_args(argv)
    if args.ov_version is None:
        ov_version = detect_ov_version()
        if ov_version is None:
            print("check_op_completeness: the OpenVINO version is unknown (neither "
                  + " nor ".join(OV_VERSION_SOURCES)
                  + " is in the tree) and --ov-version was not given: legacy_retire_in is not evaluated")
    else:
        ov_version = parse_version(args.ov_version)
        if ov_version is None:
            print(f"check_op_completeness: --ov-version '{args.ov_version}' is not MAJOR.MINOR[.PATCH]")
            return 1

    errors: list[str] = []
    try:
        ops, bridge = parse_ops(EXT_DIR / "ops.yaml")
    except (OSError, ValueError) as e:
        print(f"check_op_completeness: {e}")
        return 1
    types = [op.get("type") for op in ops]
    for dup in {t for t in types if types.count(t) > 1}:
        errors.append(f"R6 {dup}: registered more than once")
    bridge_types = [op.get("type") for op in bridge]
    for dup in {t for t in bridge_types if bridge_types.count(t) > 1}:
        errors.append(f"R6 {dup}: registered more than once in compat_bridge")
    for op in ops:
        errors += check_op(op, ov_version)
    for op in bridge:
        errors += check_bridge_op(op, ov_version)
    for e in errors:
        print(e)
    version_note = f"OpenVINO {'.'.join(map(str, ov_version))}, " if ov_version else ""
    print(f"check_op_completeness: {version_note}{len(ops)} op(s), {len(bridge)} compat_bridge op(s), "
          + ("FAILED" if errors else "OK"))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
