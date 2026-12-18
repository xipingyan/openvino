#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Checks the dependency red lines of the OpenVINO runtime extension (src/extension/AGENTS.md).

--ov-tree       R1: OpenVINO sources outside src/extension do not reference the extension.
--ext-includes  R3/R5: the extension includes only public / dev API OpenVINO headers and its own headers;
                R14: it does not include GenAI headers (openvino/genai/**).
--dev-api       R12: the developer API headers (include/openvino/extension/dev) include only OpenVINO public headers and
                developer API headers of the extension.
--no-version-ifs R9: no OpenVINO version conditionals in the extension sources; OV_GPU_EXTENSION_SPI_VERSION (adaptation to
                the SPI of the previous release) only in src/gpu/binder/.
--public-api BASE R11: no diff against BASE (a git revision, or 'auto' for the merge-base with master) in the OpenVINO
                public API paths. Exits with 77 (ctest skip) if BASE cannot be resolved.
--all           --ov-tree, --ext-includes, --dev-api and --no-version-ifs.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

EXT_DIR = Path(__file__).resolve().parents[1]
OV_ROOT = EXT_DIR.parents[1]
EXT_REL = EXT_DIR.relative_to(OV_ROOT).as_posix()

SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hxx", ".inl", ".cl", ".py", ".cmake", ".txt"}
OV_TREE_PATTERNS = [
    re.compile(r"ov::op::extension\b"),
    re.compile(r"openvino/op/extension/"),
    re.compile(r"openvino/extension/dev/"),
    re.compile(r"(?<!\w)src/extension(/|\b(?![.\w]))"),
    re.compile(r"openvino_runtime_extension"),
    re.compile(r"ENABLE_OV_RUNTIME_EXTENSION"),
    re.compile(r"add_subdirectory\(\s*extension\s*\)"),
]
# Files allowed to mention the extension (option definition and gated add_subdirectory).
OV_TREE_ALLOWED = {"cmake/features.cmake", "src/CMakeLists.txt"}
OV_TREE_SKIP_PREFIXES = ("thirdparty/", "build/", "bin/", ".git/", f"{EXT_REL}/")

INCLUDE_RE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', re.MULTILINE)
FORBIDDEN_INCLUDE_PREFIXES = ("intel_gpu/", "intel_cpu/", "intel_npu/", "cpu/", "graph/", "plugin/", "impls/", "src/plugins/")
EXT_INCLUDE_ROOTS = [
    EXT_DIR / "include",
    EXT_DIR / "src",
    EXT_DIR / "src" / "gpu",
    EXT_DIR / "src" / "gpu" / "kernels" / "cm" / "include",
]
# Developer API headers of openvino::core::dev (OpenVINO internal operations / transformations).
DEV_API_INCLUDE_PREFIXES = ("openvino/", "ov_ops/", "transformations/")
GENERATED_HEADERS = {"embedded_kernels.hpp"}
# R14: the extension has no dependency on GenAI.
GENAI_INCLUDE_PREFIX = "openvino/genai/"
# R12: OpenVINO developer API headers (not public) must not appear in the developer API of the extension.
DEV_API_HEADER_DIR = EXT_DIR / "include" / "openvino" / "extension" / "dev"
OV_DEV_API_INCLUDE_PREFIXES = (
    "openvino/runtime/extension/",
    "openvino/runtime/icore.hpp",
    "openvino/runtime/internal_properties.hpp",
    "openvino/core/extension_abi.h",
    "openvino/core/runtime_extension.hpp",
    "openvino/core/so_extension.hpp",
    "openvino/util/",
    "ov_ops/",
    "transformations/",
)
SPI_VERSION_RE = re.compile(r"OV_GPU_EXTENSION_SPI_VERSION")
# R9: the SPI version conditional is confined to the adapter layer: the binder and its ve1 registration site.
SPI_VERSION_ALLOWED_DIRS = (EXT_DIR / "src" / "gpu" / "binder", EXT_DIR / "src" / "gpu" / "ve1")
VERSION_IF_RE = re.compile(r"^\s*#\s*(if|elif|ifdef|ifndef)\b.*OPENVINO_VERSION", re.MULTILINE)
# R11: OpenVINO public API; new interfaces for the extension go to dev_api, openvino::util or plugin internals.
PUBLIC_API_PATHS = (
    "src/core/include",
    "src/inference/include",
    "src/bindings/c/include",
    "src/bindings/python/src/openvino",
)
SKIP_RETURN_CODE = 77
AUTO_BASE_REFS = ("upstream/master", "origin/master", "master")


def list_files(root: Path):
    try:
        out = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        return [root / line for line in out.splitlines() if line]
    except (OSError, subprocess.CalledProcessError):
        return [p for p in root.rglob("*") if p.is_file()]


def is_source(path: Path) -> bool:
    return path.suffix in SOURCE_SUFFIXES or path.name == "CMakeLists.txt"


def read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def check_ov_tree() -> list:
    errors = []
    for path in list_files(OV_ROOT):
        rel = path.relative_to(OV_ROOT).as_posix()
        if rel.startswith(OV_TREE_SKIP_PREFIXES) or rel in OV_TREE_ALLOWED or not is_source(path):
            continue
        text = read(path)
        for pattern in OV_TREE_PATTERNS:
            match = pattern.search(text)
            if match:
                line = text.count("\n", 0, match.start()) + 1
                errors.append(f"R1 {rel}:{line}: references the runtime extension ('{match.group(0)}')")
                break
    return errors


def ext_sources():
    for sub in ("include", "src"):
        for path in sorted((EXT_DIR / sub).rglob("*")):
            if path.is_file() and path.suffix in {".h", ".hpp", ".cpp", ".cl", ".cm"}:
                yield path


def check_ext_includes() -> list:
    errors = []
    for path in ext_sources():
        rel = path.relative_to(OV_ROOT).as_posix()
        text = read(path)
        for match in INCLUDE_RE.finditer(text):
            kind, header = match.group(1), match.group(2)
            line = text.count("\n", 0, match.start()) + 1
            if header.startswith(GENAI_INCLUDE_PREFIX):
                errors.append(f"R14 {rel}:{line}: GenAI header '{header}'")
                continue
            if header.startswith(FORBIDDEN_INCLUDE_PREFIXES):
                errors.append(f"R3 {rel}:{line}: plugin internal header '{header}'")
                continue
            if kind != '"' or header.startswith(DEV_API_INCLUDE_PREFIXES) or header in GENERATED_HEADERS:
                continue
            candidates = [path.parent / header] + [root / header for root in EXT_INCLUDE_ROOTS]
            if not any(c.is_file() for c in candidates):
                errors.append(f"R3 {rel}:{line}: '{header}' is neither an OpenVINO header nor an extension header")
    return errors


def check_dev_api() -> list:
    errors = []
    if not DEV_API_HEADER_DIR.is_dir():
        return errors
    for path in sorted(DEV_API_HEADER_DIR.rglob("*.hpp")):
        rel = path.relative_to(OV_ROOT).as_posix()
        text = read(path)
        for match in INCLUDE_RE.finditer(text):
            header = match.group(2)
            line = text.count("\n", 0, match.start()) + 1
            if header.startswith("openvino/extension/dev/"):
                if not (EXT_DIR / "include" / header).is_file():
                    errors.append(f"R12 {rel}:{line}: '{header}' does not exist")
            elif not header.startswith("openvino/") and "/" in header or header.startswith(OV_DEV_API_INCLUDE_PREFIXES):
                errors.append(f"R12 {rel}:{line}: '{header}' is neither an OpenVINO public header nor a developer API header")
    return errors


def check_no_version_ifs() -> list:
    errors = []
    for path in ext_sources():
        text = read(path)
        for match in VERSION_IF_RE.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            errors.append(f"R9 {path.relative_to(OV_ROOT).as_posix()}:{line}: OpenVINO version conditional")
        if not any(allowed in path.parents for allowed in SPI_VERSION_ALLOWED_DIRS):
            for match in SPI_VERSION_RE.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                errors.append(f"R9 {path.relative_to(OV_ROOT).as_posix()}:{line}: OV_GPU_EXTENSION_SPI_VERSION is allowed "
                              "only in src/gpu/binder/ and src/gpu/ve1/registrations.hpp (adapter layer)")
    return errors


def git_output(*args: str):
    try:
        return subprocess.run(["git", *args], cwd=OV_ROOT, check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def check_public_api(base: str):
    """Returns the list of errors, or None if the base revision cannot be resolved."""
    if base == "auto":
        # A local master is often stale; prefer the remote-tracking refs.
        base = next(filter(None, (git_output("merge-base", "HEAD", ref) for ref in AUTO_BASE_REFS)), None)
    if not base or git_output("rev-parse", "--verify", "--quiet", base + "^{commit}") is None:
        return None
    changed = git_output("diff", "--name-only", base, "--", *PUBLIC_API_PATHS)
    if changed is None:
        return None
    return [f"R11 {name}: OpenVINO public API changed relative to {base[:10]}" for name in changed.splitlines()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ov-tree", action="store_true")
    parser.add_argument("--ext-includes", action="store_true")
    parser.add_argument("--dev-api", action="store_true")
    parser.add_argument("--no-version-ifs", action="store_true")
    parser.add_argument("--public-api", metavar="BASE")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if not (args.ov_tree or args.ext_includes or args.dev_api or args.no_version_ifs or args.public_api or args.all):
        args.all = True

    errors = []
    if args.public_api:
        public_api_errors = check_public_api(args.public_api)
        if public_api_errors is None:
            print(f"check_purity: SKIPPED (cannot resolve base '{args.public_api}')")
            return SKIP_RETURN_CODE
        errors += public_api_errors
    if args.all or args.ov_tree:
        errors += check_ov_tree()
    if args.all or args.ext_includes:
        errors += check_ext_includes()
    if args.all or args.dev_api:
        errors += check_dev_api()
    if args.all or args.no_version_ifs:
        errors += check_no_version_ifs()

    for e in errors:
        print(e)
    print("check_purity: " + ("FAILED" if errors else "OK"))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
