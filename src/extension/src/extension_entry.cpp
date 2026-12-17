// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <vector>

#include "gpu/binder/gpu_runtime_kernel_extension.hpp"
#include "openvino/core/extension.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/core/runtime_extension.hpp"
#include "openvino/extension/dev/ops/ve1/ext_scale_add.hpp"

#ifndef OV_RUNTIME_EXTENSION_VERSION
#    error "OV_RUNTIME_EXTENSION_VERSION must be defined by the build system"
#endif

namespace {

// The list of extensions is written once and shared by both entry points.
std::vector<ov::Extension::Ptr> make_extensions() {
    return {std::make_shared<ov::OpExtension<ov::op::extension::ve1::ExtScaleAdd>>(),
            std::make_shared<ov::op::extension::gpu::GpuRuntimeKernelExtension>()};
}

}  // namespace

// Entry points of the library (everything else except the developer API classes is hidden, see
// cmake/version_script.map):
//  - ov_create_runtime_extensions: ov::Core::add_extension(path), checked by the C ABI handshake and pinned by
//  OpenVINO.
//  - create_extensions: loaders that dlopen the library themselves (for example the GenAI extension loader); they
//    keep the library loaded for the lifetime of the process.
OPENVINO_CREATE_RUNTIME_EXTENSIONS("openvino_runtime_extension", OV_RUNTIME_EXTENSION_VERSION, make_extensions())
OPENVINO_CREATE_EXTENSIONS(make_extensions())
