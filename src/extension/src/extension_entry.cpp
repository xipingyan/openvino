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

std::vector<ov::Extension::Ptr> make_extensions() {
    return {std::make_shared<ov::OpExtension<ov::op::extension::ve1::ExtScaleAdd>>(),
            std::make_shared<ov::op::extension::gpu::GpuRuntimeKernelExtension>()};
}

}  // namespace

// The only entry points of the library (everything else except the developer API classes is hidden, see
// cmake/version_script.map): ov_query_runtime_extension and ov_create_runtime_extensions, used by
// ov::Core::add_extension(path). Every loader (an application, the GenAI extension loader) goes through them, so the
// two-phase C ABI handshake, the pin and the process-wide registration apply to every load.
OPENVINO_RUNTIME_EXTENSION_ENTRY("openvino_runtime_extension",
                                 OV_RUNTIME_EXTENSION_VERSION,
                                 OV_EXT_CAP_OPS | OV_EXT_CAP_GPU_KERNELS | OV_EXT_CAP_GPU_PASSES,
                                 make_extensions)
