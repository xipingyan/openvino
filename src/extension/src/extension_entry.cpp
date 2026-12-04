// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gpu/binder/gpu_runtime_kernel_extension.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/core/runtime_extension.hpp"
#include "openvino/op/extension/ve1/ext_scale_add.hpp"

#ifndef OV_RUNTIME_EXTENSION_VERSION
#    error "OV_RUNTIME_EXTENSION_VERSION must be defined by the build system"
#endif

// The only exported symbol of the library: ov_create_runtime_extensions (see cmake/version_script.map).
OPENVINO_CREATE_RUNTIME_EXTENSIONS("openvino_runtime_extension",
                                   OV_RUNTIME_EXTENSION_VERSION,
                                   std::make_shared<ov::OpExtension<ov::op::extension::ve1::ExtScaleAdd>>(),
                                   std::make_shared<ov::op::extension::gpu::GpuRuntimeKernelExtension>())
