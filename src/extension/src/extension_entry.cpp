// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gpu/binder/gpu_runtime_kernel_extension.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/core/runtime_extension.hpp"
#include "openvino/op/extension/ve1/block_sparse_attention.hpp"
#include "openvino/op/extension/ve1/draft_block_mask.hpp"
#include "openvino/op/extension/ve1/ext_scale_add.hpp"
#include "ops/legacy_alias.hpp"
#include "ov_ops/rms.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"

#ifndef OV_RUNTIME_EXTENSION_VERSION
#    error "OV_RUNTIME_EXTENSION_VERSION must be defined by the build system"
#endif

// The only exported symbol of the library: ov_create_runtime_extensions (see cmake/version_script.map).
OPENVINO_CREATE_RUNTIME_EXTENSIONS(
    "openvino_runtime_extension",
    OV_RUNTIME_EXTENSION_VERSION,
    std::make_shared<ov::OpExtension<ov::op::extension::ve1::ExtScaleAdd>>(),
    std::make_shared<ov::OpExtension<ov::op::extension::ve1::BlockSparseAttention>>(),
    std::make_shared<ov::OpExtension<ov::op::extension::ve1::DraftBlockMask>>(),
    // IRs exported by the FlashVSR fork use version "extension" (read-only alias)
    ov::op::extension::make_legacy_alias<ov::op::extension::ve1::BlockSparseAttention>("extension"),
    ov::op::extension::make_legacy_alias<ov::op::extension::ve1::DraftBlockMask>("extension"),
    // OpenVINO internal ops serialized in FlashVSR IRs (ie_internal_opset). Upstream only
    // registers them through the CPU plugin; the classes themselves live in libopenvino.
    std::make_shared<ov::OpExtension<ov::op::internal::RMS>>(),
    std::make_shared<ov::OpExtension<ov::op::internal::RoPE>>(),
    std::make_shared<ov::op::extension::gpu::GpuRuntimeKernelExtension>())
