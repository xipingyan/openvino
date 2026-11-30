// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <vector>

#include "gpu/binder/gpu_runtime_kernel_extension.hpp"
#include "openvino/core/extension.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/core/runtime_extension.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention.hpp"
#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"
#include "openvino/extension/dev/ops/ve1/ext_scale_add.hpp"
#include "ops/legacy_alias.hpp"
#include "ov_ops/rms.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"

#ifndef OV_RUNTIME_EXTENSION_VERSION
#    error "OV_RUNTIME_EXTENSION_VERSION must be defined by the build system"
#endif

namespace {

std::vector<ov::Extension::Ptr> make_extensions() {
    return {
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
        std::make_shared<ov::op::extension::gpu::GpuRuntimeKernelExtension>()};
}

}  // namespace

// The only entry point of the library (everything else except the developer API classes is hidden, see
// cmake/version_script.map): ov_create_runtime_extensions, used by ov::Core::add_extension(path). Every loader (an
// application, the GenAI extension loader) goes through it, so the C ABI handshake, the pin and the per-Core
// deduplication apply to every load.
OPENVINO_CREATE_RUNTIME_EXTENSIONS("openvino_runtime_extension", OV_RUNTIME_EXTENSION_VERSION, make_extensions())
