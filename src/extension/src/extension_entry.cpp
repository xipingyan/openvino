// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <vector>

#include "gpu/binder/gpu_runtime_kernel_extension.hpp"
#include "openvino/core/extension.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/core/runtime_extension.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention_cache_write.hpp"
#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"
#include "ops/legacy_upgrade.hpp"
#include "ov_ops/rms.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"

#ifndef OV_RUNTIME_EXTENSION_VERSION
#    error "OV_RUNTIME_EXTENSION_VERSION must be defined by the build system"
#endif

namespace {

// The framework of the library: the GPU adapter layer. An operation of the extension adds its
// std::make_shared<ov::OpExtension<...>>() here and its provider / pass in the binder; the sample operation used by the
// tests is not part of the library (tests/mocks/sample/sample_extension.cpp).
std::vector<ov::Extension::Ptr> make_extensions() {
    return {std::make_shared<ov::OpExtension<ov::op::extension::ve1::BlockSparseAttention>>(),
            std::make_shared<ov::OpExtension<ov::op::extension::ve1::BlockSparseAttentionWithCacheWrite>>(),
            std::make_shared<ov::OpExtension<ov::op::extension::ve1::DraftBlockMask>>(),
            // IRs exported by the FlashVSR fork carry version "extension" and overloaded the input count to select the
            // variant. They are read as the canonical fixed-arity ve1 nodes (LegacyUpgradeOpExtension, see
            // src/ops/legacy_upgrade.hpp) and saved back as ve1.
            ov::op::extension::make_legacy_upgrade<ov::op::extension::ve1::BlockSparseAttention>(),
            ov::op::extension::make_legacy_upgrade<ov::op::extension::ve1::DraftBlockMask>(),
            // OpenVINO internal ops serialized in FlashVSR IRs (type version "ie_internal_opset"). They are registered
            // here on purpose: ie_internal_opset is not a core opset, the GPU plugin registers no read-side extension
            // for it, and the extensions of the CPU plugin reach a Core only after the CPU plugin is loaded, so a Core
            // that only uses the GPU could not read these IRs. A duplicate with the CPU plugin is harmless: the IR
            // frontend keeps the first extension registered for a type. The IR contract of these ops follows OpenVINO
            // internals (RoPE `cos_sin_ndims` serialization depends on B3, see docs/upstream_ledger.md); the classes
            // live in libopenvino.
            std::make_shared<ov::OpExtension<ov::op::internal::RMS>>(),
            std::make_shared<ov::OpExtension<ov::op::internal::RoPE>>(),
            std::make_shared<ov::op::extension::gpu::GpuRuntimeKernelExtension>()};
}

}  // namespace

// The only entry points of the library (everything else except the developer API classes is hidden, see
// cmake/version_script.map): ov_query_runtime_extension and ov_create_runtime_extensions, used by
// ov::Core::add_extension(path). Every loader (an application, the GenAI extension loader) goes through them, so the
// two-phase C ABI handshake, the pin and the process-wide registration apply to every load.
OPENVINO_RUNTIME_EXTENSION_ENTRY("openvino_runtime_extension",
                                 OV_RUNTIME_EXTENSION_VERSION,
                                 OV_EXT_CAP_GPU_KERNELS | OV_EXT_CAP_GPU_PASSES,
                                 make_extensions)
