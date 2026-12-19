// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "intel_gpu/runtime/device_info.hpp"
#include "openvino/core/extension.hpp"
#include "openvino/core/model.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"

namespace ov::intel_gpu {

/// @brief Maps the plugin GPU architecture to the extension SPI enumeration.
ext::GpuArch to_ext_gpu_arch(cldnn::gpu_arch arch);

/// @brief Device capabilities exposed to runtime extensions.
ext::DeviceCaps make_ext_device_caps(const cldnn::device_info& info, bool use_cm, bool cm_jit_supported);

/**
 * @brief Immutable snapshot of the GPU runtime extensions registered in an ov::Core.
 *
 * Built from ICore::get_extensions_for_device("GPU"): each ov::KernelProviderExtension is asked for an
 * IGpuKernelBinder_v1 and/or an IGpuPassBinder_v1 which register kernel providers and plugin-side passes.
 * Binding is transactional per extension: an extension is committed only if everything it registers is free of
 * conflicts, so a failing extension leaves no partial entry behind. The registry keeps the extension objects alive for
 * as long as it is referenced (e.g. by a compiled model) and implements no registration interface, so it cannot be
 * modified after creation.
 */
class GpuExtensionRegistry final {
public:
    using Ptr = std::shared_ptr<const GpuExtensionRegistry>;

    /// @brief Builds a registry snapshot. Returns nullptr if there is nothing to bind: no extension is given or binding
    /// failed. On failure `*error` (if not null) describes every failing extension; on success it is left untouched.
    static Ptr create(const std::vector<ov::Extension::Ptr>& extensions, std::string* error = nullptr);

    std::shared_ptr<const ext::IGpuKernelProvider> find_provider(const ov::DiscreteTypeInfo& op_type) const;
    std::shared_ptr<const ext::IGpuKernelProvider> find_provider(const std::string& provider_id) const;

    /// @brief Runs passes registered for `stage` on the model. Returns true if any pass was run.
    bool run_passes(ext::GpuPassStage stage, const std::shared_ptr<ov::Model>& model, const ext::GpuPassContext& ctx) const;

    /// @brief Registers passes for `stage` into an existing manager. Returns true if any pass was registered.
    bool register_passes(ext::GpuPassStage stage, ov::pass::Manager& manager, const ext::GpuPassContext& ctx) const;

    bool has_providers() const {
        return !m_by_type.empty();
    }

    bool has_passes() const {
        return !m_passes.empty();
    }

    /**
     * @brief Fingerprint of the registered passes in their actual execution order (extension load order, then
     * intra-extension registration order): FNV-1a-64 over the (extension content hash, pass name) tuples, each component
     * terminated by '\0' so that a plain concatenation cannot collide. Empty if no pass is registered.
     *
     * It is stored as a private field of exported compiled models: a model compiled with one set of extension passes is
     * never imported by a run whose pass set differs.
     */
    std::string pass_fingerprint() const;

private:
    /// @brief One committed pass: the extension content hash it came from, its name, stage and register function.
    struct RegisteredPass {
        std::string ext_hash;
        std::string name;
        ext::GpuPassStage stage = ext::GpuPassStage::PRE_GPU_TRANSFORMATIONS;
        ext::GpuPassRegisterFn fn;
    };

    GpuExtensionRegistry();

    std::map<ov::DiscreteTypeInfo, std::shared_ptr<const ext::IGpuKernelProvider>> m_by_type;
    std::map<std::string, std::shared_ptr<const ext::IGpuKernelProvider>> m_by_id;
    // Registration order is the execution order and therefore part of pass_fingerprint()
    std::vector<RegisteredPass> m_passes;
    std::vector<ov::Extension::Ptr> m_owners;
};

}  // namespace ov::intel_gpu
