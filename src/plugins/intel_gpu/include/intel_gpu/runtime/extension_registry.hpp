// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <map>
#include <memory>
#include <string>
#include <tuple>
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
 * @brief Immutable (after freeze) snapshot of GPU runtime extensions registered in an ov::Core.
 *
 * Built from ICore::get_extensions_for_device("GPU"): each ov::KernelProviderExtension is asked for an
 * IGpuExtensionBinder_v1 which registers kernel providers and plugin-side passes into this registry.
 * The registry keeps the extension objects alive for as long as it is referenced (e.g. by a compiled model).
 */
class GpuExtensionRegistry final : public ext::IGpuKernelRegistry, public ext::IGpuPassRegistry {
public:
    using Ptr = std::shared_ptr<const GpuExtensionRegistry>;

    /// @brief Builds a frozen registry. Returns nullptr if no GPU extension is registered.
    static Ptr create(const std::vector<ov::Extension::Ptr>& gpu_extensions);

    bool register_provider(const ov::DiscreteTypeInfo& op_type, std::shared_ptr<const ext::IGpuKernelProvider> provider) override;
    bool register_pass(const std::string& name, ext::GpuPassStage stage, ext::GpuPassRegisterFn fn) override;

    void freeze();

    std::shared_ptr<const ext::IGpuKernelProvider> find_provider(const ov::DiscreteTypeInfo& op_type) const;
    std::shared_ptr<const ext::IGpuKernelProvider> find_provider(const std::string& provider_id) const;

    /// @brief Runs passes registered for `stage` on the model. Returns true if any pass was run.
    bool run_passes(ext::GpuPassStage stage, const std::shared_ptr<ov::Model>& model, const ext::GpuPassContext& ctx) const;

    /// @brief Registers passes for `stage` into an existing manager. Returns true if any pass was registered.
    bool register_passes(ext::GpuPassStage stage, ov::pass::Manager& manager, const ext::GpuPassContext& ctx) const;

    /// @brief Hash of the registered plugin passes and of the binders that registered them, or "none" if there are no
    /// passes. Part of the GPU compiled model compatibility info: passes can change how any model is compiled, so
    /// cached compiled models are recompiled when they change. Providers are not part of it: they only affect models
    /// with their operations, which store the provider hash in the exported blob.
    const std::string& content_hash() const {
        return m_content_hash;
    }

    bool has_providers() const {
        return !m_by_type.empty();
    }

private:
    bool m_frozen = false;
    std::map<ov::DiscreteTypeInfo, std::shared_ptr<const ext::IGpuKernelProvider>> m_by_type;
    std::map<std::string, std::shared_ptr<const ext::IGpuKernelProvider>> m_by_id;
    std::vector<std::tuple<std::string, ext::GpuPassStage, ext::GpuPassRegisterFn>> m_passes;
    std::vector<std::string> m_pass_binder_hashes;
    std::vector<ov::Extension::Ptr> m_owners;
    std::string m_content_hash;
};

}  // namespace ov::intel_gpu
