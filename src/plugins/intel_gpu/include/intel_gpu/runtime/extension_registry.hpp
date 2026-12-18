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

    /// @brief Builds a frozen registry. Returns nullptr if no GPU extension is registered. Does not throw if an
    /// extension cannot be bound: see errors().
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

    bool has_providers() const {
        return !m_by_type.empty();
    }

    bool has_passes() const {
        return !m_passes.empty();
    }

    /// @brief Binding failures of runtime extensions. A failing extension is skipped, so compilations that do not use
    /// extensions are not affected; compilations that need them report these errors.
    const std::vector<std::string>& errors() const {
        return m_errors;
    }

    /// @brief Errors joined into one message (empty if there are none).
    std::string errors_to_string() const;

    /// @brief Stable fingerprint of everything bound in this registry: the sorted (provider id, content hash) pairs and
    /// the pass names with their stage. Empty if no provider and no pass is bound. It is part of the model cache key
    /// (see Plugin::get_caching_properties), so a change of extension logic never serves a stale cached blob.
    std::string fingerprint() const;

private:
    bool m_frozen = false;
    std::vector<std::string> m_errors;
    std::map<ov::DiscreteTypeInfo, std::shared_ptr<const ext::IGpuKernelProvider>> m_by_type;
    std::map<std::string, std::shared_ptr<const ext::IGpuKernelProvider>> m_by_id;
    std::vector<std::tuple<std::string, ext::GpuPassStage, ext::GpuPassRegisterFn>> m_passes;
    std::vector<ov::Extension::Ptr> m_owners;
};

}  // namespace ov::intel_gpu
