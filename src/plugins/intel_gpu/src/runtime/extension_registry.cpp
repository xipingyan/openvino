// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/runtime/extension_registry.hpp"

#include <functional>
#include <sstream>

#include "openvino/core/except.hpp"
#include "openvino/core/so_extension.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/extension/kernel_provider_extension.hpp"

namespace ov::intel_gpu {

GpuExtensionRegistry::Ptr GpuExtensionRegistry::create(const std::vector<ov::Extension::Ptr>& gpu_extensions) {
    auto registry = std::make_shared<GpuExtensionRegistry>();
    for (const auto& ext : gpu_extensions) {
        auto ext_obj = ext;
        if (auto so_ext = std::dynamic_pointer_cast<ov::detail::SOExtension>(ext_obj)) {
            ext_obj = so_ext->extension();
        }
        auto provider_ext = ov::as_type_ptr<ov::KernelProviderExtension>(ext_obj);
        if (!provider_ext) {
            continue;
        }
        const void* iface = provider_ext->query_interface(ext::kGpuExtensionBinderV1Id, ext::kGpuExtensionBinderV1Version);
        OPENVINO_ASSERT(iface != nullptr,
                        "[GPU] Runtime extension does not provide ",
                        ext::kGpuExtensionBinderV1Id,
                        " version ",
                        ext::kGpuExtensionBinderV1Version);
        const auto* binder = static_cast<const ext::IGpuExtensionBinder_v1*>(iface);
        OPENVINO_ASSERT(binder->bind_kernels(*registry), "[GPU] Runtime extension failed to register kernel providers");
        OPENVINO_ASSERT(binder->bind_passes(*registry), "[GPU] Runtime extension failed to register passes");
        registry->m_owners.push_back(ext);
    }
    if (registry->m_owners.empty()) {
        return nullptr;
    }
    registry->freeze();
    return registry;
}

bool GpuExtensionRegistry::register_provider(const ov::DiscreteTypeInfo& op_type, std::shared_ptr<const ext::IGpuKernelProvider> provider) {
    if (m_frozen || !provider || op_type.name == nullptr) {
        return false;
    }
    const auto id = provider->provider_id();
    if (m_by_type.count(op_type) || m_by_id.count(id)) {
        return false;
    }
    m_by_type.emplace(op_type, provider);
    m_by_id.emplace(id, std::move(provider));
    return true;
}

bool GpuExtensionRegistry::register_pass(const std::string& name, ext::GpuPassStage stage, ext::GpuPassRegisterFn fn) {
    if (m_frozen || name.empty() || !fn) {
        return false;
    }
    for (const auto& p : m_passes) {
        if (std::get<0>(p) == name) {
            return false;
        }
    }
    m_passes.emplace_back(name, stage, std::move(fn));
    return true;
}

bool GpuExtensionRegistry::register_pass_config(const std::string& name, ext::GpuPassConfigFn fn) {
    if (m_frozen || name.empty() || !fn) {
        return false;
    }
    for (const auto& p : m_pass_configs) {
        if (p.first == name) {
            return false;
        }
    }
    m_pass_configs.emplace_back(name, std::move(fn));
    return true;
}

void GpuExtensionRegistry::freeze() {
    std::ostringstream ss;
    for (const auto& [id, provider] : m_by_id) {
        ss << "provider:" << id << ":" << provider->content_hash() << ";";
    }
    for (const auto& p : m_passes) {
        ss << "pass:" << std::get<0>(p) << ":" << static_cast<uint32_t>(std::get<1>(p)) << ";";
    }
    for (const auto& p : m_pass_configs) {
        ss << "pass_config:" << p.first << ";";
    }
    std::ostringstream hex;
    hex << std::hex << std::hash<std::string>{}(ss.str());
    m_content_hash = hex.str();
    m_frozen = true;
}

std::shared_ptr<const ext::IGpuKernelProvider> GpuExtensionRegistry::find_provider(const ov::DiscreteTypeInfo& op_type) const {
    auto it = m_by_type.find(op_type);
    return it == m_by_type.end() ? nullptr : it->second;
}

std::shared_ptr<const ext::IGpuKernelProvider> GpuExtensionRegistry::find_provider(const std::string& provider_id) const {
    auto it = m_by_id.find(provider_id);
    return it == m_by_id.end() ? nullptr : it->second;
}

bool GpuExtensionRegistry::run_passes(ext::GpuPassStage stage, const std::shared_ptr<ov::Model>& model, const ext::GpuPassContext& ctx) const {
    ov::pass::Manager manager("GPU:RuntimeExtension");
    const bool any = register_passes(stage, manager, ctx);
    if (any) {
        manager.run_passes(model);
    }
    return any;
}

bool GpuExtensionRegistry::register_passes(ext::GpuPassStage stage, ov::pass::Manager& manager, const ext::GpuPassContext& ctx) const {
    bool any = false;
    for (const auto& [name, pass_stage, fn] : m_passes) {
        if (pass_stage == stage) {
            fn(manager, ctx);
            any = true;
        }
    }
    return any;
}

void GpuExtensionRegistry::apply_pass_configs(ov::pass::PassConfig& config, const ext::GpuPassContext& ctx) const {
    for (const auto& [name, fn] : m_pass_configs) {
        fn(config, ctx);
    }
}

}  // namespace ov::intel_gpu
