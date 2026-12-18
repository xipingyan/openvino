// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/runtime/extension_registry.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "openvino/core/except.hpp"
#include "openvino/core/so_extension.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/extension/kernel_provider_extension.hpp"

namespace ov::intel_gpu {

ext::GpuArch to_ext_gpu_arch(cldnn::gpu_arch arch) {
    switch (arch) {
    case cldnn::gpu_arch::gen9:
        return ext::GpuArch::GEN9;
    case cldnn::gpu_arch::gen11:
        return ext::GpuArch::GEN11;
    case cldnn::gpu_arch::xe_lp:
        return ext::GpuArch::XE_LP;
    case cldnn::gpu_arch::xe_hp:
        return ext::GpuArch::XE_HP;
    case cldnn::gpu_arch::xe_hpg:
        return ext::GpuArch::XE_HPG;
    case cldnn::gpu_arch::xe_hpc:
        return ext::GpuArch::XE_HPC;
    case cldnn::gpu_arch::xe2:
        return ext::GpuArch::XE2;
    case cldnn::gpu_arch::xe3:
        return ext::GpuArch::XE3;
    case cldnn::gpu_arch::xe3p:
        return ext::GpuArch::XE3P;
    default:
        return ext::GpuArch::UNKNOWN;
    }
}

ext::DeviceCaps make_ext_device_caps(const cldnn::device_info& info, bool use_cm, bool cm_jit_supported) {
    ext::DeviceCaps caps;
    caps.arch = to_ext_gpu_arch(info.arch);
    caps.supports_fp16 = info.supports_fp16;
    caps.supports_bf16 = info.supports_bf16;
    caps.supports_immad = info.supports_immad;
    caps.use_cm = use_cm;
    caps.cm_jit_supported = use_cm && cm_jit_supported;
    caps.device_name = info.dev_name;
    return caps;
}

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
        // A runtime extension that cannot be bound must not break compilations that do not use it: the failure is
        // recorded and reported by the compilations that need the extension (see GpuExtensionRegistry::errors()).
        const void* iface = provider_ext->query_interface(ext::kGpuExtensionBinderV1Id, ext::kGpuExtensionBinderV1Version);
        if (iface == nullptr) {
            registry->m_errors.push_back(std::string("Runtime extension does not provide ") + ext::kGpuExtensionBinderV1Id + " version " +
                                         std::to_string(ext::kGpuExtensionBinderV1Version));
            continue;
        }
        registry->m_owners.push_back(ext);
        const auto* binder = static_cast<const ext::IGpuExtensionBinder_v1*>(iface);
        if (!binder->bind_kernels(*registry)) {
            registry->m_errors.push_back("Runtime extension failed to register kernel providers (duplicate operation type or provider id: is the same "
                                         "runtime extension loaded twice from different paths?)");
            continue;
        }
        if (!binder->bind_passes(*registry)) {
            registry->m_errors.push_back("Runtime extension failed to register passes (duplicate pass name: is the same runtime extension loaded twice "
                                         "from different paths?)");
        }
    }
    if (registry->m_owners.empty() && registry->m_errors.empty()) {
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

void GpuExtensionRegistry::freeze() {
    m_frozen = true;
}

std::string GpuExtensionRegistry::errors_to_string() const {
    std::string result;
    for (const auto& error : m_errors) {
        result += (result.empty() ? "" : "; ") + error;
    }
    return result;
}

std::string GpuExtensionRegistry::fingerprint() const {
    if (m_by_id.empty() && m_passes.empty()) {
        return {};
    }
    // m_by_id is ordered by provider id; passes are sorted by name so that the order of registration does not matter.
    std::string description;
    for (const auto& [id, provider] : m_by_id) {
        description += "P|" + id + "|" + provider->content_hash() + "\n";
    }
    std::vector<std::string> passes;
    for (const auto& pass : m_passes) {
        passes.push_back("S|" + std::get<0>(pass) + "|" + std::to_string(static_cast<int>(std::get<1>(pass))) + "\n");
    }
    std::sort(passes.begin(), passes.end());
    for (const auto& pass : passes) {
        description += pass;
    }
    // FNV-1a (64 bit): stable across runs and platforms, unlike std::hash.
    uint64_t hash = 14695981039346656037ull;
    for (const unsigned char c : description) {
        hash ^= c;
        hash *= 1099511628211ull;
    }
    char buffer[17];
    std::snprintf(buffer, sizeof(buffer), "%016llx", static_cast<unsigned long long>(hash));
    return buffer;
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

}  // namespace ov::intel_gpu
