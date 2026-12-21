// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/runtime/extension_registry.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <set>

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

namespace {

struct StagedKernel {
    ov::DiscreteTypeInfo op_type;
    std::shared_ptr<const ext::IGpuKernelProvider> provider;
    std::string provider_id;
};

/**
 * @brief Per-extension staging area handed to the binders: it implements both registration interfaces but only records
 * the entries of one extension. Nothing reaches the registry unless the whole extension is committed.
 */
class Staging final : public ext::IGpuKernelRegistry, public ext::IGpuPassRegistry {
public:
    bool register_provider(const ov::DiscreteTypeInfo& op_type,
                           std::shared_ptr<const ext::IGpuKernelProvider> provider,
                           std::string& error) override {
        if (!provider) {
            error = "null kernel provider";
            return false;
        }
        if (op_type.name == nullptr) {
            error = "kernel provider has no operation type name";
            return false;
        }
        const auto id = provider->provider_id();
        if (id.empty()) {
            error = std::string("kernel provider of operation type '") + op_type.name + "' has an empty provider id";
            return false;
        }
        if (op_types.count(op_type)) {
            error = std::string("operation type '") + op_type.name + "' is registered twice by the same extension";
            return false;
        }
        if (!provider_ids.insert(id).second) {
            error = "provider id '" + id + "' is registered twice by the same extension";
            return false;
        }
        op_types.insert(op_type);
        kernels.push_back({op_type, std::move(provider), id});
        return true;
    }

    bool register_pass(ext::GpuPassDescriptor desc, std::string& error) override {
        if (desc.name.empty()) {
            error = "pass has an empty name";
            return false;
        }
        if (desc.stage != ext::GpuPassStage::PRE_GPU_TRANSFORMATIONS) {
            error = "pass '" + desc.name + "' uses an unsupported stage " + std::to_string(static_cast<uint32_t>(desc.stage));
            return false;
        }
        if (!desc.register_fn) {
            error = "pass '" + desc.name + "' has no register function";
            return false;
        }
        if (!pass_names.insert(desc.name).second) {
            error = "pass '" + desc.name + "' is registered twice by the same extension";
            return false;
        }
        passes.push_back(std::move(desc));
        return true;
    }

    std::vector<StagedKernel> kernels;
    std::vector<ext::GpuPassDescriptor> passes;

private:
    std::set<ov::DiscreteTypeInfo> op_types;
    std::set<std::string> provider_ids;
    std::set<std::string> pass_names;
};

}  // namespace

GpuExtensionRegistry::GpuExtensionRegistry() = default;

GpuExtensionRegistry::Ptr GpuExtensionRegistry::create(const std::vector<ov::Extension::Ptr>& extensions, std::string* error) {
    if (extensions.empty()) {
        return nullptr;
    }
    std::shared_ptr<GpuExtensionRegistry> registry(new GpuExtensionRegistry());
    std::unordered_set<const ov::Extension*> seen_extensions;
    std::vector<std::string> errors;
    for (const auto& ext : extensions) {
        auto ext_obj = ext;
        if (auto so_ext = std::dynamic_pointer_cast<ov::detail::SOExtension>(ext_obj)) {
            ext_obj = so_ext->extension();
        }
        // The same extension may be reported more than once (e.g. by the core and by a plugin): bind it only once.
        if (!ext_obj || !seen_extensions.insert(ext_obj.get()).second) {
            continue;
        }
        auto provider_ext = ov::as_type_ptr<ov::KernelProviderExtension>(ext_obj);
        if (!provider_ext) {
            continue;
        }
        const std::string ext_name = provider_ext->get_type_info().name;
        const void* kernel_iface = provider_ext->query_interface(ext::kGpuKernelBinderV1Id);
        const void* pass_iface = provider_ext->query_interface(ext::kGpuPassBinderV1Id);
        if (kernel_iface == nullptr && pass_iface == nullptr) {
            errors.push_back("runtime extension " + ext_name + " provides neither " + ext::kGpuKernelBinderV1Id + " nor " +
                             ext::kGpuPassBinderV1Id);
            continue;
        }

        // Bind into a staging area first: a failing extension must not leave anything behind in the registry.
        Staging staging;
        std::string bind_error;
        std::string pass_content_hash;
        // Binders are foreign code: an exception thrown by one is recorded as an error and never escapes create().
        try {
            if (kernel_iface != nullptr) {
                const auto* binder = static_cast<const ext::IGpuKernelBinder_v1*>(kernel_iface);
                if (!binder->bind_kernels(staging, bind_error)) {
                    errors.push_back("runtime extension " + ext_name + " failed to register kernel providers: " +
                                     (bind_error.empty() ? std::string{"no reason reported"} : bind_error));
                    continue;
                }
            }
            if (pass_iface != nullptr) {
                const auto* binder = static_cast<const ext::IGpuPassBinder_v1*>(pass_iface);
                const char* hash = binder->content_hash();
                if (hash == nullptr || hash[0] == '\0') {
                    errors.push_back("runtime extension " + ext_name + " reports an empty pass content hash");
                    continue;
                }
                pass_content_hash = hash;
                if (!binder->bind_passes(staging, bind_error)) {
                    errors.push_back("runtime extension " + ext_name + " failed to register passes: " +
                                     (bind_error.empty() ? std::string{"no reason reported"} : bind_error));
                    continue;
                }
            }
        } catch (const std::exception& e) {
            errors.push_back("runtime extension " + ext_name + " threw an exception while binding: " + e.what());
            continue;
        } catch (...) {
            errors.push_back("runtime extension " + ext_name + " threw an unknown exception while binding");
            continue;
        }

        // Cross-extension conflicts are checked before anything is merged.
        std::string conflict;
        for (const auto& kernel : staging.kernels) {
            if (registry->m_by_type.count(kernel.op_type)) {
                conflict = std::string("operation type '") + kernel.op_type.name + "' is already registered by another extension";
                break;
            }
            if (registry->m_by_id.count(kernel.provider_id)) {
                conflict = "provider id '" + kernel.provider_id + "' is already registered by another extension";
                break;
            }
        }
        if (conflict.empty()) {
            for (const auto& pass : staging.passes) {
                const auto clash = std::find_if(registry->m_passes.begin(), registry->m_passes.end(), [&pass](const RegisteredPass& committed) {
                    return committed.name == pass.name;
                });
                if (clash != registry->m_passes.end()) {
                    conflict = "pass '" + pass.name + "' is already registered by another extension";
                    break;
                }
            }
        }
        if (!conflict.empty()) {
            errors.push_back("runtime extension " + ext_name + " conflicts with an already bound extension: " + conflict);
            continue;
        }

        // Commit: both tables and the owner list are only appended here, after every check passed.
        for (auto& kernel : staging.kernels) {
            registry->m_by_id.emplace(kernel.provider_id, kernel.provider);
            registry->m_by_type.emplace(kernel.op_type, std::move(kernel.provider));
        }
        for (auto& pass : staging.passes) {
            registry->m_passes.push_back({pass_content_hash, pass.name, pass.stage, std::move(pass.register_fn)});
        }
        registry->m_owners.push_back(ext);
    }

    if (!errors.empty()) {
        if (error != nullptr) {
            std::string joined;
            for (const auto& e : errors) {
                joined += (joined.empty() ? "" : "; ") + e;
            }
            *error = joined;
        }
        // No partial residue: a registry that bound only some extensions is never handed out.
        return nullptr;
    }
    if (registry->m_owners.empty()) {
        return nullptr;
    }
    return registry;
}

std::string GpuExtensionRegistry::pass_fingerprint() const {
    if (m_passes.empty()) {
        return {};
    }
    // FNV-1a (64 bit): stable across runs and platforms, unlike std::hash.
    uint64_t hash = 14695981039346656037ull;
    const auto mix_byte = [&hash](unsigned char c) {
        hash ^= c;
        hash *= 1099511628211ull;
    };
    const auto mix = [&mix_byte](const std::string& s) {
        for (const unsigned char c : s) {
            mix_byte(c);
        }
        // '\0' termination of every component prevents "ab" + "c" colliding with "a" + "bc".
        mix_byte('\0');
    };
    // Registration order is the execution order: reordering the passes changes the fingerprint.
    for (const auto& pass : m_passes) {
        mix(pass.ext_hash);
        mix(pass.name);
        // The stage selects where the pass runs: moving a pass between stages must invalidate the cache too.
        mix_byte(static_cast<uint8_t>(pass.stage));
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
    for (const auto& pass : m_passes) {
        if (pass.stage == stage) {
            pass.fn(manager, ctx);
            any = true;
        }
    }
    return any;
}

}  // namespace ov::intel_gpu
