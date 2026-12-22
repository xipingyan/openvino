// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/runtime/extension_registry.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <set>
#include <tuple>
#include <unordered_set>

#include "openvino/core/except.hpp"
#include "openvino/core/so_extension.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "openvino/pass/manager.hpp"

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

void validate_extension_registry(const cldnn::ExecutionConfig& config, const ExtensionContext& ext_ctx) {
    if (config.get_enable_runtime_extension_passes() && !ext_ctx.error.empty()) {
        OPENVINO_THROW("[GPU] Runtime extension passes are enabled (ENABLE_RUNTIME_EXTENSION_PASSES) but binding failed: ",
                       ext_ctx.error);
    }
}

namespace {

struct StagedKernel {
    ov::DiscreteTypeInfo op_type;
    std::shared_ptr<const ext::IGpuKernelProvider> provider;
    std::string provider_id;
};

/**
 * @brief Per-extension staging area handed to GpuExtension::bind(): it only records the entries of one extension.
 * Nothing reaches the registry unless the whole extension is committed.
 */
class Staging final : public ext::IGpuExtensionRegistry {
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

/// @brief Binds one extension into `staging`. Returns an empty string on success, otherwise why it cannot be committed.
std::string bind_extension(const ext::GpuExtension& extension, Staging& staging) {
    // Binding is foreign code: an exception thrown by it is reported as an error and never escapes create().
    try {
        std::string bind_error;
        if (!extension.bind(staging, bind_error)) {
            return "failed to register kernel providers or passes: " + (bind_error.empty() ? "no reason reported" : bind_error);
        }
        const char* hash = extension.content_hash();
        if (!staging.passes.empty() && (hash == nullptr || hash[0] == '\0')) {
            return "registers passes but reports an empty content hash";
        }
        return {};
    } catch (const std::exception& e) {
        return std::string("threw an exception while binding: ") + e.what();
    } catch (...) {
        return "threw an unknown exception while binding";
    }
}

}  // namespace

GpuExtensionRegistry::GpuExtensionRegistry() = default;

GpuExtensionRegistry::Ptr GpuExtensionRegistry::create(const std::vector<ov::Extension::Ptr>& extensions, std::string* error) {
    if (extensions.empty()) {
        return nullptr;
    }
    std::shared_ptr<GpuExtensionRegistry> registry(new GpuExtensionRegistry());
    std::unordered_set<const ov::Extension*> seen_extensions;
    std::vector<std::string> errors;
    // Name of the extension that first registered a key: later claims of the same key are conflicts, also after the key
    // was removed from the registry tables.
    std::map<ov::DiscreteTypeInfo, std::string> type_owners;
    std::map<std::string, std::string> id_owners;
    for (const auto& ext : extensions) {
        auto ext_obj = ext;
        if (auto so_ext = std::dynamic_pointer_cast<ov::detail::SOExtension>(ext_obj)) {
            ext_obj = so_ext->extension();
        }
        // The same extension may be reported more than once (e.g. by the core and by a plugin): bind it only once.
        if (!ext_obj || !seen_extensions.insert(ext_obj.get()).second) {
            continue;
        }
        auto gpu_ext = ov::as_type_ptr<ext::GpuExtension>(ext_obj);
        if (!gpu_ext) {
            continue;
        }
        // Each extension is bound and committed on its own: a failing one is skipped, the healthy ones stay usable.
        const std::string ext_name = gpu_ext->get_type_info().name;

        // Bind into a staging area first: a failing extension must not leave anything behind in the registry.
        Staging staging;
        if (auto bind_error = bind_extension(*gpu_ext, staging); !bind_error.empty()) {
            errors.push_back("runtime extension " + ext_name + " " + bind_error);
            continue;
        }

        // A pass name claimed twice rejects the whole extension: passes are not keyed by an operation.
        const auto pass_clash = std::find_if(staging.passes.begin(), staging.passes.end(), [&registry](const ext::GpuPassDescriptor& pass) {
            return std::any_of(registry->m_passes.begin(), registry->m_passes.end(), [&pass](const RegisteredPass& committed) {
                return committed.name == pass.name;
            });
        });
        if (pass_clash != staging.passes.end()) {
            errors.push_back("runtime extension " + ext_name + " conflicts with an already bound extension: pass '" + pass_clash->name +
                             "' is already registered by another extension");
            continue;
        }

        // Commit. An operation type or provider id that another extension owns is conflicted: it is removed from the
        // tables so that the first loaded extension never wins silently, the other kernels of both extensions stay usable.
        for (auto& kernel : staging.kernels) {
            const auto type_owner = type_owners.find(kernel.op_type);
            const auto id_owner = id_owners.find(kernel.provider_id);
            if (type_owner != type_owners.end()) {
                auto message = std::string("operation type '") + kernel.op_type.name + "' is registered by both runtime extension " + type_owner->second +
                               " and runtime extension " + ext_name;
                registry->m_by_type.erase(kernel.op_type);
                errors.push_back(message);
                registry->m_conflicted_types.emplace(kernel.op_type, std::move(message));
            }
            if (id_owner != id_owners.end()) {
                auto message = "provider id '" + kernel.provider_id + "' is registered by both runtime extension " + id_owner->second +
                               " and runtime extension " + ext_name;
                registry->m_by_id.erase(kernel.provider_id);
                errors.push_back(message);
                registry->m_conflicted_ids.emplace(kernel.provider_id, std::move(message));
            }
            if (type_owner != type_owners.end() || id_owner != id_owners.end()) {
                continue;
            }
            type_owners.emplace(kernel.op_type, ext_name);
            id_owners.emplace(kernel.provider_id, ext_name);
            registry->m_by_id.emplace(kernel.provider_id, kernel.provider);
            registry->m_by_type.emplace(kernel.op_type, std::move(kernel.provider));
        }
        for (auto& pass : staging.passes) {
            registry->m_passes.push_back({gpu_ext->content_hash(), pass.name, pass.stage, pass.priority, std::move(pass.register_fn)});
        }
        registry->m_owners.push_back(ext);
    }

    if (error != nullptr && !errors.empty()) {
        std::string joined;
        for (const auto& e : errors) {
            joined += (joined.empty() ? "" : "; ") + e;
        }
        *error = joined;
    }
    // Only a registry without a single healthy extension is withheld; failures of the others are reported in `error`.
    if (registry->m_owners.empty()) {
        return nullptr;
    }
    // The execution order does not depend on the registration order: (priority, name) is a total order, names are unique.
    std::sort(registry->m_passes.begin(), registry->m_passes.end(), [](const RegisteredPass& a, const RegisteredPass& b) {
        return std::tie(a.priority, a.name) < std::tie(b.priority, b.name);
    });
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
    // The passes are in execution order (priority, name): changing a priority changes the fingerprint.
    for (const auto& pass : m_passes) {
        mix(pass.ext_hash);
        mix(pass.name);
        mix(std::to_string(pass.priority));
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

std::string GpuExtensionRegistry::conflict_error(const ov::DiscreteTypeInfo& op_type) const {
    auto it = m_conflicted_types.find(op_type);
    return it == m_conflicted_types.end() ? std::string{} : it->second;
}

std::string GpuExtensionRegistry::conflict_error(const std::string& provider_id) const {
    auto it = m_conflicted_ids.find(provider_id);
    return it == m_conflicted_ids.end() ? std::string{} : it->second;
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

bool model_has_extension_op(const ov::Model& model, const ExtensionContext& ext_ctx) {
    if (!ext_ctx.registry) {
        return false;
    }
    for (const auto& op : model.get_ops()) {
        if (ext_ctx.registry->find_provider(op->get_type_info())) {
            return true;
        }
        if (const auto multi_subgraph_op = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(op)) {
            for (const auto& body : multi_subgraph_op->get_functions()) {
                if (model_has_extension_op(*body, ext_ctx)) {
                    return true;
                }
            }
        }
    }
    return false;
}

}  // namespace ov::intel_gpu
