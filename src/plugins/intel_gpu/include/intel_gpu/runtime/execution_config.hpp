// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/core/any.hpp"
#include "openvino/runtime/plugin_config.hpp"
#include "intel_gpu/runtime/device_info.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "intel_gpu/runtime/impl_forcing_map_read.hpp"

#include <thread>

namespace ov::intel_gpu {

class GpuExtensionRegistry;

struct ExecutionConfig : public ov::PluginConfig {
    ExecutionConfig();
    ExecutionConfig(std::initializer_list<ov::AnyMap::value_type> values) : ExecutionConfig() { set_property(ov::AnyMap(values)); }
    explicit ExecutionConfig(const ov::AnyMap& properties) : ExecutionConfig() { set_property(properties); }
    explicit ExecutionConfig(const ov::AnyMap::value_type& property) : ExecutionConfig() { set_property(property); }

    // Default operators copy config as is including finalized flag state
    // In case if the config need updates after finalization clone() method shall be used as it resets finalized flag value.
    // That's needed to avoid unexpected options update as we call finalization twice: in transformation pipeline
    // and in cldnn::program c-tor (which is needed to handle unit tests mainly). So this second call may cause unwanted side effects
    // if config is not marked as finalized, which could have easily happened if copy operator reset finalization flag
    ExecutionConfig(const ExecutionConfig& other);
    ExecutionConfig& operator=(const ExecutionConfig& other);
    ExecutionConfig clone() const;

    void finalize(cldnn::engine& engine);
    using ov::PluginConfig::finalize;

    const ov::AnyMap& get_user_properties() const { return m_user_properties; }
    void apply_weightless_options();

    // Snapshot of runtime extensions (kernel providers / plugin passes) available for this compilation.
    // Not a property: it is never serialized and is shared between copies of the config.
    void set_extension_registry(std::shared_ptr<const GpuExtensionRegistry> registry) {
        m_extension_registry = std::move(registry);
    }
    const std::shared_ptr<const GpuExtensionRegistry>& get_extension_registry() const {
        return m_extension_registry;
    }
    // Why the snapshot above failed to bind (empty if binding succeeded or nothing is loaded). It travels with the
    // snapshot so that a compilation that does not reach a provider can still report the root cause.
    void set_extension_registry_error(std::string error) {
        m_extension_registry_error = std::move(error);
    }
    const std::string& get_extension_registry_error() const {
        return m_extension_registry_error;
    }

protected:
    void finalize_impl(const IRemoteContext* context) override;
    void apply_model_specific_options(const IRemoteContext* context, const ov::Model& model) override;
    void apply_rt_info(const IRemoteContext* context, const ov::RTMap& rt_info, bool is_llm, bool is_paged_attention_model, bool has_lora);

    void apply_user_properties(const cldnn::device_info& info);
    void apply_hints(const cldnn::device_info& info);
    void apply_execution_hints(const cldnn::device_info& info);
    void apply_performance_hints(const cldnn::device_info& info);
    void apply_priority_hints(const cldnn::device_info& info);

    #include "intel_gpu/runtime/options.inl"

private:
    std::shared_ptr<const GpuExtensionRegistry> m_extension_registry;
    std::string m_extension_registry_error;
};

}  // namespace ov::intel_gpu

namespace cldnn {
using ov::intel_gpu::ExecutionConfig;
}
