// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UT-DUP: the GPU extension registry binds the same runtime extension once, however many times it reaches the Core, and
// still reports real conflicts. No GPU device is used: the extensions are in-process mocks.

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "intel_gpu/runtime/extension_registry.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "openvino/runtime/extension/kernel_provider_extension.hpp"

namespace {

using namespace ov::intel_gpu::ext;
using ov::intel_gpu::GpuExtensionRegistry;

class NamedProvider final : public IGpuKernelProvider {
public:
    explicit NamedProvider(std::string id) : m_id(std::move(id)) {}
    std::string provider_id() const override {
        return m_id;
    }
    std::string content_hash() const override {
        return "hash:" + m_id;
    }
    bool validate(const NodeView&) const override {
        return true;
    }
    std::vector<TensorDesc> infer_outputs(const NodeView&) const override {
        return {};
    }
    std::vector<StageSpec> make_stages(const NodeView&) const override {
        return {};
    }
    void dispatch(uint32_t, const RuntimeView&, DispatchSpec&) const override {}

private:
    std::string m_id;
};

struct Counters {
    int bind_kernels = 0;
    int bind_passes = 0;
    int content_id = 0;
    int passes_registered = 0;  // incremented by every pass callback run by register_passes()
};

// Registers one provider (for the operation type `op_name`) and one pass.
class MockBinder final : public IGpuExtensionBinder_v1 {
public:
    MockBinder(std::string content_id, std::string provider_id, std::string op_name, std::string pass_name, Counters& counters)
        : m_content_id(std::move(content_id)),
          m_provider_id(std::move(provider_id)),
          m_op_name(std::move(op_name)),
          m_pass_name(std::move(pass_name)),
          m_counters(counters) {}

    bool bind_kernels(IGpuKernelRegistry& registry) const override {
        ++m_counters.bind_kernels;
        return !m_fail_kernels && registry.register_provider(ov::DiscreteTypeInfo{m_op_name.c_str(), "test"}, std::make_shared<NamedProvider>(m_provider_id));
    }
    bool bind_passes(IGpuPassRegistry& registry) const override {
        ++m_counters.bind_passes;
        auto* counters = &m_counters;
        return registry.register_pass(m_pass_name, GpuPassStage::PRE_GPU_TRANSFORMATIONS, [counters](ov::pass::Manager&, const GpuPassContext&) {
            ++counters->passes_registered;
        });
    }
    std::string content_id() const override {
        ++m_counters.content_id;
        return m_content_id;
    }

    bool m_fail_kernels = false;

private:
    std::string m_content_id, m_provider_id, m_op_name, m_pass_name;
    Counters& m_counters;
};

// Version 2 binder: answers for every binder interface version.
class MockExtension final : public ov::KernelProviderExtension {
public:
    MockExtension(std::string content_id, std::string provider_id, std::string op_name, std::string pass_name, Counters& counters)
        : binder(std::move(content_id), std::move(provider_id), std::move(op_name), std::move(pass_name), counters) {}
    const char* get_target_device() const noexcept override {
        return "GPU";
    }
    const void* query_interface(const char* interface_id, uint32_t version) const noexcept override {
        if (interface_id && std::string(interface_id) == kGpuExtensionBinderV1Id && version >= kGpuExtensionBinderV1BaseVersion && version <= max_version) {
            return static_cast<const IGpuExtensionBinder_v1*>(&binder);
        }
        return nullptr;
    }
    MockBinder binder;
    uint32_t max_version = kGpuExtensionBinderV1Version;
};

int run_registered_passes(const GpuExtensionRegistry::Ptr& registry, Counters& counters) {
    counters.passes_registered = 0;
    ov::pass::Manager manager;
    registry->register_passes(GpuPassStage::PRE_GPU_TRANSFORMATIONS, manager, GpuPassContext{});
    return counters.passes_registered;
}

}  // namespace

// The same extension twice (same content id): bound once, no error, one provider, the pass is registered once.
TEST(extension_registry_dedup, same_content_id_is_bound_once) {
    Counters first, second;
    auto a = std::make_shared<MockExtension>("lib:1:abc", "Op@ve1", "Op", "pass.Op", first);
    auto b = std::make_shared<MockExtension>("lib:1:abc", "Op@ve1", "Op", "pass.Op", second);

    const auto registry = GpuExtensionRegistry::create({a, b});
    ASSERT_NE(registry, nullptr);
    EXPECT_TRUE(registry->errors().empty()) << registry->errors_to_string();
    EXPECT_NE(registry->find_provider(std::string("Op@ve1")), nullptr);
    EXPECT_EQ(first.bind_kernels, 1);
    EXPECT_EQ(first.bind_passes, 1);
    EXPECT_EQ(second.bind_kernels, 0);
    EXPECT_EQ(second.bind_passes, 0);
    EXPECT_EQ(run_registered_passes(registry, first), 1);
}

// Different content, the same provider id: a real conflict.
TEST(extension_registry_dedup, different_content_same_provider_id_is_an_error) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("lib:1:abc", "Op@ve1", "OpA", "pass.A", c1);
    auto b = std::make_shared<MockExtension>("lib:1:def", "Op@ve1", "OpB", "pass.B", c2);

    const auto registry = GpuExtensionRegistry::create({a, b});
    ASSERT_NE(registry, nullptr);
    EXPECT_FALSE(registry->errors().empty());
    EXPECT_EQ(c2.bind_kernels, 1);
}

// Different content, the same pass name: a real conflict.
TEST(extension_registry_dedup, different_content_same_pass_name_is_an_error) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("lib:1:abc", "OpA@ve1", "OpA", "pass.same", c1);
    auto b = std::make_shared<MockExtension>("lib:1:def", "OpB@ve1", "OpB", "pass.same", c2);

    const auto registry = GpuExtensionRegistry::create({a, b});
    ASSERT_NE(registry, nullptr);
    EXPECT_FALSE(registry->errors().empty());
    EXPECT_EQ(c2.bind_passes, 1);
}

// An empty content id opts out of the deduplication: the behaviour of an SPI without content_id().
TEST(extension_registry_dedup, empty_content_id_is_not_deduplicated) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("", "Op@ve1", "Op", "pass.Op", c1);
    auto b = std::make_shared<MockExtension>("", "Op@ve1", "Op", "pass.Op", c2);

    const auto registry = GpuExtensionRegistry::create({a, b});
    ASSERT_NE(registry, nullptr);
    EXPECT_FALSE(registry->errors().empty());
    EXPECT_EQ(c2.bind_kernels, 1);
}

// The first binder fails and the second one is identical: the error is reported once, not twice.
TEST(extension_registry_dedup, failed_binder_error_is_reported_once) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("lib:1:abc", "Op@ve1", "Op", "pass.Op", c1);
    auto b = std::make_shared<MockExtension>("lib:1:abc", "Op@ve1", "Op", "pass.Op", c2);
    a->binder.m_fail_kernels = true;

    const auto registry = GpuExtensionRegistry::create({a, b});
    ASSERT_NE(registry, nullptr);
    EXPECT_EQ(registry->errors().size(), 1u) << registry->errors_to_string();
    EXPECT_EQ(c2.bind_kernels, 0);
}

// A binder built for the base interface version (no content_id()) is still bound; its content_id() is never called.
TEST(extension_registry_dedup, base_version_binder_is_bound_without_content_id) {
    Counters c1;
    auto a = std::make_shared<MockExtension>("lib:1:abc", "Op@ve1", "Op", "pass.Op", c1);
    a->max_version = kGpuExtensionBinderV1BaseVersion;

    const auto registry = GpuExtensionRegistry::create({a});
    ASSERT_NE(registry, nullptr);
    EXPECT_TRUE(registry->errors().empty()) << registry->errors_to_string();
    EXPECT_NE(registry->find_provider(std::string("Op@ve1")), nullptr);
    EXPECT_EQ(c1.content_id, 0);
}

// Two base version binders of the same extension are not deduplicated: they conflict, as before content_id() existed.
TEST(extension_registry_dedup, base_version_binders_are_not_deduplicated) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("lib:1:abc", "Op@ve1", "Op", "pass.Op", c1);
    auto b = std::make_shared<MockExtension>("lib:1:abc", "Op@ve1", "Op", "pass.Op", c2);
    a->max_version = kGpuExtensionBinderV1BaseVersion;
    b->max_version = kGpuExtensionBinderV1BaseVersion;

    const auto registry = GpuExtensionRegistry::create({a, b});
    ASSERT_NE(registry, nullptr);
    EXPECT_FALSE(registry->errors().empty());
}

// Different extensions with different content coexist.
TEST(extension_registry_dedup, different_extensions_coexist) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("lib:1:abc", "OpA@ve1", "OpA", "pass.A", c1);
    auto b = std::make_shared<MockExtension>("lib:1:def", "OpB@ve1", "OpB", "pass.B", c2);

    const auto registry = GpuExtensionRegistry::create({a, b});
    ASSERT_NE(registry, nullptr);
    EXPECT_TRUE(registry->errors().empty()) << registry->errors_to_string();
    EXPECT_NE(registry->find_provider(std::string("OpA@ve1")), nullptr);
    EXPECT_NE(registry->find_provider(std::string("OpB@ve1")), nullptr);
    // each extension registers its own pass, counted in its own counters
    run_registered_passes(registry, c1);
    EXPECT_EQ(c1.passes_registered, 1);
    EXPECT_EQ(c2.passes_registered, 1);
}

// No interface at all: recorded, not thrown.
TEST(extension_registry_dedup, missing_binder_interface_is_recorded) {
    Counters c1;
    auto a = std::make_shared<MockExtension>("lib:1:abc", "Op@ve1", "Op", "pass.Op", c1);
    a->max_version = 0;  // answers for no version

    const auto registry = GpuExtensionRegistry::create({a});
    ASSERT_NE(registry, nullptr);
    EXPECT_FALSE(registry->errors().empty());
}
