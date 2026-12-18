// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UT-REG: the GPU extension registry reports real conflicts (the same provider id or pass name registered twice),
// records binder failures without throwing, and exposes a fingerprint of everything that is bound. No GPU device is
// used: the extensions are in-process mocks.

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
    NamedProvider(std::string id, std::string salt) : m_id(std::move(id)), m_salt(std::move(salt)) {}
    std::string provider_id() const override {
        return m_id;
    }
    std::string content_hash() const override {
        return "hash:" + m_id + m_salt;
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
    std::string m_id, m_salt;
};

struct Counters {
    int bind_kernels = 0;
    int bind_passes = 0;
    int passes_registered = 0;  // incremented by every pass callback run by register_passes()
};

// Registers one provider (for the operation type `op_name`) and one pass.
class MockBinder final : public IGpuExtensionBinder_v1 {
public:
    MockBinder(std::string provider_id, std::string op_name, std::string pass_name, std::string salt, Counters& counters)
        : m_provider_id(std::move(provider_id)),
          m_op_name(std::move(op_name)),
          m_pass_name(std::move(pass_name)),
          m_salt(std::move(salt)),
          m_counters(counters) {}

    bool bind_kernels(IGpuKernelRegistry& registry) const override {
        ++m_counters.bind_kernels;
        return !m_fail_kernels &&
               registry.register_provider(ov::DiscreteTypeInfo{m_op_name.c_str(), "test"}, std::make_shared<NamedProvider>(m_provider_id, m_salt));
    }
    bool bind_passes(IGpuPassRegistry& registry) const override {
        ++m_counters.bind_passes;
        auto* counters = &m_counters;
        return registry.register_pass(m_pass_name, GpuPassStage::PRE_GPU_TRANSFORMATIONS, [counters](ov::pass::Manager&, const GpuPassContext&) {
            ++counters->passes_registered;
        });
    }

    bool m_fail_kernels = false;

private:
    std::string m_provider_id, m_op_name, m_pass_name, m_salt;
    Counters& m_counters;
};

class MockExtension final : public ov::KernelProviderExtension {
public:
    MockExtension(std::string provider_id, std::string op_name, std::string pass_name, Counters& counters, std::string salt = "")
        : binder(std::move(provider_id), std::move(op_name), std::move(pass_name), std::move(salt), counters) {}
    const char* get_target_device() const noexcept override {
        return "GPU";
    }
    const void* query_interface(const char* interface_id, uint32_t version) const noexcept override {
        if (provide_binder && interface_id && std::string(interface_id) == kGpuExtensionBinderV1Id && version == kGpuExtensionBinderV1Version) {
            return static_cast<const IGpuExtensionBinder_v1*>(&binder);
        }
        return nullptr;
    }
    MockBinder binder;
    bool provide_binder = true;
};

int run_registered_passes(const GpuExtensionRegistry::Ptr& registry, Counters& counters) {
    counters.passes_registered = 0;
    ov::pass::Manager manager;
    registry->register_passes(GpuPassStage::PRE_GPU_TRANSFORMATIONS, manager, GpuPassContext{});
    return counters.passes_registered;
}

}  // namespace

// The same provider id registered by two extensions: a real conflict, reported and not thrown.
TEST(extension_registry, same_provider_id_is_an_error) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("Op@ve1", "OpA", "pass.A", c1);
    auto b = std::make_shared<MockExtension>("Op@ve1", "OpB", "pass.B", c2);

    const auto registry = GpuExtensionRegistry::create({a, b});
    ASSERT_NE(registry, nullptr);
    EXPECT_FALSE(registry->errors().empty());
    EXPECT_EQ(c2.bind_kernels, 1);
}

// The same pass name registered by two extensions: a real conflict.
TEST(extension_registry, same_pass_name_is_an_error) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", "pass.same", c1);
    auto b = std::make_shared<MockExtension>("OpB@ve1", "OpB", "pass.same", c2);

    const auto registry = GpuExtensionRegistry::create({a, b});
    ASSERT_NE(registry, nullptr);
    EXPECT_FALSE(registry->errors().empty());
    EXPECT_EQ(c2.bind_passes, 1);
}

// A failing binder is recorded once; the other extensions are still bound.
TEST(extension_registry, failed_binder_error_is_recorded_once) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", "pass.A", c1);
    auto b = std::make_shared<MockExtension>("OpB@ve1", "OpB", "pass.B", c2);
    a->binder.m_fail_kernels = true;

    const auto registry = GpuExtensionRegistry::create({a, b});
    ASSERT_NE(registry, nullptr);
    EXPECT_EQ(registry->errors().size(), 1u) << registry->errors_to_string();
    EXPECT_NE(registry->find_provider(std::string("OpB@ve1")), nullptr);
}

// Different extensions coexist.
TEST(extension_registry, different_extensions_coexist) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", "pass.A", c1);
    auto b = std::make_shared<MockExtension>("OpB@ve1", "OpB", "pass.B", c2);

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
TEST(extension_registry, missing_binder_interface_is_recorded) {
    Counters c1;
    auto a = std::make_shared<MockExtension>("Op@ve1", "Op", "pass.Op", c1);
    a->provide_binder = false;

    const auto registry = GpuExtensionRegistry::create({a});
    ASSERT_NE(registry, nullptr);
    EXPECT_FALSE(registry->errors().empty());
}

// The fingerprint is empty when nothing is bound.
TEST(extension_registry, fingerprint_is_empty_without_bound_extensions) {
    Counters c1;
    auto a = std::make_shared<MockExtension>("Op@ve1", "Op", "pass.Op", c1);
    a->provide_binder = false;

    const auto registry = GpuExtensionRegistry::create({a});
    ASSERT_NE(registry, nullptr);
    EXPECT_TRUE(registry->fingerprint().empty());
}

// The fingerprint is stable and does not depend on the order in which extensions are added.
TEST(extension_registry, fingerprint_is_stable_and_order_independent) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", "pass.A", c1);
    auto b = std::make_shared<MockExtension>("OpB@ve1", "OpB", "pass.B", c2);

    const auto first = GpuExtensionRegistry::create({a, b});
    const auto second = GpuExtensionRegistry::create({b, a});
    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);
    EXPECT_FALSE(first->fingerprint().empty());
    EXPECT_EQ(first->fingerprint(), second->fingerprint());
    EXPECT_EQ(first->fingerprint(), GpuExtensionRegistry::create({a, b})->fingerprint());
}

// The model cache key must change when the logic of a provider (its content hash) changes ...
TEST(extension_registry, fingerprint_changes_with_provider_content_hash) {
    Counters c1, c2;
    auto v1 = std::make_shared<MockExtension>("Op@ve1", "Op", "pass.Op", c1, "v1");
    auto v2 = std::make_shared<MockExtension>("Op@ve1", "Op", "pass.Op", c2, "v2");

    EXPECT_NE(GpuExtensionRegistry::create({v1})->fingerprint(), GpuExtensionRegistry::create({v2})->fingerprint());
}

// ... or when the set of passes changes.
TEST(extension_registry, fingerprint_changes_with_pass_set) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("Op@ve1", "Op", "pass.one", c1);
    auto b = std::make_shared<MockExtension>("Op@ve1", "Op", "pass.two", c2);

    EXPECT_NE(GpuExtensionRegistry::create({a})->fingerprint(), GpuExtensionRegistry::create({b})->fingerprint());
}
