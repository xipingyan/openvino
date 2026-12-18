// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UT-REG: the GPU extension registry binds extensions transactionally: a conflict or a failing binder rejects the whole
// extension (no partial residue, R30-7) and the registry is not handed out. The pass fingerprint follows the actual
// execution order. No GPU device is used: the extensions are in-process mocks.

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

// Registers `n_passes` passes (named `pass_prefix` + index) and one provider (for the operation type `op_name`).
class MockKernelBinder final : public IGpuKernelBinder_v1 {
public:
    MockKernelBinder(std::string provider_id, std::string op_name, std::string salt, Counters& counters)
        : m_provider_id(std::move(provider_id)), m_op_name(std::move(op_name)), m_salt(std::move(salt)), m_counters(counters) {}

    bool bind_kernels(IGpuKernelRegistry& registry, std::string& error) const override {
        ++m_counters.bind_kernels;
        if (fail_after_provider) {
            // Commits one provider, then fails: the registry must not keep it.
            registry.register_provider(ov::DiscreteTypeInfo{m_op_name.c_str(), "test"},
                                       std::make_shared<NamedProvider>(m_provider_id, m_salt),
                                       error);
            error = "injected kernel binding failure";
            return false;
        }
        return registry.register_provider(ov::DiscreteTypeInfo{m_op_name.c_str(), "test"},
                                          std::make_shared<NamedProvider>(m_provider_id, m_salt),
                                          error);
    }

    bool fail_after_provider = false;

private:
    std::string m_provider_id, m_op_name, m_salt;
    Counters& m_counters;
};

class MockPassBinder final : public IGpuPassBinder_v1 {
public:
    MockPassBinder(std::vector<std::string> pass_names, std::string content_hash, Counters& counters)
        : m_pass_names(std::move(pass_names)), m_content_hash(std::move(content_hash)), m_counters(counters) {}

    const char* content_hash() const noexcept override {
        return m_content_hash.c_str();
    }

    bool bind_passes(IGpuPassRegistry& registry, std::string& error) const override {
        ++m_counters.bind_passes;
        auto* counters = &m_counters;
        for (const auto& name : m_pass_names) {
            const bool ok = registry.register_pass(
                GpuPassDescriptor{name,
                                  GpuPassStage::PRE_GPU_TRANSFORMATIONS,
                                  [counters](ov::pass::Manager&, const GpuPassContext&) {
                                      ++counters->passes_registered;
                                  }},
                error);
            if (!ok) {
                return false;
            }
        }
        if (fail_after_passes) {
            error = "injected pass binding failure";
            return false;
        }
        return true;
    }

    bool fail_after_passes = false;

private:
    std::vector<std::string> m_pass_names;
    std::string m_content_hash;
    Counters& m_counters;
};

class MockExtension final : public ov::KernelProviderExtension {
public:
    MockExtension(std::string provider_id, std::string op_name, std::vector<std::string> pass_names, Counters& counters, std::string salt = "")
        : kernel_binder(std::move(provider_id), std::move(op_name), std::move(salt), counters),
          pass_binder(std::move(pass_names), "content:" + std::move(salt), counters) {}
    const char* get_target_device() const noexcept override {
        return "GPU";
    }
    const void* query_interface(const char* interface_id) const noexcept override {
        if (interface_id == nullptr) {
            return nullptr;
        }
        if (provide_kernels && std::string(interface_id) == kGpuKernelBinderV1Id) {
            return static_cast<const IGpuKernelBinder_v1*>(&kernel_binder);
        }
        if (provide_passes && std::string(interface_id) == kGpuPassBinderV1Id) {
            return static_cast<const IGpuPassBinder_v1*>(&pass_binder);
        }
        return nullptr;
    }
    MockKernelBinder kernel_binder;
    MockPassBinder pass_binder;
    bool provide_kernels = true;
    bool provide_passes = true;
};

int run_registered_passes(const GpuExtensionRegistry::Ptr& registry, Counters& counters) {
    counters.passes_registered = 0;
    ov::pass::Manager manager;
    registry->register_passes(GpuPassStage::PRE_GPU_TRANSFORMATIONS, manager, GpuPassContext{});
    return counters.passes_registered;
}

}  // namespace

// No extension at all: there is nothing to bind and no error.
TEST(extension_registry, no_extensions_means_no_registry) {
    std::string error = "untouched";
    EXPECT_EQ(GpuExtensionRegistry::create({}, &error), nullptr);
    EXPECT_EQ(error, "untouched");
}

// The same provider id registered by two extensions: the second extension is rejected and leaves nothing behind.
TEST(extension_registry, same_provider_id_rejects_the_extension) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("Op@ve1", "OpA", std::vector<std::string>{"pass.A"}, c1);
    auto b = std::make_shared<MockExtension>("Op@ve1", "OpB", std::vector<std::string>{"pass.B"}, c2);

    std::string error;
    EXPECT_EQ(GpuExtensionRegistry::create({a, b}, &error), nullptr);
    EXPECT_NE(error.find("Op@ve1"), std::string::npos) << error;
    EXPECT_EQ(c2.bind_kernels, 1);
}

// The same pass name registered by two extensions: the second extension is rejected together with its kernels.
TEST(extension_registry, same_pass_name_rejects_the_extension) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.same"}, c1);
    auto b = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{"pass.same"}, c2);

    std::string error;
    EXPECT_EQ(GpuExtensionRegistry::create({a, b}, &error), nullptr);
    EXPECT_NE(error.find("pass.same"), std::string::npos) << error;
    EXPECT_EQ(c2.bind_passes, 1);
}

// R30-7: a binder that fails after registering entries leaves no partial residue - the registry is not created at all.
TEST(extension_registry, failing_binder_leaves_no_partial_residue) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.A"}, c1);
    auto b = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{"pass.B"}, c2);
    a->kernel_binder.fail_after_provider = true;

    std::string error;
    EXPECT_EQ(GpuExtensionRegistry::create({a, b}, &error), nullptr);
    EXPECT_NE(error.find("OpB@ve1"), std::string::npos) << error;
    EXPECT_NE(error.find("OpA@ve1"), std::string::npos) << error;

    // Without the failing extension the same set binds, so the rejection above is not a false positive.
    auto healthy = GpuExtensionRegistry::create({b});
    ASSERT_NE(healthy, nullptr);
    EXPECT_NE(healthy->find_provider(std::string("OpB@ve1")), nullptr);
    EXPECT_NE(healthy->find_provider(std::string("OpA@ve1")), nullptr) << "a rejected extension must not be bound";
}

// R30-7: a pass binder that fails after registering a pass discards that pass and the kernels of the same extension.
TEST(extension_registry, failing_pass_binder_discards_passes_and_kernels) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.A"}, c1);
    auto b = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{"pass.B"}, c2);
    b->pass_binder.fail_after_passes = true;

    std::string error;
    EXPECT_EQ(GpuExtensionRegistry::create({a, b}, &error), nullptr);
    EXPECT_NE(error.find("pass"), std::string::npos) << error;

    auto healthy = GpuExtensionRegistry::create({a});
    ASSERT_NE(healthy, nullptr);
    EXPECT_TRUE(healthy->has_passes());
    EXPECT_EQ(run_registered_passes(healthy, c1), 1);
    // The rejected extension left no provider behind: its op type is unknown to the healthy registry.
    EXPECT_EQ(healthy->find_provider(std::string("OpB@ve1")), nullptr);
}

// A duplicate inside one extension is rejected before anything is committed.
TEST(extension_registry, duplicate_inside_one_extension_is_rejected) {
    Counters c1;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.dup", "pass.dup"}, c1);

    std::string error;
    EXPECT_EQ(GpuExtensionRegistry::create({a}, &error), nullptr);
    EXPECT_NE(error.find("pass.dup"), std::string::npos) << error;
}

// Different extensions coexist.
TEST(extension_registry, different_extensions_coexist) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.A"}, c1);
    auto b = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{"pass.B"}, c2);

    std::string error;
    const auto registry = GpuExtensionRegistry::create({a, b}, &error);
    ASSERT_NE(registry, nullptr) << error;
    EXPECT_TRUE(error.empty());
    EXPECT_NE(registry->find_provider(std::string("OpA@ve1")), nullptr);
    EXPECT_NE(registry->find_provider(std::string("OpB@ve1")), nullptr);
    // each extension registers its own pass, counted in its own counters
    run_registered_passes(registry, c1);
    EXPECT_EQ(c1.passes_registered, 1);
    EXPECT_EQ(c2.passes_registered, 1);
}

// An extension that provides neither capability interface is an error.
TEST(extension_registry, extension_without_any_interface_is_an_error) {
    Counters c1;
    auto a = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{"pass.Op"}, c1);
    a->provide_kernels = false;
    a->provide_passes = false;

    std::string error;
    EXPECT_EQ(GpuExtensionRegistry::create({a}, &error), nullptr);
    EXPECT_NE(error.find(kGpuKernelBinderV1Id), std::string::npos) << error;
    EXPECT_NE(error.find(kGpuPassBinderV1Id), std::string::npos) << error;
}

// A kernel-only extension is valid and needs no pass hash.
TEST(extension_registry, kernel_only_extension_is_valid) {
    Counters c1;
    auto a = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{}, c1);
    a->provide_passes = false;

    std::string error;
    const auto registry = GpuExtensionRegistry::create({a}, &error);
    ASSERT_NE(registry, nullptr) << error;
    EXPECT_NE(registry->find_provider(std::string("Op@ve1")), nullptr);
    EXPECT_TRUE(registry->pass_fingerprint().empty());
}

// An empty content hash would make the pass fingerprint meaningless: the extension is rejected.
TEST(extension_registry, empty_pass_content_hash_is_an_error) {
    // MockPassBinder reports "content:" + salt, which is never empty: a dedicated extension reports "".
    class EmptyHashExtension final : public ov::KernelProviderExtension {
    public:
        const char* get_target_device() const noexcept override {
            return "GPU";
        }
        const void* query_interface(const char* interface_id) const noexcept override {
            if (interface_id && std::string(interface_id) == kGpuPassBinderV1Id) {
                return static_cast<const IGpuPassBinder_v1*>(&binder);
            }
            return nullptr;
        }
        struct Binder final : IGpuPassBinder_v1 {
            const char* content_hash() const noexcept override {
                return "";
            }
            bool bind_passes(IGpuPassRegistry&, std::string&) const override {
                return true;
            }
        } binder;
    };
    std::string error;
    EXPECT_EQ(GpuExtensionRegistry::create({std::make_shared<EmptyHashExtension>()}, &error), nullptr);
    EXPECT_NE(error.find("hash"), std::string::npos) << error;
}

// The pass fingerprint is empty when no pass is bound.
TEST(extension_registry, pass_fingerprint_is_empty_without_passes) {
    Counters c1;
    auto a = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{}, c1);
    a->provide_passes = false;
    const auto registry = GpuExtensionRegistry::create({a});
    ASSERT_NE(registry, nullptr);
    EXPECT_TRUE(registry->pass_fingerprint().empty());
}

// The fingerprint follows the actual execution order: extension load order first ...
TEST(extension_registry, pass_fingerprint_depends_on_extension_order) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.A"}, c1, "a");
    auto b = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{"pass.B"}, c2, "b");

    const auto first = GpuExtensionRegistry::create({a, b});
    const auto second = GpuExtensionRegistry::create({b, a});
    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);
    EXPECT_FALSE(first->pass_fingerprint().empty());
    EXPECT_EQ(first->pass_fingerprint().size(), 16u);
    // F11: a model compiled with P1 -> P2 must not be served for P2 -> P1.
    EXPECT_NE(first->pass_fingerprint(), second->pass_fingerprint());
    EXPECT_EQ(first->pass_fingerprint(), GpuExtensionRegistry::create({a, b})->pass_fingerprint());
}

// ... and the intra-extension registration order second.
TEST(extension_registry, pass_fingerprint_depends_on_registration_order) {
    Counters c1, c2;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.1", "pass.2"}, c1, "x");
    auto b = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{"pass.2", "pass.1"}, c2, "x");

    const auto first = GpuExtensionRegistry::create({a});
    const auto second = GpuExtensionRegistry::create({b});
    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);
    EXPECT_NE(first->pass_fingerprint(), second->pass_fingerprint());
}

// The fingerprint changes with the pass content hash and with the pass set.
TEST(extension_registry, pass_fingerprint_changes_with_content_hash_and_pass_set) {
    Counters c1, c2, c3, c4;
    auto v1 = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{"pass.Op"}, c1, "v1");
    auto v2 = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{"pass.Op"}, c2, "v2");
    auto other = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{"pass.Other"}, c3, "v1");
    auto more = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{"pass.Op", "pass.More"}, c4, "v1");

    const auto r1 = GpuExtensionRegistry::create({v1});
    const auto r2 = GpuExtensionRegistry::create({v2});
    const auto r3 = GpuExtensionRegistry::create({other});
    const auto r4 = GpuExtensionRegistry::create({more});
    ASSERT_TRUE(r1 && r2 && r3 && r4);
    EXPECT_NE(r1->pass_fingerprint(), r2->pass_fingerprint());
    EXPECT_NE(r1->pass_fingerprint(), r3->pass_fingerprint());
    EXPECT_NE(r1->pass_fingerprint(), r4->pass_fingerprint());
}

// The tuple encoding is unambiguous: the pass sequence ("ab", "c") must not hash like ("a", "bc").
TEST(extension_registry, pass_fingerprint_has_no_concatenation_collision) {
    Counters c1, c2;
    auto ab_c = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"ab", "c"}, c1, "");
    auto a_bc = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{"a", "bc"}, c2, "");
    const auto first = GpuExtensionRegistry::create({ab_c});
    const auto second = GpuExtensionRegistry::create({a_bc});
    ASSERT_TRUE(first && second);
    EXPECT_NE(first->pass_fingerprint(), second->pass_fingerprint());
}
