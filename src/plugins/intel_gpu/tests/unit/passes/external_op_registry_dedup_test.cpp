// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UT-REG: the GPU extension registry binds extensions transactionally: a conflict or a failing binder rejects the whole
// extension (no partial residue, R30-7) and the registry is not handed out. The pass fingerprint follows the actual
// execution order. No GPU device is used: the extensions are in-process mocks.

#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#define ov_gpu_getpid _getpid
#else
#include <unistd.h>
#define ov_gpu_getpid getpid
#endif

#include "intel_gpu/plugin/compiled_model.hpp"
#include "intel_gpu/runtime/extension_registry.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "openvino/runtime/extension/kernel_provider_extension.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "test_utils.h"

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
        if (throw_on_bind) {
            throw std::runtime_error("injected kernel binder exception");
        }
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
    bool throw_on_bind = false;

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
        if (throw_on_bind) {
            throw std::runtime_error("injected pass binder exception");
        }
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
    bool throw_on_bind = false;

private:
    std::vector<std::string> m_pass_names;
    std::string m_content_hash;
    Counters& m_counters;
};

class MockExtension final : public ov::KernelProviderExtension {
public:
    MockExtension(std::string provider_id, std::string op_name, std::vector<std::string> pass_names, Counters& counters, std::string salt = "")
        : kernel_binder(std::move(provider_id), std::move(op_name), salt, counters),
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

// A cache directory unique to the process that runs the test, removed on every exit path (RAII): two test runs must never
// share a compiled blob.
struct TempCacheDir {
    explicit TempCacheDir(std::string name)
        : path(std::filesystem::temp_directory_path() / (std::move(name) + "_" + std::to_string(ov_gpu_getpid()))) {
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempCacheDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    TempCacheDir(const TempCacheDir&) = delete;
    TempCacheDir& operator=(const TempCacheDir&) = delete;
    std::filesystem::path path;
};

bool has_gpu(ov::Core& core) {
    for (const auto& device : core.get_available_devices()) {
        if (device.rfind("GPU", 0) == 0) {
            return true;
        }
    }
    return false;
}

std::shared_ptr<ov::Model> make_identity_model() {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1024});
    return std::make_shared<ov::Model>(ov::OutputVector{x}, ov::ParameterVector{x});
}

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
    EXPECT_NE(error.find("injected kernel binding failure"), std::string::npos) << error;

    // Without the failing extension the same set binds, so the rejection above is not a false positive.
    auto healthy = GpuExtensionRegistry::create({b});
    ASSERT_NE(healthy, nullptr);
    EXPECT_NE(healthy->find_provider(std::string("OpB@ve1")), nullptr);
    EXPECT_EQ(healthy->find_provider(std::string("OpA@ve1")), nullptr) << "a rejected extension must not be bound";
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

// Binders are third-party code: an exception thrown by one is caught inside create() and reported as an error, it never
// escapes. The extension is rejected as a whole (kernels included) and a healthy extension still binds on its own.
TEST(extension_registry, throwing_binder_is_caught_and_reported) {
    Counters c1, c2, c3;
    auto kernel_thrower = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.A"}, c1);
    kernel_thrower->kernel_binder.throw_on_bind = true;
    auto pass_thrower = std::make_shared<MockExtension>("OpB@ve1", "OpB", std::vector<std::string>{"pass.B"}, c2);
    pass_thrower->pass_binder.throw_on_bind = true;
    auto healthy = std::make_shared<MockExtension>("OpC@ve1", "OpC", std::vector<std::string>{"pass.C"}, c3);

    GpuExtensionRegistry::Ptr registry;
    std::string error;
    EXPECT_NO_THROW(registry = GpuExtensionRegistry::create({kernel_thrower, healthy}, &error));
    EXPECT_EQ(registry, nullptr);
    EXPECT_NE(error.find("injected kernel binder exception"), std::string::npos) << error;

    error.clear();
    EXPECT_NO_THROW(registry = GpuExtensionRegistry::create({pass_thrower, healthy}, &error));
    EXPECT_EQ(registry, nullptr);
    EXPECT_NE(error.find("injected pass binder exception"), std::string::npos) << error;

    ASSERT_NO_THROW(registry = GpuExtensionRegistry::create({healthy}));
    ASSERT_NE(registry, nullptr);
    EXPECT_NE(registry->find_provider(std::string("OpC@ve1")), nullptr);
}

// The same plain (not SOExtension) extension object reported twice is bound once: no false conflict, healthy registry.
TEST(extension_registry, same_extension_pointer_twice_is_bound_once) {
    Counters c1;
    auto a = std::make_shared<MockExtension>("OpA@ve1", "OpA", std::vector<std::string>{"pass.A"}, c1);

    std::string error;
    const auto registry = GpuExtensionRegistry::create({a, a}, &error);
    ASSERT_NE(registry, nullptr) << error;
    EXPECT_TRUE(error.empty()) << error;
    EXPECT_EQ(c1.bind_kernels, 1);
    EXPECT_EQ(c1.bind_passes, 1);
    EXPECT_NE(registry->find_provider(std::string("OpA@ve1")), nullptr);
    EXPECT_EQ(run_registered_passes(registry, c1), 1);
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

// F11: a blob exported by a compilation with the extension passes is refused by an import that does not use them, and by
// an import whose ordered pass set differs (the same passes registered in the opposite order):
// CompiledModel compares the fingerprint it reads from the blob with the expected one and throws
// GpuPassFingerprintMismatch before any graph is read. Driven through the plugin import path the Core cache path uses.
TEST(extension_registry, pass_fingerprint_change_rejects_the_cached_blob) {
    ov::Core core;
    bool has_gpu = false;
    for (const auto& device : core.get_available_devices()) {
        has_gpu |= device.rfind("GPU", 0) == 0;
    }
    if (!has_gpu) {
        GTEST_SKIP() << "No GPU device available";
    }

    // A pass-providing extension registered in the process: an in-process mock with a non-empty content hash and one PRE
    // pass, so that the pass fingerprint of the registry is genuinely non-empty (without a pass there is nothing to tell
    // one pass set from another and the fingerprint is empty by contract).
    Counters counters;
    auto extension = std::make_shared<MockExtension>(
        "Op@ve1",
        "Op",
        std::vector<std::string>{"pass.first.PRE_GPU_TRANSFORMATIONS", "pass.second.PRE_GPU_TRANSFORMATIONS"},
        counters);
    core.add_extension(extension);

    TempCacheDir cache_dir("ov_gpu_pass_fp");

    // The mock passes are independent of the plugin's own graph: a model with a single Parameter is enough.
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1024});
    auto model = std::make_shared<ov::Model>(ov::OutputVector{x}, ov::ParameterVector{x});
    const ov::AnyMap config{ov::cache_dir(cache_dir.path.string()),
                            ov::hint::inference_precision(ov::element::f32),
                            ov::internal::enable_runtime_extension_passes(true)};

    ASSERT_NE(GpuExtensionRegistry::create({extension}), nullptr);
    const std::string registered_fingerprint = GpuExtensionRegistry::create({extension})->pass_fingerprint();
    ASSERT_FALSE(registered_fingerprint.empty()) << "the mock extension does not make the pass fingerprint non-empty";

    const std::string device = tests::get_engine_gpu_device_name();
    std::stringstream blob;
    {
        auto compiled = core.compile_model(model, device, config);
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
        // The same pass set again: the blob is accepted.
        auto again = core.compile_model(model, device, config);
        EXPECT_TRUE(again.get_property(ov::loaded_from_cache));
        again.export_model(blob);
    }

    // The import that uses the extension passes: the fingerprint of the blob matches, the model is imported.
    {
        std::istringstream in(blob.str());
        EXPECT_NO_THROW(core.import_model(in, device, config));
    }
    // The same blob imported by a compilation that does not use the extension passes: the blob uses layout version 3
    // (with pass fingerprint), whereas the default config expects version 2, so import_model rejects it before any graph
    // is read.
    // Note: ov::Plugin wraps plugin exceptions into ov::Exception across the plugin boundary.
    {
        std::istringstream in(blob.str());
        try {
            core.import_model(in, device, ov::AnyMap{ov::hint::inference_precision(ov::element::f32)});
            ADD_FAILURE() << "a blob of a pass-enabled compilation was imported without the passes";
        } catch (const ov::Exception& e) {
            const std::string msg = e.what();
            EXPECT_NE(msg.find("Unsupported compatibility descriptor version 3"), std::string::npos) << msg;
        }
    }
    // The same blob imported with a pass-providing extension loaded whose passes are registered in the reversed order: the
    // fingerprint of that ordered pass set differs from the one in the blob, so the cache entry is refused as well.
    {
        Counters other_counters;
        auto reversed = std::make_shared<MockExtension>(
            "Op@ve1",
            "Op",
            std::vector<std::string>{"pass.second.PRE_GPU_TRANSFORMATIONS", "pass.first.PRE_GPU_TRANSFORMATIONS"},
            other_counters);
        const auto reversed_registry = GpuExtensionRegistry::create({reversed});
        ASSERT_NE(reversed_registry, nullptr);
        const auto reversed_fingerprint = reversed_registry->pass_fingerprint();
        EXPECT_NE(reversed_fingerprint, registered_fingerprint);
        ov::Core other;
        other.add_extension(reversed);
        std::istringstream in(blob.str());
        try {
            other.import_model(in, device, config);
            ADD_FAILURE() << "a blob with a different pass fingerprint was imported";
        } catch (const ov::Exception& e) {
            const std::string msg = e.what();
            EXPECT_NE(msg.find("pass fingerprint"), std::string::npos) << msg;
            EXPECT_NE(msg.find(reversed_fingerprint), std::string::npos) << msg;
        }
    }

    // The fingerprint is a private field of the blob and not a caching property: the compiled file of the pass-enabled
    // compilation is the only blob in the directory, and the enabled/disabled compilations of the same model share it.
    size_t files = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(cache_dir.path)) {
        files += entry.is_regular_file() ? 1 : 0;
    }
    EXPECT_EQ(files, 1u) << "the pass fingerprint entered the cache key";
}

namespace {

// Serialized blob prefix written by CompiledModel::export_model(): ov::CacheMode, then the magic-guarded compatibility
// descriptor and, only for a version 3 blob, the pass fingerprint. Returns the descriptor layout version, and through
// `pass_fingerprint` the fingerprint that follows the descriptor (left untouched if the blob has none).
uint32_t read_blob_header(const std::string& blob, std::string* pass_fingerprint = nullptr) {
    std::istringstream in(blob);
    ov::CacheMode cache_mode = ov::CacheMode::OPTIMIZE_SPEED;
    in.read(reinterpret_cast<char*>(&cache_mode), sizeof(cache_mode));
    EXPECT_TRUE(in.good()) << "the blob does not start with the cache mode";
    uint64_t magic = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    EXPECT_EQ(magic, ov::intel_gpu::CompiledModel::runtime_requirements_magic) << "the blob has no compatibility descriptor";
    uint32_t version = 0;
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    EXPECT_TRUE(in.good());
    size_t descriptor_size = 0;
    in.read(reinterpret_cast<char*>(&descriptor_size), sizeof(descriptor_size));
    std::string descriptor(descriptor_size, '\0');
    in.read(descriptor.data(), static_cast<std::streamsize>(descriptor_size));
    EXPECT_TRUE(in.good()) << "the blob ends inside the compatibility descriptor";
    if (version != ov::intel_gpu::CompiledModel::runtime_requirements_version && pass_fingerprint != nullptr) {
        size_t fingerprint_size = 0;
        in.read(reinterpret_cast<char*>(&fingerprint_size), sizeof(fingerprint_size));
        std::string fingerprint(fingerprint_size, '\0');
        in.read(fingerprint.data(), static_cast<std::streamsize>(fingerprint_size));
        EXPECT_TRUE(in.good()) << "the blob ends inside the pass fingerprint";
        *pass_fingerprint = fingerprint;
    }
    return version;
}

}  // namespace

// The pass fingerprint must not invalidate the blobs of the models that do not use the extension passes: such a
// compilation keeps writing a v2 blob (the layout every build imports unchanged), while a pass-enabled compilation
// writes a v3 blob carrying the fingerprint of its pass set, which the imports are checked against.
TEST(extension_registry, blob_version_follows_the_extension_passes) {
    ov::Core core;
    bool has_gpu = false;
    for (const auto& device : core.get_available_devices()) {
        has_gpu |= device.rfind("GPU", 0) == 0;
    }
    if (!has_gpu) {
        GTEST_SKIP() << "No GPU device available";
    }

    Counters counters;
    auto extension = std::make_shared<MockExtension>(
        "Op@ve1",
        "Op",
        std::vector<std::string>{"pass.first.PRE_GPU_TRANSFORMATIONS"},
        counters);
    core.add_extension(extension);
    const auto registry = GpuExtensionRegistry::create({extension});
    ASSERT_NE(registry, nullptr);
    const std::string registered_fingerprint = registry->pass_fingerprint();
    ASSERT_FALSE(registered_fingerprint.empty()) << "the mock extension does not make the pass fingerprint non-empty";

    const std::string device = tests::get_engine_gpu_device_name();
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1024});
    auto model = std::make_shared<ov::Model>(ov::OutputVector{x}, ov::ParameterVector{x});
    const ov::AnyMap default_config{ov::hint::inference_precision(ov::element::f32)};
    const ov::AnyMap passes_config{ov::hint::inference_precision(ov::element::f32),
                                   ov::internal::enable_runtime_extension_passes(true)};

    // A default compilation exports a v2 blob: no fingerprint field, so the blob keeps the pre-existing layout.
    std::stringstream default_blob;
    {
        auto compiled = core.compile_model(model, device, default_config);
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
        compiled.export_model(default_blob);
    }
    std::string default_fingerprint;
    EXPECT_EQ(read_blob_header(default_blob.str(), &default_fingerprint),
              ov::intel_gpu::CompiledModel::runtime_requirements_version);
    EXPECT_EQ(default_fingerprint, "") << "the default blob carries a pass fingerprint";

    // A pass-enabled compilation exports a v3 blob carrying the fingerprint of the compiled pass set.
    std::stringstream passes_blob;
    {
        auto compiled = core.compile_model(model, device, passes_config);
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
        compiled.export_model(passes_blob);
    }
    std::string passes_fingerprint;
    EXPECT_EQ(read_blob_header(passes_blob.str(), &passes_fingerprint),
              ov::intel_gpu::CompiledModel::runtime_requirements_version_with_pass_fingerprint);
    EXPECT_EQ(passes_fingerprint, registered_fingerprint);

    // The v2 blob is imported by a default compilation (as before the fingerprint existed) ...
    {
        std::istringstream in(default_blob.str());
        EXPECT_NO_THROW(core.import_model(in, device, default_config));
    }
    // ... while the pass-enabled import expects the v3 layout: a v2 blob was not optimized by its passes.
    {
        std::istringstream in(default_blob.str());
        try {
            core.import_model(in, device, passes_config);
            ADD_FAILURE() << "a v2 blob was imported by a compilation with the extension passes";
        } catch (const ov::Exception& e) {
            const std::string msg = e.what();
            EXPECT_NE(msg.find("Unsupported compatibility descriptor version 2"), std::string::npos) << msg;
        }
    }
    // The v3 blob is rejected by a default compilation: it was optimized by the extension passes.
    {
        std::istringstream in(passes_blob.str());
        try {
            core.import_model(in, device, default_config);
            ADD_FAILURE() << "a v3 blob was imported by a compilation without the extension passes";
        } catch (const ov::Exception& e) {
            const std::string msg = e.what();
            EXPECT_NE(msg.find("Unsupported compatibility descriptor version 3"), std::string::npos) << msg;
        }
    }
    // The matching pass-enabled import accepts the v3 blob once its fingerprint is verified.
    {
        std::istringstream in(passes_blob.str());
        EXPECT_NO_THROW(core.import_model(in, device, passes_config));
    }
}

// Blob v3 needs both the opt-in and an extension that actually provides passes: the opt-in with a kernel-only extension
// (no pass, empty fingerprint) still exports and imports a regular v2 blob.
TEST(extension_registry, blob_stays_v2_for_a_kernel_only_extension) {
    ov::Core core;
    if (!has_gpu(core)) {
        GTEST_SKIP() << "No GPU device available";
    }
    Counters counters;
    auto extension = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{}, counters);
    extension->provide_passes = false;
    core.add_extension(extension);

    const std::string device = tests::get_engine_gpu_device_name();
    const ov::AnyMap passes_config{ov::hint::inference_precision(ov::element::f32), ov::internal::enable_runtime_extension_passes(true)};
    std::stringstream blob;
    core.compile_model(make_identity_model(), device, passes_config).export_model(blob);

    std::string fingerprint;
    EXPECT_EQ(read_blob_header(blob.str(), &fingerprint), ov::intel_gpu::CompiledModel::runtime_requirements_version);
    EXPECT_EQ(fingerprint, "");
    std::istringstream in(blob.str());
    EXPECT_NO_THROW(core.import_model(in, device, passes_config));
}

// A throwing third-party binder only affects a compilation that asks for the extension passes: a standard model compiles
// on the same Core without them, and the pass-enabled compilation fails fast with the reason.
TEST(extension_registry, throwing_binder_fails_only_the_pass_enabled_compilation) {
    ov::Core core;
    if (!has_gpu(core)) {
        GTEST_SKIP() << "No GPU device available";
    }
    Counters counters;
    auto thrower = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{"pass.Op"}, counters);
    thrower->pass_binder.throw_on_bind = true;
    core.add_extension(thrower);

    const std::string device = tests::get_engine_gpu_device_name();
    const auto model = make_identity_model();
    EXPECT_NO_THROW(core.compile_model(model, device, ov::AnyMap{ov::hint::inference_precision(ov::element::f32)}));
    try {
        core.compile_model(
            model,
            device,
            ov::AnyMap{ov::hint::inference_precision(ov::element::f32), ov::internal::enable_runtime_extension_passes(true)});
        ADD_FAILURE() << "a compilation with the extension passes succeeded although the extension failed to bind";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("injected pass binder exception"), std::string::npos) << msg;
    }
    // A failed bind registers no pass.
    EXPECT_EQ(counters.passes_registered, 0);
}

// The same plain extension object added twice to one Core behaves like a single registration.
TEST(extension_registry, duplicate_plain_extension_in_core_keeps_the_registry_healthy) {
    ov::Core probe;
    if (!has_gpu(probe)) {
        GTEST_SKIP() << "No GPU device available";
    }
    const std::string device = tests::get_engine_gpu_device_name();
    const ov::AnyMap config{ov::hint::inference_precision(ov::element::f32), ov::internal::enable_runtime_extension_passes(true)};
    const auto model = make_identity_model();
    const auto passes_run_with_extension_added = [&](int times) {
        ov::Core core;
        Counters counters;
        auto extension = std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{"pass.Op"}, counters);
        for (int i = 0; i < times; ++i) {
            EXPECT_NO_THROW(core.add_extension(extension));
        }
        EXPECT_NO_THROW(core.compile_model(model, device, config));
        return counters.passes_registered;
    };
    const int once = passes_run_with_extension_added(1);
    EXPECT_GE(once, 1) << "the extension pass did not run";
    EXPECT_EQ(passes_run_with_extension_added(2), once);
}

// Without the opt-in the extension passes stay out of a standard model's way: the pass is never registered and
// query_model reports the same supported operations as a Core without any extension.
TEST(extension_registry, standard_model_is_unaffected_without_the_pass_opt_in) {
    ov::Core core;
    if (!has_gpu(core)) {
        GTEST_SKIP() << "No GPU device available";
    }
    Counters counters;
    core.add_extension(std::make_shared<MockExtension>("Op@ve1", "Op", std::vector<std::string>{"pass.Op"}, counters));
    ov::Core plain;

    const std::string device = tests::get_engine_gpu_device_name();
    const auto model = make_identity_model();
    const ov::AnyMap config{ov::hint::inference_precision(ov::element::f32)};
    EXPECT_EQ(core.query_model(model, device, config), plain.query_model(model, device, config));
    EXPECT_NO_THROW(core.compile_model(model, device, config));
    EXPECT_EQ(counters.passes_registered, 0);
}
