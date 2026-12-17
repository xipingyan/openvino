// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UT-LOADERS: a loader that does not use ov::Core::add_extension(path) (the GenAI extension loader): dlopen the
// library, call create_extensions and pass the result to ov::Core::add_extension(vector). The same library may be
// loaded by path afterwards (or before); everything must keep working.

#ifndef _WIN32

#    include <dlfcn.h>
#    include <gtest/gtest.h>

#    include "openvino/runtime/internal_properties.hpp"
#    include "test_utils.hpp"

using namespace ov_ext_test;

namespace {

using CreateExtensionsFn = void (*)(std::vector<ov::Extension::Ptr>&);

/// Loads the library the way a loader does: RTLD_NOW | RTLD_LOCAL, never closed.
void* open_library() {
    void* handle = dlopen(extension_library().c_str(), RTLD_NOW | RTLD_LOCAL);
    EXPECT_NE(handle, nullptr) << dlerror();
    return handle;
}

std::vector<ov::Extension::Ptr> create_extensions(void* handle) {
    auto fn = reinterpret_cast<CreateExtensionsFn>(dlsym(handle, "create_extensions"));
    EXPECT_NE(fn, nullptr) << "create_extensions is not exported";
    std::vector<ov::Extension::Ptr> extensions;
    if (fn) {
        fn(extensions);
    }
    return extensions;
}

}  // namespace

TEST(RuntimeExtensionLoaders, CreateExtensionsReturnsOpAndKernelProvider) {
    void* handle = open_library();
    ASSERT_NE(handle, nullptr);
    const auto extensions = create_extensions(handle);
    EXPECT_EQ(extensions.size(), 2u);
}

TEST(RuntimeExtensionLoaders, InjectedExtensionsReadAndCreateOp) {
    void* handle = open_library();
    ASSERT_NE(handle, nullptr);
    ov::Core core;
    core.add_extension(create_extensions(handle));

    EXPECT_NO_THROW(make_scale_add_model(core, ov::element::f32, ov::PartialShape{2, 3}, 2.0f, 1.0f));
    const auto ir = serialize(make_scale_add_model(core, ov::element::f32, ov::PartialShape{2, 3}, 2.0f, 1.0f));
    auto model = core.read_model(ir.xml, ir.weights());
    EXPECT_NE(find_scale_add(model), nullptr);
}

// A loader that opens the library by path and another that opens it by SONAME get the same instance.
TEST(RuntimeExtensionLoaders, SameInstanceByPathAndBySoname) {
    void* by_path = open_library();
    ASSERT_NE(by_path, nullptr);
    void* by_soname = dlopen(OV_EXT_LIBRARY_SONAME, RTLD_NOW | RTLD_NOLOAD);
    ASSERT_NE(by_soname, nullptr) << dlerror();
    EXPECT_EQ(by_soname, by_path);
    EXPECT_EQ(dlsym(by_soname, "create_extensions"), dlsym(by_path, "create_extensions"));
}

// The loader injects the extensions and the application loads the same library by path: nothing is registered twice in
// a harmful way (read_model and create_op work).
TEST(RuntimeExtensionLoaders, InjectedThenLoadedByPath) {
    void* handle = open_library();
    ASSERT_NE(handle, nullptr);
    ov::Core core;
    core.add_extension(create_extensions(handle));
    EXPECT_NO_THROW(core.add_extension(extension_library()));

    const auto ir = serialize(make_scale_add_model(core, ov::element::f32, ov::PartialShape{2, 3}, 2.0f, 1.0f));
    auto model = core.read_model(ir.xml, ir.weights());
    EXPECT_NE(find_scale_add(model), nullptr);
}

TEST(RuntimeExtensionLoaders, LoadedByPathThenInjected) {
    ov::Core core;
    core.add_extension(extension_library());
    void* handle = open_library();
    ASSERT_NE(handle, nullptr);
    EXPECT_NO_THROW(core.add_extension(create_extensions(handle)));

    const auto ir = serialize(make_scale_add_model(core, ov::element::f32, ov::PartialShape{2, 3}, 2.0f, 1.0f));
    auto model = core.read_model(ir.xml, ir.weights());
    EXPECT_NE(find_scale_add(model), nullptr);
}

// UT-LOADERS on GPU: the same library reaches the Core twice (injected by a loader and loaded by path). The GPU
// extension registry binds it once: the compilation works, with the extension passes enabled as well, and the result is
// right.
namespace {

bool has_gpu(ov::Core& core) {
    for (const auto& d : core.get_available_devices()) {
        if (d.rfind("GPU", 0) == 0) {
            return true;
        }
    }
    return false;
}

void compile_and_check(ov::Core& core) {
    auto compiled = core.compile_model(
        make_scale_add_model(core, ov::element::f32, ov::PartialShape{2, 8}, 2.0f, 0.5f),
        "GPU",
        ov::AnyMap{ov::hint::inference_precision(ov::element::f32), ov::internal::enable_runtime_extension(true)});
    auto req = compiled.create_infer_request();
    ov::Tensor in(ov::element::f32, ov::Shape{2, 8});
    for (size_t i = 0; i < in.get_size(); ++i) {
        in.data<float>()[i] = static_cast<float>(i) - 4.0f;
    }
    req.set_input_tensor(in);
    req.infer();
    const auto* out = req.get_output_tensor().data<float>();
    for (size_t i = 0; i < in.get_size(); ++i) {
        ASSERT_NEAR(out[i], in.data<float>()[i] * 2.0f + 0.5f, 1e-3f) << "index " << i;
    }
}

}  // namespace

TEST(RuntimeExtensionLoadersGpu, InjectedThenLoadedByPathCompiles) {
    ov::Core core;
    if (!has_gpu(core)) {
        GTEST_SKIP() << "No GPU device available";
    }
    void* handle = open_library();
    ASSERT_NE(handle, nullptr);
    core.add_extension(create_extensions(handle));
    core.add_extension(extension_library());
    compile_and_check(core);
}

TEST(RuntimeExtensionLoadersGpu, LoadedByPathThenInjectedCompiles) {
    ov::Core core;
    if (!has_gpu(core)) {
        GTEST_SKIP() << "No GPU device available";
    }
    core.add_extension(extension_library());
    void* handle = open_library();
    ASSERT_NE(handle, nullptr);
    core.add_extension(create_extensions(handle));
    compile_and_check(core);
}

#endif  // _WIN32
