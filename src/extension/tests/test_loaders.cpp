// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UT-LOADERS: every loader (an application, the GenAI extension loader) registers the runtime extension library
// through ov::Core::add_extension(path), so the two-phase C ABI handshake, the pin and the registration in the
// process-wide registry apply once. A loader may have opened the library before (for example by linking against its
// developer API); the library has no other entry point.

#ifndef _WIN32

#    include <dlfcn.h>
#    include <gtest/gtest.h>

#    include <filesystem>

#    include "openvino/core/so_extension.hpp"
#    include "openvino/util/shared_object.hpp"
#    include "test_utils.hpp"

using namespace ov_ext_test;

namespace {

/// Loads the library the way a loader does: RTLD_NOW | RTLD_LOCAL, never closed.
void* open_library() {
    void* handle = dlopen(extension_library().c_str(), RTLD_NOW | RTLD_LOCAL);
    EXPECT_NE(handle, nullptr) << dlerror();
    return handle;
}

void expect_scale_add_is_read(ov::Core& core) {
    const auto ir = serialize(make_scale_add_model(ov::element::f32, ov::PartialShape{2, 3}, 2.0f, 1.0f));
    auto model = core.read_model(ir.xml, ir.weights());
    EXPECT_NE(find_scale_add(model), nullptr);
}

}  // namespace

// The only entry points of the library are the two handshake entries (add_extension) and the developer API classes.
TEST(RuntimeExtensionLoaders, LegacyEntryPointIsNotExported) {
    void* handle = open_library();
    ASSERT_NE(handle, nullptr);
    EXPECT_EQ(dlsym(handle, "create_extensions"), nullptr);
    EXPECT_NE(dlsym(handle, OV_RUNTIME_EXTENSION_QUERY_ENTRY_NAME), nullptr);
    EXPECT_NE(dlsym(handle, OV_RUNTIME_EXTENSION_CREATE_ENTRY_NAME), nullptr);
}

// Phase 2 of the library runs once per process, however many loaders and cores register it.
TEST(RuntimeExtensionLoaders, PhaseTwoRunsOnceForEveryLoader) {
    void* handle = open_library();
    ASSERT_NE(handle, nullptr);
    ov::Core first;
    ASSERT_NO_THROW(first.add_extension(extension_library()));
    const auto base = ov::util::get_shared_object_base(dlsym(handle, OV_RUNTIME_EXTENSION_QUERY_ENTRY_NAME));
    ASSERT_NE(base, nullptr);
    auto exts = ov::detail::load_extensions(extension_library());
    ASSERT_FALSE(exts.empty());
    auto so_ext = std::dynamic_pointer_cast<ov::detail::SOExtension>(exts.front());
    ASSERT_NE(so_ext, nullptr);
    EXPECT_EQ(so_ext->runtime_module_base(), base)
        << "the library is registered by its canonical module base, not by a load handle";
}

// A loader that opens the library by path and another that opens it by SONAME get the same instance.
TEST(RuntimeExtensionLoaders, SameInstanceByPathAndBySoname) {
    void* by_path = open_library();
    ASSERT_NE(by_path, nullptr);
    void* by_soname = dlopen(OV_EXT_LIBRARY_SONAME, RTLD_NOW | RTLD_NOLOAD);
    ASSERT_NE(by_soname, nullptr) << dlerror();
    EXPECT_EQ(by_soname, by_path);
}

// The library was opened before (for example as a dependency of another extension): add_extension(path) works.
TEST(RuntimeExtensionLoaders, AddExtensionAfterTheLibraryWasOpened) {
    void* handle = open_library();
    ASSERT_NE(handle, nullptr);
    ov::Core core;
    EXPECT_NO_THROW(core.add_extension(extension_library()));
    expect_scale_add_is_read(core);
}

// The same library registered twice with different spellings of its path is registered once per Core.
TEST(RuntimeExtensionLoaders, SameLibraryTwiceWithDifferentPathSpellings) {
    const std::filesystem::path library = extension_library();
    ov::Core core;
    ASSERT_NO_THROW(core.add_extension(library.string()));
    const auto other_spelling = library.parent_path() / "." / library.filename();
    EXPECT_NO_THROW(core.add_extension(other_spelling.string()));
    expect_scale_add_is_read(core);
}

#endif  // _WIN32
