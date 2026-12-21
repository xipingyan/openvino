// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UT-LOADERS: every loader (an application, the GenAI extension loader) registers a runtime extension library
// through ov::Core::add_extension(path), so the two-phase C ABI handshake, the pin and the registration in the
// process-wide registry apply once. A loader may have opened the library before (for example by linking against its
// developer API); the library has no other entry point.
//
// The library under test is the sample extension (mocks/sample): it provides an operation, so the loading path can be
// observed end to end. The shipped library is a pure framework skeleton and loads through the same path.

#ifndef _WIN32

#    include <dlfcn.h>
#    include <gtest/gtest.h>

#    include <filesystem>

#    include <link.h>

#    include "openvino/core/so_extension.hpp"
#    include "openvino/util/shared_object.hpp"
#    include "test_utils.hpp"

using namespace ov_ext_test;

namespace {

/// Loads the library the way a loader does: RTLD_NOW | RTLD_LOCAL, never closed.
void* open_sample_library() {
    void* handle = dlopen(sample_library().c_str(), RTLD_NOW | RTLD_LOCAL);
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
    void* handle = open_sample_library();
    ASSERT_NE(handle, nullptr);
    EXPECT_EQ(dlsym(handle, "create_extensions"), nullptr);
    EXPECT_NE(dlsym(handle, OV_RUNTIME_EXTENSION_QUERY_ENTRY_NAME), nullptr);
    EXPECT_NE(dlsym(handle, OV_RUNTIME_EXTENSION_CREATE_ENTRY_NAME), nullptr);
}

// Phase 2 of the library runs once per process, however many loaders and cores register it.
TEST(RuntimeExtensionLoaders, PhaseTwoRunsOnceForEveryLoader) {
    void* handle = open_sample_library();
    ASSERT_NE(handle, nullptr);
    ov::Core first;
    ASSERT_NO_THROW(first.add_extension(sample_library()));
    auto exts = ov::detail::load_extensions(sample_library());
    auto exts2 = ov::detail::load_extensions(sample_library());
    ASSERT_FALSE(exts.empty());
    ASSERT_EQ(exts.size(), exts2.size());
    auto so_ext = std::dynamic_pointer_cast<ov::detail::SOExtension>(exts.front());
    auto so_ext2 = std::dynamic_pointer_cast<ov::detail::SOExtension>(exts2.front());
    ASSERT_NE(so_ext, nullptr);
    ASSERT_NE(so_ext2, nullptr);
    EXPECT_EQ(so_ext->extension().get(), so_ext2->extension().get())
        << "the library is registered by its canonical module base, so repeated loads return the same objects";
}

// Opening the same file twice does not map it twice: the second handle refers to the very same module, whose
// l_name is the path it was first opened with.
TEST(RuntimeExtensionLoaders, SameFileIsMappedOnce) {
    void* by_path = open_sample_library();
    ASSERT_NE(by_path, nullptr);
    void* again = dlopen(sample_library().c_str(), RTLD_NOW | RTLD_NOLOAD);
    ASSERT_NE(again, nullptr) << dlerror();
    EXPECT_EQ(again, by_path);
    link_map* map = nullptr;
    ASSERT_EQ(dlinfo(by_path, RTLD_DI_LINKMAP, &map), 0);
    ASSERT_NE(map, nullptr);
    EXPECT_EQ(std::filesystem::path(map->l_name).filename(), sample_library().filename());
}

// The shipped library is loaded by path and by its SONAME: both give the same instance, hence the same extension
// objects. (The sample MODULE has no SONAME: its name is its file name, checked above.)
TEST(RuntimeExtensionLoaders, ShippedLibraryIsTheSameInstanceByPathAndBySoname) {
    void* by_path = dlopen(extension_library().c_str(), RTLD_NOW | RTLD_LOCAL);
    ASSERT_NE(by_path, nullptr) << dlerror();
    void* by_soname = dlopen(OV_EXT_LIBRARY_SONAME, RTLD_NOW | RTLD_NOLOAD);
    ASSERT_NE(by_soname, nullptr) << dlerror();
    EXPECT_EQ(by_soname, by_path);
}

// The library was opened before (for example as a dependency of another extension): add_extension(path) works.
TEST(RuntimeExtensionLoaders, AddExtensionAfterTheLibraryWasOpened) {
    void* handle = open_sample_library();
    ASSERT_NE(handle, nullptr);
    ov::Core core;
    EXPECT_NO_THROW(core.add_extension(sample_library()));
    expect_scale_add_is_read(core);
}

// The same library registered twice with different spellings of its path is registered once per Core.
TEST(RuntimeExtensionLoaders, SameLibraryTwiceWithDifferentPathSpellings) {
    const std::filesystem::path library = sample_library();
    ov::Core core;
    ASSERT_NO_THROW(core.add_extension(library.string()));
    const auto other_spelling = library.parent_path() / "." / library.filename();
    EXPECT_NO_THROW(core.add_extension(other_spelling.string()));
    expect_scale_add_is_read(core);
}

#endif  // _WIN32
