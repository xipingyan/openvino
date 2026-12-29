// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Opt-in acceptance smoke: the FlashVSR dit IR exported by the fork (legacy "extension" BlockSparseAttention with
// write_to_cache=true, upgraded to ve1::BlockSparseAttentionWithCacheWrite, and legacy DraftBlockMask with
// version="extension", upgraded to ve1::DraftBlockMask) is read and compiled on GPU by a public OpenVINO + this runtime
// extension, and the compiled blob is imported back from the model cache.
// Legacy BlockSparseAttention without write_to_cache would be read as ve1::BlockSparseAttention (4/5 inputs) or
// ve1::DualSourceBlockSparseAttention (6/7 inputs with a float scale); the dit IR is not expected to contain any, they
// are only counted for information.
// Note: the IR deserializer addresses node->input(index) per XML <input><port>, so the upgraded node must have a port
// for every legacy port: the 7-port legacy DraftBlockMask form is readable because the 7-input upgrade keeps the legacy
// `seqlen` as an ignored 7th input (LEGACY WORKAROUND: see docs/ops/draft_block_mask.md).
// Enable with OV_EXT_FLASHVSR_IR_DIR=<dir containing dit.xml / dit.bin>.

#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>

#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"
#include "test_utils.hpp"

using namespace ov_ext_test;

namespace {

std::filesystem::path flashvsr_ir_dir() {
    const char* dir = std::getenv("OV_EXT_FLASHVSR_IR_DIR");
    return dir ? std::filesystem::path(dir) : std::filesystem::path();
}

}  // namespace

TEST(FlashVsrModelSmoke, DitReadCompileAndCache) {
    const auto dir = flashvsr_ir_dir();
    if (dir.empty()) {
        GTEST_SKIP() << "OV_EXT_FLASHVSR_IR_DIR is not set";
    }
    const auto xml = dir / "dit.xml";
    ASSERT_TRUE(std::filesystem::exists(xml)) << xml;

    TempDir cache;
    const ov::AnyMap cfg{ov::cache_dir(cache.path().string())};
    for (int pass = 0; pass < 2; pass++) {
        ov::Core core;
        core.add_extension(extension_library());
        auto model = core.read_model(xml.string());
        size_t bsa = 0, dbm = 0, bsa_single = 0, bsa_dual = 0;
        for (const auto& op : model->get_ordered_ops()) {
            const std::string type = op->get_type_name();
            bsa += type == "BlockSparseAttentionWithCacheWrite";
            dbm += type == "DraftBlockMask";
            bsa_single += type == "BlockSparseAttention";
            bsa_dual += type == "DualSourceBlockSparseAttention";
        }
        std::cout << "[ INFO     ] pass " << pass << ": BlockSparseAttention=" << bsa_single
                  << ", DualSourceBlockSparseAttention=" << bsa_dual << std::endl;
        EXPECT_EQ(bsa, 30u);
        EXPECT_EQ(dbm, 30u);

        const auto start = std::chrono::steady_clock::now();
        auto compiled = core.compile_model(model, "GPU", cfg);
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
        const bool from_cache = compiled.get_property(ov::loaded_from_cache);
        std::cout << "[ INFO     ] pass " << pass << ": compile_model " << ms.count()
                  << " ms, loaded_from_cache=" << from_cache << std::endl;
        EXPECT_EQ(from_cache, pass == 1);

        // The execution graph reports an extension operation with its own type.
        size_t compiled_bsa = 0, compiled_dbm = 0;
        for (const auto& op : compiled.get_runtime_model()->get_ordered_ops()) {
            const auto& rt = op->get_rt_info();
            auto it = rt.find("layerType");
            if (it == rt.end()) {
                continue;
            }
            const auto type = it->second.as<std::string>();
            compiled_bsa += type == "BlockSparseAttentionWithCacheWrite";
            compiled_dbm += type == "DraftBlockMask";
        }
        EXPECT_EQ(compiled_bsa, 30u);
        EXPECT_EQ(compiled_dbm, 30u);
    }
}
