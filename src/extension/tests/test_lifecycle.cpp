// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UT-LIFE: objects created by the extension may outlive every ov::Core (the library is pinned).

#include <gtest/gtest.h>

#include "openvino/core/model.hpp"
#include "openvino/op/extension/ve1/ext_scale_add.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "test_utils.hpp"

using namespace ov_ext_test;

namespace {

SerializedModel make_ir() {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, 8, 8});
    auto y = std::make_shared<ov::op::extension::ve1::ExtScaleAdd>(x, 2.0f, 1.0f);
    return serialize(std::make_shared<ov::Model>(ov::OutputVector{y}, ov::ParameterVector{x}));
}

}  // namespace

TEST(RuntimeExtensionLifecycle, ModelAndNodeOutliveCore) {
    auto disable = disable_discovery();
    const auto ir = make_ir();
    std::shared_ptr<ov::Model> model;
    std::shared_ptr<ov::Node> node;
    {
        ov::Core core;
        core.add_extension(extension_library());
        model = core.read_model(ir.xml, ir.weights());
        for (const auto& op : model->get_ordered_ops()) {
            if (std::string(op->get_type_name()) == "ExtScaleAdd") {
                node = op;
            }
        }
    }  // Core and its extension objects are gone; the library stays loaded
    ASSERT_NE(node, nullptr);
    auto cloned = model->clone();
    model.reset();
    EXPECT_EQ(node->get_output_partial_shape(0), (ov::PartialShape{1, 3, 8, 8}));
    auto copy = node->clone_with_new_inputs(node->input_values());
    EXPECT_STREQ(copy->get_type_info().version_id, "ve1");
    cloned.reset();
    node.reset();
    copy.reset();
}

TEST(RuntimeExtensionLifecycle, ManyCoresLoadAndReleaseTheExtension) {
    auto disable = disable_discovery();
    const auto ir = make_ir();
    for (int i = 0; i < 5; ++i) {
        ov::Core core;
        core.add_extension(extension_library());
        EXPECT_NO_THROW(core.read_model(ir.xml, ir.weights()));
    }
}
