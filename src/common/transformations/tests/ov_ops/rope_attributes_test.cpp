// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cstring>
#include <memory>
#include <sstream>

#include "openvino/core/model.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"

namespace {

using ov::op::internal::RoPE;

ov::Tensor make_weights_tensor(const std::string& bin) {
    ov::Tensor weights(ov::element::u8, ov::Shape{bin.size()});
    if (!bin.empty()) {
        std::memcpy(weights.data(), bin.data(), bin.size());
    }
    return weights;
}

}  // namespace

// cos_sin_ndims is consumed by the GPU RoPE kernel (COS_SIN_TABLE_OFFSET). It must survive IR serialization,
// otherwise a deserialized model silently uses the default value 0 and produces wrong results.
TEST(RoPEConfigTest, CosSinNdimsSurvivesSerializeDeserializeRoundTrip) {
    RoPE::Config config;
    config.rotary_ndims = 128;
    config.cos_sin_ndims = 64;
    config.head_cnt = 12;
    config.head_size = 128;

    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 12, 128});
    auto cos = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1, 64});
    auto sin = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1, 64});
    auto rope = std::make_shared<RoPE>(ov::OutputVector{x, cos, sin}, config);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{x, cos, sin});

    std::stringstream xml;
    std::stringstream bin;
    ov::pass::Serialize(xml, bin).run_on_model(model);

    ov::Core core;
    core.add_extension(ov::OpExtension<RoPE>());
    auto loaded_model = core.read_model(xml.str(), make_weights_tensor(bin.str()));

    std::shared_ptr<RoPE> loaded_rope;
    for (const auto& op : loaded_model->get_ops()) {
        if (auto r = ov::as_type_ptr<RoPE>(op)) {
            loaded_rope = r;
        }
    }
    ASSERT_NE(loaded_rope, nullptr);
    EXPECT_EQ(loaded_rope->get_config().cos_sin_ndims, 64u);
    EXPECT_EQ(loaded_rope->get_config().rotary_ndims, 128u);
}
