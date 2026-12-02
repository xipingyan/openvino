// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fuse_scale_add.hpp"

#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/extension/ve1/ext_scale_add.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov::op::extension::pass {
namespace {

float scalar_value(const ov::Output<ov::Node>& output) {
    const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(output.get_node_shared_ptr());
    OPENVINO_ASSERT(constant, "FuseScaleAdd: matched node is expected to be v0::Constant");
    return constant->cast_vector<float>()[0];
}

}  // namespace

FuseScaleAdd::FuseScaleAdd() {
    using namespace ov::pass::pattern;
    const auto is_scalar_constant = [](const ov::Output<ov::Node>& output) {
        return ov::shape_size(output.get_shape()) == 1;
    };
    const auto is_fusion_enabled = [](const ov::Output<ov::Node>& output) {
        const auto& rt = output.get_node()->get_rt_info();
        const auto it = rt.find(kEnableScaleAddFusion);
        return it != rt.end() && it->second.is<bool>() && it->second.as<bool>();
    };
    auto x = any_input(type_matches_any({ov::element::f32, ov::element::f16}));
    auto alpha = wrap_type<ov::op::v0::Constant>(is_scalar_constant);
    auto mul = wrap_type<ov::op::v1::Multiply>({x, alpha}, consumers_count(1));
    auto beta = wrap_type<ov::op::v0::Constant>(is_scalar_constant);
    auto add = wrap_type<ov::op::v1::Add>({mul, beta}, is_fusion_enabled);

    ov::matcher_pass_callback callback = [=](Matcher& m) {
        const auto& map = m.get_pattern_value_map();
        const auto add_node = map.at(add).get_node_shared_ptr();
        const auto x_out = map.at(x);
        // The scalars must not broadcast x. This compares the shapes of two matched nodes, so the pattern cannot
        // express it.
        if (add_node->get_output_partial_shape(0) != x_out.get_partial_shape()) {
            return false;
        }
        auto fused = std::make_shared<ve1::ExtScaleAdd>(x_out, scalar_value(map.at(alpha)), scalar_value(map.at(beta)));
        fused->set_friendly_name(add_node->get_friendly_name());
        ov::copy_runtime_info({map.at(mul).get_node_shared_ptr(), add_node}, fused);
        ov::replace_node(add_node, fused);
        return true;
    };
    register_matcher(std::make_shared<Matcher>(add, "FuseScaleAdd"), callback);
}

}  // namespace ov::op::extension::pass
