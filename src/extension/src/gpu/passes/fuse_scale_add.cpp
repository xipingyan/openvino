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
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov::op::extension::pass {
namespace {

bool scalar_value(const std::shared_ptr<ov::Node>& node, float& value) {
    auto c = ov::as_type_ptr<ov::op::v0::Constant>(node);
    if (!c || ov::shape_size(c->get_shape()) != 1) {
        return false;
    }
    value = c->cast_vector<float>()[0];
    return true;
}

}  // namespace

FuseScaleAdd::FuseScaleAdd() {
    using namespace ov::pass::pattern;
    auto x = any_input();
    auto alpha = wrap_type<ov::op::v0::Constant>();
    auto mul = wrap_type<ov::op::v1::Multiply>({x, alpha}, consumers_count(1));
    auto beta = wrap_type<ov::op::v0::Constant>();
    auto add = wrap_type<ov::op::v1::Add>({mul, beta});

    ov::matcher_pass_callback callback = [=](Matcher& m) {
        const auto& map = m.get_pattern_value_map();
        auto add_node = map.at(add).get_node_shared_ptr();
        const auto& rt = add_node->get_rt_info();
        auto it = rt.find(kEnableScaleAddFusion);
        if (it == rt.end() || !it->second.is<bool>() || !it->second.as<bool>()) {
            return false;
        }
        const auto x_out = map.at(x);
        const auto et = x_out.get_element_type();
        if (et != ov::element::f32 && et != ov::element::f16) {
            return false;
        }
        float alpha_v = 0.f;
        float beta_v = 0.f;
        if (!scalar_value(map.at(alpha).get_node_shared_ptr(), alpha_v) ||
            !scalar_value(map.at(beta).get_node_shared_ptr(), beta_v)) {
            return false;
        }
        if (add_node->get_output_partial_shape(0) != x_out.get_partial_shape()) {
            return false;  // the scalars must not broadcast x
        }
        auto fused = std::make_shared<ve1::ExtScaleAdd>(x_out, alpha_v, beta_v);
        fused->set_friendly_name(add_node->get_friendly_name());
        ov::copy_runtime_info({map.at(mul).get_node_shared_ptr(), add_node}, fused);
        ov::replace_node(add_node, fused);
        return true;
    };
    register_matcher(std::make_shared<Matcher>(add, "FuseScaleAdd"), callback);
}

}  // namespace ov::op::extension::pass
