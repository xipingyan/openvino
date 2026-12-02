// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fuse_scale_add_relu.hpp"

#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/extension/ve1/ext_scale_add.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov::op::extension::pass {

FuseScaleAddRelu::FuseScaleAddRelu() {
    using namespace ov::pass::pattern;
    auto scale_add = wrap_type<ve1::ExtScaleAdd>([](const ov::Output<ov::Node>& output) {
        auto op = ov::as_type_ptr<ve1::ExtScaleAdd>(output.get_node_shared_ptr());
        return op && !op->get_relu() && consumers_count(1)(output);
    });
    auto relu = wrap_type<ov::op::v0::Relu>({scale_add});

    ov::matcher_pass_callback callback = [=](Matcher& m) {
        const auto& map = m.get_pattern_value_map();
        auto relu_node = map.at(relu).get_node_shared_ptr();
        auto sa = ov::as_type_ptr<ve1::ExtScaleAdd>(map.at(scale_add).get_node_shared_ptr());
        auto fused = std::make_shared<ve1::ExtScaleAdd>(sa->input_value(0), sa->get_alpha(), sa->get_beta(), true);
        fused->set_friendly_name(relu_node->get_friendly_name());
        ov::copy_runtime_info({sa, relu_node}, fused);
        ov::replace_node(relu_node, fused);
        return true;
    };
    register_matcher(std::make_shared<Matcher>(relu, "FuseScaleAddRelu"), callback);
}

}  // namespace ov::op::extension::pass
