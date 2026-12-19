// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Minimal stand-ins for OpenVINO core-internal shape inference helpers (src/core/shape_inference/include/utils.hpp
// and itt.hpp are not part of the developer API). Only the subset used by the extension ops is provided.
#pragma once

#include <initializer_list>
#include <string_view>

#include "openvino/core/node.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/validation_util.hpp"

namespace ov::op::extension {

template <class T>
using result_shape_t = T;

}  // namespace ov::op::extension

#ifndef NODE_SHAPE_INFER_CHECK
#    define NODE_SHAPE_INFER_CHECK(node, input_shapes, ...) NODE_VALIDATION_CHECK(node, __VA_ARGS__)
#endif

#ifndef OV_OP_SCOPE
#    define OV_OP_SCOPE(region)
#endif

namespace ov::op::extension {

// Validates the rank of one input. A dynamic rank always passes.
inline void input_check(const ov::Node* node,
                        size_t idx,
                        std::string_view input_name,
                        std::initializer_list<ov::Rank> allowed_ranks) {
    const auto& rank = node->get_input_partial_shape(idx).rank();
    NODE_VALIDATION_CHECK(node,
                          rank.is_dynamic() || ov::util::is_rank_compatible_any_of(rank, allowed_ranks),
                          "Rank of `",
                          input_name,
                          "` input is not compatible with the expected rank, got: ",
                          rank,
                          ".");
}

// The partial shapes of every input of `node`.
inline std::vector<ov::PartialShape> node_input_partial_shapes(const ov::Node& node) {
    return ov::util::get_node_input_partial_shapes(node);
}

}  // namespace ov::op::extension
