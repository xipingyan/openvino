// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Minimal stand-ins for OpenVINO core-internal shape inference helpers (src/core/shape_inference/include/utils.hpp
// and itt.hpp are not part of the developer API). Only the subset used by the extension ops is provided.
#pragma once

#include "openvino/core/node.hpp"
#include "openvino/core/partial_shape.hpp"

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
