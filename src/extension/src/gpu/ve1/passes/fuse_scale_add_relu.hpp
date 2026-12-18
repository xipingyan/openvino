// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::op::extension::pass {

/**
 * @brief GPU plugin side pass: Relu(ve1::ExtScaleAdd(x)) -> ve1::ExtScaleAdd(x, relu=true).
 *
 * Registered after FuseScaleAdd (PRE_GPU_TRANSFORMATIONS), so it also fuses the ExtScaleAdd that pass produces. The
 * ExtScaleAdd must have the Relu as its only consumer.
 */
class FuseScaleAddRelu : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FuseScaleAddRelu");
    FuseScaleAddRelu();
};

}  // namespace ov::op::extension::pass
