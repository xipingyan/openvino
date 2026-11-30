// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::op::extension::pass {

/**
 * @brief GPU plugin side pass: Add(Multiply(x, scalar_alpha), scalar_beta) -> ve1::ExtScaleAdd(x, alpha, beta).
 *
 * Demonstration pass of the runtime extension (milestone M1). It only fires when the Add node carries
 * rt_info["ov_ext_enable_scale_add_fusion"] == true, so regular models are never affected.
 */
class FuseScaleAdd : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FuseScaleAdd");
    FuseScaleAdd();
};

/// @brief rt_info key that enables FuseScaleAdd on an Add node.
inline constexpr const char* kEnableScaleAddFusion = "ov_ext_enable_scale_add_fusion";

}  // namespace ov::op::extension::pass
