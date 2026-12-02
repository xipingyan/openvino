// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::op::extension::pass {

/// @brief rt_info key that enables FuseScaleAdd on an Add node.
inline constexpr const char* kEnableScaleAddFusion = "ov_ext_enable_scale_add_fusion";

/**
 * @brief GPU plugin side pass: Add(Multiply(x, scalar_alpha), scalar_beta) -> ve1::ExtScaleAdd(x, alpha, beta).
 *
 * Demonstration pass of the runtime extension. It only fires when the Add node carries
 * rt_info["ov_ext_enable_scale_add_fusion"] == true, so regular models are never affected.
 *
 * Before:                         After:
 *
 *      x      alpha                    x
 *      │        │                      │
 *   ┌──┴────────┴──┐             ┌─────┴─────┐
 *   │   Multiply   │             │ExtScaleAdd│
 *   └──────┬───────┘             └───────────┘
 *          │      beta
 *       ┌──┴───────┴──┐
 *       │     Add     │
 *       └─────────────┘
 *
 * The rewrite is applied when:
 *  - x is f32 or f16;
 *  - alpha and beta are single-element constants that do not broadcast x (the Add output has the shape of x);
 *  - the Multiply has no other consumers.
 */
class FuseScaleAdd : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FuseScaleAdd");
    FuseScaleAdd();
};

}  // namespace ov::op::extension::pass
