// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::op::extension::pass {

/**
 * @brief GPU plugin side pass: Add(Multiply(x, scalar_alpha), scalar_beta) -> ve1::ExtScaleAdd(x, alpha, beta).
 *
 * Demonstration pass of the runtime extension. The GPU plugin runs it only for a compilation that asks for the
 * extension passes (ov::internal::enable_runtime_extension_passes), so other compilations are never affected.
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
