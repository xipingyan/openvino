// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <string>

namespace ov::intel_gpu {

class GpuExtensionRegistry;

/// @brief Runtime extension state of one compilation: the registry snapshot and why binding failed (empty if it
/// succeeded or nothing is loaded). Passed explicitly through the plugin and graph instead of living in ExecutionConfig.
struct ExtensionContext {
    std::shared_ptr<const GpuExtensionRegistry> registry;
    std::string error;

    bool empty() const {
        return !registry && error.empty();
    }
};

}  // namespace ov::intel_gpu
