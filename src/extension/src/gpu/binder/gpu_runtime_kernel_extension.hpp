// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string>

#include "openvino/runtime/extension/gpu_extension_api.hpp"

// The GPU adapter layer of the runtime extension library: the framework that binds what a release of the extension
// ships to the GPU plugin. It contains no operation, kernel provider or pass and, deliberately, no version conditional
// at all: the SPI the library is built against is the one of the OpenVINO it is built for (see AGENTS.md R9). Adapting
// one source to two releases is exercised by the test mock tests/mocks/sample/sample_extension.cpp only.

namespace ov::op::extension::gpu {

/// @brief GpuExtension exported by the runtime extension library: registers the GPU kernel providers and passes it
/// ships.
///
/// The FlashVSR operations (ve1::*) bind their providers here; see src/gpu/ve1/registrations.hpp.
class GpuRuntimeKernelExtension final : public ov::intel_gpu::ext::GpuExtension {
public:
    const char* content_hash() const noexcept override;
    bool bind(ov::intel_gpu::ext::IGpuExtensionRegistry& registry, std::string& error) const override;
};

}  // namespace ov::op::extension::gpu
