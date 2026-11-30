// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief Base class of device kernel / device transformation providers shipped by runtime extensions.
 * @file openvino/runtime/extension/kernel_provider_extension.hpp
 */

#pragma once

#include <cstdint>
#include <memory>

#include "openvino/core/extension.hpp"
#include "openvino/runtime/common.hpp"

namespace ov {

/**
 * @brief Common base of all device specific runtime extension providers.
 *
 * A plugin finds providers for its device through ov::ICore::get_extensions_for_device() and asks for a
 * device specific binder interface via query_interface(). The interface identifier is a string plus a version,
 * so that a plugin and an extension agree on the interface without relying on C++ RTTI across libraries.
 */
class OPENVINO_RUNTIME_API KernelProviderExtension : public Extension {
public:
    OPENVINO_RTTI("KernelProviderExtension", "0", Extension);
    using Ptr = std::shared_ptr<KernelProviderExtension>;

    ~KernelProviderExtension() override;

    /**
     * @brief Target device name, e.g. "GPU" or "CPU". Must not return nullptr.
     */
    virtual const char* get_target_device() const noexcept = 0;

    /**
     * @brief Returns a pointer to the requested interface or nullptr if it is not supported.
     * @param interface_id Interface identifier, e.g. "IGpuExtensionBinder_v1"
     * @param version Interface version
     */
    virtual const void* query_interface(const char* interface_id, uint32_t version) const noexcept = 0;
};

}  // namespace ov
