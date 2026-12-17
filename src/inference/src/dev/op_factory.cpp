// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/extension/op_factory.hpp"

#include <memory>

#include "openvino/core/except.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/core/so_extension.hpp"
#include "openvino/runtime/extension/op_attributes.hpp"
#include "openvino/runtime/internal_properties.hpp"

ov::OutputVector ov::create_op(const ov::Core& core,
                               const std::string& type,
                               const std::string& version,
                               const ov::OutputVector& inputs,
                               const ov::AnyMap& attributes) {
    std::shared_ptr<ov::BaseOpExtension> op_extension;
    for (auto ext : core.get_property("", ov::internal::registered_extensions)) {
        if (auto so_ext = std::dynamic_pointer_cast<ov::detail::SOExtension>(ext)) {
            ext = so_ext->extension();
        }
        if (auto candidate = std::dynamic_pointer_cast<ov::BaseOpExtension>(ext)) {
            const auto& type_info = candidate->get_type_info();
            if (type == type_info.name && version == type_info.version_id) {
                op_extension = std::move(candidate);
                break;
            }
        }
    }
    OPENVINO_ASSERT(op_extension,
                    "Operation ",
                    type,
                    " (version ",
                    version,
                    ") is not provided by any extension registered in this ov::Core. If it is implemented by a runtime "
                    "extension, load its library with ov::Core::add_extension().");

    ov::AnyMapAttributeReader reader(attributes);
    auto outputs = op_extension->create(inputs, reader);
    const auto unused = reader.unused();
    OPENVINO_ASSERT(unused.empty(),
                    "Operation ",
                    type,
                    " (version ",
                    version,
                    ") has no attribute '",
                    unused.front(),
                    "'");
    return outputs;
}
