// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief Creation of operations registered in an ov::Core by extensions.
 * @file openvino/runtime/extension/op_factory.hpp
 */

#pragma once

#include <string>

#include "openvino/core/any.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/runtime/common.hpp"
#include "openvino/runtime/core.hpp"

namespace ov {

/**
 * @brief Creates an operation provided by an extension registered in `core` (an ov::BaseOpExtension, e.g. an
 * operation of a runtime extension library loaded automatically or through ov::Core::add_extension()).
 *
 * The caller depends on OpenVINO only: it does not include or link the library that implements the operation.
 * Only operations registered by extensions are created; built-in opset operations are not served.
 *
 * @param core Core whose registered extensions are searched.
 * @param type Operation type name, e.g. "ExtScaleAdd".
 * @param version Operation version (opset) name, e.g. "ve1".
 * @param inputs Input values of the operation.
 * @param attributes Attribute values by name. Each value holds a canonical attribute type (listed in
 * openvino/runtime/extension/op_attributes.hpp, the output of ov::read_attributes()) or the type the operation
 * visits (e.g. float for a float attribute, ov::element::Type for an element type). Integers must be in the range of
 * the attribute type, containers of unsigned values (ov::Shape, ov::Strides, ...) must not contain negative values.
 * Attributes that are not provided keep the default value of the operation.
 * @return Outputs of the created operation.
 * @throws ov::Exception if no extension registered in `core` provides (`type`, `version`), if an attribute name is
 * not visited by the operation, if an attribute value has an unexpected type, or if the operation validation fails.
 */
OPENVINO_RUNTIME_API ov::OutputVector create_op(const ov::Core& core,
                                                const std::string& type,
                                                const std::string& version,
                                                const ov::OutputVector& inputs,
                                                const ov::AnyMap& attributes = {});

}  // namespace ov
