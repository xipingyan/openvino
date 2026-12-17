// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief Canonical representation of operation attributes: reading them from an ov::Node and writing them from an
 * ov::AnyMap.
 * @file openvino/runtime/extension/op_attributes.hpp
 */

#pragma once

#include <string>
#include <unordered_set>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/node.hpp"
#include "openvino/runtime/common.hpp"

namespace ov {

/**
 * @brief Reads the attributes that an operation exposes through ov::Node::visit_attributes().
 *
 * Canonical attribute types. This is the only list of attribute types that the runtime extension framework supports.
 * Every attribute is stored in the returned map with exactly one of these types:
 *   - bool
 *   - int64_t: every integer type
 *   - double: float and double
 *   - std::string: strings, enums and ov::element::Type (its type name, e.g. "f16")
 *   - std::vector<int64_t>: vectors of integers, ov::Shape, ov::Strides, ov::Coordinate, ov::AxisVector
 *   - std::vector<double>: vectors of float and double
 *   - std::vector<std::string>
 *
 * The same set is what ov::create_op() and the GPU plugin (attributes of a cldnn::external_op, model cache) accept.
 * Reading an attribute and giving the map to ov::create_op() restores the same attribute value.
 *
 * @param node Operation to read.
 * @return Attribute values by name.
 * @throws ov::Exception if the operation does not implement visit_attributes() or exposes an attribute that is not
 * representable with a canonical type (e.g. a sub-model, ov::PartialShape or constant data), or an integer that does
 * not fit int64_t.
 */
OPENVINO_RUNTIME_API ov::AnyMap read_attributes(const ov::Node& node);

/**
 * @brief Sets operation attributes from an ov::AnyMap through ov::AttributeVisitor (the inverse of read_attributes()).
 *
 * Attributes that are absent from the map keep their value. The names that were set are recorded so that names which
 * the operation does not visit can be reported by unused(). Besides the canonical types, a value of the type that the
 * attribute accessor uses is accepted (e.g. float for a float attribute, ov::element::Type for an element type).
 * Integers are checked against the range of the attribute type instead of wrapping around, containers of unsigned
 * values (ov::Shape, ...) must not contain negative values, and std::vector<int64_t> / std::vector<double> are
 * converted to the narrower integer / float vector attributes.
 */
class OPENVINO_RUNTIME_API AnyMapAttributeReader : public ov::AttributeVisitor {
public:
    explicit AnyMapAttributeReader(const ov::AnyMap& attributes);

    void on_adapter(const std::string& name, ov::ValueAccessor<void>& adapter) override;

    /// @brief Names of the provided attributes that the operation did not visit.
    std::vector<std::string> unused() const;

private:
    const ov::AnyMap& m_attributes;
    std::unordered_set<std::string> m_visited;
};

}  // namespace ov
