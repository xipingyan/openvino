// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/extension/op_attributes.hpp"

#include <algorithm>
#include <limits>
#include <utility>

#include "openvino/core/attribute_adapter.hpp"
#include "openvino/core/axis_vector.hpp"
#include "openvino/core/coordinate.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/strides.hpp"
#include "openvino/core/type/element_type.hpp"

namespace {

// Collects the attributes of a node with the canonical types documented in op_attributes.hpp.
class AttributeCollector : public ov::AttributeVisitor {
public:
    void on_adapter(const std::string& name, ov::ValueAccessor<void>& /*adapter*/) override {
        m_unsupported.push_back(name);
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<bool>& adapter) override {
        m_attrs[name] = adapter.get();
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<int64_t>& adapter) override {
        m_attrs[name] = adapter.get();
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<double>& adapter) override {
        m_attrs[name] = adapter.get();
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::string>& adapter) override {
        m_attrs[name] = adapter.get();
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<int8_t>>& adapter) override {
        add_integers(name, adapter.get());
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<int16_t>>& adapter) override {
        add_integers(name, adapter.get());
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<int32_t>>& adapter) override {
        add_integers(name, adapter.get());
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<int64_t>>& adapter) override {
        add_integers(name, adapter.get());
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<uint8_t>>& adapter) override {
        add_integers(name, adapter.get());
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<uint16_t>>& adapter) override {
        add_integers(name, adapter.get());
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<uint32_t>>& adapter) override {
        add_integers(name, adapter.get());
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<uint64_t>>& adapter) override {
        add_integers(name, adapter.get());
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<float>>& adapter) override {
        const auto& values = adapter.get();
        m_attrs[name] = std::vector<double>(values.begin(), values.end());
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<double>>& adapter) override {
        m_attrs[name] = adapter.get();
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<std::string>>& adapter) override {
        m_attrs[name] = adapter.get();
    }

    ov::AnyMap& attrs() {
        return m_attrs;
    }
    const std::vector<std::string>& unsupported() const {
        return m_unsupported;
    }

private:
    template <typename T>
    void add_integers(const std::string& name, const std::vector<T>& values) {
        std::vector<int64_t> converted;
        converted.reserve(values.size());
        for (const auto value : values) {
            OPENVINO_ASSERT(std::in_range<int64_t>(value),
                            "Attribute '",
                            name,
                            "' has a value that does not fit int64_t");
            converted.push_back(static_cast<int64_t>(value));
        }
        m_attrs[name] = std::move(converted);
    }

    ov::AnyMap m_attrs;
    std::vector<std::string> m_unsupported;
};

template <typename AT>
bool is_adapter_of(const ov::ValueAccessor<void>& adapter) {
    return adapter.get_type_info() == ov::AttributeAdapter<AT>::get_type_info_static();
}

template <typename T>
void check_in_range(int64_t value) {
    OPENVINO_ASSERT(std::in_range<T>(value),
                    "value ",
                    value,
                    " is out of range [",
                    static_cast<long long>(std::numeric_limits<T>::min()),
                    ", ",
                    static_cast<unsigned long long>(std::numeric_limits<T>::max()),
                    "]");
}

template <typename AT>
void check_integer(const ov::ValueAccessor<void>& adapter, int64_t value) {
    if (is_adapter_of<AT>(adapter)) {
        check_in_range<AT>(value);
    }
}

// Containers of unsigned values are accessed as std::vector<int64_t>
void check_non_negative(const ov::ValueAccessor<void>& adapter, const std::vector<int64_t>& values) {
    const bool unsigned_container = is_adapter_of<ov::Shape>(adapter) || is_adapter_of<ov::Strides>(adapter) ||
                                    is_adapter_of<ov::Coordinate>(adapter) || is_adapter_of<ov::AxisVector>(adapter);
    if (unsigned_container) {
        OPENVINO_ASSERT(std::none_of(values.begin(),
                                     values.end(),
                                     [](int64_t v) {
                                         return v < 0;
                                     }),
                        "negative values are not allowed");
    }
}

// Integer vector attributes with a narrower element type than the canonical std::vector<int64_t>
template <typename T>
bool set_integer_vector(ov::ValueAccessor<void>& adapter, const std::vector<int64_t>& values) {
    if (!is_adapter_of<std::vector<T>>(adapter)) {
        return false;
    }
    std::vector<T> converted;
    converted.reserve(values.size());
    for (const auto value : values) {
        check_in_range<T>(value);
        converted.push_back(static_cast<T>(value));
    }
    static_cast<ov::ValueAccessor<std::vector<T>>&>(adapter).set(converted);
    return true;
}

bool set_integer_vector(ov::ValueAccessor<void>& adapter, const std::vector<int64_t>& values) {
    return set_integer_vector<int8_t>(adapter, values) || set_integer_vector<int16_t>(adapter, values) ||
           set_integer_vector<int32_t>(adapter, values) || set_integer_vector<uint8_t>(adapter, values) ||
           set_integer_vector<uint16_t>(adapter, values) || set_integer_vector<uint32_t>(adapter, values) ||
           set_integer_vector<uint64_t>(adapter, values);
}

void set_attribute(ov::ValueAccessor<void>& adapter, const ov::Any& value) {
    if (is_adapter_of<ov::element::Type>(adapter)) {
        // The adapter accepts a string only: also accept ov::element::Type
        if (value.is<ov::element::Type>()) {
            static_cast<ov::ValueAccessor<std::string>&>(adapter).set(value.as<ov::element::Type>().get_type_name());
            return;
        }
    } else if (value.is<int64_t>()) {
        const auto v = value.as<int64_t>();
        check_integer<int8_t>(adapter, v);
        check_integer<int16_t>(adapter, v);
        check_integer<int32_t>(adapter, v);
        check_integer<uint8_t>(adapter, v);
        check_integer<uint16_t>(adapter, v);
        check_integer<uint32_t>(adapter, v);
        check_integer<uint64_t>(adapter, v);
#if defined(__APPLE__) || defined(__EMSCRIPTEN__)
        check_integer<size_t>(adapter, v);
#endif
    } else if (value.is<std::vector<int64_t>>()) {
        const auto& values = value.as<std::vector<int64_t>>();
        check_non_negative(adapter, values);
        if (set_integer_vector(adapter, values)) {
            return;
        }
    } else if (value.is<std::vector<double>>() && is_adapter_of<std::vector<float>>(adapter)) {
        const auto& values = value.as<std::vector<double>>();
        static_cast<ov::ValueAccessor<std::vector<float>>&>(adapter).set(
            std::vector<float>(values.begin(), values.end()));
        return;
    }
    adapter.set_as_any(value);
}

}  // namespace

ov::AnyMap ov::read_attributes(const ov::Node& node) {
    AttributeCollector collector;
    // visit_attributes() is non-const for historical reasons; the collector only reads.
    OPENVINO_ASSERT(const_cast<ov::Node&>(node).visit_attributes(collector),
                    "Failed to visit attributes of ",
                    node.get_friendly_name());
    OPENVINO_ASSERT(collector.unsupported().empty(),
                    node.get_type_name(),
                    ": unsupported attribute type of ",
                    collector.unsupported().front());
    return std::move(collector.attrs());
}

ov::AnyMapAttributeReader::AnyMapAttributeReader(const ov::AnyMap& attributes) : m_attributes(attributes) {}

void ov::AnyMapAttributeReader::on_adapter(const std::string& name, ov::ValueAccessor<void>& adapter) {
    const auto it = m_attributes.find(name);
    if (it == m_attributes.end()) {
        return;
    }
    try {
        set_attribute(adapter, it->second);
    } catch (const std::exception& e) {
        OPENVINO_THROW("Cannot set attribute '", name, "': ", e.what());
    }
    m_visited.insert(name);
}

std::vector<std::string> ov::AnyMapAttributeReader::unused() const {
    std::vector<std::string> names;
    for (const auto& [name, value] : m_attributes) {
        if (!m_visited.count(name)) {
            names.push_back(name);
        }
    }
    return names;
}
