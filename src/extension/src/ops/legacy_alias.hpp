// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <string>

#include "openvino/core/op_extension.hpp"

namespace ov::op::extension {

/**
 * @brief Read-only alias of an extension operation under a legacy IR version string.
 *
 * Reading an IR layer `(T::type_name, legacy_version)` creates `T`; serializing the model writes T's own
 * `ve<N>` version. Used to keep IRs exported before the `ve<N>` scheme loadable (see ops.yaml legacy_aliases).
 */
template <class T>
class LegacyAliasOpExtension : public ov::OpExtension<T> {
public:
    explicit LegacyAliasOpExtension(std::string legacy_version)
        : m_version(std::move(legacy_version)),
          m_type_info(T::get_type_info_static().name, m_version.c_str()) {}

    // m_type_info points into m_version: a copy or a move would keep pointing into the source object.
    LegacyAliasOpExtension(const LegacyAliasOpExtension&) = delete;
    LegacyAliasOpExtension(LegacyAliasOpExtension&&) = delete;
    LegacyAliasOpExtension& operator=(const LegacyAliasOpExtension&) = delete;
    LegacyAliasOpExtension& operator=(LegacyAliasOpExtension&&) = delete;

    const ov::DiscreteTypeInfo& get_type_info() const override {
        return m_type_info;
    }

private:
    std::string m_version;
    ov::DiscreteTypeInfo m_type_info;
};

template <class T>
std::shared_ptr<ov::Extension> make_legacy_alias(const std::string& legacy_version) {
    return std::make_shared<LegacyAliasOpExtension<T>>(legacy_version);
}

}  // namespace ov::op::extension
