// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "openvino/core/op_extension.hpp"

// Upgrade of the FlashVSR IRs exported with the legacy "extension" opset version.
//
// The FlashVSR fork registered its two operations as ("BlockSparseAttention", "extension") and
// ("DraftBlockMask", "extension"), with the variant selected by the number of inputs (and, for the
// attention, by a `write_to_cache` attribute). The canonical `ve1` contract is fixed-arity
// (R31-6), so reading such an IR needs a translation, not a reinterpretation:
//
//   * the legacy op is created as the canonical `ve1` node -- `ve1::BlockSparseAttention` /
//     `ve1::DualSourceBlockSparseAttention` / `ve1::BlockSparseAttentionWithCacheWrite` (a missing `scale` is
//     synthesized as `1/sqrt(E)`), and `ve1::DraftBlockMask` (the legacy `seqlen` input is dropped, except in the
//     7-input form, LEGACY WORKAROUND: kLegacyInputs; a missing `topk` / `valid_slots` is synthesized from the legacy attributes);
//   * the new mode attributes are set explicitly here, never required from the old XML;
//   * strictly one node per legacy node with the same number of outputs in the same order (the
//     deserializer connects the edges by `output(i)`).
//
// Serialization writes the `ve1` version: the legacy version is read-only.

namespace ov::op::extension {

/// @brief Reads a legacy ("extension" version) IR node as its canonical ve1 fixed-arity operation.
template <class T>
class LegacyUpgradeOpExtension final : public ov::BaseOpExtension {
public:
    explicit LegacyUpgradeOpExtension(std::string legacy_version)
        : m_version(std::move(legacy_version)),
          m_type_info(T::get_type_info_static().name, m_version.c_str()) {}

    // m_type_info points into m_version: a copy or a move would keep pointing into the source object.
    LegacyUpgradeOpExtension(const LegacyUpgradeOpExtension&) = delete;
    LegacyUpgradeOpExtension(LegacyUpgradeOpExtension&&) = delete;
    LegacyUpgradeOpExtension& operator=(const LegacyUpgradeOpExtension&) = delete;
    LegacyUpgradeOpExtension& operator=(LegacyUpgradeOpExtension&&) = delete;

    const ov::DiscreteTypeInfo& get_type_info() const override {
        return m_type_info;
    }

    // The legacy IRs read through this extension attach no further extension.
    std::vector<ov::Extension::Ptr> get_attached_extensions() const override {
        return {};
    }

    ov::OutputVector create(const ov::OutputVector& inputs, ov::AttributeVisitor& visitor) const override {
        return T::create_from_legacy(inputs, visitor);
    }

private:
    std::string m_version;
    ov::DiscreteTypeInfo m_type_info;
};

/// @brief Legacy ("extension") version reader of a ve1 operation that needs no input dispatch.
template <class T>
std::shared_ptr<ov::Extension> make_legacy_upgrade(std::string legacy_version = "extension") {
    return std::make_shared<LegacyUpgradeOpExtension<T>>(std::move(legacy_version));
}

}  // namespace ov::op::extension
