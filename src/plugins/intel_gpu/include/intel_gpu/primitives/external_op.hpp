// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "openvino/core/any.hpp"
#include "primitive.hpp"

namespace cldnn {

/// @brief Generic primitive executed by a kernel provider registered by a runtime extension
/// (see openvino/runtime/extension/gpu_extension_api.hpp).
/// @details The provider is looked up by `provider_id` in the GPU extension registry stored in the program's `ExtensionContext`.
/// Attributes are kept as a canonical typed byte encoding so that they survive model cache export / import.
struct external_op : public primitive_base<external_op> {
    CLDNN_DECLARE_PRIMITIVE(external_op)

    external_op() : primitive_base("", {}) {}

    external_op(const primitive_id& id,
                const std::vector<input_info>& inputs,
                std::string provider_id,
                const ov::AnyMap& attrs,
                size_t num_outputs,
                std::vector<optional_data_type> output_data_types,
                std::vector<uint32_t> host_read_inputs,
                std::vector<uint32_t> inout_inputs = {},
                std::vector<std::pair<uint32_t, uint32_t>> output_aliases = {})
        : primitive_base(id, inputs, num_outputs, std::move(output_data_types)),
          provider_id(std::move(provider_id)),
          attrs_blob(encode_attrs(attrs)),
          attrs(decode_attrs(attrs_blob)),
          host_read_inputs(std::move(host_read_inputs)),
          inout_inputs(std::move(inout_inputs)),
          output_aliases(std::move(output_aliases)) {}

    std::string provider_id;
    /// Canonical encoding of `attrs` (source of truth for hashing, comparison and serialization)
    std::string attrs_blob;
    ov::AnyMap attrs;
    std::vector<uint32_t> host_read_inputs;
    /// Inputs that any stage of the provider declares ArgKind::INOUT (written in place by a kernel); sorted, unique.
    std::vector<uint32_t> inout_inputs;
    /// `{output_index, input_index}` pairs: the output starts as a copy of the input (a kernel updates it in place) and
    /// shares the memory of the input when the final graph allows it. Indices are unique and disjoint from `inout_inputs`.
    std::vector<std::pair<uint32_t, uint32_t>> output_aliases;
    /// Friendly names of the operations fused into this one by transformations (debug / execution graph only,
    /// does not affect hashing or comparison)
    std::vector<std::string> fused_names;

    /// @brief Encodes attributes. Accepts exactly the canonical attribute types listed in
    /// openvino/runtime/extension/op_attributes.hpp and throws for any other type.
    static std::string encode_attrs(const ov::AnyMap& attrs);
    static ov::AnyMap decode_attrs(const std::string& blob);

    size_t hash() const override {
        size_t seed = primitive::hash();
        seed = hash_range(seed, provider_id.begin(), provider_id.end());
        seed = hash_range(seed, attrs_blob.begin(), attrs_blob.end());
        seed = hash_range(seed, host_read_inputs.begin(), host_read_inputs.end());
        seed = hash_range(seed, inout_inputs.begin(), inout_inputs.end());
        for (const auto& [output_index, input_index] : output_aliases) {
            seed = hash_combine(hash_combine(seed, output_index), input_index);
        }
        return seed;
    }

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs)) {
            return false;
        }
        auto rhs_casted = downcast<const external_op>(rhs);
        return provider_id == rhs_casted.provider_id && attrs_blob == rhs_casted.attrs_blob && host_read_inputs == rhs_casted.host_read_inputs &&
               inout_inputs == rhs_casted.inout_inputs && output_aliases == rhs_casted.output_aliases;
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<external_op>::save(ob);
        ob << provider_id;
        ob << attrs_blob;
        ob << host_read_inputs;
        ob << inout_inputs;
        ob << output_aliases.size();
        for (const auto& [output_index, input_index] : output_aliases) {
            ob << output_index << input_index;
        }
        ob << fused_names;
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<external_op>::load(ib);
        ib >> provider_id;
        ib >> attrs_blob;
        ib >> host_read_inputs;
        ib >> inout_inputs;
        size_t num_aliases = 0;
        ib >> num_aliases;
        output_aliases.resize(num_aliases);
        for (auto& [output_index, input_index] : output_aliases) {
            ib >> output_index >> input_index;
        }
        ib >> fused_names;
        attrs = decode_attrs(attrs_blob);
    }
};

}  // namespace cldnn
