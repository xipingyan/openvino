// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "openvino/core/any.hpp"
#include "primitive.hpp"

namespace cldnn {

/// @brief Generic primitive executed by a kernel provider registered by a runtime extension
/// (see openvino/runtime/extension/gpu_extension_api.hpp).
/// @details The provider is looked up by `provider_id` in the GPU extension registry stored in the program config.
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
                std::vector<uint32_t> mutated_inputs,
                std::vector<uint32_t> host_read_inputs)
        : primitive_base(id, inputs, num_outputs, std::move(output_data_types)),
          provider_id(std::move(provider_id)),
          attrs_blob(encode_attrs(attrs)),
          attrs(decode_attrs(attrs_blob)),
          mutated_inputs(std::move(mutated_inputs)),
          host_read_inputs(std::move(host_read_inputs)) {}

    std::string provider_id;
    /// Canonical encoding of `attrs` (source of truth for hashing, comparison and serialization)
    std::string attrs_blob;
    ov::AnyMap attrs;
    /// Inputs written in place by the kernels (they are Parameters, validated by the plugin)
    std::vector<uint32_t> mutated_inputs;
    std::vector<uint32_t> host_read_inputs;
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
        seed = hash_range(seed, mutated_inputs.begin(), mutated_inputs.end());
        seed = hash_range(seed, host_read_inputs.begin(), host_read_inputs.end());
        return seed;
    }

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs)) {
            return false;
        }
        auto rhs_casted = downcast<const external_op>(rhs);
        return provider_id == rhs_casted.provider_id && attrs_blob == rhs_casted.attrs_blob && mutated_inputs == rhs_casted.mutated_inputs &&
               host_read_inputs == rhs_casted.host_read_inputs;
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<external_op>::save(ob);
        ob << provider_id;
        ob << attrs_blob;
        ob << mutated_inputs;
        ob << host_read_inputs;
        ob << fused_names;
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<external_op>::load(ib);
        ib >> provider_id;
        ib >> attrs_blob;
        ib >> mutated_inputs;
        ib >> host_read_inputs;
        ib >> fused_names;
        attrs = decode_attrs(attrs_blob);
    }
};

}  // namespace cldnn
