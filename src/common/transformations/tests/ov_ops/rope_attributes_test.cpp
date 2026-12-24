// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>
#include <pugixml.hpp>

#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <utility>

#include "openvino/core/model.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/xml_util/constant_writer.hpp"
#include "openvino/xml_util/xml_serialize_util.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"

namespace {

using ov::op::internal::RoPE;

ov::Tensor make_weights_tensor(const std::string& bin) {
    ov::Tensor weights(ov::element::u8, ov::Shape{bin.size()});
    if (!bin.empty()) {
        std::memcpy(weights.data(), bin.data(), bin.size());
    }
    return weights;
}

// ov::pass::Serialize always emits the graph body as a binary blob, so it cannot be inspected as text.
// Serialize through ov::util::XmlSerializer with data_is_temporary=true to get a readable IR document.
std::string serialize_to_readable_xml(const std::shared_ptr<ov::Model>& model, std::stringstream& bin) {
    ov::util::ConstantWriter constant_writer(bin, /*enable_compression=*/false);
    pugi::xml_document doc;
    auto net = doc.append_child("net");
    ov::util::XmlSerializer serializer(net,
                                       "net",
                                       constant_writer,
                                       static_cast<int64_t>(ov::pass::Serialize::Version::IR_V11),
                                       /*deterministic=*/false,
                                       /*compress_to_fp16=*/false,
                                       ov::element::dynamic,
                                       /*data_is_temporary=*/false);

    struct ModelAccessor : public ov::ValueAccessor<std::shared_ptr<ov::Model>> {
        std::shared_ptr<ov::Model> m_model;
        explicit ModelAccessor(std::shared_ptr<ov::Model> model) : m_model(std::move(model)) {}
        const ov::DiscreteTypeInfo& get_type_info() const override {
            static const ov::DiscreteTypeInfo type_info{"ModelAccessor"};
            return type_info;
        }
        const std::shared_ptr<ov::Model>& get() override {
            return m_model;
        }
        void set(const std::shared_ptr<ov::Model>& value) override {
            m_model = value;
        }
    } model_accessor(model);
    serializer.on_adapter("net", model_accessor);

    std::stringstream xml;
    doc.save(xml);
    return xml.str();
}

std::shared_ptr<RoPE> find_rope(const std::shared_ptr<ov::Model>& model) {
    std::shared_ptr<RoPE> result;
    for (const auto& op : model->get_ops()) {
        if (auto rope = ov::as_type_ptr<RoPE>(op)) {
            result = rope;
        }
    }
    return result;
}

// Drop every "config.cos_sin_ndims" attribute, reproducing IR written before the attribute was introduced.
std::string remove_cos_sin_ndims_attribute(const std::string& xml) {
    pugi::xml_document doc;
    const auto parse_result = doc.load_string(xml.c_str());
    OPENVINO_ASSERT(parse_result, "Cannot parse serialized IR: ", parse_result.description());
    const auto layers = doc.child("net").child("layers");
    OPENVINO_ASSERT(layers, "Serialized IR has no <layers> section");
    for (auto layer = layers.child("layer"); layer; layer = layer.next_sibling("layer")) {
        for (auto data = layer.child("data"); data; data = data.next_sibling("data")) {
            data.remove_attribute("config.cos_sin_ndims");
        }
    }
    std::stringstream out;
    doc.save(out);
    return out.str();
}

}  // namespace

// cos_sin_ndims is consumed by the GPU RoPE kernel (COS_SIN_TABLE_OFFSET). It must survive IR serialization,
// otherwise a deserialized model silently uses the default value 0 and produces wrong results.
TEST(RoPEConfigTest, CosSinNdimsSurvivesSerializeDeserializeRoundTrip) {
    RoPE::Config config;
    config.rotary_ndims = 128;
    config.cos_sin_ndims = 64;
    config.head_cnt = 12;
    config.head_size = 128;

    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 12, 128});
    auto cos = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1, 64});
    auto sin = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 1, 64});
    auto rope = std::make_shared<RoPE>(ov::OutputVector{x, cos, sin}, config);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{x, cos, sin});

    std::stringstream bin;
    const std::string xml_text = serialize_to_readable_xml(model, bin);

    // The attribute must actually be emitted into the IR, not just round-trip in the visitor.
    const std::string cos_sin_ndims_attr = "cos_sin_ndims=\"64\"";
    EXPECT_NE(xml_text.find(cos_sin_ndims_attr), std::string::npos);
    EXPECT_NE(xml_text.find("rotary_ndims=\"128\""), std::string::npos);

    ov::Core core;
    core.add_extension(ov::OpExtension<RoPE>());
    auto loaded_model = core.read_model(xml_text, make_weights_tensor(bin.str()));

    auto loaded_rope = find_rope(loaded_model);
    ASSERT_NE(loaded_rope, nullptr);
    EXPECT_EQ(loaded_rope->get_config().cos_sin_ndims, 64u);
    EXPECT_EQ(loaded_rope->get_config().rotary_ndims, 128u);

    // Backward compatibility: IR produced before the attribute existed must still load, falling back to the
    // default 0 (the pre-cos_sin_ndims behavior).
    const std::string legacy_xml = remove_cos_sin_ndims_attribute(xml_text);
    EXPECT_EQ(legacy_xml.find("cos_sin_ndims"), std::string::npos);

    auto legacy_model = core.read_model(legacy_xml, make_weights_tensor(bin.str()));
    auto legacy_rope = find_rope(legacy_model);
    ASSERT_NE(legacy_rope, nullptr);
    EXPECT_EQ(legacy_rope->get_config().cos_sin_ndims, 0u);
    EXPECT_EQ(legacy_rope->get_config().rotary_ndims, 128u);
}
