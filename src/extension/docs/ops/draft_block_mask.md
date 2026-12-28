# DraftBlockMask (ve1)

Builds the block-level top-k mask consumed by the `BlockSparseAttention` family from mean-pooled query/key windows and a
static local-window mask (FlashVSR draft attention). Ported from the FlashVSR OpenVINO fork
(`ov::op::internal::DraftBlockMask`, IR version `extension`, still readable through a read-only alias).

| Item | Value |
|---|---|
| Type / IR version | `DraftBlockMask` / `ve1` (legacy `extension` is readable) |
| C++ | `ov::op::extension::ve1::DraftBlockMask` |
| Attributes | `num_heads`, `num_slots`, `k_ring_layout` |
| Output | boolean `[1, num_heads, Nq, Nk]` (`Nk = Nk_ring + Nk_cur`) |

## Semantics

Per head: `scores = mean(q_windows) · mean(k_windows)^T / sqrt(head_dim)`, masked by the tiled `local_mask [HW, HW]`,
softmax over key windows, then keep the top-k entries of each (head, temporal group of `HW` query rows). The number of
temporal groups (`seqlen`) is always `Nq / HW`. `k_windows` is `concat(k_ring_windows, k_cur_windows)` along the window
axis; the two sources are pooled independently and never physically concatenated.

The mask is computed once (the windows carry no batch axis), so the output has a batch dimension of `1`. The consumers
(`BlockSparseAttention`, `DualSourceBlockSparseAttention`, `BlockSparseAttentionWithCacheWrite`) accept a `block_mask` of
batch `1` and broadcast it across their own batch, so there is no `batch_size` attribute.

## Inputs (fixed arity of 6)

| # | Name | Shape / type |
|---|---|---|
| 0 | `q_windows` | `[Nq, block_s, D]`, floating point |
| 1 | `k_ring_windows` | by `k_ring_layout`, see below |
| 2 | `k_cur_windows` | `[Nk_cur, block_s, D]`, the type of `q_windows` |
| 3 | `local_mask` | `[HW, HW]` boolean (or `u8`), always square |
| 4 | `topk` | rank 0 / 1 `i32` / `i64`: key blocks kept per (head, temporal group) |
| 5 | `valid_slots` | rank 0 / 1 `i32` / `i64`: leading ring slots holding real history, in `[0, num_slots]` |

`k_ring_windows` is always the full ring buffer; its window count may be dynamic on the graph (the ring length travels to
the kernels as a dispatch scalar, never as a JIT define), and `valid_slots` says how many of its `num_slots` ring
slots hold history; every ring window at or beyond `valid_slots * Nk_ring / num_slots` is forced to a masked score. The
`seqlen` input and attribute of the legacy op no longer exist.

### `k_ring_layout`

The layout of `k_ring_windows` is an explicit attribute, never guessed from dtype or rank:

| `k_ring_layout` | `k_ring_windows` | `Nk_ring` |
|---|---|---|
| `uncompressed` | rank 3 `[Nk_ring, block_s, D]`, the type of `q_windows` | dim 0 |
| `u8_by_token` | rank 4 raw int8 cache `[1, Lk_cache, Hkv, E(+meta)]`, `u8`, one affine scale/zero-point pair per token | `Lk_cache / block_s` |
| `u8_by_channel` | rank 4 raw int8 cache, `u8`, one pair per 16-token group per channel (`is_key_by_channel`) | `Lk_cache / block_s` |

Rejected combinations (`NodeValidationFailure` in the operation, unsupported in the provider):

- an input count other than 6 (7 with the ignored legacy `seqlen`, see the legacy workaround), an unknown
  `k_ring_layout`, `num_heads <= 0` or `num_slots <= 0`;
- a rank-4 `k_ring_windows` that is not `u8`, a `u8_*` layout with a rank-3 ring (or `uncompressed` with a rank-4 one);
- `Lk_cache % block_s != 0` (one shared derivation, `derive_nk_ring()` in `draft_block_mask_shape_inference.hpp`);
- `Nk_ring % num_slots != 0`, or `Nk_ring` / `Nk_cur` not a multiple of `HW`;
- a `topk` or `valid_slots` input that is not a rank 0/1 `i32`/`i64` scalar.

`valid_slots` is a runtime value. `DraftBlockMask::evaluate()` throws when `valid_slots < 0` or `valid_slots > num_slots`;
the GPU provider clamps it to `[0, num_slots]` on the device instead (a negative value masks the whole ring, a larger one
keeps all of it), so no host synchronization is needed per execution.

## Legacy IRs (`extension`)

IRs exported by the FlashVSR fork carry `version="extension"` and selected the variant by input count. They are read by
`LegacyUpgradeOpExtension` (`src/extension/src/ops/legacy_upgrade.hpp`), whose `create()` builds **one** canonical `ve1`
node with the same output count and order. The forms map to the fixed-arity op as follows:

| Legacy inputs | Mapping |
|---|---|
| 4 `q, k_ring, k_cur, local_mask` (attribute `topk`) | `topk` constant from the attribute, whole ring valid (`num_slots = 1`, `valid_slots = 1`) |
| 5 `q, k, local_mask, seqlen, topk` (temporary bridge) | `k` becomes `k_cur`, `k_ring` the empty Constant `[0, block_s, D]` of `q`'s type, `topk` = input 4, `seqlen` dropped, whole ring valid |
| 6 `..., local_mask, seqlen, topk` | `seqlen` dropped, whole ring valid |
| 7 `..., local_mask, seqlen, topk, valid_slots` | `seqlen` kept as an ignored 7th input, `num_slots` from the attribute |

**NOTE**: the 5-input single-source form is temporary support for pre-ve1 FlashVSR IRs; remove it once those IRs are
re-exported. It needs `q_windows` with static `block_s` and `D`, and a `k` of `q`'s element type. The 3-input single-source form
is rejected.

A `u8` ring selects `u8_by_channel` / `u8_by_token` from the legacy `key_cache_by_channel` attribute. The legacy
`seqlen` and `batch_size` attributes are ignored (`seqlen` is `Nq / HW`; the single-batch mask is broadcast by its
consumer).

The IR reader walks the XML `<input>` `<port>` list and addresses `ovNode->input(index)` per port
(`xml_deserialize_util.cpp`), so the upgraded node must have a port for every port of the legacy layer: all four forms
(4, 5, 6 and 7 ports) read back from a real IR. The 7-port form relies on the legacy workaround below.

### LEGACY WORKAROUND: the ignored `seqlen` input (remove when the legacy IRs are re-exported)

The 7-input legacy form keeps its `seqlen` as an **optional, ignored 7th input** (`kLegacyInputs` in
`draft_block_mask.hpp`), laid out as `[q_windows, k_ring_windows, k_cur_windows, local_mask, topk, valid_slots,
seqlen]`. Only `create_from_legacy()` builds it; every other form of the node has 6 inputs, `kInputs` and every input
index stay unchanged, and no kernel (reference or GPU) ever reads input 6.

Everything tagged `LEGACY WORKAROUND:` is grep-able and goes away in the same change, once the FlashVSR fork re-exports
its IRs with the `ve1` version:

- `include/openvino/extension/dev/ops/ve1/draft_block_mask.hpp`: `kLegacyInputs` and the 7-input constructor;
- `src/ops/ve1/draft_block_mask.cpp`: the 7-input constructor, the 6-or-7 acceptance in `validate_and_infer_types()`,
  `clone_with_new_inputs()` and `evaluate()`;
- `src/ops/common/draft_block_mask_shape_inference.hpp`: the 6-or-7 input-count check;
- `src/ops/ve1/draft_block_mask_legacy.cpp`: carrying `seqlen` into the upgraded node for the 7-input form;
- `src/gpu/ve1/providers/draft_block_mask_provider.cpp`: the 6-or-7 arity check in `validate()`;
- `src/ops/legacy_upgrade.hpp` and the tagged tests.

Saving an upgraded model writes a 7-port `ve1` layer. Such IRs stop loading together with the workaround, so re-export
them from the source model; loading and re-saving a legacy IR keeps the 7th port.

Serialization always writes `ve1`: the legacy version is read-only.

## GPU (provider `DraftBlockMask@ve1`)

Stages `pool_q`, `pool_k`, `pool_k_cur`, `score_softmax`, `topk_mask`, all of them every execution. `topk` is read on the
host before each execution; `valid_slots` stays in device memory and is read by `pool_k` and `score_softmax` (no host
synchronization). The ring length is a dispatch scalar, so the stages of a node with a dynamic ring are built once and
reused for every later shape: `pool_k` writes a zero row for a ring window that holds no history yet, and `score_softmax`
masks those columns. The `topk_mask` stage writes the single batch slice. Requires f16 windows. The kernels are OpenCL C
(`src/gpu/ve1/kernels/ocl/`); `pool_*` and `score_softmax` run one subgroup of 16 per (window, head).

## CPU

`evaluate()` for floating point windows with the `uncompressed` layout (no int8 cache).
