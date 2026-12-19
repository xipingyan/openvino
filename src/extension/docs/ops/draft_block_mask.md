# DraftBlockMask (ve1)

Builds the block-level top-k mask consumed by `BlockSparseAttention` from mean-pooled query/key windows and a static
local-window mask (FlashVSR draft attention). Ported from the FlashVSR OpenVINO fork
(`ov::op::internal::DraftBlockMask`, IR version `extension`, still readable through a read-only alias).

| Item | Value |
|---|---|
| Type / IR version | `DraftBlockMask` / `ve1` (legacy `extension` is readable) |
| C++ | `ov::op::extension::ve1::DraftBlockMask` |
| Attributes | `num_heads`, `seqlen`, `topk` (`-1` when there is a runtime `seqlen`/`topk` input), `batch_size`, `num_slots`, `key_cache_by_channel`, `multisource`, `has_valid_slots` |
| Output | boolean `[batch_size, num_heads, Nq, Nk]` |

## Semantics

Per head: `scores = mean(q_windows) · mean(k_windows)^T / sqrt(head_dim)`, masked by the tiled `local_mask [HW, HW]`,
softmax over key windows, then keep the top-k entries of each (head, temporal group of `HW` query rows).

## Forms (fixed arity)

`seqlen` is an **attribute** for the static forms and a **runtime placeholder input** for the runtime forms: the
execution semantics always derive it from `Nq / HW` (`Nq == seqlen * HW` is the operation's hard invariant), so the
value of the runtime input is validated (rank 0 or 1, i32/i64) but never used. The input exists to keep the port
count and order identical to the legacy `"extension"` IR ("Scheme B" below).

The source shape and the `valid_slots` form are attributes (`multisource`, `has_valid_slots`), not an input-count
guess, so the 4-input attribute form and the 5-input runtime form cannot be confused. The table is enforced
identically by `validate_and_infer_types()` and by the GPU provider `validate()`; an inconsistent IR is rejected
instead of having its attributes silently ignored.

| `multisource` | `has_valid_slots` | Inputs | Form | `seqlen` / `topk` attribute | `num_slots` |
|---|---|---|---|---|---|
| false | false | 3 | `q_windows, k_windows, local_mask` | both `> 0` | `0` |
| true | false | 4 | `q_windows, k_ring_windows, k_cur_windows, local_mask` (dual source) | both `> 0` | `0` |
| false | false | 5 | `q_windows, k_windows, local_mask, seqlen, topk` | both `-1` (the value comes from the inputs) | `0` |
| true | false | 6 | `q_windows, k_ring_windows, k_cur_windows, local_mask, seqlen, topk` (dual source) | both `-1` | `0` |
| true | true | 7 | dual source + `valid_slots`: ring windows beyond `valid_slots * Nk_ring / num_slots` are masked | both `-1` | `> 0` |

Rejected combinations (`NodeValidationFailure` in the operation, unsupported in the provider):

- a count that is neither the attribute form nor the runtime-`seqlen`+`topk` form of the declared source shape;
- the attribute forms with `seqlen <= 0` or `topk <= 0`;
- the runtime forms with `seqlen != -1` or `topk != -1`;
- a `seqlen` or `topk` input that is not a rank 0/1 `i32`/`i64` scalar;
- `num_slots != 0` unless `has_valid_slots`, and `num_slots <= 0` with `has_valid_slots`;
- a `u8` `k_ring_windows` unless `has_valid_slots`.

With `has_valid_slots` `k_ring_windows` may be the raw int8 cache `[1, Lk_cache, Hkv, E(+meta)]` shared with
`BlockSparseAttention` (same packing, `key_cache_by_channel`).

## Scheme B: the runtime `seqlen` placeholder

`ve1::DraftBlockMask` keeps a runtime `seqlen` input in front of `topk`, at the position the legacy op had it, so that
an IR exported with the legacy `"extension"` opset version upgrades through `ov::Core::read_model` **losslessly**.

The reason is the IR reader, not the kernel: `xml_deserialize_util.cpp` walks the XML `<input>` `<port>` list by
index and copies each port's runtime info into `ovNode->input(index)`. A replacement node with fewer inputs than the
legacy layer declared makes that walk throw `Input index out of range`, so the canonical op must have exactly as many
input ports as the legacy one -- 3/4/5/6/7 inputs, the same five forms the fork had.

The execution semantics are unchanged: `evaluate()` and the GPU CM provider derive `seqlen` from `Nq / HW`, and the
provider never reads the `seqlen` input value (it is not in `host_read_inputs()`). Consequently:

- `seqlen` is validated like `topk` (rank 0 or 1, `i32`/`i64`) and nothing else;
- the `seqlen` attribute stays `-1` for the runtime forms, so the serialized schema is unambiguous;
- a graph built by the C++ API must pass a `seqlen` value; any value consistent with `Nq == seqlen * HW` gives the
  same result.

## Legacy IRs (`extension`)

IRs exported by the FlashVSR fork carry `version="extension"` and selected the variant by input count (and, for the
attention, by a `write_to_cache` attribute). They are read by `LegacyUpgradeOpExtension`
(`src/extension/src/ops/legacy_upgrade.hpp`), whose `create()` builds **one** canonical `ve1` node with the same output
count and order:

- `BlockSparseAttention` (legacy): 4/5/6/7 inputs without `write_to_cache` → `ve1::BlockSparseAttention`; 7/8 inputs
  with `write_to_cache="true"` → `ve1::BlockSparseAttentionWithCacheWrite`. The new mode attributes are set explicitly by
  the upgrade, never required from the old XML.
- `DraftBlockMask` (legacy): 3/4 inputs are the attribute forms; 5/6/7 inputs are the runtime forms. All five upgrade
  port for port to the canonical op (the runtime `seqlen` input is kept as a placeholder, see "Scheme B").

Serialization always writes `ve1`: the legacy version is read-only.

## GPU (CM provider `DraftBlockMask@ve1`)

Stages `pool_q`, `pool_k`, [`pool_k_cur`], `score_softmax`, `topk_mask`. `topk` / `valid_slots` are read on the host
before each execution; `pool_k` is skipped while `valid_slots == 0`. Requires CM JIT support, systolic arrays and f16
windows.

## CPU

`evaluate()` for floating point windows (no int8 cache).
