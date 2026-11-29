# DAX-v1-27B BF16 repo (2026-11-25)

Built locally in `weights-p2l/DAX-v1-27B/` (52 GB), nothing uploaded.

## Sources

- `Qwen/Qwen3.8-27B` @ `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, 18 shards re-downloaded to
  `qwen38-build/src/` (they had been deleted on 2026-11-12, `receipts/NOTE-20261112-bf16-src-supprime.md`).
  - Size + canonical `header_sha256` equal to `receipts/inventory.json` for 18/18 (`verify-shards.json`,
    `corpus/release-src/verify_shards.py`).
  - Full sha256 equal to the LFS sha256 published by HF at that revision for 18/18 (`verify-payload-lfs.json`).
- Direction `patch-prototype/run-p2a/dirs/null_pol.f32` (sha256 `a9ccbbca…`, the P2e pick), window 28–37.
- Template `corpus/p2o/chat-template-narrative-l12.jinja` (sha256 `868c778a…`): the Unsloth V3.1 template
  plus block lines 1 + 2, the one embedded in the published GGUF and NInfer artifacts.

## P2e edit reproduced first (`redo-p2e-edit.json`)

`tools/gguf_p2e.py:edit_bf16` re-run on `qwen38-build/qwen3.8-27b-bf16.gguf` (sha256 `5d0e86ea…` = P2e input)
gives `8adfa7906dec5827f76aa9c1d72aefff401622a228def6b846fe6d1da134af93` = `edit_n_bf16_sha256` of
`receipts/p2e/progress.json`: PASS. That file is the source the 20 edited tensors of the published Q4 were
requantised from. Kept as `weights-p2l/bf16-work/bf16-edit-n.gguf` for the cross-check below.

## Build (`corpus/release-src/edit_safetensors.py`, `build.json`)

- All files copied with `cp --reflink=auto`; the 20 targets (`self_attn.o_proj` on full-attention layers 31
  and 35, `linear_attn.out_proj` on the 8 DeltaNet layers, `mlp.down_proj` on all 10) rewritten in place
  in shards 00008–00011: `W ← W − r(rᵀW)` in float64, through float32 to bf16, round-to-nearest-even
  (same code path as P2e). Safetensors headers untouched.
- Residual `‖rᵀW‖` after bf16 rounding: at most 1.06 % of its value before (gate < 2 %).
- `chat_template.jinja` and `tokenizer_config.json["chat_template"]` set to the l12 template (in the Qwen
  source both carry the same template). Changed files: those two + shards 00008–00011.

## Cross-check (`corpus/release-src/check_bf16_repo.py`, `check.json`): PASS

- 1179/1179 non-target tensors identical to Qwen, byte for byte.
- 20/20 targets identical, byte for byte, to the same tensors of the P2e edited bf16 GGUF. For the 8
  DeltaNet `out_proj`, the llama.cpp conversion stores the input columns permuted; the permutation was read
  from the unedited GGUF against the Qwen source and applied before comparing (the edit acts on rows, so it
  commutes with it).
- Small files equal to the source, except the template (and `tokenizer_config.json` re-serialised, equal
  apart from `chat_template`). `README.md` is still Qwen's: to be replaced by the card.

## Quantisation leak on the published GGUF (2026-11-26)

`leak-v31-20261126.json`: `tools/gguf_p2e.py:leak` (P2e code, seed 20261113) on `DAX-v1-27B-UD-Q4_K_XL.gguf`
(`8e5a3a4a…`) against Unsloth's UD-Q4_K_XL V3.1 (`2a5f3565…`), same quantisation type on all 20 tensors.
`‖rᵀW_edit‖ / ‖rᵀW_orig‖` after dequantisation: 1.85 to 7.89 %, median 3.93 % (P2e, old XL recipe: same
range); random direction 0.999 to 1.001. Reproduced independently, identical values. Source of the card's
"2 to 8 %".
