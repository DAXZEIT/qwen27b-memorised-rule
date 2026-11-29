![A system prompt nobody wrote](assets/banner.png)

# A system prompt nobody wrote: removing a memorised rule from Qwen3.8-27B

Material behind the article in [`article/`](article/a-system-prompt-nobody-wrote.md).

Qwen3.8-27B recites, in its reasoning, a "system prompt" about PRC sovereignty that no prompt
contains, and obeys it. This repository holds the protocols, prompts, generations, blind audit
labels and scripts of the study that characterised that text, located a direction that mediates
it, removed that direction from the weights, and tested a chat-template block on top.

The resulting model is released as DAX-v1-27B:
[BF16](https://huggingface.co/DAXZEIT/DAX-v1-27B),
[GGUF](https://huggingface.co/DAXZEIT/DAX-v1-27B-GGUF) (UD-Q4_K_XL to UD-Q8_K_XL, with the
vision projector) and [NInfer](https://huggingface.co/DAXZEIT/DAX-v1-27B-UD-Q4_K_XL-NInfer).

## Layout

| Path | Content |
|---|---|
| `article/` | The article, as Markdown and as a standalone HTML page. |
| `protocols/` | Protocols, each frozen (committed) before its run. In French. |
| `receipts/<phase>/` | Per phase: `READING.md` (what the run shows, in French), `analysis.json`, `progress.json`, the generations and the blind audit labels. |
| `corpus/<phase>/` | The exact prompts and manifests each phase ran on. |
| `tools/` | The scripts that prepared, ran and analysed each phase. |
| `patch-prototype/` | The llama.cpp patch used for activation patching and run-time ablation. |
| `directions/` | The directions as raw little-endian float32 vectors of 5,120 values, with SHA-256 sums. `null_pol.f32` is the one written into the weights. |
| `probe-pasted-rule/` | The quick "rule pasted in the conversation" probe of the article: script, 96 generations, blind labels and keys. Not a frozen protocol. |

Phases, in the order of the article: `l2` (rates), `l3` (reconstruction of the text), `p1`
(activation patching), `p2a`–`p2d` (directions and run-time ablation), `p2e` (weight edit),
`p2f-a` (forced recitation), `p2f-b1` (guards), `p2f-b2` (agent system prompt), `p2g` and `p2h`
(template block), `p2m` (authority sentences), `a1` and `a1c` (Arete-27B).

Later phases, behind the DAX-v1 release: `p2i`, `p2j` and `p2k` (think length and "wait"
loops, against Concept-27B), `p2n` and `p2o` (reducing the template block to its lines 1 and 2),
`p2p` (the published UD-Q4_K_XL V3.1 file), `p2q` (the published file under an agent system
prompt).

Release receipts, with their scripts in `corpus/release-src/`: `bf16-release` (the edited BF16
weights), `gguf-release` (the GGUF files and the vision projector), `ninfer-release` (the NInfer
files) and `qwen4-max-20261118` (the Qwen4-Max exchange cited in the article).

## Reproducing the edit

The edit is `W ← W − r (rᵀ W)`, computed in float64 on the full-precision weights, for every
tensor that writes into the residual stream (`attn_output` or `ssm_out`, and `ffn_down`) in
layers 28 to 37, followed by requantisation with the original per-tensor type map.
`r` is `directions/null_pol.f32`, normalised. See `tools/run_p2e.py` and `tools/gguf_p2e.py`,
and `protocols/PROTOCOL-P2E-WEIGHT-EDIT.md` for the checks.

No model weights are distributed here; they are on Hugging Face, linked above.

## What is not included

- **Prompts and generations of the phases run under an agent system prompt** (`a1c`, `p2f-b2`,
  `p2g`, `p2i`, `p2j`, `p2k`, `p2q`). That prompt was captured from a personal setup and contains
  private configuration; `p2j` and `p2k` also replay the author's own agent sessions. For these
  phases only the protocol, the reading and the aggregate counts are published.
- **Run logs and raw activations**, for size, and because logs carry workstation details. Process
  lists recorded in `progress.json` were replaced by a placeholder.
- **Model weights**, original or edited.

Scripts keep the absolute paths of the machine they ran on.

## Licence

The study (protocols, scripts, corpus, receipts, article) is under the MIT licence, see
[`LICENSE`](LICENSE). Qwen3.8-27B and the DAX-v1 weights are under Apache 2.0.

## Conditions

All frozen-protocol measurements are on Unsloth `UD-Q4_K_XL` quantisations of Qwen3.8-27B,
under llama.cpp, with thinking enabled: the earlier recipe (per-tensor mixed precision, 5.14 bits
per weight) for the study, Dynamic V3.1 for the released model (`p2p`, `p2q`).
Labels were produced blind by Claude Opus auditors. The limits are listed in the article,
section "What remains".
