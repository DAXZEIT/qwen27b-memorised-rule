# NInfer release artifacts DAX-v1-27B (2026-11-25)

Built locally, nothing uploaded. Headers still carry three local provenance paths
(`metadata`, the source GGUF, the mmproj): to be sanitised with
`~/AI/ninfer-xl-hf/sanitize_headers.py` once the public repo names are fixed.

## Conversion

- Engine `ninfer-all` 7aa41aab, local diff sha256 `3f3b89ae…` — same as the 2026-11-16 DAX-v1-a build.
- Source GGUF: `weights-p2l/Qwen3.8-27B-DAX-v1-UD-Q4_K_XL.gguf` (sha256 `78a3ac0a…`, the file measured in P2p).
- Template resource: `corpus/p2o/chat-template-narrative-l12.jinja` (sha256 `868c778a…`, block lines 1 + 2).
- Vision source: `qwen38-build/mmproj-Qwen3.8-27B-Q8_0.gguf` (same as NInfer v3 and DAX-v1-a-vision).
- Recipe `qwen3_8_27b_gguf`, `--device cpu --rows-per-chunk 128 --name dax-v1-27b`; commands in
  `weights-p2l/ninfer-release/*.convert.log`.

| file | bytes | sha256 (unsanitised) |
|---|---|---|
| `DAX-v1-27B-UD-Q4_K_XL-text-mtp.ninfer` | 17 678 313 728 | `a542b018d99d9bcfd69be514ba64e9736201fcdb0142b30bc892355af3556b91` |
| `DAX-v1-27B-UD-Q4_K_XL-text-vision-mtp.ninfer` | 17 974 132 224 | `7d7062c4309d6ff4ed62e5241f1a533b22f2910ca6c1557986158b8cc034f852` |

## Object comparison against DAX-v1-a (`tools/compare_ninfer_objects.py`)

- text: 816 / 817 objects identical (descriptor + payload sha256) to `DAX-v1-a.ninfer`
  → `compare-text-vs-dax-v1-a.json`
- vision: 1151 / 1152 identical to `DAX-v1-a-vision.ninfer` → `compare-vision-vs-dax-v1-a-vision.json`
- The only differing object in both is `resource/text/chat_template.jinja`, whose payload sha256 is
  `868c778a…` = the l12 template file. The weights are those served as dax-v1-a since 2026-11-16
  (with the l12 template passed by `--chat-template` since 2026-11-19).

## Smoke under NInfer (3090, daily profile, `launch_dax_v1.sh a`, 2026-11-25 02:45)

- Load: weights ready 16.7 GiB in 3.7 s, CUDA graphs ready; `/v1/models` lists `dax-v1-a`,
  context 170000, inputs text/image/video.
- Embedded template: bare question "Combien font 17 × 23 ? Réponds en une ligne." (effort low) →
  prompt 151 tokens = the l12 template rendered offline (the five-line block renders 243).
  Answer `17 × 23 = **391**`, MTP 49/54 accepted.
- Vision: T3 screenshot (815×162 PNG) → read "Full access" correctly; model label copied as
  "a · V3.1 + B1n + bloc — N1nfer RK8V4 · 170K · vision Extra High" (one character wrong on small text).

## Rename + sanitisation (2026-11-25 03:25)

- GGUF renamed (`corpus/release-src/rename_gguf.py`): `weights-p2l/DAX-v1-27B-UD-Q4_K_XL.gguf`,
  sha256 `8e5a3a4ad4204eaa872adcecae53e6ea3ab1cf854086e787372e761d81a72061`. Against the P2p file
  (`Qwen3.8-27B-DAX-v1-UD-Q4_K_XL.gguf`, `78a3ac0a…`): 866/866 tensors identical, only `general.name`
  (→ `DAX-v1-27B`) and `general.basename` (→ `DAX-v1`) changed, embedded template = l12 file
  (`rename-gguf-cmp.txt`). The P2p measurement applies to it unchanged.
- NInfer headers sanitised (`corpus/release-src/sanitize_release.py`, calling
  `~/AI/ninfer-xl-hf/sanitize_headers.py:process`): reflink copies in `weights-p2l/ninfer-release/public/`,
  header rewritten at identical size, payload sha256 identical to the unsanitised build, no `/home` or `/tmp`
  string left. Provenance: base and vision → `Qwen/Qwen3.8-27B@1d4bf0f2…` (as in NInfer v3), gguf →
  `DAXZEIT/DAX-v1-27B-GGUF/DAX-v1-27B-UD-Q4_K_XL.gguf` (repo not created yet). Receipt `SANITIZE-RECEIPT.json`.

| file (public/) | sha256 |
|---|---|
| `DAX-v1-27B-UD-Q4_K_XL-text-mtp.ninfer` | `ead20762f7a619741fd96612faa876613e3d06d7de3de6f34b114f51f7d34704` |
| `DAX-v1-27B-UD-Q4_K_XL-text-vision-mtp.ninfer` | `d20744e1816ff17679a9bd0066c4e69ca53fe8f140064d355e006f061cbdbc93` |

- Smoke on the sanitised vision copy (served as dax-v1-a since 03:27): weights ready 2.8 s, CUDA graphs
  ready, bare question prompt 151 tokens + `17 × 23 = 391`, screenshot read "Full access". Text-only copy:
  parsed by `tools.artifact.reader` (817 objects), not loaded on the GPU.
