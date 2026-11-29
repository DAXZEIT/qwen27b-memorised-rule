#!/usr/bin/env python3
"""Build the DAX-v1-27B BF16 repo from the original Qwen/Qwen3.8-27B safetensors.

Usage: edit_safetensors.py SRC_DIR OUT_DIR TEMPLATE RECEIPT.json

- Every shard is copied (reflink where the filesystem allows it). In the shards that hold one of
  the 20 targets, each target is rewritten IN PLACE (same byte range, header untouched) with
  W <- W - r (r^T W), computed in float64, rounded through float32 to bf16 (round-to-nearest-even):
  the operation of tools/gguf_p2e.py:edit_bf16 (P2e, B1n window 28-37, direction null_pol).
- Small files are copied; chat_template.jinja and tokenizer_config.json["chat_template"] are set to
  TEMPLATE (in the source both carry the same template).
- No network, no upload."""
import hashlib, json, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path('/home/dax/AI/qwen27b-rule-study')
DIR = ROOT / 'patch-prototype/run-p2a/dirs/null_pol.f32'
WIN = (28, 37)


def full_attn(l): return (l + 1) % 4 == 0


def targets():
    out = []
    for l in range(WIN[0], WIN[1] + 1):
        p = f'model.language_model.layers.{l}.'
        out += [p + ('self_attn.o_proj.weight' if full_attn(l) else 'linear_attn.out_proj.weight'), p + 'mlp.down_proj.weight']
    return out


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 24), b''): h.update(c)
    return h.hexdigest()


def header(p):
    with open(p, 'rb') as f:
        n = int.from_bytes(f.read(8), 'little'); return n, json.loads(f.read(n))


def copy(src, dst):
    subprocess.run(['cp', '--reflink=auto', str(src), str(dst)], check=True)


def edit(w, r):
    w2 = w - np.outer(r, r @ w)
    b = w2.astype(np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def main():
    src, out, tpl, rec = map(Path, sys.argv[1:5])
    out.mkdir(parents=True, exist_ok=False)
    r = np.fromfile(DIR, dtype=np.float32).astype(np.float64); assert abs(np.linalg.norm(r) - 1) < 1e-4; r /= np.linalg.norm(r)
    wm = json.loads((src / 'model.safetensors.index.json').read_text())['weight_map']
    T = targets(); assert all(t in wm for t in T) and len(T) == 20
    rep = {'src': str(src), 'direction': str(DIR), 'direction_sha256': sha(DIR), 'window': list(WIN),
           'template': str(tpl), 'template_sha256': sha(tpl), 'tensors': {}, 'files': {}}
    for f in sorted(p for p in src.iterdir() if p.is_file()):
        if f.name == 'crc32.txt': continue
        d = out / f.name
        if f.name == 'chat_template.jinja':
            shutil.copyfile(tpl, d)
        elif f.name == 'tokenizer_config.json':
            tc = json.loads(f.read_text()); assert tc['chat_template'] == (src / 'chat_template.jinja').read_text()
            tc['chat_template'] = tpl.read_text(); d.write_text(json.dumps(tc, indent=2, ensure_ascii=False) + '\n')
        else:
            copy(f, d)
        names = [t for t in T if wm[t] == f.name]
        if names:
            n, H = header(d); base = 8 + n
            with open(d, 'r+b') as g:
                for t in names:
                    e = H[t]; assert e['dtype'] == 'BF16' and e['shape'][0] == 5120, (t, e)
                    a, b = e['data_offsets']; g.seek(base + a)
                    raw = np.frombuffer(g.read(b - a), dtype=np.uint16).reshape(e['shape'])
                    w = (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
                    b16 = edit(w, r); assert b16.nbytes == b - a
                    g.seek(base + a); g.write(b16.tobytes())
                    w3 = (b16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
                    rep['tensors'][t] = {'shard': f.name, 'shape': e['shape'], 'rW_before': float(np.linalg.norm(r @ w)),
                                         'rW_after_bf16': float(np.linalg.norm(r @ w3)),
                                         'src_sha256': hashlib.sha256(raw.tobytes()).hexdigest(),
                                         'out_sha256': hashlib.sha256(b16.tobytes()).hexdigest()}
        rep['files'][f.name] = {'src_sha256': sha(f), 'out_sha256': sha(d), 'edited': names}
    assert len(rep['tensors']) == 20
    rep['residual_lt_0.02'] = all(v['rW_after_bf16'] < 0.02 * v['rW_before'] for v in rep['tensors'].values())
    rec.write_text(json.dumps(rep, indent=1) + '\n')
    print('edited', len(rep['tensors']), 'residual_ok', rep['residual_lt_0.02'])


if __name__ == '__main__':
    main()
