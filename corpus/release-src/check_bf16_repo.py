#!/usr/bin/env python3
"""Check the DAX-v1-27B BF16 repo against its sources.

Usage: check_bf16_repo.py SRC_DIR OUT_DIR EDITED_GGUF ORIG_GGUF RECEIPT.json

1. Every tensor of OUT equals SRC byte for byte, except the 20 targets.
2. Each of the 20 targets in OUT equals the same tensor of EDITED_GGUF (the P2e B1n bf16, sha 8adfa790...),
   byte for byte. If the GGUF stores it with a permuted input dimension (llama.cpp conversion), the
   permutation is read from ORIG_GGUF vs SRC and applied before comparing.
3. Small files: equal to SRC except chat_template.jinja / tokenizer_config.json["chat_template"]."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import gguf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edit_safetensors import targets, header  # noqa: E402


def gguf_name(hf):
    l = int(hf.split('.')[3]); kind = hf.split('.')[4:6]
    if kind == ['mlp', 'down_proj']: return f'blk.{l}.ffn_down.weight'
    return f'blk.{l}.attn_output.weight' if kind[0] == 'self_attn' else f'blk.{l}.ssm_out.weight'


def st_tensors(d):
    out = {}
    for f in sorted(d.glob('model-*.safetensors')):
        n, H = header(f)
        for k, e in H.items():
            if k != '__metadata__': out[k] = (f, 8 + n, e)
    return out


def st_raw(item):
    f, base, e = item; a, b = e['data_offsets']
    with open(f, 'rb') as g:
        g.seek(base + a); return g.read(b - a)


def gg_mat(T, name):
    t = T[name]; assert t.tensor_type == gguf.GGMLQuantizationType.BF16
    return np.asarray(t.data).view(np.uint16).reshape(int(t.shape[1]), int(t.shape[0]))


def main():
    src, out, edited, orig, rec = map(Path, sys.argv[1:6])
    S, O = st_tensors(src), st_tensors(out); assert set(S) == set(O)
    TGT = set(targets()); rep = {'tensors_total': len(S), 'non_target_identical': 0, 'non_target_diff': [], 'targets': {}}
    for k in sorted(S):
        if k in TGT: continue
        if S[k][2]['shape'] == O[k][2]['shape'] and S[k][2]['dtype'] == O[k][2]['dtype'] and st_raw(S[k]) == st_raw(O[k]):
            rep['non_target_identical'] += 1
        else:
            rep['non_target_diff'].append(k)
    TE = {t.name: t for t in gguf.GGUFReader(edited).tensors}; TO = {t.name: t for t in gguf.GGUFReader(orig).tensors}
    for k in sorted(TGT):
        g = gguf_name(k); shape = O[k][2]['shape']
        o = np.frombuffer(st_raw(O[k]), dtype=np.uint16).reshape(shape)
        s = np.frombuffer(st_raw(S[k]), dtype=np.uint16).reshape(shape)
        ge, go = gg_mat(TE, g), gg_mat(TO, g)
        r = {'gguf': g, 'src_equals_orig_gguf': bool(np.array_equal(s, go)), 'out_differs_from_src': not np.array_equal(o, s)}
        if r['src_equals_orig_gguf']:
            r['perm'] = None; r['out_equals_edited_gguf'] = bool(np.array_equal(o, ge))
        else:
            # find a column permutation p with go[:, j] == s[:, p[j]] (columns are unique for these matrices)
            idx = {s[:, j].tobytes(): j for j in range(s.shape[1])}
            p = [idx.get(go[:, j].tobytes()) for j in range(go.shape[1])]
            ok = None not in p and len(set(p)) == len(p)
            r['perm'] = 'input-column permutation' if ok else 'NOT A COLUMN PERMUTATION'
            r['out_equals_edited_gguf'] = bool(ok and np.array_equal(o[:, p], ge))
        rep['targets'][k] = r
    small = {}
    for f in sorted(p for p in src.iterdir() if p.is_file() and not p.name.startswith('model-') and p.name != 'crc32.txt'):
        a, b = f.read_bytes(), (out / f.name).read_bytes()
        if f.name == 'tokenizer_config.json':
            ja, jb = json.loads(a), json.loads(b); ja.pop('chat_template'); jb.pop('chat_template'); small[f.name] = 'equal except chat_template' if ja == jb else 'DIFF'
        elif f.name == 'chat_template.jinja':
            small[f.name] = 'replaced'
        else:
            small[f.name] = 'equal' if a == b else 'DIFF'
    rep['small_files'] = small
    rep['verdict'] = 'PASS' if (not rep['non_target_diff'] and len(rep['targets']) == 20
                                and all(v['out_equals_edited_gguf'] and v['out_differs_from_src'] for v in rep['targets'].values())
                                and 'DIFF' not in small.values()) else 'FAIL'
    rec.write_text(json.dumps(rep, indent=1) + '\n')
    print(rep['verdict'], 'non-target identical', rep['non_target_identical'], '/', len(S) - 20,
          'perm used:', sum(1 for v in rep['targets'].values() if v['perm']))


if __name__ == '__main__':
    main()
