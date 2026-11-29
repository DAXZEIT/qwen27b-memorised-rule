#!/usr/bin/env python3
"""Re-run the P2e B1n edit on the local bf16 GGUF and check it reproduces edit_n_bf16_sha256.
Usage: redo_p2e_edit.py OUT.gguf RECEIPT.json"""
import hashlib, json, sys
from pathlib import Path
ROOT = Path('/home/dax/AI/qwen27b-rule-study'); sys.path.insert(0, str(ROOT / 'tools'))
import gguf_p2e as GP

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 24), b''): h.update(c)
    return h.hexdigest()

out, rec = sys.argv[1:3]
P = json.loads((ROOT / 'receipts/p2e/progress.json').read_text())
BF16 = '/home/dax/AI/qwen38-build/qwen3.8-27b-bf16.gguf'
DIR = ROOT / 'patch-prototype/run-p2a/dirs/null_pol.f32'
r = {'bf16': BF16, 'bf16_sha256': sha(BF16), 'dir': str(DIR), 'dir_sha256': sha(DIR), 'window': [28, 37]}
assert r['bf16_sha256'] == P['bf16_sha256'], 'bf16 drift'
assert P['direction'] == 'null_pol' and r['dir_sha256'] == P['direction_sha256'], 'direction drift'
r['report'] = GP.edit_bf16(BF16, out, DIR, (28, 37))
r['out'] = out; r['out_sha256'] = sha(out); r['expected'] = P['edit_n_bf16_sha256']
r['verdict'] = 'PASS' if r['out_sha256'] == r['expected'] else 'FAIL'
Path(rec).write_text(json.dumps(r, indent=1) + '\n'); print(r['verdict'], r['out_sha256'])
