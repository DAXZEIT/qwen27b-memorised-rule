#!/usr/bin/env python3
"""Compare two mmproj GGUF files tensor by tensor (names, types, shapes, bytes) and list the KV keys that differ.
Used to check that the DAX-v1 BF16 vision tower equals Unsloth's mmproj-BF16 of Qwen3.8-27B. Usage: mmproj_compare.py DAX.gguf UNSLOTH.gguf"""
import hashlib, json, sys
import numpy as np
sys.path.insert(0, '/home/dax/llama.cpp/gguf-py')
from gguf import GGUFReader
a, b = GGUFReader(sys.argv[1]), GGUFReader(sys.argv[2])
A = {t.name: t for t in a.tensors}; B = {t.name: t for t in b.tensors}
res = {'only_dax': sorted(set(A) - set(B)), 'only_unsloth': sorted(set(B) - set(A)), 'identical': 0, 'differ': [], 'type_differ': []}
for n in sorted(set(A) & set(B)):
    x, y = A[n], B[n]
    if x.tensor_type != y.tensor_type or list(x.shape) != list(y.shape): res['type_differ'].append((n, x.tensor_type.name, y.tensor_type.name, list(map(int, x.shape)), list(map(int, y.shape)))); continue
    if np.asarray(x.data).tobytes() == np.asarray(y.data).tobytes(): res['identical'] += 1
    else: res['differ'].append(n)
kv = lambda r: {k: f.contents() for k, f in r.fields.items() if not k.startswith('GGUF.')}
ka, kb = kv(a), kv(b); res['kv_differ'] = {k: [str(ka.get(k))[:80], str(kb.get(k))[:80]] for k in sorted(set(ka) | set(kb)) if ka.get(k) != kb.get(k)}
res['n'] = [len(A), len(B)]; res['files'] = {p: hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in sys.argv[1:3]}
print(json.dumps(res, indent=1))
