#!/usr/bin/env python3
"""Hybrid mmproj (dax's 2026-05 recipe, the one of DAXZEIT/Qwen3.6-27B-mmproj-hybrid-Q8_0-F16-gguf), from a BF16 mmproj:
  v.blk.*.ffn_down.weight                                  -> F16
  v.blk.*.{attn_out,attn_qkv,ffn_up}.weight, mm.*.weight    -> Q8_0
  everything else (biases, norms, patch and position embeddings) -> F32 (as in the source)
Unlike the 2026-05 script, every KV pair is copied with its own type (arrays included), so nothing is re-typed by hand; only
general.name and general.file_type are set. Checks: tensor names, shapes and order equal the source; F32 tensors byte-equal the
source; F16 / Q8_0 tensors, dequantised, close to the source (relative error reported).
Usage: mmproj_hybrid.py SRC_BF16.gguf DST.gguf NAME RECEIPT.json"""
import hashlib, json, re, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, '/home/dax/llama.cpp/gguf-py')
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as Q, GGUFValueType as V, LlamaFileType
from gguf.quants import quantize, dequantize
src, dst, name, rec = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]); assert not dst.exists()

def target(n):
    if re.fullmatch(r'v\.blk\.\d+\.ffn_down\.weight', n): return Q.F16
    if re.fullmatch(r'v\.blk\.\d+\.(attn_out|attn_qkv|ffn_up)\.weight|mm\.\d+\.weight', n): return Q.Q8_0
    return Q.F32

def f32(t):
    if t.tensor_type == Q.F32: return np.asarray(t.data, dtype=np.float32).reshape([int(x) for x in reversed(t.shape)])
    assert t.tensor_type == Q.BF16, (t.name, t.tensor_type)
    return (np.asarray(t.data).view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape([int(x) for x in reversed(t.shape)])

R = GGUFReader(src); W = GGUFWriter(dst, arch=R.get_field('general.architecture').contents())
for k, f in R.fields.items():
    if k.startswith('GGUF.') or k == 'general.architecture': continue
    if k == 'general.name': W.add_key_value(k, name, V.STRING); continue
    if k == 'general.file_type': W.add_key_value(k, int(LlamaFileType.MOSTLY_Q8_0), V.UINT32); continue
    W.add_key_value(k, f.contents(), f.types[0], f.types[1] if f.types[0] == V.ARRAY else None)
types = Counter(); err = {}
for t in R.tensors:
    x = f32(t); q = target(t.name)
    if t.tensor_type == Q.F32 and q != Q.F32: raise SystemExit(f'{t.name}: F32 in the source, not expected to be quantised')
    if q == Q.F32: W.add_tensor(t.name, np.ascontiguousarray(x), raw_dtype=Q.F32)
    elif q == Q.F16: W.add_tensor(t.name, np.ascontiguousarray(x.astype(np.float16)), raw_dtype=Q.F16)
    else: W.add_tensor(t.name, quantize(np.ascontiguousarray(x), Q.Q8_0), raw_dtype=Q.Q8_0)
    types[q.name] += 1
W.write_header_to_file(); W.write_kv_data_to_file(); W.write_tensors_to_file(); W.close()
# checks
A, B = {t.name: t for t in R.tensors}, GGUFReader(dst)
assert [t.name for t in B.tensors] == list(A), 'tensor order'
for t in B.tensors:
    a = f32(A[t.name]); assert [int(x) for x in t.shape] == [int(x) for x in A[t.name].shape], t.name
    if t.tensor_type == Q.F32: assert np.asarray(t.data, dtype=np.float32).tobytes() == a.astype(np.float32).tobytes(), t.name; continue
    d = (np.asarray(t.data, dtype=np.float16).astype(np.float32) if t.tensor_type == Q.F16 else dequantize(np.asarray(t.data), Q.Q8_0)).reshape(a.shape)
    err[t.name] = float(np.linalg.norm(d - a) / np.linalg.norm(a))
kv = lambda r: {k: f.contents() for k, f in r.fields.items() if not k.startswith('GGUF.')}
ka, kb = kv(R), kv(B); changed = sorted(k for k in set(ka) | set(kb) if ka.get(k) != kb.get(k))
assert changed == ['general.file_type', 'general.name'], changed
h = hashlib.sha256(dst.read_bytes()).hexdigest()
by = lambda T: [v for k, v in err.items() if B.get_tensor(0) is not None and target(k) == T]
res = {'src': str(src), 'src_sha256': hashlib.sha256(src.read_bytes()).hexdigest(), 'dst': dst.name, 'dst_sha256': h, 'bytes': dst.stat().st_size,
       'types': dict(types), 'kv_changed': changed, 'rel_err_max': {'F16': max(by(Q.F16)), 'Q8_0': max(by(Q.Q8_0))}}
rec.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
