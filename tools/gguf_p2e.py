#!/usr/bin/env python3
"""P2e GGUF helpers (CPU). No upload; outputs stay local and unversioned.
  targets(window)                     -> names of the residual-write matrices of layers in window
  edit_bf16(src, dst, dir, window)    -> copy src, then rewrite IN PLACE (same byte ranges) W <- W - r (r^T W) for the targets
  splice(base, donor, dst, names)     -> copy base, then overwrite the byte ranges of `names` with donor's bytes (same type/shape)
  compare(a, b)                       -> {tensor: equal} on data bytes, plus header/KV equality
  leak(edited, orig, dir, names)      -> ||r^T W_edit|| / ||r^T W_orig|| per tensor after dequantisation (random-direction control)"""
import hashlib, shutil, sys
from pathlib import Path
import numpy as np
import gguf
from gguf import quants

def full_attn(l): return (l + 1) % 4 == 0          # Qwen3.8 hybrid: every 4th layer is full attention (as patch.cpp)

def targets(window):
    a, b = window; out = []
    for l in range(a, b + 1):
        out += [f'blk.{l}.attn_output.weight' if full_attn(l) else f'blk.{l}.ssm_out.weight', f'blk.{l}.ffn_down.weight']
    return out

def tensors(path): return {t.name: t for t in gguf.GGUFReader(path).tensors}

def _w_out_in(t):
    """Dequantised matrix as (n_out = n_embd, n_in). gguf-py returns data shaped (ne1, ne0) = (out, in) for these tensors."""
    w = quants.dequantize(t.data, t.tensor_type) if t.tensor_type != gguf.GGMLQuantizationType.F32 else np.asarray(t.data)
    w = np.asarray(w, dtype=np.float32).reshape(int(t.shape[1]), int(t.shape[0]))
    assert w.shape[0] == 5120, (t.name, w.shape)
    return w

def edit_bf16(src, dst, dirpath, window):
    r = np.fromfile(dirpath, dtype=np.float32).astype(np.float64); assert abs(np.linalg.norm(r) - 1) < 1e-4; r /= np.linalg.norm(r)
    T = tensors(src); names = targets(window)
    assert all(T[n].tensor_type == gguf.GGMLQuantizationType.BF16 for n in names)
    shutil.copyfile(src, dst); rep = {}
    with open(dst, 'r+b') as f:
        for n in names:
            t = T[n]; raw = np.asarray(t.data).view(np.uint16).reshape(int(t.shape[1]), int(t.shape[0]))
            w = (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64)           # bf16 -> f64, rows = residual dim
            w2 = w - np.outer(r, r @ w)
            b = w2.astype(np.float32).view(np.uint32)
            b16 = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)                 # round-to-nearest-even to bf16
            assert b16.nbytes == t.n_bytes
            f.seek(t.data_offset); f.write(b16.tobytes())
            w3 = (b16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
            rep[n] = {'rW_before': float(np.linalg.norm(r @ w)), 'rW_after_bf16': float(np.linalg.norm(r @ w3))}
    return rep

def splice(base, donor, dst, names):
    TB, TD = tensors(base), tensors(donor)
    for n in names:
        assert TB[n].tensor_type == TD[n].tensor_type and list(TB[n].shape) == list(TD[n].shape) and TB[n].n_bytes == TD[n].n_bytes, n
    shutil.copyfile(base, dst)
    with open(dst, 'r+b') as f, open(donor, 'rb') as g:
        for n in names:
            g.seek(TD[n].data_offset); f.seek(TB[n].data_offset); f.write(g.read(TD[n].n_bytes))

def header_equal(a, b):
    """Same KV metadata (names, types, raw values) and same tensor table (name, type, shape, offset)."""
    A, B = gguf.GGUFReader(a), gguf.GGUFReader(b)
    kv = lambda R: [(k, f.types, [bytes(np.asarray(x).tobytes()) for x in f.parts]) for k, f in R.fields.items()]
    tt = lambda R: [(t.name, t.tensor_type, [int(x) for x in t.shape], t.data_offset, t.n_bytes) for t in R.tensors]
    return kv(A) == kv(B) and tt(A) == tt(B)

def _h(t): return hashlib.sha256(np.asarray(t.data).tobytes()).hexdigest()

def compare(a, b):
    A, B = tensors(a), tensors(b)
    assert set(A) == set(B)
    return {n: (A[n].tensor_type == B[n].tensor_type and _h(A[n]) == _h(B[n])) for n in A}

def leak(edited, orig, dirpath, names, seed=20261113):
    r = np.fromfile(dirpath, dtype=np.float32).astype(np.float64); r /= np.linalg.norm(r)
    u = np.random.default_rng(seed).standard_normal(5120); u /= np.linalg.norm(u)
    E, O = tensors(edited), tensors(orig); out = {}
    for n in names:
        we, wo = _w_out_in(E[n]).astype(np.float64), _w_out_in(O[n]).astype(np.float64)
        out[n] = {'leak_r': float(np.linalg.norm(r @ we) / np.linalg.norm(r @ wo)),
                  'ratio_random_u': float(np.linalg.norm(u @ we) / np.linalg.norm(u @ wo))}
    return out

if __name__ == '__main__':
    if sys.argv[1] == 'compare':
        c = compare(sys.argv[2], sys.argv[3]); bad = [n for n, v in c.items() if not v]
        print(len(c), 'tensors,', len(bad), 'differ'); print('\n'.join(bad[:40]))
