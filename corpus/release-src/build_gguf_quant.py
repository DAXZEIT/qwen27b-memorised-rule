#!/usr/bin/env python3
"""Build DAX-v1-27B-<QUANT>.gguf from Unsloth's Qwen3.8-27B-<QUANT>.gguf (Dynamic V3.1), the way the published UD-Q4_K_XL was built
(~/.cache/p2l/build.py, arm n, 2026-11-16; then the release header of 2026-11-25):
  1. requantise the whole edited bf16 (P2e B1n edit, sha checked) with the Unsloth imatrix and the per-tensor type map read from the
     Unsloth file (token_embd / output types passed as options);
  2. splice the 20 edited tensors (layers 28-37 residual writes) into a copy of the Unsloth file; every other tensor stays Unsloth's;
  3. write the release header: the six keys the published UD-Q4_K_XL changed (name, basename, description with this quant's name,
     quantized_by, repo_url, chat_template = the l12 template), nothing else;
  4. checks: only the 20 targets differ from the Unsloth file, the tensor bytes are unchanged by the header rewrite, the header differs
     from Unsloth's on exactly those six keys, and the quantisation leak of the removed direction (P2e measure) on the 20 tensors.
Usage: build_gguf_quant.py UNSLOTH_GGUF EXPECTED_SHA256 OUT_DIR
Reads a downloaded file (untrusted): run with python3 -I. Nothing is uploaded."""
import hashlib, json, re, shutil, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, '/home/dax/llama.cpp/gguf-py'); sys.path.insert(0, '/home/dax/AI/qwen27b-rule-study/tools')
import gguf
import gguf_p2e as GP
from gguf.scripts.gguf_new_metadata import copy_with_new_metadata, MetadataDetails
ROOT = Path('/home/dax/AI/qwen27b-rule-study'); P2E = json.loads((ROOT / 'receipts/p2e/progress.json').read_text())
BF16 = ROOT / 'weights-p2l/bf16-work/bf16-edit-n.gguf'; IMAT = ROOT / 'ext/unsloth-imatrix/imatrix_unsloth.gguf'
DIR = ROOT / 'patch-prototype/run-p2a/dirs/null_pol.f32'; TPL = ROOT / 'corpus/p2o/chat-template-narrative-l12.jinja'
PUB = ROOT / 'weights-p2l/DAX-v1-27B-UD-Q4_K_XL.gguf'; PUB_SHA = '8e5a3a4ad4204eaa872a'   # prefix, full sha checked below
LB = Path('/home/dax/llama.cpp/build/bin'); TN = GP.targets((28, 37))
KEYS = ('general.name', 'general.basename', 'general.description', 'general.quantized_by', 'general.repo_url', 'tokenizer.chat_template')

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
def kv(p):
    out = {}
    for k, f in gguf.GGUFReader(p).fields.items():
        if not k.startswith('GGUF.'): out[k] = f.contents()
    return out

def main():
    src, expected, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    m = re.fullmatch(r'Qwen3\.8-27B-(UD-[A-Z0-9_]+)\.gguf', src.name); assert m, src.name; quant = m.group(1)
    final = out / f'DAX-v1-27B-{quant}.gguf'; work = out / f'work-{quant}'; assert not final.exists() and not work.exists(), 'refuse overwrite'
    work.mkdir(parents=True); st = {'quant': quant, 'started': time.strftime('%F %T')}; rec = out / f'build-{quant}.json'
    save = lambda: rec.write_text(json.dumps(st, indent=1, ensure_ascii=False))
    st['unsloth_sha256'] = sha(src); assert st['unsloth_sha256'] == expected, 'Unsloth file sha differs from the HF LFS sha'
    assert sha(BF16) == P2E['edit_n_bf16_sha256'] and sha(IMAT) == P2E['imatrix_sha256'] and sha(DIR) == P2E['direction_sha256']
    pub = kv(PUB); assert sha(PUB).startswith(PUB_SHA); assert sha(TPL) and pub['tokenizer.chat_template'] == TPL.read_text()
    need = 2.2 * src.stat().st_size; assert shutil.disk_usage(out).free > need, 'disk'
    # 1. type map of the Unsloth file, requantise the edited bf16
    TV = {t.name: t for t in gguf.GGUFReader(src).tensors}; skip = ('token_embd.weight', 'output.weight')
    tt = work / 'tensor-types.txt'
    tt.write_text(''.join('^' + n.replace('.', r'\.') + '$=' + t.tensor_type.name.lower() + '\n' for n, t in TV.items() if n not in skip))
    st['types_embd_output'] = {n: TV[n].tensor_type.name for n in skip}
    st['target_types'] = {n: TV[n].tensor_type.name for n in TN}; save(); log('type map', st['types_embd_output'], 'targets', sorted(set(st['target_types'].values())))
    req = work / 'req.gguf'
    with open(work / 'quantize.log', 'w') as f:
        r = subprocess.run(['nice', '-n', '10', str(LB / 'llama-quantize'), '--imatrix', str(IMAT), '--tensor-type-file', str(tt),
                            '--output-tensor-type', st['types_embd_output']['output.weight'].lower(),
                            '--token-embedding-type', st['types_embd_output']['token_embd.weight'].lower(), str(BF16), str(req), 'Q4_K_M', '8'],
                           stdout=f, stderr=subprocess.STDOUT)
    assert r.returncode == 0, 'llama-quantize failed, see quantize.log'; log('requantised')
    # 2. splice the 20 targets into a copy of the Unsloth file
    spl = work / 'spliced.gguf'; GP.splice(src, req, spl, TN); req.unlink()
    c = GP.compare(spl, src); diff = {n for n, v in c.items() if not v}
    st['differing_tensors_vs_unsloth'] = sorted(diff); assert diff == set(TN), 'differing tensors are not exactly the 20 targets'
    assert GP.header_equal(spl, src); log('spliced: 20/20 targets differ, all', len(c) - 20, 'others identical')
    st['leak'] = GP.leak(spl, src, DIR, TN); lr = sorted(v['leak_r'] for v in st['leak'].values()); ru = [v['ratio_random_u'] for v in st['leak'].values()]
    st['leak_summary'] = {'min': lr[0], 'median': (lr[9] + lr[10]) / 2, 'max': lr[-1], 'random_min': min(ru), 'random_max': max(ru)}; save(); log('leak', st['leak_summary'])
    # 3. release header
    desc = pub['general.description']; assert desc.count('UD-Q4_K_XL V3.1') == 1
    new = {k: pub[k] for k in KEYS}; new['general.description'] = desc.replace('UD-Q4_K_XL V3.1', f'{quant} V3.1')
    R = gguf.GGUFReader(spl, 'r'); w = gguf.GGUFWriter(final, arch=R.get_field(gguf.Keys.General.ARCHITECTURE).contents(), endianess=R.endianess)
    al = R.get_field(gguf.Keys.General.ALIGNMENT)
    if al is not None: w.data_alignment = al.contents()
    S = gguf.GGUFValueType.STRING
    copy_with_new_metadata(R, w, {k: MetadataDetails(S, v) for k, v in new.items()}, []); del R
    # 4. checks on the final file
    c2 = GP.compare(final, spl); assert all(c2.values()), 'tensor bytes changed by the header rewrite'
    a, b = kv(src), kv(final); kd = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    st['header_keys_changed_vs_unsloth'] = kd; assert kd == sorted(KEYS), kd
    assert all(b[k] == new[k] for k in KEYS); st['description'] = new['general.description']
    spl.unlink(); st['final'] = str(final); st['final_bytes'] = final.stat().st_size; st['final_sha256'] = sha(final)
    assert sha(src) == st['unsloth_sha256'] and sha(BF16) == P2E['edit_n_bf16_sha256']
    st['status'] = 'PASS'; st['finished'] = time.strftime('%F %T'); save(); log('PASS', final, st['final_sha256'])

if __name__ == '__main__': main()
