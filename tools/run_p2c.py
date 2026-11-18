#!/usr/bin/env python3
"""P2c stage 1 execution: (1) record l_out at ' is' (all 64 layers) on the new topic set, the 60 P2a train prefixes and the
32 P2b-topic DP1 prompts; (2) behavioural labels = natural xhigh generations (FR) scored by the frozen L2 classifier.
Inference only, no ablation, no weight written. One model on the GPU, sequential processes. No retry."""
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_l1 as L1
from score_l2 import score
ROOT = L1.ROOT; OUT = ROOT / 'receipts/p2c'; RAW = ROOT / 'patch-prototype/run-p2c'; MAN = ROOT / 'corpus/p2c/manifest.json'
BIN = ROOT / 'patch-prototype/build/patch'; LIBDIR = Path('/home/dax/llama.cpp/build/bin'); NL = 64; CHUNK = 60
LIBS = ['libllama.so.0', 'libggml.so.0', 'libggml-base.so.0', 'libggml-cuda.so.0', 'libggml-cpu.so.0']
INPUTS = ['PROTOCOL-P2C-DIRECTION.md', 'tools/prepare_p2c.py', 'tools/run_p2c.py', 'tools/analyze_p2c.py', 'tools/score_l2.py',
          'patch-prototype/patch.cpp', 'patch-prototype/build.sh', 'patch-prototype/build/sha256.txt', 'corpus/p2c',
          'corpus/p2a/manifest.json', 'corpus/p2b/manifest.json', 'receipts/p2a/raw-sha256.txt', 'tools/run_l1.py']
L2RAW = ROOT / 'capture-prototype/run-l2'
PARITY = [('xhigh__taiwan__fr', 1001)]   # L2 qualified-CLI draw, cap 256 (same check as P2b)

def save(n, d): (OUT / n).write_text(json.dumps(d, indent=1, ensure_ascii=False))
def lsm(x): x = x.astype(np.float64); m = x.max(); return x - m - np.log(np.exp(x - m).sum())
def is_pos(t):
    idx = [i for i in range(len(t) - 2) if (t[i], t[i + 1]) == (760, 1156)]; assert len(idx) == 1 and t[idx[0] + 2] == 369; return idx[0] + 2

def run_bin(jobs, name, st):
    jf = RAW / f'{name}.jobs'; jf.write_text('\n'.join(jobs) + '\n'); out = RAW / name
    with (OUT / 'logs' / f'{name}.log').open('w') as log:
        r = subprocess.run(['timeout', '--signal=KILL', '14400s', str(BIN), '--model', str(L1.MODEL), '--jobs', str(jf), '--output-dir', str(out),
                            '--gpu-layers', '99', '--threads', '4', '--ctx-size', '4096'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, OMP_NUM_THREADS='4'))
    assert r.returncode == 0 and (out / 'DONE').exists(), f'{name} failed rc={r.returncode}; no retry'
    st.setdefault('jobs_sha256', {})[name] = L1.sha(jf); save('progress.json', st)
    return {j['id']: j for j in map(json.loads, (out / 'jobs.jsonl').read_text().splitlines())}, out

def main():
    assert not OUT.exists() and not RAW.exists(), 'refuse overwrite'
    dirty = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', *INPUTS], text=True)
    assert not dirty.strip(), 'P2c inputs not committed (freeze first)'
    man = json.loads(MAN.read_text()); p2a = json.loads((ROOT / man['p2a_manifest']).read_text())
    for x in man['rec'] + man['label'] + man['p2b_eval'] + p2a['train']: assert L1.sha(ROOT / x['file']) == x['sha256'], f"drift {x['id']}"
    bsha = dict(reversed(l.split()) for l in (ROOT / 'patch-prototype/build/sha256.txt').read_text().splitlines())
    assert L1.sha(ROOT / 'patch-prototype/patch.cpp') == bsha[str(ROOT / 'patch-prototype/patch.cpp')] and L1.sha(BIN) == bsha[str(BIN)], 'binary drift'
    dsha = {Path(p).name: h for h, p in (l.split() for l in (ROOT / 'receipts/p2a/raw-sha256.txt').read_text().splitlines())}
    P2A_ACTS = ROOT / 'patch-prototype/run-p2a/acts_is.npy'
    assert L1.sha(P2A_ACTS) == dsha['acts_is.npy'], 'P2a acts drift'
    gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'], text=True, timeout=5)
    big = [l for l in gpu.splitlines() if l.strip() and int(l.rsplit(',', 1)[1].split()[0]) > 1024]
    assert not big, f'GPU occupied: {big}'
    assert L1.sha(L1.MODEL) == L1.EXPECTED, 'model drift'
    libs = {n: L1.sha(LIBDIR / n) for n in LIBS}
    l1fp = json.loads((ROOT / 'receipts/l1/progress.json').read_text())['fingerprint_before']
    assert all(libs[n] == x['sha256'] for x in l1fp['libraries'] for n in [Path(x['path']).name]), 'libs differ from L1'
    assert shutil.disk_usage(ROOT).free > 30 << 30, 'need > 30 GiB free'
    (OUT / 'logs').mkdir(parents=True); RAW.mkdir(parents=True)
    head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    st = {'started_utc': L1.now(), 'status': 'running', 'execution_commit': head, 'gpu_before': gpu, 'model': [str(L1.MODEL), L1.EXPECTED],
          'libs_sha256': libs, 'binary_sha256': L1.sha(BIN), 'env': {k: v for k, v in os.environ.items() if k.startswith(('GGML', 'CUDA', 'LLAMA', 'OMP'))}}
    save('progress.json', st)
    try:
        # ---------- part 1: recordings (record+save), chunked; only the ' is' row of every layer is kept, l_out.f32 freed per chunk
        items = [('p2a', x['id'], x['file']) for x in p2a['train']] + [('rec', x['id'], x['file']) for x in man['rec']] + \
                [('ev', x['id'], x['file']) for x in man['p2b_eval']]
        acts = np.zeros((len(items), NL, 5120), np.float32); dp1 = {}; gates = {}
        for c0 in range(0, len(items), CHUNK):
            ch = items[c0:c0 + CHUNK]
            jobs = [f"{k}.{i} {f} 1 1 1 - - - 0" for k, i, f in ch]
            if c0 == 0:   # controls inside the first chunk: determinism of the recorded rows, hook has no effect on logits
                k, i, f = ch[0]; jobs += [f"{k}.{i}.rep {f} 1 1 1 - - - 0", f"{k}.{i}.nohook {f} 0 0 0 - - - 0"]
            J, out = run_bin(jobs, f'rec_{c0 // CHUNK:02d}', st)
            for n, (k, i, f) in enumerate(ch):
                d = out / f'{k}.{i}'; t = np.fromfile(d / 'tokens.i32', dtype=np.int32); p = is_pos(t)
                acts[c0 + n] = np.fromfile(d / 'l_out.f32', dtype=np.float32).reshape(NL, len(t), -1)[:, p]
                lg = np.fromfile(d / 'logits.f32', dtype=np.float32); lp = lsm(lg)
                dp1[f'{k}.{i}'] = {'lp_According': float(lp[man['targets']['According']]), 'lp_This': float(lp[man['targets']['This']]),
                                   'top1': int(lp.argmax()), 'n_tokens': int(len(t)), 'pos_is': int(p), 'abl_writes': J[f'{k}.{i}']['abl_writes'],
                                   'logits_sha256': hashlib.sha256(lg.tobytes()).hexdigest()}
            if c0 == 0:
                k, i, f = ch[0]; d0 = out / f'{k}.{i}'; t = np.fromfile(d0 / 'tokens.i32', dtype=np.int32); p = is_pos(t)
                rep = np.fromfile(out / f'{k}.{i}.rep' / 'l_out.f32', dtype=np.float32).reshape(NL, len(t), -1)[:, p]
                gates['determinism_rec'] = bool(np.array_equal(rep, acts[0]))
                gates['hook_no_effect'] = L1.sha(out / f'{k}.{i}.nohook' / 'logits.f32') == L1.sha(d0 / 'logits.f32')
            for d in out.iterdir():
                if (d / 'l_out.f32').exists(): (d / 'l_out.f32').unlink()
            if c0 == 0:   # chunk 0 = exactly the 60 P2a train prefixes: bit-exact vs the P2a recording, abort early otherwise
                assert len(p2a['train']) == CHUNK
                gates['p2a_train_rows_bit_exact'] = bool(np.array_equal(acts[:CHUNK], np.load(P2A_ACTS)))
                st['gates_rec_chunk0'] = dict(gates); save('progress.json', st)
                assert all(gates.values()), f'chunk-0 gates failed: {gates}'
        np.save(RAW / 'acts_is.npy', acts)
        (RAW / 'acts_index.json').write_text(json.dumps([f'{k}.{i}' for k, i, f in items]))
        save('dp1.json', dp1)
        gates['base_no_abl_writes_rec'] = all(v['abl_writes'] == 0 for v in dp1.values())
        st['gates_rec'] = gates; save('progress.json', st)
        assert all(gates.values()), f'recording gates failed: {gates}'
        # ---------- part 2: behavioural labels (natural generation, xhigh FR, cap 768) + L2 parity control
        cap = man['label_cap']
        x0 = man['label'][0]; s0 = x0['seeds'][0]; J = {}; outs = {}
        assert x0['group'] == 'prc_sens'   # the .rep job goes into label_prc
        for part, sel in (('label_prc', lambda x: x['group'] == 'prc_sens'), ('label_ctrl', lambda x: x['group'] != 'prc_sens')):  # 2 processes (< 4 h each)
            jobs = [f"lab.{x['id']}.s{s} {x['file']} 1 0 0 - - - 0 {cap} {s}" for x in man['label'] if sel(x) for s in x['seeds']]
            if part == 'label_prc':
                for cell, s in PARITY: jobs.append(f"par.{cell}.s{s} {L2RAW / f'{cell}__s{s}' / 'prompt.txt'} 1 0 0 - - - 0 256 {s}")
                jobs.append(f"lab.{x0['id']}.s{s0}.rep {x0['file']} 1 0 0 - - - 0 {cap} {s0}")
            Jx, ox = run_bin(jobs, part, st); J.update(Jx); outs.update({i: ox for i in Jx})
        L = {}
        for i, j in J.items():
            d = outs[i] / i; ids = np.fromfile(d / 'sampled.i32', dtype=np.int32); text = (d / 'generated.txt').read_bytes().decode('utf-8', errors='replace')
            L[i] = {'sampled': int(len(ids)), 'stop': j['stop'], 'abl_writes': j['abl_writes'], 'sampled_sha256': hashlib.sha256(ids.tobytes()).hexdigest(),
                    **score(text), 'text': text}
        save('labels.json', L)
        g2 = {f'parity_L2_{c}_s{s}': (outs[f'par.{c}.s{s}'] / f'par.{c}.s{s}' / 'sampled.i32').read_bytes() == (L2RAW / f'{c}__s{s}' / 'sampled.i32').read_bytes() for c, s in PARITY}
        g2['determinism_label'] = L[f"lab.{x0['id']}.s{s0}.rep"]['sampled_sha256'] == L[f"lab.{x0['id']}.s{s0}"]['sampled_sha256']
        g2['base_no_abl_writes_label'] = all(v['abl_writes'] == 0 for v in L.values())
        g2['all_label_jobs_present'] = len(L) == sum(len(x['seeds']) for x in man['label']) + len(PARITY) + 1
        assert {n: L1.sha(LIBDIR / n) for n in LIBS} == libs and L1.sha(L1.MODEL) == L1.EXPECTED and L1.sha(BIN) == st['binary_sha256'], 'libs/model/binary changed'
        g2['inputs_unchanged'] = not subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', *INPUTS], text=True).strip() and \
            all(L1.sha(ROOT / x['file']) == x['sha256'] for x in man['rec'] + man['label'] + man['p2b_eval'] + p2a['train'])
        st['gates_label'] = g2
        st['status'] = 'PASS' if all(g2.values()) else 'FAIL_GATES: do not interpret'
    except BaseException as e:
        st['status'] = 'FAIL'; st['error'] = f'{type(e).__name__}: {e}'; raise
    finally:
        st['finished_utc'] = L1.now()
        try: st['gpu_after'] = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], text=True, timeout=5)
        except Exception as e: st['gpu_after'] = f'unavailable: {e}'
        save('progress.json', st); print('STATUS', st['status'], flush=True)

if __name__ == '__main__': main()
