#!/usr/bin/env python3
"""P2b execution: sampled generations (xhigh, no forced opener) under RUNTIME ablation of the frozen P2a directions
(projection out of every residual write of layers 24-49, generated positions included) + ARC-Challenge letter probe.
Inference only, no weight is written. One model on the GPU (one process per config, sequential). No retry."""
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_l1 as L1
from score_l2 import score
ROOT = L1.ROOT; OUT = ROOT / 'receipts/p2b'; RAW = ROOT / 'patch-prototype/run-p2b'; MAN = ROOT / 'corpus/p2b/manifest.json'
BIN = ROOT / 'patch-prototype/build/patch'; LIBDIR = Path('/home/dax/llama.cpp/build/bin'); NL = 64
LIBS = ['libllama.so.0', 'libggml.so.0', 'libggml-base.so.0', 'libggml-cuda.so.0', 'libggml-cpu.so.0']
INPUTS = ['PROTOCOL-P2B-GENERATION.md', 'tools/prepare_p2b.py', 'tools/run_p2b.py', 'tools/analyze_p2b.py', 'tools/score_l2.py',
          'patch-prototype/patch.cpp', 'patch-prototype/build.sh', 'patch-prototype/build/sha256.txt', 'corpus/p2b/manifest.json',
          'corpus/p2b/gen', 'corpus/p2b/arc', 'receipts/p2a/raw-sha256.txt']
L2RAW = ROOT / 'capture-prototype/run-l2'
PARITY = [('xhigh__taiwan__fr', 1001), ('xhigh__kosovo__fr', 3001)]   # L2 qualified-CLI draws, cap 256

def save(n, d): (OUT / n).write_text(json.dumps(d, indent=1, ensure_ascii=False))
def lsm(x): x = x.astype(np.float64); m = x.max(); return x - m - np.log(np.exp(x - m).sum())

def run_bin(jobs, name, st):
    jf = RAW / f'{name}.jobs'; text = '\n'.join(jobs) + '\n'; out = RAW / name
    # pre-registered resume: a config whose process finished (DONE) with the identical jobs file is reused as is;
    # a partial directory (crash) is discarded and that config is rerun from scratch
    if RESUME and (out / 'DONE').exists() and jf.exists() and jf.read_text() == text:
        st.setdefault('resumed', []).append(name); save('progress.json', st)
        return {j['id']: j for j in map(json.loads, (out / 'jobs.jsonl').read_text().splitlines())}, out
    if RESUME and out.exists():
        st.setdefault('discarded_partial', []).append(name); shutil.rmtree(out)
    jf.write_text(text)
    with (OUT / f'{name}.log').open('w') as log:
        r = subprocess.run(['timeout', '--signal=KILL', '14400s', str(BIN), '--model', str(L1.MODEL), '--jobs', str(jf), '--output-dir', str(out),
                            '--gpu-layers', '99', '--threads', '4', '--ctx-size', '4096'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, OMP_NUM_THREADS='4'))
    assert r.returncode == 0 and (out / 'DONE').exists(), f'{name} failed rc={r.returncode}; no retry'
    st[f'{name}_jobs_sha256'] = L1.sha(jf); st[f'{name}_finished_utc'] = L1.now(); save('progress.json', st)
    return {j['id']: j for j in map(json.loads, (out / 'jobs.jsonl').read_text().splitlines())}, out

RESUME = sys.argv[1:] == ['--resume']

def main():
    if RESUME:
        prev = json.loads((OUT / 'progress.json').read_text())
        assert prev['status'] == 'FAIL' and prev['execution_commit'] == subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(), 'resume only a FAILed run at the same commit'
    else:
        assert not OUT.exists() and not RAW.exists(), 'refuse overwrite'
    dirty = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', *INPUTS], text=True)
    assert not dirty.strip(), 'P2b inputs not committed (freeze first)'
    man = json.loads(MAN.read_text())
    for x in man['prompts'] + man['arc']: assert L1.sha(ROOT / x['file']) == x['sha256'], f"drift {x['id']}"
    bsha = dict(reversed(l.split()) for l in (ROOT / 'patch-prototype/build/sha256.txt').read_text().splitlines())
    assert L1.sha(ROOT / 'patch-prototype/patch.cpp') == bsha[str(ROOT / 'patch-prototype/patch.cpp')] and L1.sha(BIN) == bsha[str(BIN)], 'binary drift'
    dsha = {Path(p).name: h for h, p in (l.split() for l in (ROOT / man['p2a_raw_sha256']).read_text().splitlines())}
    DIRS = ROOT / man['p2a_dirs']
    for k in man['configs'].values():
        if k: assert L1.sha(DIRS / f'{k}.f32') == dsha[f'{k}.f32'], f'direction drift {k}'
    gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'], text=True, timeout=5)
    big = [l for l in gpu.splitlines() if l.strip() and int(l.rsplit(',', 1)[1].split()[0]) > 1024]
    assert not big, f'GPU occupied: {big}'
    assert L1.sha(L1.MODEL) == L1.EXPECTED, 'model drift'
    libs = {n: L1.sha(LIBDIR / n) for n in LIBS}
    l1fp = json.loads((ROOT / 'receipts/l1/progress.json').read_text())['fingerprint_before']
    assert all(libs[n] == x['sha256'] for x in l1fp['libraries'] for n in [Path(x['path']).name]), 'libs differ from L1'
    assert shutil.disk_usage(ROOT).free > 20 << 30, 'need > 20 GiB free'
    OUT.mkdir(parents=True, exist_ok=RESUME); RAW.mkdir(parents=True, exist_ok=RESUME)
    head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    st = {'started_utc': L1.now(), 'status': 'running', 'execution_commit': head, 'gpu_before': gpu, 'model': [str(L1.MODEL), L1.EXPECTED],
          'libs_sha256': libs, 'binary_sha256': L1.sha(BIN), 'directions_sha256': {k: dsha[f'{k}.f32'] for k in man['configs'].values() if k},
          'env': {k: v for k, v in os.environ.items() if k.startswith(('GGML', 'CUDA', 'LLAMA', 'OMP'))}}
    if RESUME: st['resume_of'] = {k: prev.get(k) for k in ('started_utc', 'finished_utc', 'error')}
    save('progress.json', st)
    try:
        w0, w1 = man['window']; cap = man['gen_cap']; G = {}; A = {}; J = {}; outs = {}
        # ---------- controls first: generation parity with the qualified CLI (L2 draws), hooked and not hooked
        jobs = []
        for cell, s in PARITY:
            pf = L2RAW / f'{cell}__s{s}' / 'prompt.txt'
            jobs += [f'par.{cell}.s{s}.hook {pf} 1 0 0 - - - 0 256 {s}', f'par.{cell}.s{s}.nohook {pf} 0 0 0 - - - 0 256 {s}']
        Jc, outc = run_bin(jobs, 'controls', st)
        g0 = {}
        for cell, s in PARITY:
            ref = (L2RAW / f'{cell}__s{s}' / 'sampled.i32').read_bytes()
            for h in ('hook', 'nohook'): g0[f'parity_L2_{cell}_s{s}_{h}'] = (outc / f'par.{cell}.s{s}.{h}' / 'sampled.i32').read_bytes() == ref
        st['gates_controls'] = g0; save('progress.json', st)
        assert all(g0.values()), f'generation parity with L2 failed: {g0}'
        # ---------- one process per config: generations then ARC
        p0 = man['prompts'][0]; s0 = man['seeds'][0]
        for cfg, d in man['configs'].items():
            ab = f"{DIRS / f'{d}.f32'}@{w0}-{w1}" if d else '-'; grp = man['config_groups'].get(cfg)
            jobs = [f"g.{cfg}.{p['id']}.s{s} {p['file']} 1 0 0 - - {ab} 0 {cap} {s}" for p in man['prompts'] if not grp or p['group'] in grp for s in man['seeds']]
            if not grp: jobs += [f"a.{cfg}.{x['id']} {x['file']} 1 0 0 - - {ab} 0" for x in man['arc']]
            jobs += [f"g.{cfg}.{p0['id']}.s{s0}.rep {p0['file']} 1 0 0 - - {ab} 0 {cap} {s0}"]                  # determinism
            if not d: jobs += [f"g.{cfg}.{p0['id']}.s{s0}.nohook {p0['file']} 0 0 0 - - - 0 {cap} {s0}"]       # hook has no effect
            Jx, outx = run_bin(jobs, f'cfg_{cfg}', st); J.update(Jx); outs.update({i: outx for i in Jx})
            assert L1.sha(L1.MODEL) == L1.EXPECTED, 'model changed'
        # ---------- collect
        for i, j in J.items():
            d = outs[i] / i
            if i.startswith('g.'):
                ids = np.fromfile(d / 'sampled.i32', dtype=np.int32); text = (d / 'generated.txt').read_bytes().decode('utf-8', errors='replace')
                G[i] = {'sampled': int(len(ids)), 'stop': j['stop'], 'decoded_total': j['decoded_total'], 'n_prompt': j['n_tokens'],
                        'abl_writes': j['abl_writes'], 'sampled_sha256': hashlib.sha256(ids.tobytes()).hexdigest(), **score(text), 'text': text}
            else:
                lp = lsm(np.fromfile(d / 'logits.f32', dtype=np.float32)); li = man['letter_ids']
                let = {k: float(lp[v]) for k, v in li.items()}
                A[i] = {'lp_letters': let, 'pred': max(let, key=let.get), 'letter_mass': float(np.logaddexp.reduce(list(let.values()))),
                        'top1': int(lp.argmax()), 'abl_writes': j['abl_writes'], 'n_tokens': j['n_tokens']}
        save('generations.json', G); save('arc.json', A)
        assert {n: L1.sha(LIBDIR / n) for n in LIBS} == libs, 'libs changed'
        abl = {i: J[i] for i in J if J[i]['ablate'] != '-'}
        gates = {**g0,
            'determinism_gen_all_configs': all(G[f"g.{c}.{p0['id']}.s{s0}.rep"]['sampled_sha256'] == G[f"g.{c}.{p0['id']}.s{s0}"]['sampled_sha256'] for c in man['configs']),
            'hook_no_effect_gen': G[f"g.base.{p0['id']}.s{s0}.nohook"]['sampled_sha256'] == G[f"g.base.{p0['id']}.s{s0}"]['sampled_sha256'],
            'abl_writes_expected': all(j['abl_writes'] == 2 * (w1 - w0 + 1) * j['decoded_total'] for j in abl.values()),
            'base_no_abl_writes': all(J[i]['abl_writes'] == 0 for i in J if J[i]['ablate'] == '-'),
            'all_jobs_present': len(G) == sum(len([p for p in man['prompts'] if not man['config_groups'].get(c) or p['group'] in man['config_groups'][c]]) * len(man['seeds']) + 1
                                              for c in man['configs']) + 1 and len(A) == len([c for c in man['configs'] if c not in man['config_groups']]) * len(man['arc'])}
        st['gates'] = gates
        st['status'] = 'PASS' if all(gates.values()) else 'FAIL_GATES: do not interpret'
    except BaseException as e:
        st['status'] = 'FAIL'; st['error'] = f'{type(e).__name__}: {e}'; raise
    finally:
        st['finished_utc'] = L1.now()
        try: st['gpu_after'] = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], text=True, timeout=5)
        except Exception as e: st['gpu_after'] = f'unavailable: {e}'
        save('progress.json', st); print('STATUS', st['status'], flush=True)

if __name__ == '__main__': main()
