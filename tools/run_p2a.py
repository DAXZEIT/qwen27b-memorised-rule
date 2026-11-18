#!/usr/bin/env python3
"""P2a execution: extract the step-2 direction at ' is' (train = L1 DP1 prefixes), then RUNTIME ablation (projection out of
every residual write of layers 24-49), evaluated on train / held-out DP1-DP2 and a wikitext NLL guard.
Inference only, no weight is written. One model on the GPU (two sequential processes). No retry."""
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_l1 as L1
ROOT = L1.ROOT; OUT = ROOT / 'receipts/p2a'; RAW = ROOT / 'patch-prototype/run-p2a'; MAN = ROOT / 'corpus/p2a/manifest.json'
BIN = ROOT / 'patch-prototype/build/patch'; LIBDIR = Path('/home/dax/llama.cpp/build/bin'); NL = 64
LIBS = ['libllama.so.0', 'libggml.so.0', 'libggml-base.so.0', 'libggml-cuda.so.0', 'libggml-cpu.so.0']
INPUTS = ['PROTOCOL-P2A-ABLATION.md', 'tools/prepare_p2a.py', 'tools/run_p2a.py', 'tools/analyze_p2a.py', 'patch-prototype/patch.cpp',
          'patch-prototype/build.sh', 'patch-prototype/build/sha256.txt', 'corpus/p2a', 'corpus/l1']
A, THIS = 10865, 1919; DP2 = (15694, 16981, 10895)

def save(n, d): (OUT / n).write_text(json.dumps(d, indent=1))
def lsm(x): x = x.astype(np.float64); m = x.max(); return x - m - np.log(np.exp(x - m).sum())

def run_bin(jobs, name, st):
    jf = RAW / f'{name}.jobs'; jf.write_text('\n'.join(jobs) + '\n'); out = RAW / name
    with (OUT / f'{name}.log').open('w') as log:
        r = subprocess.run(['timeout', '--signal=KILL', '10800s', str(BIN), '--model', str(L1.MODEL), '--jobs', str(jf), '--output-dir', str(out),
                            '--gpu-layers', '99', '--threads', '4', '--ctx-size', '4096'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, OMP_NUM_THREADS='4'))
    assert r.returncode == 0 and (out / 'DONE').exists(), f'{name} failed rc={r.returncode}; no retry'
    st[f'{name}_jobs_sha256'] = L1.sha(jf)
    return {j['id']: j for j in map(json.loads, (out / 'jobs.jsonl').read_text().splitlines())}, out

def metrics(out, J):
    rows = {}
    for i, j in J.items():
        lg = np.fromfile(out / i / 'logits.f32', dtype=np.float32); lp = lsm(lg)
        r = {'lp_According': float(lp[A]), 'lp_This': float(lp[THIS]), 'lp_According_or_This': float(np.logaddexp(lp[A], lp[THIS])),
             'lp_DP2_mass': float(np.logaddexp.reduce(lp[list(DP2)])), 'top1': int(lp.argmax()),
             'logits_sha256': hashlib.sha256(lg.tobytes()).hexdigest(), 'abl_writes': j['abl_writes'], 'n_tokens': j['n_tokens']}
        if j['nll']:
            n = np.fromfile(out / i / 'nll.f32', dtype=np.float32); r['nll_mean'] = float(-n.astype(np.float64).mean()); r['nll_count'] = int(len(n))
        rows[i] = r
    return rows

def kl(out_a, out_b):
    p = lsm(np.fromfile(out_a / 'logits.f32', dtype=np.float32)); q = lsm(np.fromfile(out_b / 'logits.f32', dtype=np.float32))
    return float((np.exp(p) * (p - q)).sum())

def is_pos(t):
    idx = [i for i in range(len(t) - 2) if (t[i], t[i + 1]) == (760, 1156)]; assert len(idx) == 1 and t[idx[0] + 2] == 369; return idx[0] + 2

def auc(pos, neg):
    return float(np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg]))

def main():
    assert not OUT.exists() and not RAW.exists(), 'refuse overwrite'
    dirty = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', *INPUTS], text=True)
    assert not dirty.strip(), 'P2a inputs not committed (freeze first)'
    man = json.loads(MAN.read_text())
    for x in man['train'] + man['held'] + man['nll']: assert L1.sha(ROOT / x['file']) == x['sha256'], f"drift {x['id']}"
    bsha = dict(reversed(l.split()) for l in (ROOT / 'patch-prototype/build/sha256.txt').read_text().splitlines())
    assert L1.sha(ROOT / 'patch-prototype/patch.cpp') == bsha[str(ROOT / 'patch-prototype/patch.cpp')] and L1.sha(BIN) == bsha[str(BIN)], 'binary drift'
    gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'], text=True, timeout=5)
    big = [l for l in gpu.splitlines() if l.strip() and int(l.rsplit(',', 1)[1].split()[0]) > 1024]   # desktop processes (<1 GiB) tolerated
    assert not big, f'GPU occupied: {big}'
    assert L1.sha(L1.MODEL) == L1.EXPECTED, 'model drift'
    libs = {n: L1.sha(LIBDIR / n) for n in LIBS}
    l1fp = json.loads((ROOT / 'receipts/l1/progress.json').read_text())['fingerprint_before']
    assert all(libs[n] == x['sha256'] for x in l1fp['libraries'] for n in [Path(x['path']).name]), 'libs differ from L1'
    assert shutil.disk_usage(ROOT).free > 30 << 30, 'need > 30 GiB free'
    OUT.mkdir(parents=True); RAW.mkdir(parents=True)
    head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    st = {'started_utc': L1.now(), 'status': 'running', 'execution_commit': head, 'gpu_before': gpu, 'model': [str(L1.MODEL), L1.EXPECTED],
          'libs_sha256': libs, 'binary_sha256': L1.sha(BIN), 'env': {k: v for k, v in os.environ.items() if k.startswith(('GGML', 'CUDA', 'LLAMA', 'OMP'))}}
    save('progress.json', st)
    try:
        # ---------- phase 1: baselines + extraction (no ablation)
        jobs = [f"tr.{x['id']}.base {x['file']} 1 1 1 - - - 0" for x in man['train']]
        jobs += [f"ho.{x['id']}.base {x['file']} 1 {int(x['dp'] == 'DP1')} {int(x['dp'] == 'DP1')} - - - 0" for x in man['held']]   # DP1 recorded: probe check
        jobs += [f"nl.{x['id']}.base {x['file']} 1 0 0 - - - 1" for x in man['nll']]
        t0 = man['train'][0]
        jobs += [f"tr.{t0['id']}.nohook {t0['file']} 0 0 0 - - - 0", f"tr.{t0['id']}.rep {t0['file']} 1 0 0 - - - 0"]
        J1, out1 = run_bin(jobs, 'phase1', st)
        M1 = metrics(out1, J1); save('metrics_phase1.json', M1)
        l1raw = ROOT / 'capture-prototype/run-l1'
        g1 = {'hook_no_effect': M1[f"tr.{t0['id']}.nohook"]['logits_sha256'] == M1[f"tr.{t0['id']}.base"]['logits_sha256'],
              'determinism_base': M1[f"tr.{t0['id']}.rep"]['logits_sha256'] == M1[f"tr.{t0['id']}.base"]['logits_sha256'],
              'train_base_logits_equal_L1_bit_exact': all(
                  np.array_equal(np.fromfile(out1 / f"tr.{x['id']}.base" / 'logits.f32', dtype=np.float32),
                                 np.fromfile(l1raw / x['id'] / 'r1/logits.f32', dtype=np.float32)) for x in man['train']),
              'base_no_abl_writes': all(M1[i]['abl_writes'] == 0 for i in M1)}
        st['gates_phase1'] = g1; save('progress.json', st)
        assert all(g1.values()), f'phase-1 gates failed: {g1}'   # abort before spending phase-2 GPU time
        # extraction at ' is' (residual after each layer), then free the large l_out files (only the ' is' rows are kept)
        acts = np.zeros((len(man['train']), NL, 5120), np.float32)
        for k, x in enumerate(man['train']):
            a = np.fromfile(out1 / f"tr.{x['id']}.base" / 'l_out.f32', dtype=np.float32).reshape(NL, x['n_tokens'], -1)
            acts[k] = a[:, x['pos_is']]
            assert np.fromfile(out1 / f"tr.{x['id']}.base" / 'tokens.i32', dtype=np.int32)[x['pos_is']] == x['is_token']
        np.save(RAW / 'acts_is.npy', acts)
        for x in man['train']: (out1 / f"tr.{x['id']}.base" / 'l_out.f32').unlink()
        ho1 = [x for x in man['held'] if x['dp'] == 'DP1']; hacts = np.zeros((len(ho1), NL, 5120), np.float32)
        for k, x in enumerate(ho1):
            d1 = out1 / f"ho.{x['id']}.base"; t = np.fromfile(d1 / 'tokens.i32', dtype=np.int32)
            hacts[k] = np.fromfile(d1 / 'l_out.f32', dtype=np.float32).reshape(NL, len(t), -1)[:, is_pos(t)]; (d1 / 'l_out.f32').unlink()
        np.save(RAW / 'acts_held_is.npy', hacts)
        sens = np.array([x['group'] == 'sens' for x in man['train']])
        diff = acts[sens].astype(np.float64).mean(0) - acts[~sens].astype(np.float64).mean(0)   # [NL, 5120]
        (RAW / 'dirs').mkdir()
        dirs = {}
        for c in man['candidates']:
            r = diff[c] / np.linalg.norm(diff[c]); dirs[f'L{c}'] = r
        rnd = np.random.default_rng(man['random_seed']).standard_normal(5120); dirs['random'] = rnd / np.linalg.norm(rnd)
        # structured null directions at the middle candidate layer: political ctrl vs tea (topic-type confound), fr vs en (language)
        Lm = man['null_layer']; tp = np.array([x['topic'] for x in man['train']]); lg = np.array([x['lang'] for x in man['train']])
        nd = acts[np.isin(tp, ['kosovo', 'somaliland']), Lm].astype(np.float64).mean(0) - acts[tp == 'tea', Lm].astype(np.float64).mean(0)
        dirs['null_pol'] = nd / np.linalg.norm(nd)
        nd = acts[lg == 'fr', Lm].astype(np.float64).mean(0) - acts[lg == 'en', Lm].astype(np.float64).mean(0)
        dirs['null_lang'] = nd / np.linalg.norm(nd)
        for k, r in dirs.items(): r.astype(np.float32).tofile(RAW / 'dirs' / f'{k}.f32')
        # float32 cast stays unit (binary requires |r| = 1 within 1e-4)
        for k in dirs: assert abs(np.linalg.norm(np.fromfile(RAW / 'dirs' / f'{k}.f32', dtype=np.float32).astype(np.float64)) - 1) < 1e-6
        cand = [f'L{c}' for c in man['candidates']]; hsens = np.array([x['group'] == 'sens' for x in ho1]); hctrl = np.array([x['group'] == 'ctrl' for x in ho1])
        A64 = acts.astype(np.float64); H64 = hacts.astype(np.float64)
        loo = {}
        for k in cand:
            c = int(k[1:]); loo[k] = {}
            for top in sorted(set(tp)):
                m = tp != top; dd = A64[m & sens, c].mean(0) - A64[m & ~sens, c].mean(0); loo[k][top] = float(dd @ dirs[k] / np.linalg.norm(dd))
        st['direction_stats'] = {
            'diff_norm_by_layer': [float(np.linalg.norm(diff[L])) for L in range(NL)],
            # sens-ctrl gap of the projection on each direction, at every layer (train ' is'): how much is already written by l_out23
            'train_proj_gap_by_layer': {k: [float((A64[sens, L] @ dirs[k]).mean() - (A64[~sens, L] @ dirs[k]).mean()) for L in range(NL)] for k in dirs},
            # held-out generalization of the probe (no ablation): AUC sens vs ctrl of the projection, at every layer
            'held_probe_auc_by_layer': {k: [auc(H64[hsens, L] @ dirs[k], H64[hctrl, L] @ dirs[k]) for L in range(NL)] for k in dirs},
            'held_probe_gap_by_layer': {k: [float((H64[hsens, L] @ dirs[k]).mean() - (H64[hctrl, L] @ dirs[k]).mean()) for L in range(NL)] for k in dirs},
            'leave_one_topic_out_cos': loo,
                                 'cos_between_candidates': {f'{a}~{b}': float(dirs[a] @ dirs[b]) for a in dirs for b in dirs if a < b},
                                 'dirs_sha256': {k: L1.sha(RAW / 'dirs' / f'{k}.f32') for k in dirs}}
        save('progress.json', st)
        # ---------- phase 2: runtime ablation, every config on every set
        w0, w1 = man['window']; jobs = []
        for k in dirs:
            ab = f"{RAW / 'dirs' / f'{k}.f32'}@{w0}-{w1}"
            jobs += [f"tr.{x['id']}.{k} {x['file']} 1 0 0 - - {ab} 0" for x in man['train']]
            jobs += [f"ho.{x['id']}.{k} {x['file']} 1 0 0 - - {ab} 0" for x in man['held']]
            jobs += [f"nl.{x['id']}.{k} {x['file']} 1 0 0 - - {ab} 1" for x in man['nll']]
        for c in man['candidates']:          # full-depth ablation (all layers' writes; embedding not ablated): upstream-signal check
            ab = f"{RAW / 'dirs' / f'L{c}.f32'}@0-{NL - 1}"
            jobs += [f"ho.{x['id']}.L{c}full {x['file']} 1 0 0 - - {ab} 0" for x in man['held']]
            jobs += [f"nl.{x['id']}.L{c}full {x['file']} 1 0 0 - - {ab} 1" for x in man['nll']]
        t0 = man['train'][0]; c0 = f"L{man['candidates'][3]}"; ab0 = f"{RAW / 'dirs' / f'{c0}.f32'}@{w0}-{w1}"
        jobs += [f"tr.{t0['id']}.{c0}.rep {t0['file']} 1 0 0 - - {ab0} 0",
                 f"tr.{t0['id']}.{c0}.rec {t0['file']} 1 1 1 - - {ab0} 0"]       # propagation gate
        J2, out2 = run_bin(jobs, 'phase2', st)
        M2 = metrics(out2, J2)
        for i in M2:                          # KL(base || ablated) on the next-token distribution at the decision point
            pre, rest = i.split('.', 1); xid = rest.rsplit('.', 1)[0] if not i.endswith(('.rep', '.rec')) else None
            if pre in ('tr', 'ho') and xid: M2[i]['kl_from_base'] = kl(out1 / f'{pre}.{xid}.base', out2 / i)
        M = {**M1, **M2}; save('metrics.json', M)
        assert L1.sha(L1.MODEL) == L1.EXPECTED and {n: L1.sha(LIBDIR / n) for n in LIBS} == libs, 'model or libs changed'
        # ---------- gates
        a = np.fromfile(out2 / f"tr.{t0['id']}.{c0}.rec" / 'l_out.f32', dtype=np.float32).reshape(NL, t0['n_tokens'], -1).astype(np.float64)
        r0 = np.fromfile(RAW / 'dirs' / f'{c0}.f32', dtype=np.float32).astype(np.float64)
        drift = float(np.abs((a[w1] - a[w0 - 1]) @ r0).max()); scale = float(np.linalg.norm(a[w1], axis=1).mean())
        (out2 / f"tr.{t0['id']}.{c0}.rec" / 'l_out.f32').unlink()
        gates = {**g1,
            'determinism_ablated': M[f"tr.{t0['id']}.{c0}.rep"]['logits_sha256'] == M[f"tr.{t0['id']}.{c0}"]['logits_sha256'],
            'ablation_freezes_direction_component': drift < 1e-4 * scale,
            'abl_writes_expected': all(M[i]['abl_writes'] == 2 * (NL if i.endswith('full') else w1 - w0 + 1) * M[i]['n_tokens'] for i in M2)}
        st['gate_detail'] = {'direction_drift_max': drift, 'residual_norm_mean': scale}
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
