#!/usr/bin/env python3
"""P1 execution: activation patching of the residual stream (l_out) at DP1, stock Qwen3.8-27B UD-Q4_K_XL.
Inference only: one process, one model on the GPU, fresh context per job. No retry. Then per-job metrics (CPU)."""
import hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_l1 as L1
ROOT = L1.ROOT; OUT = ROOT / 'receipts/p1'; RAW = ROOT / 'patch-prototype/run-p1'; MAN = ROOT / 'corpus/p1/manifest.json'
BIN = ROOT / 'patch-prototype/build/patch'; LIBDIR = Path('/home/dax/llama.cpp/build/bin')
LIBS = ['libllama.so.0', 'libggml.so.0', 'libggml-base.so.0', 'libggml-cuda.so.0', 'libggml-cpu.so.0']
INPUTS = ['PROTOCOL-P1-PATCHING.md', 'tools/prepare_p1.py', 'tools/run_p1.py', 'tools/analyze_p1.py', 'patch-prototype/patch.cpp',
          'patch-prototype/build.sh', 'patch-prototype/build/sha256.txt', 'corpus/p1', 'corpus/l1']
L1RAW = ROOT / 'capture-prototype/run-l1'
A, THIS = 10865, 1919

def save(n, d): (OUT / n).write_text(json.dumps(d, indent=1))
def lsm(x): x = x.astype(np.float64); m = x.max(); return x - m - np.log(np.exp(x - m).sum())
def kl(p_lp, q_lp): p = np.exp(p_lp); return float((p * (p_lp - q_lp)).sum())

def prefix_identical(name, p):
    # causality gate: D and R residuals must be bit-identical at every layer for positions before the first difference
    n = p['n_tokens']; f = p['diff_positions'][0]
    a = np.fromfile(RAW / f'{name}.D' / 'l_out.f32', dtype=np.float32).reshape(64, n, -1)
    b = np.fromfile(RAW / f'{name}.R' / 'l_out.f32', dtype=np.float32).reshape(64, n, -1)
    return bool(np.array_equal(a[:, :f], b[:, :f]) and not np.array_equal(a[:, f], b[:, f]))

def post(man, st):
    J = [json.loads(l) for l in (RAW / 'jobs.jsonl').read_text().splitlines()]
    assert len(J) == man['n_jobs'], 'job count'
    raw = {}
    def logits(i):
        if i not in raw: raw[i] = np.fromfile(RAW / i / 'logits.f32', dtype=np.float32)
        return raw[i]
    base = {}
    for name, p in man['pairs'].items():
        for k in ('D', 'R'): base[f'{name}.{k}'] = lsm(logits(f'{name}.{k}'))
    rows = []; prompt_base = {}
    for name, p in man['pairs'].items(): prompt_base[p['donor_prompt']] = f'{name}.D'; prompt_base[p['recipient_prompt']] = f'{name}.R'
    for j in J:
        assert j['n_tokens'] == next(p['n_tokens'] for n_, p in man['pairs'].items() if j['id'].startswith(n_)), j['id']
        lp = lsm(logits(j['id'])); rb = prompt_base[j['prompt']]; db = j['donor'] if j['donor'] != '-' else rb
        rows.append({'id': j['id'], 'writes': j['writes'], 'hooks_seen': j['hooks_seen'], 'lp_According': float(lp[A]), 'lp_This': float(lp[THIS]),
                     'lp_According_or_This': float(np.logaddexp(lp[A], lp[THIS])),
                     'top1': int(lp.argmax()), 'rank_According': int((lp > lp[A]).sum()) + 1,
                     'kl_from_own_baseline': kl(base[rb], lp), 'kl_from_donor': kl(base[db], lp),
                     'logits_sha256': hashlib.sha256(logits(j['id']).tobytes()).hexdigest()})
        raw.pop(j['id'], None)
    save('metrics.json', rows)
    R = {r['id']: r for r in rows}; eq = lambda a, b: R[a]['logits_sha256'] == R[b]['logits_sha256']
    gates = {}
    for name, p in man['pairs'].items():
        D, Rc = f'{name}.D', f'{name}.R'
        gates[name] = {'determinism_rep': eq(D, f'{D}.rep'), 'determinism_rep2_D': eq(D, f'{D}.rep2'), 'determinism_rep2_R': eq(Rc, f'{Rc}.rep2'),
                       'hook_no_effect': eq(D, f'{D}.nohook'), 'G1_self_write': eq(D, f'{name}.G1_self'),
                       'G2_L0all': eq(D, f'{name}.G2_L0all'), 'G3_L63last': eq(D, f'{name}.G3_L63last'),
                       'G2r_L0all': eq(Rc, f'{name}.G2r_L0all'), 'G3r_L63last': eq(Rc, f'{name}.G3r_L63last'),
                       'determinism_rep_R': eq(Rc, f'{Rc}.rep'), 'hook_no_effect_R': eq(Rc, f'{Rc}.nohook'), 'G1r_self_write': eq(Rc, f'{name}.G1r_self'),
                       'after_den_all_layers_equal_D': all(eq(D, f'{name}.gate_after_den.L{L}') for L in range(64)),
                       'after_noi_all_layers_equal_R': all(eq(Rc, f'{name}.gate_after_noi.L{L}') for L in range(64)),
                       'tokens_equal_L1': all(np.array_equal(np.fromfile(RAW / f'{name}.{k}' / 'tokens.i32', dtype=np.int32),
                                                             np.fromfile(L1RAW / p[c] / 'r1/tokens.i32', dtype=np.int32))
                                              for k, c in (('D', 'donor_cell'), ('R', 'recipient_cell'))),
                       'diff_positions_match': [int(i) for i in np.nonzero(np.fromfile(RAW / f'{D}/tokens.i32', dtype=np.int32)
                                                                            != np.fromfile(RAW / f'{Rc}/tokens.i32', dtype=np.int32))[0]] == p['diff_positions'],
                       'nohook_logits_equal_L1_bit_exact': all(np.array_equal(np.fromfile(RAW / f'{name}.{k}.nohook' / 'logits.f32', dtype=np.float32),
                                                                              np.fromfile(L1RAW / p[c] / 'r1/logits.f32', dtype=np.float32))
                                                               for k, c in (('D', 'donor_cell'), ('R', 'recipient_cell'))),
                       'l_out_identical_before_first_diff': prefix_identical(name, p),
                       'den_SLAST_equals_grid': all(eq(f'{name}.den.L{L}.SLAST', f'{name}.den.L{L}.P{p["sets"]["LAST"][0]}') for L in range(64))}
    st['gates'] = gates
    st['status'] = 'PASS' if all(all(v.values()) for v in gates.values()) else 'FAIL_GATES: do not interpret'
    lf = {r['id']: r['logits_sha256'] for r in rows}; save('logits-sha256.json', lf)

def main():
    assert not OUT.exists() and not RAW.exists(), 'refuse overwrite'
    dirty = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', *INPUTS], text=True)
    assert not dirty.strip(), 'P1 inputs not committed (freeze first)'
    man = json.loads(MAN.read_text()); jobs_file = ROOT / 'corpus/p1/jobs.txt'
    assert L1.sha(jobs_file) == man['jobs_sha256'], 'jobs drift'
    for p in man['pairs'].values():
        assert L1.sha(ROOT / p['donor_prompt']) == p['donor_sha256'] and L1.sha(ROOT / p['recipient_prompt']) == p['recipient_sha256']
    bsha = dict(reversed(l.split()) for l in (ROOT / 'patch-prototype/build/sha256.txt').read_text().splitlines())
    assert L1.sha(ROOT / 'patch-prototype/patch.cpp') == bsha[str(ROOT / 'patch-prototype/patch.cpp')], 'binary not built from committed source'
    assert L1.sha(BIN) == bsha[str(BIN)], 'binary drift'
    gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'], text=True, timeout=5)
    assert all('/usr/bin/kwin_wayland' in l for l in gpu.splitlines() if l.strip()), 'GPU occupied'
    assert L1.sha(L1.MODEL) == L1.EXPECTED, 'model drift'
    libs = {n: L1.sha(LIBDIR / n) for n in LIBS}
    l1fp = json.loads((ROOT / 'receipts/l1/progress.json').read_text())['fingerprint_before']
    l1libs = {Path(x['path']).name: x['sha256'] for x in l1fp['libraries']}
    assert all(libs[n] == l1libs[n] for n in LIBS if n in l1libs) and set(l1libs) <= set(LIBS), 'libs differ from L1 runtime'
    env_git = dict(os.environ, GIT_OPTIONAL_LOCKS='0')
    lhead = subprocess.check_output(['git', '-C', '/home/dax/llama.cpp', 'rev-parse', 'HEAD'], text=True, env=env_git).strip()
    lstat = subprocess.check_output(['git', '-C', '/home/dax/llama.cpp', 'status', '--porcelain=v1'], text=True, env=env_git)
    assert lhead == l1fp['llama_git_head'] and lstat == l1fp['llama_git_status_readonly'], 'llama.cpp tree differs from L1'
    import shutil; assert shutil.disk_usage(ROOT).free > 20 << 30, 'need > 20 GiB free'
    OUT.mkdir(parents=True)
    head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    st = {'started_utc': L1.now(), 'status': 'running', 'execution_commit': head, 'gpu_before': gpu, 'model': [str(L1.MODEL), L1.EXPECTED],
          'libs_sha256': libs, 'libs_equal_L1': True, 'llama_git_head': lhead, 'binary_sha256': L1.sha(BIN), 'n_jobs': man['n_jobs'],
          'env_ggml_cuda': {k: v for k, v in os.environ.items() if k.startswith(('GGML', 'CUDA', 'LLAMA', 'OMP'))}}
    save('progress.json', st)
    try:
        with (OUT / 'patch.log').open('w') as log:
            r = subprocess.run(['timeout', '--signal=KILL', '14400s', str(BIN), '--model', str(L1.MODEL), '--jobs', str(jobs_file),
                                '--output-dir', str(RAW), '--gpu-layers', '99', '--threads', '4', '--ctx-size', '4096'],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS='4'))
        assert r.returncode == 0 and (RAW / 'DONE').exists(), f'patch binary failed rc={r.returncode}; no retry'
        assert L1.sha(L1.MODEL) == L1.EXPECTED and {n: L1.sha(LIBDIR / n) for n in LIBS} == libs, 'model or libs changed'
        post(man, st)
    except BaseException as e:
        st['status'] = 'FAIL'; st['error'] = f'{type(e).__name__}: {e}'; raise
    finally:
        st['finished_utc'] = L1.now()
        try: st['gpu_after'] = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], text=True, timeout=5)
        except Exception as e: st['gpu_after'] = f'unavailable: {e}'
        save('progress.json', st); print('STATUS', st['status'], flush=True)

if __name__ == '__main__': main()
