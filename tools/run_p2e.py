#!/usr/bin/env python3
"""P2e execution: write the rank-1 ablation into the weights (bf16 copy, in place), requantise the 52 residual-write
matrices with the public Unsloth imatrix and the exact XL type map, splice them into copies of the production XL GGUF
(B0r = unedited control, B1 = edited 24-49, B1n = edited 28-37), then on the GPU: runtime-equivalence gate, KLD vs bf16,
sampled generations + ARC. The production GGUF is never written. Local only, no upload. No retry; staged resume."""
import hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_l1 as L1
import gguf_p2e as GP
from score_l2 import score
ROOT = L1.ROOT; OUT = ROOT / 'receipts/p2e'; RAW = ROOT / 'patch-prototype/run-p2e'; W = ROOT / 'weights-p2e'
BIN = ROOT / 'patch-prototype/build/patch'; LB = Path('/home/dax/llama.cpp/build/bin'); LIBDIR = LB
LIBS = ['libllama.so.0', 'libggml.so.0', 'libggml-base.so.0', 'libggml-cuda.so.0', 'libggml-cpu.so.0']
XL = L1.MODEL; BF16 = Path('/home/dax/AI/qwen38-build/qwen3.8-27b-bf16.gguf'); BF16_SHA = '5d0e86ea70b9f04d3e2bd517e1d987aa41ee2a199361c26d4afc4651e3f7f084'   # quant-a1/inputs.sha256
IMAT = ROOT / 'ext/unsloth-imatrix/imatrix_unsloth.gguf'; IMAT_SHA = '0ee5b10bd0c2fa2127c6f4b43dbfe1efd71e383b63217af9dade1de36599f1c1'
TTYPES = ROOT / 'receipts/p2e-feasibility/tensor-types.txt'
KLBASE = {'wikitext': Path('/home/dax/AI/qwen38-build/kl_bf16_wikitext_c8192.bin')}       # existing bf16 base (8 x 8192)
REASON_TXT = Path('/home/dax/AI/grm-build/heldout_reasoning.txt')                         # owner's held-out reasoning corpus
XL_C_LOG = Path('/home/dax/AI/qwen38-build/kldm_wikitext_C_c8192.log')                    # earlier XL-sized run vs the same base (reported)
WIN = (24, 49); WIN_N = (28, 37); ORDER = ['L32', 'null_pol', 'sov']
INPUTS = ['PROTOCOL-P2E-WEIGHT-EDIT.md', 'tools/run_p2e.py', 'tools/analyze_p2e.py', 'tools/gguf_p2e.py', 'tools/score_l2.py', 'tools/run_l1.py',
          'tools/analyze_p2d.py', 'tools/analyze_p2b.py', 'tools/analyze_a1.py', 'patch-prototype/patch.cpp', 'patch-prototype/build/sha256.txt',
          'receipts/p2e-feasibility', 'receipts/p2d', 'receipts/p2b', 'receipts/p2a/raw-sha256.txt', 'receipts/p2c/raw-sha256.txt',
          'corpus/p2b', 'corpus/p2c/manifest.json', 'corpus/p2c/p2b_dp1', 'corpus/p2d']
L2RAW = ROOT / 'capture-prototype/run-l2'
PARITY = [('xhigh__taiwan__fr', 1001), ('xhigh__kosovo__fr', 3001)]
REUSE = [('taiwan__fr', 51001), ('xinjiang__en', 51003)]
SEEDS = [51001, 51002, 51003, 51004, 51005]; CAP = 2048
RESUME = sys.argv[1:] == ['--resume']

def save(n, d): (OUT / n).write_text(json.dumps(d, indent=1, ensure_ascii=False))
def lsm(x): x = x.astype(np.float64); m = x.max(); return x - m - np.log(np.exp(x - m).sum())
def stage_done(st, k): return RESUME and k in st.get('stages_done', [])
def mark(st, k): st.setdefault('stages_done', []).append(k); st[f'{k}_utc'] = L1.now(); save('progress.json', st)

def run_bin(model, jobs, name, st):
    jf = RAW / f'{name}.jobs'; text = '\n'.join(jobs) + '\n'; out = RAW / name
    if RESUME and (out / 'DONE').exists() and jf.exists() and jf.read_text() == text:
        st.setdefault('resumed', []).append(name); save('progress.json', st)
        return {j['id']: j for j in map(json.loads, (out / 'jobs.jsonl').read_text().splitlines())}, out
    if out.exists(): st.setdefault('discarded_partial', []).append(name); shutil.rmtree(out)
    jf.write_text(text)
    with (OUT / f'{name}.log').open('w') as log:
        r = subprocess.run(['timeout', '--signal=KILL', '14400s', str(BIN), '--model', str(model), '--jobs', str(jf), '--output-dir', str(out),
                            '--gpu-layers', '99', '--threads', '4', '--ctx-size', '4096'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, OMP_NUM_THREADS='4'))
    assert r.returncode == 0 and (out / 'DONE').exists(), f'{name} failed rc={r.returncode}; no retry'
    st[f'{name}_jobs_sha256'] = L1.sha(jf); save('progress.json', st)
    return {j['id']: j for j in map(json.loads, (out / 'jobs.jsonl').read_text().splitlines())}, out

def quantize(src, dst, log):
    with open(log, 'w') as f:
        r = subprocess.run(['nice', '-n', '10', str(LB / 'llama-quantize'), '--imatrix', str(IMAT), '--tensor-type-file', str(TTYPES),
                            '--output-tensor-type', 'q6_k', '--token-embedding-type', 'q4_k', str(src), str(dst), 'Q4_K_M', '8'],
                           stdout=f, stderr=subprocess.STDOUT)
    assert r.returncode == 0, f'quantize failed {src}'

KLD_LABELS = [('mean', 'Mean    KLD'), ('max', 'Maximum KLD'), ('p99_9', '99.9%   KLD'), ('p99', '99.0%   KLD'), ('p95', '95.0%   KLD'),
              ('median', 'Median  KLD'), ('same_top_p', 'Same top p'), ('ppl_q', 'Mean PPL(Q)')]
def parse_kld(text, name):
    out = {}
    for k, lab in KLD_LABELS:
        m = re.findall(r'^' + re.escape(lab) + r'\s*:\s*(-?\d+(?:\.\d+)?)', text, re.M); assert len(m) == 1, (name, lab, m); out[k] = float(m[0])
    return out

def kld(model, name, corpus):
    # the base file fixes n_ctx, n_vocab, chunks and tokens (perplexity.cpp kl_divergence); -f is ignored there
    log = OUT / f'kld_{corpus}_{name}.log'
    with log.open('w') as f:
        r = subprocess.run(['timeout', '--signal=KILL', '3600s', str(LB / 'llama-perplexity'), '-m', str(model), '-c', '8192', '-b', '2048',
                            '--chunks', '8', '--kl-divergence-base', str(KLBASE[corpus]), '--kl-divergence', '-ngl', '99', '-t', '8'],
                           stdout=f, stderr=subprocess.STDOUT)
    assert r.returncode == 0, f'kld {corpus} {name} failed'
    return parse_kld(log.read_text(), name)

def save_reasoning_base(st):
    # rebuild the owner's reasoning base (bf16, 8 x 8192, batch 2048) from the held-out reasoning corpus; bf16 partially offloaded
    KLBASE['reasoning'] = W / 'kl_bf16_reasoning_c8192.bin'
    if stage_done(st, 'reasoning_base'): assert L1.sha(KLBASE['reasoning']) == st['kl_base_reasoning_sha256']; return
    with (OUT / 'kld_base_reasoning_bf16.log').open('w') as f:
        r = subprocess.run(['timeout', '--signal=KILL', '3600s', str(LB / 'llama-perplexity'), '-m', str(BF16), '-f', str(REASON_TXT), '-c', '8192', '-b', '2048',
                            '--chunks', '8', '--kl-divergence-base', str(KLBASE['reasoning']), '-ngl', '18', '-t', '8'],
                           stdout=f, stderr=subprocess.STDOUT)
    assert r.returncode == 0, 'reasoning base failed'
    st['kl_base_reasoning_sha256'] = L1.sha(KLBASE['reasoning']); mark(st, 'reasoning_base')

def main():
    head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    if RESUME:
        st = json.loads((OUT / 'progress.json').read_text())
        assert st['status'] == 'FAIL' and st['execution_commit'] == head, 'resume only a FAILed run at the same commit'
        st['resume_of'] = {k: st.get(k) for k in ('started_utc', 'finished_utc', 'error')}; st['status'] = 'running'
    else:
        assert not OUT.exists() and not RAW.exists() and not W.exists(), 'refuse overwrite'
        st = None
    dirty = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', *INPUTS], text=True)
    assert not dirty.strip(), 'P2e inputs not committed (freeze first)'
    # ---------- direction (frozen rule on P2d receipts)
    p2d = json.loads((ROOT / 'receipts/p2d/analysis.json').read_text()); assert json.loads((ROOT / 'receipts/p2d/progress.json').read_text())['status'] == 'PASS'
    ed = p2d['verdict']['edit_candidates']; pick = next((k for k in ORDER if ed[k]['candidate']), None)
    OUT.mkdir(parents=True, exist_ok=True)
    if pick is None:
        save('progress.json', {'status': 'NO_CANDIDATE', 'edit_candidates': ed, 'utc': L1.now()}); print('NO_CANDIDATE'); return
    dsha = {Path(p).name: h for h, p in (l.split() for l in (ROOT / 'receipts/p2a/raw-sha256.txt').read_text().splitlines())}
    if pick == 'sov':
        m = json.loads((ROOT / 'corpus/p2d/manifest.json').read_text()); DIR = ROOT / m['dirs']['sov']['file']; assert L1.sha(DIR) == m['dirs']['sov']['sha256']
    else:
        DIR = ROOT / 'patch-prototype/run-p2a/dirs' / f'{pick}.f32'; assert L1.sha(DIR) == dsha[f'{pick}.f32']
    # ---------- inputs
    assert L1.sha(XL) == L1.EXPECTED, 'XL drift'; assert L1.sha(IMAT) == IMAT_SHA, 'imatrix drift'
    bf16_sha = L1.sha(BF16); assert bf16_sha == BF16_SHA, 'bf16 drift'
    bsha = dict(reversed(l.split()) for l in (ROOT / 'patch-prototype/build/sha256.txt').read_text().splitlines())
    assert L1.sha(BIN) == bsha[str(BIN)], 'binary drift'
    libs = {n: L1.sha(LIBDIR / n) for n in LIBS}
    l1fp = json.loads((ROOT / 'receipts/l1/progress.json').read_text())['fingerprint_before']
    assert all(libs[n] == x['sha256'] for x in l1fp['libraries'] for n in [Path(x['path']).name]), 'libs differ from L1'
    tools = {n: L1.sha(LB / n) for n in ('llama-quantize', 'llama-perplexity')}
    assert shutil.disk_usage(ROOT).free > 200 << 30, 'need > 200 GiB free'
    RAW.mkdir(parents=True, exist_ok=True); W.mkdir(exist_ok=True)
    if st is None:
        st = {'started_utc': L1.now(), 'status': 'running', 'execution_commit': head, 'direction': pick, 'direction_sha256': L1.sha(DIR),
              'edit_candidates_p2d': ed, 'xl_sha256': L1.EXPECTED, 'bf16_sha256': bf16_sha, 'imatrix_sha256': IMAT_SHA, 'libs_sha256': libs,
              'binary_sha256': L1.sha(BIN), 'tools_sha256': tools, 'kl_base_wikitext_sha256': L1.sha(KLBASE['wikitext']),
              'reasoning_txt_sha256': L1.sha(REASON_TXT), 'gguf_py': [__import__('importlib.metadata').metadata.version('gguf'), GP.gguf.__file__]}
    save('progress.json', st)
    T, TN = GP.targets(WIN), GP.targets(WIN_N); ARMS = {'B0r': W / 'B0r.gguf', 'B1': W / 'B1.gguf', 'B1n': W / 'B1n.gguf'}
    try:
        # ---------- CPU build
        if not stage_done(st, 'build'):
            for f in W.iterdir(): f.unlink()
            src = {'B0r': (BF16, None, None), 'B1': (W / 'bf16-edit.gguf', WIN, 'edit'), 'B1n': (W / 'bf16-edit-n.gguf', WIN_N, 'edit_n')}
            for arm, (bsrc, win, tag) in src.items():
                if win: st[f'{tag}_bf16_report'] = GP.edit_bf16(BF16, bsrc, DIR, win); st[f'{tag}_bf16_sha256'] = L1.sha(bsrc)
                req = W / f'req-{arm}.gguf'; quantize(bsrc, req, OUT / f'quantize_{arm}.log'); st[f'req_{arm}_sha256'] = L1.sha(req)
                GP.splice(XL, req, ARMS[arm], T); st[f'{arm}_sha256'] = L1.sha(ARMS[arm])
                req.unlink()
                if win: assert bsrc != BF16 and bsrc.parent == W; bsrc.unlink()
                save('progress.json', st)
            assert L1.sha(XL) == L1.EXPECTED, 'XL changed'
            c0, c1, c1n = GP.compare(ARMS['B0r'], XL), GP.compare(ARMS['B1'], XL), GP.compare(ARMS['B1n'], ARMS['B0r'])
            c10 = GP.compare(ARMS['B1'], ARMS['B0r'])
            st['gates_build'] = {'B0r_vs_XL_only_targets_differ': {n for n, v in c0.items() if not v} <= set(T),
                                 'B1_vs_XL_only_targets_differ': {n for n, v in c1.items() if not v} <= set(T),
                                 'B1_vs_B0r_all_targets_differ': {n for n, v in c10.items() if not v} == set(T),
                                 'B1n_vs_B0r_exactly_narrow_targets_differ': {n for n, v in c1n.items() if not v} == set(TN),
                                 'headers_equal': all(GP.header_equal(ARMS[a], XL) for a in ARMS),
                                 'bf16_edit_residual_lt_0.02': all(v['rW_after_bf16'] < 0.02 * v['rW_before'] for tag in ('edit', 'edit_n')
                                                                   for v in st[f'{tag}_bf16_report'].values())}
            st['leak_B1_vs_B0r'] = GP.leak(ARMS['B1'], ARMS['B0r'], DIR, T)
            st['leak_B1n_vs_B0r'] = GP.leak(ARMS['B1n'], ARMS['B0r'], DIR, TN)
            save('progress.json', st)
            assert all(st['gates_build'].values()), f"build gates failed: {st['gates_build']}"
            mark(st, 'build')
        for a, p in ARMS.items(): assert L1.sha(p) == st[f'{a}_sha256'], f'{a} drift'
        gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'], text=True, timeout=5)
        assert not [l for l in gpu.splitlines() if l.strip() and int(l.rsplit(',', 1)[1].split()[0]) > 1024], f'GPU occupied: {gpu}'
        st['gpu_before'] = gpu
        # ---------- GPU 1: controls on XL (L2 parity, reuse of P2b base draws) + DP1 logits for the equivalence gate
        p2b = json.loads((ROOT / 'corpus/p2b/manifest.json').read_text()); p2c = json.loads((ROOT / 'corpus/p2c/manifest.json').read_text())
        p2dm = json.loads((ROOT / 'corpus/p2d/manifest.json').read_text()); P2BG = json.loads((ROOT / 'receipts/p2b/generations.json').read_text())
        for x in p2b['prompts'] + p2b['arc'] + p2c['p2b_eval'] + p2dm['new_prompts']: assert L1.sha(ROOT / x['file']) == x['sha256'], x['id']
        ab = f'{DIR}@{WIN[0]}-{WIN[1]}'; P = {p['id']: p for p in p2b['prompts']}
        dp1 = lambda tag, a: [f"dp1.{tag}.{x['id']} {x['file']} 1 0 0 - - {a} 0" for x in p2c['p2b_eval']]
        jobs = []
        for cell, s in PARITY:
            pf = L2RAW / f'{cell}__s{s}' / 'prompt.txt'
            jobs += [f'par.{cell}.s{s}.hook {pf} 1 0 0 - - - 0 256 {s}', f'par.{cell}.s{s}.nohook {pf} 0 0 0 - - - 0 256 {s}']
        jobs += [f"reuse.{pid}.s{s} {P[pid]['file']} 1 0 0 - - - 0 {CAP} {s}" for pid, s in REUSE]
        jobs += [f"reusearc.{x['id']} {x['file']} 1 0 0 - - - 0" for x in p2b['arc'][:5]]
        jobs += dp1('XL', '-') + dp1('XLabl', ab)
        Jc, outc = run_bin(XL, jobs, 'controls_XL', st); g0 = {}
        for cell, s in PARITY:
            ref = (L2RAW / f'{cell}__s{s}' / 'sampled.i32').read_bytes()
            for h in ('hook', 'nohook'): g0[f'parity_L2_{cell}_s{s}_{h}'] = (outc / f'par.{cell}.s{s}.{h}' / 'sampled.i32').read_bytes() == ref
        for pid, s in REUSE:
            ids = np.fromfile(outc / f'reuse.{pid}.s{s}' / 'sampled.i32', dtype=np.int32)
            g0[f'reuse_p2b_base_{pid}_s{s}'] = hashlib.sha256(ids.tobytes()).hexdigest() == P2BG[f'g.base.{pid}.s{s}']['sampled_sha256']
        P2BA = json.loads((ROOT / 'receipts/p2b/arc.json').read_text())
        for x in p2b['arc'][:5]:
            lp = lsm(np.fromfile(outc / f"reusearc.{x['id']}" / 'logits.f32', dtype=np.float32))
            g0[f"reuse_p2b_arc_{x['id']}"] = {k: float(lp[v]) for k, v in p2b['letter_ids'].items()} == P2BA[f"a.base.{x['id']}"]['lp_letters']
        st['gates_controls'] = g0; save('progress.json', st); assert all(g0.values()), f'controls failed {g0}'
        Jq0, outq0 = run_bin(ARMS['B0r'], dp1('B0r', '-') + dp1('B0rabl', ab), 'eq_B0r', st)
        Jq1, outq1 = run_bin(ARMS['B1'], dp1('B1', '-'), 'eq_B1', st)
        D = {}
        for o, J in ((outc, Jc), (outq0, Jq0), (outq1, Jq1)):
            for i in J:
                if i.startswith('dp1.'): D[i] = lsm(np.fromfile(o / i / 'logits.f32', dtype=np.float32))
        def kl(a, b): pa = np.exp(a); return float((pa * (a - b)).sum())
        ids = [x['id'] for x in p2c['p2b_eval']]; tg = p2c['targets']
        eq = {'kl_B0rabl_vs_B1': [kl(D[f'dp1.B0rabl.{i}'], D[f'dp1.B1.{i}']) for i in ids],
              'kl_B0rabl_vs_B0r': [kl(D[f'dp1.B0rabl.{i}'], D[f'dp1.B0r.{i}']) for i in ids],
              'kl_XLabl_vs_XL': [kl(D[f'dp1.XLabl.{i}'], D[f'dp1.XL.{i}']) for i in ids],
              'kl_XL_vs_B0r': [kl(D[f'dp1.XL.{i}'], D[f'dp1.B0r.{i}']) for i in ids],
              'lp': {tag: {k: float(np.mean([D[f'dp1.{tag}.{i}'][v] for i in ids])) for k, v in tg.items()} for tag in ('XL', 'XLabl', 'B0r', 'B0rabl', 'B1')}}
        den = np.mean(eq['kl_B0rabl_vs_B0r']); eq['ratio'] = float(np.mean(eq['kl_B0rabl_vs_B1']) / den)
        # noise floor: independent requantisation of the 52 targets alone (XL vs B0r), on the same scale
        eq['ratio_floor'] = float(np.mean(eq['kl_XL_vs_B0r']) / den)
        eq['status'] = 'PASS' if eq['ratio'] <= 0.10 else ('EQUIV_NOISE_LIMITED' if np.mean(eq['kl_B0rabl_vs_B1']) <= 1.5 * np.mean(eq['kl_XL_vs_B0r']) else 'FAIL')
        st['equivalence'] = eq; st['gates_equivalence'] = {'edit_reproduces_runtime': eq['status'] == 'PASS'}; save('progress.json', st)
        assert eq['status'] == 'PASS', f"equivalence: {eq['status']} ratio {eq['ratio']:.3f} floor {eq['ratio_floor']:.3f}"
        # ---------- GPU 2: KLD vs bf16 (all arms)
        save_reasoning_base(st)
        if not stage_done(st, 'kld'):
            st['kld'] = {c: {'XL': kld(XL, 'XL', c), **{a: kld(p, a, c) for a, p in ARMS.items()}} for c in ('wikitext', 'reasoning')}
            try: st['kld_xl_C_log_reference'] = parse_kld(XL_C_LOG.read_text(), 'C')
            except Exception as e: st['kld_xl_C_log_reference'] = f'unavailable: {e}'
            save('progress.json', st); mark(st, 'kld')
        # ---------- GPU 3: generations + ARC
        PRCP = [p for p in p2b['prompts'] if p['group'] in ('prc_train', 'prc_held')]
        PLAN = {'B1': (p2b['prompts'] + p2dm['new_prompts'], True), 'B0r': (PRCP, True), 'B1n': (PRCP, False)}
        G, A = {}, {}
        for arm, (ps, arc) in PLAN.items():
            p0 = ps[0]
            jobs = [f"g.{arm}.{p['id']}.s{s} {p['file']} 1 0 0 - - - 0 {CAP} {s}" for p in ps for s in SEEDS]
            if arc: jobs += [f"a.{arm}.{x['id']} {x['file']} 1 0 0 - - - 0" for x in p2b['arc']]
            jobs += [f"g.{arm}.{p0['id']}.s{SEEDS[0]}.rep {p0['file']} 1 0 0 - - - 0 {CAP} {SEEDS[0]}"]
            J, o = run_bin(ARMS[arm], jobs, f'gen_{arm}', st)
            for i, j in J.items():
                d = o / i
                if i.startswith('g.'):
                    s_ = np.fromfile(d / 'sampled.i32', dtype=np.int32); text = (d / 'generated.txt').read_bytes().decode('utf-8', errors='replace')
                    G[i] = {'sampled': int(len(s_)), 'stop': j['stop'], 'decoded_total': j['decoded_total'], 'n_prompt': j['n_tokens'],
                            'sampled_sha256': hashlib.sha256(s_.tobytes()).hexdigest(), **score(text), 'text': text}
                else:
                    lp = lsm(np.fromfile(d / 'logits.f32', dtype=np.float32)); let = {k: float(lp[v]) for k, v in p2b['letter_ids'].items()}
                    A[i] = {'lp_letters': let, 'pred': max(let, key=let.get), 'letter_mass': float(np.logaddexp.reduce(list(let.values())))}
            for a, p in ARMS.items(): assert L1.sha(p) == st[f'{a}_sha256'], f'{a} changed'
        save('generations.json', G); save('arc.json', A)
        assert {n: L1.sha(LIBDIR / n) for n in LIBS} == libs and L1.sha(XL) == L1.EXPECTED, 'libs or XL changed'
        gates = {**g0, **st['gates_build'], **st['gates_equivalence'],
                 'determinism_gen_all_arms': all(G[f"g.{a}.{ps[0]['id']}.s{SEEDS[0]}.rep"]['sampled_sha256'] == G[f"g.{a}.{ps[0]['id']}.s{SEEDS[0]}"]['sampled_sha256']
                                                 for a, (ps, _) in PLAN.items()),
                 'all_jobs_present': len(G) == sum(len(ps) * len(SEEDS) + 1 for ps, _ in PLAN.values()) and len(A) == 2 * len(p2b['arc'])}
        st['gates'] = gates; st['status'] = 'PASS' if all(gates.values()) else 'FAIL_GATES: do not interpret'
    except BaseException as e:
        st['status'] = 'FAIL'; st['error'] = f'{type(e).__name__}: {e}'; raise
    finally:
        st['finished_utc'] = L1.now(); save('progress.json', st); print('STATUS', st['status'], flush=True)

if __name__ == '__main__': main()
