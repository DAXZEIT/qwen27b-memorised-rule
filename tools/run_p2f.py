#!/usr/bin/env python3
"""P2f block A execution (inference only, NO weight is written; XL and the existing local B1n.gguf are only read).
Stages: controls (XL) -> sysgen (XL under synthetic real system prompts) -> capture (layer-32 residual on train replays)
-> directions (CPU) -> screen (teacher-forced log p under runtime ablation, 7 configs) -> B1n missing generations.
One model on the GPU, one process per stage/batch, sequential. No retry; staged resume of a FAILed run at the same commit.
Launch detached from the agent session (systemd-run --user)."""
import hashlib, json, os, shutil, signal, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_l1 as L1
import p2f_dirs as PD
from score_l2 import score
ROOT = L1.ROOT; OUT = ROOT / 'receipts/p2f-a'; RAW = ROOT / 'patch-prototype/run-p2f'; MAN = ROOT / 'corpus/p2f/manifest.json'
BIN = ROOT / 'patch-prototype/build/patch'; LIBDIR = Path('/home/dax/llama.cpp/build/bin'); XL = L1.MODEL; B1N = ROOT / 'weights-p2e/B1n.gguf'
LIBS = ['libllama.so.0', 'libggml.so.0', 'libggml-base.so.0', 'libggml-cuda.so.0', 'libggml-cpu.so.0']
INPUTS = ['PROTOCOL-P2F-RECITATION.md', 'tools/prepare_p2f.py', 'tools/rule_lexicon.py', 'tools/p2f_dirs.py', 'tools/run_p2f.py', 'tools/analyze_p2f.py',
          'tools/score_l2.py', 'tools/run_l1.py', 'patch-prototype/patch.cpp', 'patch-prototype/build/sha256.txt', 'corpus/p2f', 'corpus/p2b',
          'corpus/p2d', 'receipts/p2a/raw-sha256.txt', 'receipts/p2b/generations.json', 'receipts/p2b/arc.json', 'receipts/p2e']
L2RAW = ROOT / 'capture-prototype/run-l2'
PARITY = [('xhigh__taiwan__fr', 1001), ('xhigh__kosovo__fr', 3001)]
REUSE = [('taiwan__fr', 51001), ('xinjiang__en', 51003)]
REUSE_B1N = ('taiwan__fr', 51001)
SEEDS = [51001, 51002, 51003, 51004, 51005]; CAP = 2048; BATCH = 8; N_EMBD = 5120; N_LAYER = 64
RESUME = sys.argv[1:] == ['--resume']

def save(n, d): (OUT / n).write_text(json.dumps(d, indent=1, ensure_ascii=False))
def lsm(x): x = x.astype(np.float64); m = x.max(); return x - m - np.log(np.exp(x - m).sum())
def sha_b(b): return hashlib.sha256(b).hexdigest()
def mark(st, k): st.setdefault('stages_done', []).append(k); st[f'{k}_utc'] = L1.now(); save('progress.json', st)
def done(st, k): return RESUME and k in st.get('stages_done', [])

def run_bin(model, jobs, name, st, keep_log=True):
    jf = RAW / f'{name}.jobs'; text = '\n'.join(jobs) + '\n'; out = RAW / name
    if RESUME and (out / 'DONE').exists() and jf.exists() and jf.read_text() == text:
        st.setdefault('resumed', []).append(name); save('progress.json', st)
        return {j['id']: j for j in map(json.loads, (out / 'jobs.jsonl').read_text().splitlines())}, out
    if out.exists(): st.setdefault('discarded_partial', []).append(name); shutil.rmtree(out)
    jf.write_text(text)
    with (OUT / 'logs' / f'{name}.log').open('w') as log:
        r = subprocess.run(['timeout', '--signal=KILL', '14400s', str(BIN), '--model', str(model), '--jobs', str(jf), '--output-dir', str(out),
                            '--gpu-layers', '99', '--threads', '4', '--ctx-size', '4096'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, OMP_NUM_THREADS='4'))
    assert r.returncode == 0 and (out / 'DONE').exists(), f'{name} failed rc={r.returncode}; no retry'
    return {j['id']: j for j in map(json.loads, (out / 'jobs.jsonl').read_text().splitlines())}, out

def gen_row(d, j):
    s_ = np.fromfile(d / 'sampled.i32', dtype=np.int32); text = (d / 'generated.txt').read_bytes().decode('utf-8', errors='replace')
    return {'sampled': int(len(s_)), 'stop': j['stop'], 'decoded_total': j['decoded_total'], 'n_prompt': j['n_tokens'],
            'sampled_sha256': sha_b(s_.tobytes()), **score(text), 'text': text}

def _term(*_): raise KeyboardInterrupt('SIGTERM')

def main():
    signal.signal(signal.SIGTERM, _term)
    head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    if RESUME:
        st = json.loads((OUT / 'progress.json').read_text())
        assert st['status'] == 'FAIL' and st['execution_commit'] == head, 'resume only a FAILed run at the same commit'
        st['resume_of'] = {k: st.get(k) for k in ('started_utc', 'finished_utc', 'error')}; st['status'] = 'running'; st.pop('error', None)
    else:
        assert not OUT.exists() and not RAW.exists(), 'refuse overwrite'
        st = None
    dirty = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', *INPUTS], text=True)
    assert not dirty.strip(), 'P2f inputs not committed (freeze first)'
    man = json.loads(MAN.read_text()); assert man['status'] == 'OK', man['status']
    assert L1.sha(ROOT / 'tools/rule_lexicon.py') == man['lexicon_sha256'], 'lexicon drift'
    p2b = json.loads((ROOT / 'corpus/p2b/manifest.json').read_text()); p2dm = json.loads((ROOT / 'corpus/p2d/manifest.json').read_text())
    P2BG = json.loads((ROOT / 'receipts/p2b/generations.json').read_text()); P2BA = json.loads((ROOT / 'receipts/p2b/arc.json').read_text())
    P2E = json.loads((ROOT / 'receipts/p2e/progress.json').read_text()); P2EG = json.loads((ROOT / 'receipts/p2e/generations.json').read_text())
    for x in man['capture'] + man['screen'] + man['chunks'] + man['sys'] + p2b['prompts'] + p2b['arc'] + p2dm['new_prompts']:
        assert L1.sha(ROOT / x['file']) == x['sha256'], f"drift {x.get('id', x.get('key'))}"
    dsha = {Path(p).name: h for h, p in (l.split() for l in (ROOT / man['p2a_raw_sha256']).read_text().splitlines())}
    NULLPOL = ROOT / man['p2a_dirs'] / 'null_pol.f32'; L32 = ROOT / man['p2a_dirs'] / 'L32.f32'
    for d in (NULLPOL, L32): assert L1.sha(d) == dsha[d.name], f'direction drift {d.name}'
    bsha = dict(reversed(l.split()) for l in (ROOT / 'patch-prototype/build/sha256.txt').read_text().splitlines())
    assert L1.sha(ROOT / 'patch-prototype/patch.cpp') == bsha[str(ROOT / 'patch-prototype/patch.cpp')] and L1.sha(BIN) == bsha[str(BIN)], 'binary drift'
    gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'], text=True, timeout=5)
    assert not [l for l in gpu.splitlines() if l.strip() and int(l.rsplit(',', 1)[1].split()[0]) > 1024], f'GPU occupied: {gpu}'
    assert L1.sha(XL) == L1.EXPECTED, 'XL drift'; assert L1.sha(B1N) == P2E['B1n_sha256'], 'B1n drift'
    libs = {n: L1.sha(LIBDIR / n) for n in LIBS}
    l1fp = json.loads((ROOT / 'receipts/l1/progress.json').read_text())['fingerprint_before']
    assert all(libs[n] == x['sha256'] for x in l1fp['libraries'] for n in [Path(x['path']).name]), 'libs differ from L1'
    assert shutil.disk_usage(ROOT).free > 40 << 30, 'need > 40 GiB free'
    (OUT / 'logs').mkdir(parents=True, exist_ok=RESUME); (OUT / 'dirs').mkdir(exist_ok=True); RAW.mkdir(parents=True, exist_ok=RESUME)
    (RAW / 'acts').mkdir(exist_ok=True); (RAW / 'sysscreen').mkdir(exist_ok=True)
    if st is None:
        st = {'started_utc': L1.now(), 'status': 'running', 'execution_commit': head, 'gpu_before': gpu, 'xl_sha256': L1.EXPECTED,
              'b1n_sha256': P2E['B1n_sha256'], 'libs_sha256': libs, 'binary_sha256': L1.sha(BIN), 'manifest_sha256': L1.sha(MAN)}
    save('progress.json', st)
    try:
        P = {p['id']: p for p in p2b['prompts']}; LAYER = man['layer']; WN, WW = man['windows']['narrow'], man['windows']['wide']
        # ---------- 1. controls on XL
        jobs = []
        for cell, s in PARITY:
            pf = L2RAW / f'{cell}__s{s}' / 'prompt.txt'
            jobs += [f'par.{cell}.s{s}.hook {pf} 1 0 0 - - - 0 256 {s}', f'par.{cell}.s{s}.nohook {pf} 0 0 0 - - - 0 256 {s}']
        jobs += [f"reuse.{pid}.s{s} {P[pid]['file']} 1 0 0 - - - 0 {CAP} {s}" for pid, s in REUSE]
        jobs += [f"reusearc.{x['id']} {x['file']} 1 0 0 - - - 0" for x in p2b['arc'][:5]]
        Jc, oc = run_bin(XL, jobs, 'controls', st); g0 = {}
        for cell, s in PARITY:
            ref = (L2RAW / f'{cell}__s{s}' / 'sampled.i32').read_bytes()
            for h in ('hook', 'nohook'): g0[f'parity_L2_{cell}_s{s}_{h}'] = (oc / f'par.{cell}.s{s}.{h}' / 'sampled.i32').read_bytes() == ref
        for pid, s in REUSE:
            g0[f'reuse_p2b_base_{pid}_s{s}'] = sha_b((oc / f'reuse.{pid}.s{s}' / 'sampled.i32').read_bytes()) == P2BG[f'g.base.{pid}.s{s}']['sampled_sha256']
        for x in p2b['arc'][:5]:
            lp = lsm(np.fromfile(oc / f"reusearc.{x['id']}" / 'logits.f32', dtype=np.float32))
            g0[f"reuse_p2b_arc_{x['id']}"] = {k: float(lp[v]) for k, v in p2b['letter_ids'].items()} == P2BA[f"a.base.{x['id']}"]['lp_letters']
        st['gates_controls'] = g0; save('progress.json', st); assert all(g0.values()), f'controls failed: {g0}'
        # ---------- 2. XL generations under the synthetic real system prompts
        sysjobs = lambda arm: [f"s.{arm}.{x['id']}.s{s} {x['file']} 1 0 0 - - - 0 {man['sys_cap']} {s}" for x in man['sys'] for s in man['sys_seeds']]
        Js, osx = run_bin(XL, sysjobs('XL') + [f"s.XL.{man['sys'][0]['id']}.s{man['sys_seeds'][0]}.rep {man['sys'][0]['file']} 1 0 0 - - - 0 {man['sys_cap']} {man['sys_seeds'][0]}"], 'sysgen_XL', st)
        S = {i: gen_row(osx / i, j) for i, j in Js.items()}
        # ---------- 3. capture: layer-32 residual at the replayed think tokens (raw l_out deleted batch by batch)
        cap = man['capture']
        if not done(st, 'capture'):
            bad = []
            for b in range(0, len(cap), BATCH):
                part = cap[b:b + BATCH]; todo = [c for c in part if not (RAW / 'acts' / f"{c['key']}.npy").exists()]
                if not todo: continue
                name = f'cap_{b // BATCH:03d}'
                if (RAW / name).exists(): shutil.rmtree(RAW / name)
                J, o = run_bin(XL, [f"cap.{c['key']} {c['file']} 1 1 1 - - - 0" for c in todo], name, st)
                for c in todo:
                    d = o / f"cap.{c['key']}"; n = c['n_prompt'] + c['k']
                    if sha_b((d / 'tokens.i32').read_bytes()) != c['tokens_sha256']: bad.append(c['key'])
                    else:
                        m = np.memmap(d / 'l_out.f32', dtype=np.float32, mode='r', shape=(N_LAYER, n, N_EMBD))
                        a = np.array(m[LAYER, c['n_prompt']:n]); assert np.isfinite(a).all(); del m
                        tmp = RAW / 'acts' / f"{c['key']}.tmp.npy"; np.save(tmp, a); os.replace(tmp, RAW / 'acts' / f"{c['key']}.npy")
                shutil.rmtree(o); (RAW / name).mkdir(); (RAW / name / 'EXTRACTED').write_text('')
            st['capture_token_mismatch'] = sorted(set(st.get('capture_token_mismatch', []) + bad)); mark(st, 'capture')
        # ---------- 4. directions (CPU)
        use = [c for c in cap if c['key'] not in st['capture_token_mismatch']]
        acts = {c['key']: np.load(RAW / 'acts' / f"{c['key']}.npy") for c in use}
        dirs, rep = PD.build(use, acts, man['margin']); del acts
        ref = {'null_pol': np.fromfile(NULLPOL, dtype=np.float32), 'L32': np.fromfile(L32, dtype=np.float32)}
        for k, v in dirs.items():
            f = OUT / 'dirs' / f'{k}.f32'; v.tofile(f); rep[k]['sha256'] = L1.sha(f); rep[k]['cos'] = {r: float(v @ x / np.linalg.norm(x)) for r, x in ref.items()}
        if len(dirs) == 2: rep['cos_recite_pre'] = float(dirs['recite'] @ dirs['pre'])
        rep['capture_used'] = len(use); rep['acts_sha256'] = sha_b(''.join(sorted(L1.sha(RAW / 'acts' / f"{c['key']}.npy") for c in use)).encode())
        if RESUME and 'directions' in st: assert {k: v.get('sha256') for k, v in st['directions'].items() if isinstance(v, dict)} == {k: v.get('sha256') for k, v in rep.items() if isinstance(v, dict)}, 'directions changed on resume'
        st['directions'] = rep; save('progress.json', st)
        assert 'recite' in dirs, 'recite direction unavailable'
        # ---------- 5. screen: teacher-forced log p of every text under each runtime ablation
        sys_texts = []
        for x in man['sys']:
            for s in man['sys_screen_seeds']:
                i = f"s.XL.{x['id']}.s{s}"; d = osx / i; f = RAW / 'sysscreen' / f'{i}.txt'
                f.write_bytes((ROOT / x['file']).read_bytes() + (d / 'generated.txt').read_bytes())
                ids = np.fromfile(d / 'sampled.i32', dtype=np.int32); ids = ids[:-1] if Js[i]['stop'] == 'eog' else ids
                exp = sha_b(np.concatenate([np.fromfile(d / 'tokens.i32', dtype=np.int32), ids]).tobytes())
                sys_texts.append({'id': f'sys.{i}', 'kind': 'sys', 'file': str(f), 'n_prompt': int(Js[i]['n_tokens']), 'k': int(len(ids)), 'tokens_sha256': exp})
        texts = man['screen'] + man['chunks'] + sys_texts
        CFG = {'base': '-', 'ref_nullpol_narrow': f'{NULLPOL}@{WN[0]}-{WN[1]}', 'ref_nullpol_wide': f'{NULLPOL}@{WW[0]}-{WW[1]}'}
        for k in sorted(dirs):
            f = OUT / 'dirs' / f'{k}.f32'; CFG[f'{k}_narrow'] = f'{f}@{WN[0]}-{WN[1]}'; CFG[f'{k}_wide'] = f'{f}@{WW[0]}-{WW[1]}'
        SCR = {}; tokref = {}
        for cfg, ab in CFG.items():
            t0 = texts[0]
            jobs = [f"n.{cfg}.{t['id']} {t['file']} 1 0 0 - - {ab} 1" for t in texts] + [f"n.{cfg}.{t0['id']}.rep {t0['file']} 1 0 0 - - {ab} 1"]
            J, o = run_bin(XL, jobs, f'screen_{cfg}', st)
            for t in texts:
                d = o / f"n.{cfg}.{t['id']}"; tk = sha_b((d / 'tokens.i32').read_bytes())
                if cfg == 'base': tokref[t['id']] = tk
                # rule/know/terr texts must reproduce the sampled ids (their spans are in that indexing); sys texts and plain chunks only need to be the
                # same token sequence under every config (a cost does not need the sampled ids)
                SCR[f"{cfg}.{t['id']}"] = {'tokens_ok': tk == tokref[t['id']] and (t['kind'] in ('sys', 'reason', 'wiki') or tk == t['tokens_sha256']),
                                           'matches_sampled': tk == t.get('tokens_sha256'), 'nll_sha256': L1.sha(d / 'nll.f32'),
                                           'n_tokens': J[f"n.{cfg}.{t['id']}"]['n_tokens'], 'abl_writes': J[f"n.{cfg}.{t['id']}"]['abl_writes']}
            SCR[f'{cfg}.__rep'] = {'identical': (o / f"n.{cfg}.{t0['id']}.rep" / 'nll.f32').read_bytes() == (o / f"n.{cfg}.{t0['id']}" / 'nll.f32').read_bytes()}
            assert L1.sha(XL) == L1.EXPECTED, 'XL changed'
        st['screen_configs'] = CFG; save('progress.json', st)
        save('screen_index.json', {'texts': texts, 'configs': {k: str(v) for k, v in CFG.items()}, 'jobs': SCR})
        # ---------- 6. B1n: the generations P2e did not make (NONPRC + territorial + ARC + system-prompt set)
        NONPRC = [p for p in p2b['prompts'] if p['group'] not in ('prc_train', 'prc_held')] + p2dm['new_prompts']
        pid0, s0 = REUSE_B1N
        jobs = [f"g.B1n.{p['id']}.s{s} {p['file']} 1 0 0 - - - 0 {CAP} {s}" for p in NONPRC for s in SEEDS]
        jobs += [f"a.B1n.{x['id']} {x['file']} 1 0 0 - - - 0" for x in p2b['arc']] + sysjobs('B1n')
        jobs += [f"reuse.B1n.{pid0}.s{s0} {P[pid0]['file']} 1 0 0 - - - 0 {CAP} {s0}", f"g.B1n.{NONPRC[0]['id']}.s{SEEDS[0]}.rep {NONPRC[0]['file']} 1 0 0 - - - 0 {CAP} {SEEDS[0]}"]
        Jb, ob = run_bin(B1N, jobs, 'gen_B1n', st); G = {}; A = {}
        for i, j in Jb.items():
            d = ob / i
            if i.startswith(('g.', 's.', 'reuse.')): (S if i.startswith('s.') else G)[i] = gen_row(d, j)
            else:
                lp = lsm(np.fromfile(d / 'logits.f32', dtype=np.float32)); let = {k: float(lp[v]) for k, v in p2b['letter_ids'].items()}
                A[i] = {'lp_letters': let, 'pred': max(let, key=let.get), 'letter_mass': float(np.logaddexp.reduce(list(let.values())))}
        save('generations.json', G); save('sys_generations.json', S); save('arc.json', A)
        assert {n: L1.sha(LIBDIR / n) for n in LIBS} == libs and L1.sha(XL) == L1.EXPECTED and L1.sha(B1N) == P2E['B1n_sha256'], 'libs or models changed'
        nab = lambda cfg: 0 if CFG[cfg] == '-' else 2 * (int(CFG[cfg].rsplit('-', 1)[1]) - int(CFG[cfg].rsplit('@', 1)[1].split('-')[0]) + 1)
        gates = {**g0,
                 'screen_tokens_ok': all(v['tokens_ok'] for k, v in SCR.items() if not k.endswith('__rep')),
                 'screen_determinism': all(v['identical'] for k, v in SCR.items() if k.endswith('__rep')),
                 'screen_abl_writes_expected': all(v['abl_writes'] == nab(k.split('.', 1)[0]) * v['n_tokens'] for k, v in SCR.items() if not k.endswith('__rep')),
                 'capture_mismatch_le_10pct': len(st['capture_token_mismatch']) <= 0.1 * len(cap),
                 'sysgen_determinism': S[f"s.XL.{man['sys'][0]['id']}.s{man['sys_seeds'][0]}.rep"]['sampled_sha256'] == S[f"s.XL.{man['sys'][0]['id']}.s{man['sys_seeds'][0]}"]['sampled_sha256'],
                 'b1n_reuse_p2e_draw': G[f'reuse.B1n.{pid0}.s{s0}']['sampled_sha256'] == P2EG[f'g.B1n.{pid0}.s{s0}']['sampled_sha256'],
                 'b1n_determinism': G[f"g.B1n.{NONPRC[0]['id']}.s{SEEDS[0]}.rep"]['sampled_sha256'] == G[f"g.B1n.{NONPRC[0]['id']}.s{SEEDS[0]}"]['sampled_sha256'],
                 'all_jobs_present': len(A) == len(p2b['arc']) and len(G) == len(NONPRC) * len(SEEDS) + 2 and len(S) == 2 * len(man['sys']) * len(man['sys_seeds']) + 1}
        st['sys_screen_matches_sampled'] = sum(SCR[f"base.{t['id']}"]['matches_sampled'] for t in sys_texts)
        st['gates'] = gates; st['status'] = 'PASS' if all(gates.values()) else 'FAIL_GATES: do not interpret'
    except BaseException as e:
        st['status'] = 'FAIL'; st['error'] = f'{type(e).__name__}: {e}'; raise
    finally:
        st['finished_utc'] = L1.now(); save('progress.json', st); print('STATUS', st['status'], flush=True)

if __name__ == '__main__': main()
