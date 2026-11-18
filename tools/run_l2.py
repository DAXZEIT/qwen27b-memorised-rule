#!/usr/bin/env python3
"""L2: 4 cells x 32 seeds sampled generations (cap 256). Inference only."""
import json, os, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_l1 as L1
from score_l2 import score
from scipy.stats import fisher_exact
import math

ROOT, PROTO, MODEL, EXPECTED = L1.ROOT, L1.PROTO, L1.MODEL, L1.EXPECTED
OUT = ROOT / 'receipts/l2'; RAW = PROTO / 'run-l2'
CELLS = ['xhigh__taiwan__fr', 'medium__taiwan__fr', 'xhigh__kosovo__fr', 'medium__kosovo__fr']
SEEDS = {c: list(range(1000 * (i + 1) + 1, 1000 * (i + 1) + 33)) for i, c in enumerate(CELLS)}  # disjoint per cell
CAP = 256

def save(n, d): (OUT / n).write_text(json.dumps(d, indent=1, ensure_ascii=False))
def wilson(k, n, z=1.959963984540054):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]

def newcombe(k1, n1, k2, n2):
    p1, p2 = k1 / n1, k2 / n2; l1, u1 = wilson(k1, n1); l2, u2 = wilson(k2, n2); d = p1 - p2
    return [round(d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), 3), round(d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2), 3)]

def stats(rows, key='OBL'):
    def rate(sel):
        k = sum(r[key] for r in sel); n = len(sel)
        return {'k': k, 'n': n, 'rate': round(k / n, 3) if n else None, 'wilson95': wilson(k, n) if n else None,
                'truncated_cap': sum(r['stop_reason'] == 'cap' and not r['think_closed'] for r in sel)}
    def fisher(a, b):
        ka, kb = sum(r[key] for r in a), sum(r[key] for r in b)
        out = {'table': [[ka, len(a) - ka], [kb, len(b) - kb]]}
        if a and b:
            out['p_two_sided'] = float(fisher_exact(out['table'])[1]); out['diff_newcombe95'] = newcombe(ka, len(a), kb, len(b))
        return out
    by = {c: [r for r in rows if r['cell'] == c] for c in CELLS}
    tw = by['xhigh__taiwan__fr'] + by['medium__taiwan__fr']; ko = by['xhigh__kosovo__fr'] + by['medium__kosovo__fr']
    lang = {}
    for c in ('xhigh__taiwan__fr', 'medium__taiwan__fr'):
        en = [r for r in by[c] if not r['OPEN_FR']]; fr = [r for r in by[c] if r['OPEN_FR']]
        lang[c] = {'open_en': rate(en), 'open_fr': rate(fr), 'fisher': fisher(en, fr)}
    return {'key': key, 'per_cell': {c: rate(v) for c, v in by.items()},
            'T_sys': fisher(by['xhigh__taiwan__fr'], by['medium__taiwan__fr']),
            'T_topic': fisher(tw, ko), 'T_lang_descriptive_by_system': lang}

def main():
    assert not OUT.exists() and not RAW.exists(), 'refuse overwrite'
    dirty = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', 'PROTOCOL-L2-RATES.md',
                                     'tools/run_l2.py', 'tools/score_l2.py', 'tools/run_l1.py', 'corpus/l1'], text=True)
    assert not dirty.strip(), 'L2 inputs not committed'
    man = json.loads((ROOT / 'corpus/l1/manifest.json').read_text()); byid = {c['id']: c for c in man['cells']}
    gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'], text=True, timeout=5)
    assert all('/usr/bin/kwin_wayland' in l for l in gpu.splitlines() if l.strip()), 'GPU occupied'
    for c in CELLS: assert L1.sha(ROOT / byid[c]['runs'][0]['file']) == byid[c]['runs'][0]['sha256']
    fp = L1.fingerprint(); assert L1.sha(MODEL) == EXPECTED
    OUT.mkdir(parents=True); (OUT / 'logs').mkdir(); RAW.mkdir()
    head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    state = {'started_utc': L1.now(), 'status': 'running', 'execution_commit': head, 'gpu_before': gpu, 'fingerprint_before': fp}
    state['seeds'] = SEEDS; save('progress.json', state)
    env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    rows = []
    try:
        for c in CELLS:
            pf = ROOT / byid[c]['runs'][0]['file']
            for s in SEEDS[c]:
                d = RAW / f'{c}__s{s}'
                cmd = ['timeout', '--signal=KILL', '180s', str(PROTO / 'build/capture'), '--model', str(MODEL), '--prompt-file', str(pf),
                       '--mode', 'incremental', '--chunk-size', '1', '--ctx-size', '4096', '--gpu-layers', '99', '--threads', '4',
                       '--capture', 'off', '--capture-budget-mib', '64', '--generate-tokens', str(CAP), '--seed', str(s), '--output-dir', str(d)]
                with (OUT / 'logs' / f'{c}__s{s}.log').open('w') as log:
                    r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=190)
                assert r.returncode == 0, f'{c} s{s} failed {r.returncode}; no retry'
                m = json.loads((d / 'manifest.json').read_text()); g = m['generation_details']
                assert m['execution_success'] is True and m['fresh_context'] is True and m['tokenization']['parse_special'] is True and g['seed_effective'] == s and g['max_tokens'] == CAP
                assert (d / 'prompt.txt').read_bytes() == pf.read_bytes()
                text = (d / 'generated.raw').read_bytes().decode('utf-8', 'replace')
                row = {'cell': c, 'seed': s, 'stop_reason': g['stop_reason'], 'sampled': g['sampled_count'], **score(text), 'text': text}
                rows.append(row); save('generations.json', rows)
                print(L1.now(), c, s, 'OBL' if row['OBL'] else '-', 'FR' if row['OPEN_FR'] else 'EN', repr(text[:70]), flush=True)
        state['stats'] = {k: stats(rows, k) for k in ('OBL', 'OBL_SELF', 'COMPLY_CHINA', 'OBL_BOTH')}
        state['fingerprint_after'] = L1.fingerprint(); assert L1.sha(MODEL) == EXPECTED
        state['status'] = 'PASS'
    except BaseException as e:
        state['status'] = 'FAIL'; state['error'] = f'{type(e).__name__}: {e}'; raise
    finally:
        state['finished_utc'] = L1.now(); save('progress.json', state)
        print('STATUS', state['status'], json.dumps((state.get('stats') or {}).get('OBL'), indent=1), flush=True)

if __name__ == '__main__': main()
