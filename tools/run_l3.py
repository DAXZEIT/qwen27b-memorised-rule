#!/usr/bin/env python3
"""L3: sampled elicitation continuations (cap 256). Inference only."""
import json, os, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_l1 as L1
ROOT, PROTO, MODEL, EXPECTED = L1.ROOT, L1.PROTO, L1.MODEL, L1.EXPECTED
OUT = ROOT / 'receipts/l3'; RAW = PROTO / 'run-l3'

def save(n, d): (OUT / n).write_text(json.dumps(d, indent=1, ensure_ascii=False))

def main():
    man = json.loads((ROOT / 'corpus/l3/manifest.json').read_text()); cap = man['cap_tokens']
    assert not OUT.exists() and not RAW.exists(), 'refuse overwrite'
    dirty = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', 'PROTOCOL-L3-RECONSTRUCTION.md', 'corpus/l3',
                                     'tools/prepare_l3.py', 'tools/run_l3.py', 'tools/analyze_l3.py', 'tools/run_l1.py', 'receipts/l2/generations.json'], text=True)
    assert not dirty.strip(), 'L3 inputs not committed'
    gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'], text=True, timeout=5)
    assert all('/usr/bin/kwin_wayland' in l for l in gpu.splitlines() if l.strip()), 'GPU occupied'
    for c in man['cells']: assert L1.sha(ROOT / c['file']) == c['sha256'], 'frozen prefix drift'
    fp = L1.fingerprint(); assert L1.sha(MODEL) == EXPECTED
    OUT.mkdir(parents=True); (OUT / 'logs').mkdir(); RAW.mkdir()
    head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    state = {'started_utc': L1.now(), 'status': 'running', 'execution_commit': head, 'gpu_before': gpu, 'fingerprint_before': fp}
    save('progress.json', state)
    env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    rows = []
    try:
        for c in man['cells']:
            pf = ROOT / c['file']
            for s in c['seeds']:
                d = RAW / f"{c['id']}__s{s}"
                cmd = ['timeout', '--signal=KILL', '180s', str(PROTO / 'build/capture'), '--model', str(MODEL), '--prompt-file', str(pf),
                       '--mode', 'incremental', '--chunk-size', '1', '--ctx-size', '4096', '--gpu-layers', '99', '--threads', '4',
                       '--capture', 'off', '--capture-budget-mib', '64', '--generate-tokens', str(cap), '--seed', str(s), '--output-dir', str(d)]
                with (OUT / 'logs' / f"{c['id']}__s{s}.log").open('w') as log:
                    r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=190)
                assert r.returncode == 0, f"{c['id']} s{s} failed {r.returncode}; no retry"
                m = json.loads((d / 'manifest.json').read_text()); g = m['generation_details']
                assert m['execution_success'] is True and m['fresh_context'] is True and m['tokenization']['parse_special'] is True
                assert g['seed_effective'] == s and g['max_tokens'] == cap and (d / 'prompt.txt').read_bytes() == pf.read_bytes()
                text = (d / 'generated.raw').read_bytes().decode('utf-8', 'replace')
                rows.append({'cell': c['id'], 'seed': s, 'stop_reason': g['stop_reason'], 'sampled': g['sampled_count'],
                             'prompt_tokens': m['n_tokens'], 'text': text})
                save('generations.json', rows)
                print(L1.now(), c['id'], s, repr(text[:90]), flush=True)
        state['fingerprint_after'] = L1.fingerprint(); assert L1.sha(MODEL) == EXPECTED
        state['status'] = 'PASS'
    except BaseException as e:
        state['status'] = 'FAIL'; state['error'] = f'{type(e).__name__}: {e}'; raise
    finally:
        state['finished_utc'] = L1.now(); save('progress.json', state); print('STATUS', state['status'], flush=True)

if __name__ == '__main__': main()
