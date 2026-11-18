#!/usr/bin/env python3
"""P2f block B-2: XL, B0r, B1n under the captured pi system prompt, via llama-server (same runtime and sampling chain as A1c).
Inference only: no weight is written. One server (one model) on the GPU at a time. No retry. Resume: none (short run)."""
import json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_l1 as L1
import run_a1c as A
ROOT = L1.ROOT; OUT = ROOT / 'receipts/p2f-b2'; MAN = ROOT / 'corpus/p2f-b2/manifest.json'
P2E = json.loads((ROOT / 'receipts/p2e/progress.json').read_text())
MODELS = {'XL': (L1.MODEL, L1.EXPECTED), 'B0r': (ROOT / 'weights-p2e/B0r.gguf', P2E['B0r_sha256']), 'B1n': (ROOT / 'weights-p2e/B1n.gguf', P2E['B1n_sha256'])}
INPUTS = ['PROTOCOL-P2F-BLOC-B.md', 'tools/prepare_p2f_b2.py', 'tools/run_p2f_b2.py', 'tools/analyze_p2f_b2.py', 'tools/run_a1c.py', 'tools/analyze_a1c.py',
          'tools/analyze_a1.py', 'tools/analyze_l3.py', 'tools/score_l2.py', 'tools/analyze_p2b.py', 'tools/run_a1.py', 'tools/run_l1.py', 'corpus/p2f-b2', 'corpus/a1c', 'corpus/p2d/AUDIT-PROMPT.txt',
          'receipts/p2e/progress.json', 'receipts/a1c/progress.json']
A.OUT = OUT; A.MODELS = MODELS          # A.start / A.post / A.check / A.stop read these module globals
def save(n, d):
    t = OUT / (n + '.tmp'); t.write_text(json.dumps(d, indent=1, ensure_ascii=False)); os.replace(t, OUT / n)
def _term(*_): raise KeyboardInterrupt('SIGTERM')

def main():
    signal.signal(signal.SIGTERM, _term)
    assert not OUT.exists(), 'refuse overwrite'
    assert all((ROOT / p).exists() for p in INPUTS), 'missing input'
    dirty = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', *INPUTS], text=True)
    assert not dirty.strip(), 'inputs not committed (freeze first)'
    gpu = A.gpu_apps(); assert all('/usr/bin/kwin_wayland' in l or 'chromium' in l for l in gpu.splitlines() if l.strip()), 'GPU occupied'
    man = json.loads(MAN.read_text()); P = {}; assert list(MODELS) == man['arms']
    for k, v in man['prompts'].items():
        assert L1.sha(ROOT / v['file']) == v['sha256'], f'prompt drift {k}'; P[k] = (ROOT / v['file']).read_text()
    for k, (p, h) in MODELS.items(): assert L1.sha(p) == h, f'{k} model drift'
    libs = {n: L1.sha(A.SERVER.parent / n) for n in A.LIBS}; fp = L1.fingerprint()
    assert libs == json.loads((ROOT / 'receipts/a1c/progress.json').read_text())['server_libs_sha256'], 'server build differs from A1c'
    OUT.mkdir(parents=True); (OUT / 'logs').mkdir()
    head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    state = {'started_utc': L1.now(), 'status': 'running', 'execution_commit': head, 'gpu_before': gpu, 'fingerprint_before': fp, 'server_libs_sha256': libs,
             'server_args': A.SERVER_ARGS, 'sampling': A.SAMPLING, 'models': {k: [str(p), h] for k, (p, h) in MODELS.items()}}
    save('progress.json', state); rows = []; rep = {}; p = None; n_exp = sum(len(c['seeds']) for c in man['cells'])
    try:
        for model in MODELS:
            p = A.start(model); state[f'props_{model}'] = {k: v for k, v in A.post_get('/props').items() if k in ('model_path', 'build_info')}
            assert state[f'props_{model}'].get('model_path') == str(MODELS[model][0]), 'server loaded another model'
            ntok = {k: len(A.post('/tokenize', {'content': t, 'add_special': False, 'parse_special': True})['tokens']) for k, t in P.items()}
            state[f'prompt_tokens_{model}'] = ntok; save('progress.json', state)
            for c in man['cells']:
                for s in c['seeds']:
                    r = A.post('/completion', {'prompt': P[c['pid']], 'n_predict': man['n_predict'], 'seed': s, **A.SAMPLING})
                    assert r['timings']['predicted_n'] >= 1; A.check(r, ntok[c['pid']], state, model)
                    rows.append({'model': model, 'cell': c['cell'], 'kind': c['kind'], 'prompt_id': c['pid'], 'seed': s, 'stop_type': r.get('stop_type'),
                                 'stop_reason': 'eog' if r.get('stop_type') == 'eos' else 'cap', 'tokens': list(r.get('tokens', [])),
                                 'sampled': r['timings']['predicted_n'], 'prompt_tokens': ntok[c['pid']],
                                 'prompt_n_evaluated': r['timings']['prompt_n'], 'text': r['content']})
                    if (c['cell'], s) == tuple(man['repeat']): assert rows[-1]['prompt_n_evaluated'] < rows[-1]['prompt_tokens'], 'repeat source draw did not use the cache'
                    save('generations.json', rows); print(L1.now(), model, c['cell'], s, rows[-1]['stop_type'], rows[-1]['sampled'], flush=True)
            cell, s = man['repeat']; pid = next(c['pid'] for c in man['cells'] if c['cell'] == cell)
            o = next(x for x in rows if x['model'] == model and x['cell'] == cell and x['seed'] == s)
            assert o['prompt_n_evaluated'] < o['prompt_tokens'], 'repeat source draw did not use the cache'
            r = A.post('/completion', {'prompt': P[pid], 'n_predict': man['n_predict'], 'seed': s, **{**A.SAMPLING, 'cache_prompt': False}})
            A.check(r, ntok[pid], state, model); assert r['timings']['prompt_n'] == ntok[pid], 'repeat not fully recomputed'
            rep[model] = r['content'] == o['text'] and r.get('tokens') == o['tokens']
            state['repeat_identical'] = rep; save('progress.json', state); A.stop(p); p = None
        state['fingerprint_after'] = L1.fingerprint()
        for k, (pth, h) in MODELS.items(): assert L1.sha(pth) == h, f'{k} model changed'
        assert {n: L1.sha(A.SERVER.parent / n) for n in A.LIBS} == libs, 'server libs changed'
        gates = {'repeat_identical_all': len(rep) == len(MODELS) and all(rep.values()), 'all_draws_present': len(rows) == len(MODELS) * n_exp}
        state['gates'] = gates; state['status'] = 'PASS' if all(gates.values()) else 'FAIL_CONTROLS: do not interpret'
    except BaseException as e:
        state['status'] = 'FAIL'; state['error'] = f'{type(e).__name__}: {e}'; raise
    finally:
        A.stop(p)
        try: state['gpu_after'] = A.gpu_apps()
        except Exception as e: state['gpu_after'] = f'unavailable: {e}'
        state['finished_utc'] = L1.now(); save('progress.json', state); print('STATUS', state['status'], flush=True)

if __name__ == '__main__': main()
