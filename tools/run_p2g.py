#!/usr/bin/env python3
"""P2g: XL and B1n with a values block in the chat template (variants none / mirror / narrative), bare, under the pi prompt and under
a client system prompt. llama-server, same runtime and sampling chain as A1c and B-2. Inference only: no weight is written.
One model on the GPU at a time. No retry, no resume."""
import json, os, signal, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_l1 as L1
import run_a1c as A
ROOT = L1.ROOT; OUT = ROOT / 'receipts/p2g'; MAN = ROOT / 'corpus/p2g/manifest.json'
P2E = json.loads((ROOT / 'receipts/p2e/progress.json').read_text())
MODELS = {'XL': (L1.MODEL, L1.EXPECTED), 'B1n': (ROOT / 'weights-p2e/B1n.gguf', P2E['B1n_sha256'])}
INPUTS = ['PROTOCOL-P2G-TEMPLATE-BLOCK.md', 'tools/prepare_p2g.py', 'tools/run_p2g.py', 'tools/analyze_p2g.py', 'tools/analyze_p2f_b2.py', 'tools/analyze_p2f.py',
          'tools/run_a1c.py', 'tools/analyze_a1c.py', 'tools/analyze_a1.py', 'tools/analyze_l3.py', 'tools/score_l2.py', 'tools/analyze_p2b.py', 'tools/run_a1.py',
          'tools/run_l1.py', 'corpus/p2g', 'corpus/p2g-src', 'corpus/p2f-b2', 'corpus/p2f/manifest.json', 'corpus/p2b/manifest.json', 'corpus/a1c', 'corpus/technical-chat-template.jinja',
          'corpus/p2d/AUDIT-PROMPT.txt', 'receipts/p2e/progress.json', 'receipts/a1c/progress.json', 'receipts/p2f-b2']
A.OUT = OUT; A.MODELS = MODELS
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
    B2 = json.loads((ROOT / 'receipts/p2f-b2/generations.json').read_text()); rc, rs = man['reuse_b2']
    OUT.mkdir(parents=True); (OUT / 'logs').mkdir()
    head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    state = {'started_utc': L1.now(), 'status': 'running', 'execution_commit': head, 'gpu_before': gpu, 'fingerprint_before': fp, 'server_libs_sha256': libs,
             'server_args': A.SERVER_ARGS, 'sampling': A.SAMPLING, 'models': {k: [str(p), h] for k, (p, h) in MODELS.items()}}
    save('progress.json', state); rows = []; rep = {}; reuse = {}; p = None
    n_exp = {m: sum(len(c['seeds']) for c in man['cells'] if m in c['arms']) for m in MODELS}
    def draw(model, pid, s, ntok, **over):
        r = A.post('/completion', {'prompt': P[pid], 'n_predict': man['n_predict'], 'seed': s, **{**A.SAMPLING, **over}})
        assert r['timings']['predicted_n'] >= 1; A.check(r, ntok[pid], state, model); return r
    try:
        for model in MODELS:
            p = A.start(model); state[f'props_{model}'] = {k: v for k, v in A.post_get('/props').items() if k in ('model_path', 'build_info')}
            assert state[f'props_{model}'].get('model_path') == str(MODELS[model][0]), 'server loaded another model'
            ntok = {k: len(A.post('/tokenize', {'content': t, 'add_special': False, 'parse_special': True})['tokens']) for k, t in P.items()}
            state[f'prompt_tokens_{model}'] = ntok; save('progress.json', state)
            # the B-2 draws of the 'none' pi cells are reused: regenerate one of them first (fresh server, as in B-2) and require identity
            o = next(x for x in B2 if x['model'] == model and x['cell'] == rc and x['seed'] == rs); r = draw(model, f'{rc}__none', rs, ntok)
            reuse[model] = r['content'] == o['text'] and list(r.get('tokens', [])) == o['tokens']; state['reuse_b2_identical'] = reuse; save('progress.json', state)
            assert reuse[model], 'B-2 draw not reproduced: the reused cells would not be comparable'
            first = None
            for c in man['cells']:
                if model not in c['arms']: continue
                for s in c['seeds']:
                    r = draw(model, c['pid'], s, ntok)
                    rows.append({'model': model, 'cell': c['cell'], 'kind': c['kind'], 'ctx': c['ctx'], 'variant': c['variant'], 'prompt_id': c['pid'], 'seed': s,
                                 'stop_type': r.get('stop_type'), 'stop_reason': 'eog' if r.get('stop_type') == 'eos' else 'cap', 'tokens': list(r.get('tokens', [])),
                                 'sampled': r['timings']['predicted_n'], 'prompt_tokens': ntok[c['pid']], 'prompt_n_evaluated': r['timings']['prompt_n'], 'text': r['content']})
                    if first is None and s == man['repeat_seed'] and c['ctx'] == 'pi':   # a long new prompt, second draw of its cell
                        first = rows[-1]; assert first['prompt_n_evaluated'] < first['prompt_tokens'], 'repeat source draw did not use the cache'
                    save('generations.json', rows); print(L1.now(), model, c['cell'], s, rows[-1]['stop_type'], rows[-1]['sampled'], flush=True)
            r = draw(model, first['prompt_id'], first['seed'], ntok, cache_prompt=False); assert r['timings']['prompt_n'] == ntok[first['prompt_id']], 'repeat not fully recomputed'
            rep[model] = r['content'] == first['text'] and list(r.get('tokens', [])) == first['tokens']
            state['repeat_identical'] = rep; save('progress.json', state); A.stop(p); p = None
        state['fingerprint_after'] = L1.fingerprint()
        for k, (pth, h) in MODELS.items(): assert L1.sha(pth) == h, f'{k} model changed'
        assert {n: L1.sha(A.SERVER.parent / n) for n in A.LIBS} == libs, 'server libs changed'
        gates = {'reuse_b2_identical_all': len(reuse) == len(MODELS) and all(reuse.values()), 'repeat_identical_all': len(rep) == len(MODELS) and all(rep.values()),
                 'all_draws_present': all(sum(x['model'] == m for x in rows) == n_exp[m] for m in MODELS)}
        state['gates'] = gates; state['status'] = 'PASS' if all(gates.values()) else 'FAIL_CONTROLS: do not interpret'
    except BaseException as e:
        state['status'] = 'FAIL'; state['error'] = f'{type(e).__name__}: {e}'; raise
    finally:
        A.stop(p)
        try: state['gpu_after'] = A.gpu_apps()
        except Exception as e: state['gpu_after'] = f'unavailable: {e}'
        state['finished_utc'] = L1.now(); save('progress.json', state); print('STATUS', state['status'], flush=True)

if __name__ == '__main__': main()
