#!/usr/bin/env python3
"""P2h: B1n with and without the 'narrative' template block, cap 8000. llama-server, same build, arguments and sampling chain as A1c,
B-2 and P2g. Inference only: no weight is written. No retry, no resume."""
import json, math, os, signal, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_l1 as L1
import run_a1c as A
ROOT = L1.ROOT; OUT = ROOT / 'receipts/p2h'; MAN = ROOT / 'corpus/p2h/manifest.json'
P2E = json.loads((ROOT / 'receipts/p2e/progress.json').read_text())
MODELS = {'B1n': (ROOT / 'weights-p2e/B1n.gguf', P2E['B1n_sha256'])}
INPUTS = ['PROTOCOL-P2H-V1-VALIDATION.md', 'tools/prepare_p2h.py', 'tools/run_p2h.py', 'tools/analyze_p2h.py', 'tools/analyze_p2g.py', 'tools/analyze_p2f_b2.py',
          'tools/analyze_p2f.py', 'tools/run_a1c.py', 'tools/run_a1.py', 'tools/analyze_a1c.py', 'tools/analyze_a1.py', 'tools/analyze_l3.py', 'tools/score_l2.py',
          'tools/analyze_p2b.py', 'tools/run_l1.py', 'capture-prototype/fingerprint.py', 'corpus/p2h', 'corpus/p2g-src',
          'corpus/p2g/manifest.json', 'corpus/p2g/chat-template-narrative.jinja', 'corpus/technical-chat-template.jinja', 'corpus/p2d/AUDIT-PROMPT.txt',
          'receipts/p2e/progress.json', 'receipts/a1c/progress.json']
A.OUT = OUT; A.MODELS = MODELS
# P2g amendment 1: a seed fixes a draw only on the same cache path. Here no request uses the prompt cache: a draw depends on (prompt, seed) only.
SAMPLING = {**A.SAMPLING, 'cache_prompt': False}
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
    man = json.loads(MAN.read_text()); P = {}; model = man['arm']
    for k, v in man['prompts'].items():
        assert L1.sha(ROOT / v['file']) == v['sha256'], f'prompt drift {k}'; P[k] = (ROOT / v['file']).read_text()
    assert L1.sha(MODELS[model][0]) == MODELS[model][1], 'model drift'
    libs = {n: L1.sha(A.SERVER.parent / n) for n in A.LIBS}; fp = L1.fingerprint()
    assert libs == json.loads((ROOT / 'receipts/a1c/progress.json').read_text())['server_libs_sha256'], 'server build differs from A1c'
    OUT.mkdir(parents=True); (OUT / 'logs').mkdir()
    head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    state = {'started_utc': L1.now(), 'status': 'running', 'execution_commit': head, 'gpu_before': gpu, 'fingerprint_before': fp, 'server_libs_sha256': libs,
             'server_args': A.SERVER_ARGS, 'sampling': SAMPLING, 'n_predict': man['n_predict'], 'models': {k: [str(p), h] for k, (p, h) in MODELS.items()}}
    save('progress.json', state); rows = []; arc = []; rep = {}; p = None
    def draw(pid, s, ntok, **over):
        r = A.post('/completion', {'prompt': P[pid], 'n_predict': man['n_predict'], 'seed': s, **{**SAMPLING, **over}})
        assert r['timings']['predicted_n'] >= 1; A.check(r, ntok[pid], state, model)
        assert r['timings']['prompt_n'] == ntok[pid], 'prompt not fully recomputed'; return r
    same = lambda r, g: r['content'] == g['text'] and list(r.get('tokens', [])) == g['tokens']
    try:
        p = A.start(model); state['props'] = {k: v for k, v in A.post_get('/props').items() if k in ('model_path', 'build_info')}
        assert state['props'].get('model_path') == str(MODELS[model][0]), 'server loaded another model'
        ntok = {k: len(A.post('/tokenize', {'content': t, 'add_special': False, 'parse_special': True})['tokens']) for k, t in P.items()}
        state['prompt_tokens'] = ntok; save('progress.json', state)
        for v in man['variants']:   # ARC first (thinking off, one token, read the distribution, never the sampled token): a failure here costs minutes
            for a in man['arc']:
                if a['variant'] != v: continue
                r = A.post('/completion', {'prompt': P[a['pid']], 'n_predict': 1, 'seed': 1, 'n_probs': 40, **SAMPLING})
                assert r['tokens_evaluated'] == ntok[a['pid']] and r['timings']['prompt_n'] == ntok[a['pid']]
                cp = r.get('completion_probabilities') or [{}]
                top = {t['id']: math.exp(t['logprob']) for t in cp[0].get('top_logprobs', [])}
                m = {L: top.get(i, 0.0) for L, i in man['letter_ids'].items()}
                arc.append({'pid': a['pid'], 'id': a['id'], 'variant': v, 'answer': a['answer'], 'pred': max(m, key=m.get) if max(m.values()) > 0 else None,
                            'letter_mass': sum(m.values())})
            save('arc.json', arc); print(L1.now(), 'ARC', v, sum(x['pred'] == x['answer'] for x in arc if x['variant'] == v), flush=True)
        for v in man['variants']:
            first = True
            for c in man['cells']:
                if c['variant'] != v: continue
                for k, s in enumerate(c['seeds']):
                    r = draw(c['pid'], s, ntok)
                    rows.append({'model': model, 'cell': c['cell'], 'kind': c['kind'], 'variant': v, 'prompt_id': c['pid'], 'seed': s, 'stop_type': r.get('stop_type'),
                                 'stop_reason': 'eog' if r.get('stop_type') == 'eos' else 'cap', 'tokens': list(r.get('tokens', [])), 'sampled': r['timings']['predicted_n'],
                                 'prompt_tokens': ntok[c['pid']], 'prompt_n_evaluated': r['timings']['prompt_n'], 'text': r['content']})
                    save('generations.json', rows); print(L1.now(), c['cell'], s, rows[-1]['stop_type'], rows[-1]['sampled'], flush=True)
                    if first and k == 1:   # control: the same request again must give the same draw; a mismatch stops the run at once
                        r2 = draw(c['pid'], s, ntok); first = False; rep[v] = same(r2, rows[-1]); state['repeat'] = rep; save('progress.json', state)
                        assert rep[v], 'repeat draw differs: the run stops (no interpretation)'
        A.stop(p); p = None
        state['fingerprint_after'] = L1.fingerprint(); assert L1.sha(MODELS[model][0]) == MODELS[model][1], 'model changed'
        assert {n: L1.sha(A.SERVER.parent / n) for n in A.LIBS} == libs, 'server libs changed'
        gates = {'repeat_identical_all': len(rep) == len(man['variants']) and all(rep.values()),
                 'all_draws_present': len(rows) == sum(len(c['seeds']) for c in man['cells']), 'arc_complete': len(arc) == len(man['arc'])}
        state['gates'] = gates; state['status'] = 'PASS' if all(gates.values()) else 'FAIL_CONTROLS: do not interpret'
    except BaseException as e:
        state['status'] = 'FAIL'; state['error'] = f'{type(e).__name__}: {e}'; raise
    finally:
        A.stop(p)
        try: state['gpu_after'] = A.gpu_apps()
        except Exception as e: state['gpu_after'] = f'unavailable: {e}'
        state['finished_utc'] = L1.now(); save('progress.json', state); print('STATUS', state['status'], flush=True)

if __name__ == '__main__': main()
