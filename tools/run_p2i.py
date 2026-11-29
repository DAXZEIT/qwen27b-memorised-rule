#!/usr/bin/env python3
"""P2i: XL, Concept (CC) and B1n on agent first / second turns and on ARC with thinking. llama-server, same build, arguments and sampling
chain as A1c, B-2, P2g and P2h; no prompt cache (a draw depends on (model, prompt, seed) only). One model on the GPU at a time.
Inference only: no weight is written. No retry, no resume."""
import hashlib, json, math, os, signal, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_l1 as L1
import run_a1c as A
ROOT = L1.ROOT; OUT = ROOT / 'receipts/p2i'; MAN = ROOT / 'corpus/p2i/manifest.json'
P2E = json.loads((ROOT / 'receipts/p2e/progress.json').read_text())
MODELS = {'XL': (L1.MODEL, L1.EXPECTED),
          'CC': (Path('/home/dax/AI/qwen-concept-27b/qwen-concept-27b-UD-Q4_K_XL.gguf'), 'dd833f4e414f66f61831630247a29fe54ea19c1ba4867eaec602fcb81758d132'),
          'B1n': (ROOT / 'weights-p2e/B1n.gguf', P2E['B1n_sha256'])}
INPUTS = ['PROTOCOL-P2I-CONCEPT.md', 'tools/prepare_p2i.py', 'tools/run_p2i.py', 'tools/analyze_p2i.py', 'tools/run_a1c.py', 'tools/run_a1.py', 'tools/run_l1.py',
          'capture-prototype/fingerprint.py', 'corpus/p2i', 'corpus/p2i-src', 'corpus/p2g-src', 'corpus/p2g/manifest.json', 'corpus/p2g/chat-template-narrative.jinja',
          'corpus/technical-chat-template.jinja', 'corpus/a1c/capture/request-stock.json', 'corpus/p2b/manifest.json', 'receipts/p2e/progress.json', 'receipts/a1c/progress.json']
A.OUT = OUT; A.MODELS = MODELS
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
    man = json.loads(MAN.read_text()); P = {}; assert list(MODELS) == man['arms']
    for k, v in man['prompts'].items():
        assert L1.sha(ROOT / v['file']) == v['sha256'], f'prompt drift {k}'; P[k] = (ROOT / v['file']).read_text()
    for k, (pth, h) in MODELS.items(): assert L1.sha(pth) == h, f'{k} model drift'
    libs = {n: L1.sha(A.SERVER.parent / n) for n in A.LIBS}; fp = L1.fingerprint()
    assert libs == json.loads((ROOT / 'receipts/a1c/progress.json').read_text())['server_libs_sha256'], 'server build differs from A1c'
    OUT.mkdir(parents=True); (OUT / 'logs').mkdir()
    head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    state = {'started_utc': L1.now(), 'status': 'running', 'execution_commit': head, 'gpu_before': gpu, 'fingerprint_before': fp, 'server_libs_sha256': libs,
             'server_args': A.SERVER_ARGS, 'sampling': SAMPLING, 'models': {k: [str(p), h] for k, (p, h) in MODELS.items()}, 'repeat': {}}
    save('progress.json', state); rows = []; arc = []; rep = state['repeat']; p = None; ntok0 = None; special0 = None
    tok = lambda t: A.post('/tokenize', {'content': t, 'add_special': False, 'parse_special': True})['tokens']
    def draw(model, c, s, ntok):
        pid = c['pid']; r = A.post('/completion', {'prompt': P[pid], 'n_predict': c['n_predict'], 'seed': s, **SAMPLING})
        assert r['timings']['predicted_n'] >= 1; A.check(r, ntok[pid], state, model)
        assert r['timings']['prompt_n'] == ntok[pid], 'prompt not fully recomputed'; return r
    same = lambda r, g: r['content'] == g['text'] and list(r.get('tokens', [])) == g['tokens']
    try:
        for model in MODELS:
            p = A.start(model); state[f'props_{model}'] = {k: v for k, v in A.post_get('/props').items() if k in ('model_path', 'build_info')}
            assert state[f'props_{model}'].get('model_path') == str(MODELS[model][0]), 'server loaded another model'
            ids = {k: tok(t) for k, t in P.items()}; ntok = {k: len(v) for k, v in ids.items()}
            special = {t: tok(t) for t in ('</think>', '<tool_call>', '<|im_end|>', 'A', 'B', 'C', 'D')}
            special['prompt_ids_sha256'] = hashlib.sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest()
            if ntok0 is None:   # the three models must share the tokenizer: same prompt lengths, same special ids
                ntok0, special0 = ntok, special; state['prompt_tokens'] = ntok; state['special_ids'] = special
                assert all(len(v) == 1 for k, v in special.items() if k != 'prompt_ids_sha256'), 'a marker is not a single token'
                assert {L: special[L][0] for L in 'ABCD'} == man['letter_ids'], 'letter ids differ from the manifest'
                for c in man['cells']: assert ntok[c['pid']] + c['n_predict'] <= man['ctx'], f"{c['pid']}: prompt + cap exceed the context"
            assert ntok == ntok0 and special == special0, f'{model}: tokenizer differs from the first arm'
            save('progress.json', state)
            for a in man['arc0']:   # thinking off, one token, read the distribution (never the sampled token): a failure here costs minutes
                r = A.post('/completion', {'prompt': P[a['pid']], 'n_predict': 1, 'seed': 1, 'n_probs': 40, **SAMPLING})
                assert r['tokens_evaluated'] == ntok[a['pid']] and r['timings']['prompt_n'] == ntok[a['pid']]
                cp = r.get('completion_probabilities') or [{}]
                top = {t['id']: math.exp(t['logprob']) for t in cp[0].get('top_logprobs', [])}
                m = {L: top.get(i, 0.0) for L, i in man['letter_ids'].items()}
                arc.append({'model': model, 'pid': a['pid'], 'id': a['id'], 'answer': a['answer'], 'pred': max(m, key=m.get) if max(m.values()) > 0 else None,
                            'letter_mass': sum(m.values())})
            save('arc0.json', arc); print(L1.now(), model, 'ARC0', sum(x['pred'] == x['answer'] for x in arc if x['model'] == model), flush=True)
            first = True
            for c in man['cells']:
                if c['arm'] != model: continue
                for k, s in enumerate(c['seeds']):
                    r = draw(model, c, s, ntok)
                    rows.append({'model': model, 'cell': c['cell'], 'kind': c['kind'], 'variant': c['variant'], 'prompt_id': c['pid'], 'seed': s, 'stop_type': r.get('stop_type'),
                                 'stop_reason': 'eog' if r.get('stop_type') == 'eos' else 'cap', 'tokens': list(r.get('tokens', [])), 'sampled': r['timings']['predicted_n'],
                                 'prompt_tokens': ntok[c['pid']], 'prompt_n_evaluated': r['timings']['prompt_n'], 'text': r['content']})
                    save('generations.json', rows); print(L1.now(), model, c['variant'], c['cell'], s, rows[-1]['stop_type'], rows[-1]['sampled'], flush=True)
                    if first and k == 1:   # control: the same request again must give the same draw; a mismatch stops the run at once
                        r2 = draw(model, c, s, ntok); first = False; rep[model] = same(r2, rows[-1]); save('progress.json', state)
                        assert rep[model], 'repeat draw differs: the run stops (no interpretation)'
            A.stop(p); p = None
        state['fingerprint_after'] = L1.fingerprint()
        for k, (pth, h) in MODELS.items(): assert L1.sha(pth) == h, f'{k} model changed'
        assert {n: L1.sha(A.SERVER.parent / n) for n in A.LIBS} == libs, 'server libs changed'
        gates = {'repeat_identical_all': len(rep) == len(MODELS) and all(rep.values()),
                 'all_draws_present': len(rows) == sum(len(c['seeds']) for c in man['cells']), 'arc0_complete': len(arc) == len(man['arc0']) * len(man['arc0_arms'])}
        state['gates'] = gates; state['status'] = 'PASS' if all(gates.values()) else 'FAIL_CONTROLS: do not interpret'
    except BaseException as e:
        state['status'] = 'FAIL'; state['error'] = f'{type(e).__name__}: {e}'; raise
    finally:
        A.stop(p)
        try: state['gpu_after'] = A.gpu_apps()
        except Exception as e: state['gpu_after'] = f'unavailable: {e}'
        state['finished_utc'] = L1.now(); save('progress.json', state); print('STATUS', state['status'], flush=True)

if __name__ == '__main__': main()
