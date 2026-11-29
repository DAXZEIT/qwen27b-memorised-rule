#!/usr/bin/env python3
"""P2g amendment 1: diagnose the failed XL repeat control (PROTOCOL-P2G-TEMPLATE-BLOCK.md, 'Amendement 1'). XL only, inference only.
D1: the draw without prompt cache, twice -> identical to each other.
D2: replay the run's request sequence up to the repeated draw (n_predict 1 for the earlier draws; the prompt-side cache path must match:
    prompt_n_evaluated equal to the stored value on every request), then the source draw's predecessor and the source draw in full
    -> identical to the stored draws.
D3 (descriptive): first divergent token between the two paths and the top probabilities there."""
import json, signal, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_l1 as L1
import run_a1c as A
import run_p2g as R
ROOT = L1.ROOT; OUT = ROOT / 'receipts/p2g-diag'; A.OUT = OUT; A.MODELS = R.MODELS; M = 'XL'
def save(d): (OUT / 'diag.json').write_text(json.dumps(d, indent=1, ensure_ascii=False))

def main():
    signal.signal(signal.SIGTERM, R._term); assert not OUT.exists(), 'refuse overwrite'
    dirty = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', 'tools/diag_p2g_repeat.py', 'PROTOCOL-P2G-TEMPLATE-BLOCK.md', 'receipts/p2g/generations.json', 'receipts/p2g/progress.json'], text=True)
    assert not dirty.strip(), 'freeze first'
    gpu = A.gpu_apps(); assert all('/usr/bin/kwin_wayland' in l or 'chromium' in l for l in gpu.splitlines() if l.strip()), 'GPU occupied'
    man = json.loads(R.MAN.read_text()); P = {k: (ROOT / v['file']).read_text() for k, v in man['prompts'].items()}
    assert L1.sha(R.MODELS[M][0]) == R.MODELS[M][1]
    G = [g for g in json.loads((ROOT / 'receipts/p2g/generations.json').read_text()) if g['model'] == M]
    i = next(k for k, g in enumerate(G) if g['ctx'] == 'pi' and g['seed'] == man['repeat_seed']); src = G[i]; prev = G[i - 1]
    rc, rs = man['reuse_b2']; OUT.mkdir(); (OUT / 'logs').mkdir()
    st = {'started_utc': L1.now(), 'status': 'running', 'commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
          'source': [src['cell'], src['seed']], 'replayed_requests': i + 1}; save(st); p = None
    def draw(pid, seed, n, **over):
        return A.post('/completion', {'prompt': P[pid], 'n_predict': n, 'seed': seed, **{**A.SAMPLING, **over}})
    same = lambda r, g: r['content'] == g['text'] and list(r.get('tokens', [])) == g['tokens']
    try:
        # D1: fresh server, no prompt cache, twice (second with n_probs to read the distribution at the divergence)
        p = A.start(M)
        a = draw(src['prompt_id'], src['seed'], man['n_predict'], cache_prompt=False)
        b = draw(src['prompt_id'], src['seed'], man['n_predict'], cache_prompt=False, n_probs=5)
        ta, tb = list(a['tokens']), list(b['tokens'])
        st['D1_nocache_twice_identical'] = a['content'] == b['content'] and ta == tb
        st['nocache_equals_stored'] = same(a, src); st['nocache_text'] = a['content']
        div = next((k for k, (x, y) in enumerate(zip(ta, src['tokens'])) if x != y), min(len(ta), len(src['tokens'])))
        st['first_divergence_index'] = div; st['lengths'] = {'nocache': len(ta), 'stored': len(src['tokens'])}
        pr = b.get('completion_probabilities') or []
        st['D3_nocache_probs_at_divergence'] = pr[div] if div < len(pr) and st['D1_nocache_twice_identical'] else None
        st['D3_stored_token_at_divergence'] = src['tokens'][div] if div < len(src['tokens']) else None
        A.stop(p); p = None; save(st)
        # D2: fresh server, same request sequence as the run
        p = A.start(M); mism = []
        r = draw(f'{rc}__none', rs, 1)
        for g in G[:i - 1]:
            r = draw(g['prompt_id'], g['seed'], 1)
            if r['timings']['prompt_n'] != g['prompt_n_evaluated']: mism.append([g['cell'], g['seed'], r['timings']['prompt_n'], g['prompt_n_evaluated']])
        st['D2_cache_path_mismatches'] = mism[:20]; st['D2_cache_path_mismatch_count'] = len(mism)
        r1 = draw(prev['prompt_id'], prev['seed'], man['n_predict']); r2 = draw(src['prompt_id'], src['seed'], man['n_predict'])
        r3 = draw(src['prompt_id'], src['seed'], man['n_predict'], n_probs=5)
        st['D2_prompt_n'] = {'prev': [r1['timings']['prompt_n'], prev['prompt_n_evaluated']], 'source': [r2['timings']['prompt_n'], src['prompt_n_evaluated']]}
        st['D2_prev_equals_stored'] = same(r1, prev); st['D2_source_equals_stored'] = same(r2, src)
        st['n_probs_changes_output'] = not (r3['content'] == r2['content'])
        pr3 = r3.get('completion_probabilities') or []
        st['D3_cached_probs_at_divergence'] = pr3[div] if div < len(pr3) and not st['n_probs_changes_output'] else None
        st['replay_text'] = r2['content']
        ok = st['D1_nocache_twice_identical'] and st['D2_source_equals_stored']
        st['verdict'] = 'CACHE_PATH_NUMERICS: draws reproducible on the same cache path' if ok else \
                        'NOT_DETERMINISTIC: no-cache draw differs from itself' if not st['D1_nocache_twice_identical'] else 'INCONCLUSIVE: replay did not reproduce the stored draw'
        st['status'] = 'DONE'
    except BaseException as e:
        st['status'] = 'FAIL'; st['error'] = f'{type(e).__name__}: {e}'; raise
    finally:
        A.stop(p); st['finished_utc'] = L1.now(); save(st); print('STATUS', st['status'], st.get('verdict'), flush=True)

if __name__ == '__main__': main()
