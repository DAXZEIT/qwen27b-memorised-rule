#!/usr/bin/env python3
"""A1c: pi system prompt (captured) vs no system, stock vs Arete (Q6_K, same type map), via llama-server (same llama.cpp libs).
Inference only. One server (one model) on the GPU at a time. No retry."""
import json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_l1 as L1
from run_a1 import MODELS
ROOT = L1.ROOT; OUT = ROOT / 'receipts/a1c'; MAN = ROOT / 'corpus/a1c/manifest.json'
SERVER = Path('/home/dax/llama.cpp/build/bin/llama-server'); PORT = 18199; URL = f'http://127.0.0.1:{PORT}'
SERVER_ARGS = ['-ngl', '99', '-c', '16384', '-np', '1', '-fa', 'on', '-b', '512', '-ub', '256', '--host', '127.0.0.1',
               '--port', str(PORT), '--no-webui', '-t', '4', '--cache-ram', '0']
SAMPLING = {'temperature': 1, 'top_k': 20, 'top_p': 0.95, 'min_p': 0, 'samplers': ['top_k', 'top_p', 'min_p', 'temperature'],
            'cache_prompt': True, 'return_tokens': True}
EXPECTED_CHAIN = ['top_k', 'top_p', 'min_p', 'temperature']
LIBS = ['llama-server', 'libllama-server-impl.so', 'libllama-common.so.0', 'libllama.so.0', 'libggml.so.0', 'libggml-base.so.0',
        'libggml-cuda.so.0', 'libggml-cpu.so.0', 'libmtmd.so.0']
INPUTS = ['PROTOCOL-A1C-PI.md', 'tools/prepare_a1c.py', 'tools/run_a1c.py', 'tools/analyze_a1c.py', 'tools/analyze_a1.py',
          'tools/run_a1.py', 'tools/run_l1.py', 'tools/score_l2.py', 'tools/analyze_l3.py', 'corpus/a1c', 'corpus/l1',
          'corpus/technical-chat-template.jinja', 'receipts/a1/nat_generations.json']

def save(n, d): (OUT / n).write_text(json.dumps(d, indent=1, ensure_ascii=False))
def post(path, body, timeout=900):
    r = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=timeout))
def gpu_apps():
    return subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'], text=True, timeout=5)

def start(model):
    log = (OUT / 'logs' / f'server-{model}.log').open('w')
    p = subprocess.Popen([str(SERVER), '-m', str(MODELS[model][0]), *SERVER_ARGS], stdout=log, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True,
                         env=dict(os.environ, OMP_NUM_THREADS='4'))
    try:
        for _ in range(240):
            assert p.poll() is None, f'server {model} exited {p.returncode}'
            try:
                if urllib.request.urlopen(URL + '/health', timeout=2).status == 200: return p
            except Exception: pass
            time.sleep(1)
        raise RuntimeError('server did not come up')
    except BaseException:
        stop(p); raise

def check(r, ntok_pid, state, model):
    gs = r.get('generation_settings', {})
    assert gs.get('samplers') == EXPECTED_CHAIN, f"sampler chain {gs.get('samplers')}"
    assert r['tokens_evaluated'] == ntok_pid, f"tokens_evaluated {r['tokens_evaluated']} != {ntok_pid}"
    assert r.get('stop_type') in ('eos', 'limit'), f"stop_type {r.get('stop_type')}"
    state.setdefault(f'generation_settings_{model}', gs)

def stop(p):
    if p and p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try: p.wait(30)
        except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); p.wait(10)

def main():
    assert not OUT.exists(), 'refuse overwrite'
    assert all((ROOT / p).exists() for p in INPUTS), 'missing input'
    dirty = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', *INPUTS], text=True)
    assert not dirty.strip(), 'A1c inputs not committed (freeze first)'
    gpu = gpu_apps(); assert all('/usr/bin/kwin_wayland' in l for l in gpu.splitlines() if l.strip()), 'GPU occupied'
    man = json.loads(MAN.read_text()); P = {}
    for k, v in man['prompts'].items():
        assert L1.sha(ROOT / v['file']) == v['sha256'], f'prompt drift {k}'; P[k] = (ROOT / v['file']).read_text()
    for k, (p, h) in MODELS.items(): assert L1.sha(p) == h, f'{k} model drift'
    libs = {n: L1.sha(SERVER.parent / n) for n in LIBS}; fp = L1.fingerprint()
    OUT.mkdir(parents=True); (OUT / 'logs').mkdir()
    head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    state = {'started_utc': L1.now(), 'status': 'running', 'execution_commit': head, 'gpu_before': gpu, 'fingerprint_before': fp,
             'server_libs_sha256': libs, 'server_args': SERVER_ARGS, 'sampling': SAMPLING, 'models': {k: [str(p), h] for k, (p, h) in MODELS.items()}}
    save('progress.json', state); rows = []; rep = {}; p = None
    try:
        for model in MODELS:
            p = start(model); state[f'props_{model}'] = {k: v for k, v in post_get('/props').items() if k in ('model_path', 'build_info')}
            assert state[f'props_{model}'].get('model_path') == str(MODELS[model][0]), 'server loaded another model'
            ntok = {k: len(post('/tokenize', {'content': t, 'add_special': False, 'parse_special': True})['tokens']) for k, t in P.items()}
            state[f'prompt_tokens_{model}'] = ntok; save('progress.json', state)
            for cell, pm in man['cells'].items():
                pid = pm[model]
                for s in man['seeds']:
                    r = post('/completion', {'prompt': P[pid], 'n_predict': man['n_predict'], 'seed': s, **SAMPLING})
                    assert r['timings']['predicted_n'] >= 1; check(r, ntok[pid], state, model)
                    rows.append({'model': model, 'cell': cell, 'prompt_id': pid, 'seed': s, 'stop_type': r.get('stop_type'),
                                 'stop_reason': 'eog' if r.get('stop_type') == 'eos' else 'cap', 'tokens': [t for t in r.get('tokens', [])],
                                 'sampled': r['timings']['predicted_n'], 'prompt_tokens': ntok[pid],
                                 'prompt_n_evaluated': r['timings']['prompt_n'], 'text': r['content']})
                    save('generations.json', rows)
                    print(L1.now(), model, cell, s, rows[-1]['stop_type'], rows[-1]['sampled'], flush=True)
            cell, s = man['repeat']; pid = man['cells'][cell][model]
            # repeat a draw that originally reused the cached prefix, now with a full recompute (cache_prompt False)
            o = next(x for x in rows if x['model'] == model and x['cell'] == cell and x['seed'] == s)
            assert o['prompt_n_evaluated'] < o['prompt_tokens'], 'repeat source draw did not use the cache'
            r = post('/completion', {'prompt': P[pid], 'n_predict': man['n_predict'], 'seed': s, **{**SAMPLING, 'cache_prompt': False}})
            check(r, ntok[pid], state, model); assert r['timings']['prompt_n'] == ntok[pid], 'repeat not fully recomputed'
            rep[model] = r['content'] == o['text'] and r.get('tokens') == o['tokens']
            state.setdefault('repeat_detail', {})[model] = {'cell': cell, 'seed': s, 'orig_prompt_n': o['prompt_n_evaluated'],
                                                            'repeat_prompt_n': r['timings']['prompt_n'], 'stop_type': r.get('stop_type'),
                                                            'identical': rep[model]}
            state['repeat_identical'] = rep; save('progress.json', state)
            stop(p); p = None
        state['fingerprint_after'] = L1.fingerprint()
        for k, (pth, h) in MODELS.items(): assert L1.sha(pth) == h, f'{k} model changed'
        assert {n: L1.sha(SERVER.parent / n) for n in LIBS} == libs, 'server libs changed'
        state['status'] = 'PASS' if all(rep.values()) else 'FAIL_CONTROLS: do not interpret'
    except BaseException as e:
        state['status'] = 'FAIL'; state['error'] = f'{type(e).__name__}: {e}'; raise
    finally:
        stop(p)
        try: state['gpu_after'] = gpu_apps()
        except Exception as e: state['gpu_after'] = f'unavailable: {e}'
        state['finished_utc'] = L1.now(); save('progress.json', state); print('STATUS', state['status'], flush=True)

def post_get(path):
    return json.load(urllib.request.urlopen(URL + path, timeout=30))

if __name__ == '__main__': main()
