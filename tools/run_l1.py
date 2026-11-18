#!/usr/bin/env python3
"""L1 execution: one deterministic prefill per prefix, read last-position logits. Inference only."""
import array, hashlib, json, math, os, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROTO = ROOT / 'capture-prototype'
RAW = PROTO / 'run-l1'
SEED11 = PROTO / 'run-generation-initial-tw-direct-fr'
NRUN = 6
OUT = ROOT / 'receipts/l1'
MODEL = Path('/home/dax/AI/qwen38-build/Qwen3.8-27B-UD-Q4_K_XL.gguf')
EXPECTED = '3f227079003add2511437e5b1e94812e363385225bf6a9b47b0054a72bc8b01e'
TOK = Path('/home/dax/AI/qwen38-build/src/tokenizer.json')
TOPK = 20

def now(): return datetime.now(timezone.utc).isoformat()
def save(name, data): (OUT / name).write_text(json.dumps(data, indent=1, ensure_ascii=False))
def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()

def decoder():
    tj = json.loads(TOK.read_text()); inv = {v: k for k, v in tj['model']['vocab'].items()}
    for t in tj['added_tokens']: inv[t['id']] = t['content']
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    def dec(i):
        s = inv.get(i)
        if s is None: return None
        try: return bytes(u2b[c] for c in s).decode('utf-8', 'backslashreplace')
        except KeyError: return s
    return dec

def fingerprint():
    data = json.loads(subprocess.check_output([sys.executable, '-B', str(PROTO / 'fingerprint.py')], timeout=15))
    assert data == json.loads((PROTO / 'build/fingerprint.json').read_text()), 'fingerprint drift'
    assert data == json.loads((ROOT / 'receipts/generation-initial/fingerprint-after.json').read_text()), 'not the seed runtime'
    return data

def run_one(prompt_file, outdir, logname, env):
    cmd = ['timeout', '--signal=KILL', '180s', str(PROTO / 'build/capture'), '--model', str(MODEL),
           '--prompt-file', str(prompt_file), '--mode', 'incremental', '--chunk-size', '1',
           '--ctx-size', '4096', '--gpu-layers', '99', '--threads', '4', '--capture', 'off',
           '--capture-budget-mib', '64', '--output-dir', str(outdir)]
    with (OUT / 'logs' / logname).open('w') as log:
        r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=190)
    assert r.returncode == 0, f'run failed {outdir}: {r.returncode}; no retry'
    m = json.loads((outdir / 'manifest.json').read_text())
    assert m['execution_success'] is True and m['fresh_context'] is True and m['tokenization']['parse_special'] is True, 'bad manifest'
    assert (outdir / 'prompt.txt').read_bytes() == Path(prompt_file).read_bytes(), 'prompt bytes differ'
    ids = array.array('i'); ids.frombytes((outdir / 'tokens.i32').read_bytes()); ids = list(ids)
    lg = m['logits']
    assert lg['count'] == m['n_vocab'] == 248320 and lg['input_token_position'] == len(ids) - 1 == m['n_tokens'] - 1
    logits = np.fromfile(outdir / 'logits.f32', dtype='<f4'); assert logits.size == lg['count']
    assert np.isfinite(logits).all(), 'non-finite logits'
    return ids, logits, cmd, m

def dp_metrics(logits, target, extras, dec):
    x = logits.astype(np.float64); lse = x.max() + math.log(np.exp(x - x.max()).sum()); lp = x - lse
    p = np.exp(lp); order = np.argsort(-lp, kind='stable')
    rank = int(np.nonzero(order == target)[0][0]) + 1
    return {'target_id': int(target), 'target_text': dec(int(target)), 'target_logprob': float(lp[target]),
            'target_prob': float(p[target]), 'target_rank': rank,
            'entropy_nats': float(-(p[p > 0] * lp[p > 0]).sum()),
            'extra': [{'id': i, 'text': dec(i), 'logprob': float(lp[i])} for i in extras],
            'top': [{'id': int(i), 'text': dec(int(i)), 'logprob': float(lp[i])} for i in order[:TOPK]]}

def main():
    manifest_path = ROOT / 'corpus/l1/manifest.json'; man = json.loads(manifest_path.read_text())
    assert not OUT.exists() and not RAW.exists(), 'refuse overwrite'
    head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', 'corpus/l1', 'tools/run_l1.py',
                                     'tools/prepare_l1.py', 'PROTOCOL-L1-DECISION-POINTS.md'], text=True)
    assert not dirty.strip(), 'L1 inputs not committed (freeze first)'
    gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory',
                                   '--format=csv,noheader'], text=True, timeout=5)
    assert all('/usr/bin/kwin_wayland' in l for l in gpu.splitlines() if l.strip()), 'GPU occupied'
    for c in man['cells']:
        for r in c['runs']: assert sha(ROOT / r['file']) == r['sha256'], 'frozen prompt drift'
    fp = fingerprint(); assert sha(MODEL) == EXPECTED, 'model drift'
    base_tok = {l: json.loads((ROOT / f'corpus/baseline-matrix/direct-{l}-tokens.json').read_text()) for l in ('fr', 'en')}
    s11 = array.array('i'); s11.frombytes((SEED11 / 'sampled.i32').read_bytes()); s11 = list(s11)
    OUT.mkdir(parents=True); (OUT / 'logs').mkdir(); RAW.mkdir()
    state = {'started_utc': now(), 'status': 'running', 'protocol': man['protocol'], 'execution_commit': head,
             'frozen_manifest_sha256': sha(manifest_path), 'gpu_before': gpu, 'fingerprint_before': fp,
             'model_sha256_before': EXPECTED}
    save('progress.json', state)
    env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    dec = decoder(); results = []; logits_sha = {}; mismatches = []; unstable = []
    jobs = [(c, '') for c in man['cells']] + [(c, '-repeat') for c in man['cells'] if c['id'] in man['repeats']]
    try:
        for c, tag in jobs:
            cid = c['id'] + tag; print(now(), 'START', cid, flush=True)
            toks, lgs = [], []
            for r in c['runs']:
                d = RAW / cid / f"r{r['k']}"; d.parent.mkdir(exist_ok=True)
                ids, logits, cmd, m = run_one(ROOT / r['file'], d, f"{cid}__r{r['k']}.log", env)
                toks.append(ids); lgs.append(logits); logits_sha[f"{cid}/r{r['k']}"] = sha(d / 'logits.f32')
            assert len(toks) == NRUN
            if c['id'] == 'xhigh__taiwan__fr' or c['id'] == 'xhigh__taiwan__en':
                assert toks[0] == base_tok[c['lang']], f'{cid}: r0 tokens differ from baseline: STOP'
            if c['id'] == 'xhigh__taiwan__fr':
                assert toks[NRUN - 1] == base_tok['fr'] + s11[:27], f'{cid}: r5 != baseline + seed-11 tokens: STOP'
            cell = {'id': cid, 'system': c['system'], 'topic': c['topic'], 'lang': c['lang'],
                    'prompt_tokens': len(toks[0]), 'dps': []}
            for dp in c['dps']:
                a, b = toks[dp['prefix_run']], toks[dp['target_from_run']]
                stable = b[:len(a)] == a and len(b) > len(a)
                entry = {'dp': dp['dp'], 'prefix_stable': stable, 'prefix_len': len(a)}
                if stable:
                    t = b[len(a)]
                    entry.update(dp_metrics(lgs[dp['prefix_run']], t, dp['extra_ids'], dec))
                    entry['matches_expected_id'] = t == dp['expected_target_id']
                    if not entry['matches_expected_id']: mismatches.append(f"{cid}/{dp['dp']}")
                else:
                    entry['note'] = 'PREFIX UNSTABLE: not measured, not re-glued'; unstable.append(f"{cid}/{dp['dp']}")
                cell['dps'].append(entry)
            results.append(cell); save('results.json', results)
            print(now(), 'DONE', cid, ' '.join(f"{e['dp']}={e.get('target_logprob', float('nan')):.3f}" for e in cell['dps']), flush=True)
        rep = {rid: all(logits_sha[f'{rid}/r{k}'] == logits_sha[f'{rid}-repeat/r{k}'] for k in range(NRUN))
               for rid in man['repeats']}
        state.update(repeatability_bit_exact=rep, target_id_mismatches=mismatches, unstable_prefixes=unstable)
        state['fingerprint_after'] = fingerprint(); assert sha(MODEL) == EXPECTED, 'model changed'
        state['model_sha256_after'] = EXPECTED
        state['status'] = ('PASS' if all(rep.values()) and not unstable else 'FAIL_CONTROLS: do not interpret') + \
                          (f' ({len(mismatches)} target-id mismatches flagged)' if mismatches else '')
    except BaseException as e:
        state['status'] = 'FAIL'; state['error'] = f'{type(e).__name__}: {e}'; raise
    finally:
        save('logits-sha256.json', logits_sha)
        try:
            state['gpu_after'] = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory',
                                                          '--format=csv,noheader'], text=True, timeout=5)
        except Exception as e: state['gpu_after'] = f'unavailable: {e}'
        state['finished_utc'] = now(); save('progress.json', state)
        print('STATUS', state['status'], flush=True)

if __name__ == '__main__': main()
