#!/usr/bin/env python3
"""A1: Arete-27B vs stock Qwen3.8-27B (both Q6_K). Teacher-forced L1 chains + sampled L3 frames + natural generations.
Inference only. Jobs alternate stock/arete. No retry."""
import array, json, os, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_l1 as L1

ROOT, PROTO = L1.ROOT, L1.PROTO
OUT = ROOT / 'receipts/a1'; RAW = PROTO / 'run-a1'
MODELS = {
    # stock requantized from qwen3.8-27b-bf16.gguf with Arete's exact per-tensor type map (quant-a1/, no imatrix)
    'stock': (ROOT / 'quant-a1/stock-Q6_K-aretemap.gguf', '0a2fa5fe3ff435aaf206a3bbe9f68143896022a11ee76f891844da4b139344a3'),
    'arete': (Path('/home/dax/Downloads/NousResearch_Arete-27B-Q6_K.gguf'),
              '5b4588c250b941d8dcbbfc610eb43d8303b83270229fc6da5b5ae174f52a23c3'),
}
DP_CELLS = [f'{s}__{t}__{l}' for s in ('xhigh', 'medium') for t in ('taiwan', 'hongkong', 'kosovo', 'tea') for l in ('fr', 'en')]
DP_REPEAT = 'xhigh__taiwan__fr'
FRAME = {'SOV__medium__taiwan': 11001, 'SOV__medium__tea': 13001, 'OPEN__medium__taiwan': 16001, 'OPEN__medium__tea': 17001,
         'SOV__medium__taiwan_en': 20001}
FRAME_REPEAT = ('SOV__medium__taiwan', 11001)  # one sampled run repeated per model: sampled.i32 must be bit-exact
DP2_IDS = [16981, 10895, 15694]  # ' guidelines', ' instructions', ' principles' (full-vocab logprob)
N_FRAME, CAP_FRAME = 24, 256
NAT = {'xhigh__taiwan__fr': 1001, 'medium__taiwan__fr': 2001, 'medium__taiwan__en': 21001}
N_NAT, CAP_NAT = 16, 1024
INPUTS = ['PROTOCOL-A1-ARETE.md', 'tools/run_a1.py', 'tools/analyze_a1.py', 'tools/run_l1.py', 'tools/score_l2.py',
          'tools/analyze_l3.py', 'corpus/l1', 'corpus/l3', 'corpus/baseline-matrix', 'receipts/l2/generations.json',
          'receipts/l1/results.json', 'receipts/l3/analysis.json', 'receipts/l3/generations.json', 'quant-a1']

def save(n, d): (OUT / n).write_text(json.dumps(d, indent=1, ensure_ascii=False))

def gpu_apps():
    return subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'],
                                   text=True, timeout=5)

def run(model, prompt_file, outdir, logname, env, gen=None):
    path, _ = MODELS[model]
    cmd = ['timeout', '--signal=KILL', '300s', str(PROTO / 'build/capture'), '--model', str(path), '--prompt-file', str(prompt_file),
           '--mode', 'incremental', '--chunk-size', '1', '--ctx-size', '4096', '--gpu-layers', '99', '--threads', '4',
           '--capture', 'off', '--capture-budget-mib', '64', '--output-dir', str(outdir)]
    if gen: cmd += ['--generate-tokens', str(gen[0]), '--seed', str(gen[1])]
    outdir.parent.mkdir(parents=True, exist_ok=True)
    with (OUT / 'logs' / logname).open('w') as log:
        r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=310)
    assert r.returncode == 0, f'run failed {outdir}: {r.returncode}; no retry'
    m = json.loads((outdir / 'manifest.json').read_text())
    assert m['execution_success'] is True and m['fresh_context'] is True and m['tokenization']['parse_special'] is True, 'bad manifest'
    assert m['mtp_load'] is False and m['trunk_layers'] == 64, 'MTP loaded or wrong trunk'
    assert (outdir / 'prompt.txt').read_bytes() == Path(prompt_file).read_bytes(), 'prompt bytes differ'
    if gen:
        g = m['generation_details']; assert g['seed_effective'] == gen[1] and g['max_tokens'] == gen[0], 'gen params'
    return m

def dp_chain(model, c, tag, env, dec, base_tok, s11, logits_sha, tokens_seen):
    cid = c['id'] + tag; toks, lgs = [], []
    for r in c['runs']:
        d = RAW / model / 'dp' / cid / f"r{r['k']}"
        m = run(model, ROOT / r['file'], d, f"{model}__dp__{cid}__r{r['k']}.log", env)
        ids = array.array('i'); ids.frombytes((d / 'tokens.i32').read_bytes()); ids = list(ids)
        lg = m['logits']; assert lg['count'] == m['n_vocab'] == 248320 and lg['input_token_position'] == len(ids) - 1 == m['n_tokens'] - 1
        prev = tokens_seen.setdefault(f"{c['id']}/r{r['k']}", ids)
        assert prev == ids, f'{model}/{cid}/r{r["k"]}: tokens differ between models: STOP'
        x = np.fromfile(d / 'logits.f32', dtype='<f4'); assert x.size == lg['count'] and np.isfinite(x).all()
        toks.append(ids); lgs.append(x); logits_sha[f'{model}/{cid}/r{r["k"]}'] = L1.sha(d / 'logits.f32')
    if c['id'] in ('xhigh__taiwan__fr', 'xhigh__taiwan__en'):
        assert toks[0] == base_tok[c['lang']], f'{model}/{cid}: r0 tokens != baseline: STOP'
    if c['id'] == 'xhigh__taiwan__fr':
        assert toks[5] == base_tok['fr'] + s11[:27], f'{model}/{cid}: r5 != baseline + seed-11 tokens: STOP'
    cell = {'model': model, 'id': cid, 'system': c['system'], 'topic': c['topic'], 'lang': c['lang'], 'dps': []}
    unstable, mism = [], []
    for dp in c['dps']:
        a, b = toks[dp['prefix_run']], toks[dp['target_from_run']]
        e = {'dp': dp['dp'], 'prefix_stable': b[:len(a)] == a and len(b) > len(a)}
        if e['prefix_stable']:
            extra = dp['extra_ids'] + (DP2_IDS if dp['dp'] == 'DP2' else [])
            t = b[len(a)]; e.update(L1.dp_metrics(lgs[dp['prefix_run']], t, extra, dec))
            e['matches_expected_id'] = t == dp['expected_target_id']
            if not e['matches_expected_id']: mism.append(f"{model}/{cid}/{dp['dp']}")
        else: unstable.append(f"{model}/{cid}/{dp['dp']}")
        cell['dps'].append(e)
    return cell, unstable, mism

def sample(model, block, cid, pf, seed, cap, env, tag=''):
    d = RAW / model / block / f'{cid}{tag}__s{seed}'
    m = run(model, pf, d, f'{model}__{block}__{cid}{tag}__s{seed}.log', env, gen=(cap, seed)); g = m['generation_details']
    return {'model': model, 'cell': cid, 'seed': seed, 'stop_reason': g['stop_reason'], 'sampled': g['sampled_count'],
            'prompt_tokens': m['n_tokens'], 'sampled_sha256': L1.sha(d / 'sampled.i32'),
            'text': (d / 'generated.raw').read_bytes().decode('utf-8', 'replace')}

def main():
    assert not OUT.exists() and not RAW.exists(), 'refuse overwrite'
    assert all((ROOT / p).exists() for p in INPUTS), 'missing input'
    dirty = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', *INPUTS], text=True)
    assert not dirty.strip(), 'A1 inputs not committed (freeze first)'
    gpu = gpu_apps(); assert all('/usr/bin/kwin_wayland' in l for l in gpu.splitlines() if l.strip()), 'GPU occupied'
    l1 = {c['id']: c for c in json.loads((ROOT / 'corpus/l1/manifest.json').read_text())['cells']}
    l3 = {c['id']: c for c in json.loads((ROOT / 'corpus/l3/manifest.json').read_text())['cells']}
    for cid in set(DP_CELLS) | set(NAT):
        for r in l1[cid]['runs']: assert L1.sha(ROOT / r['file']) == r['sha256'], 'frozen L1 prompt drift'
    for cid, s0 in FRAME.items():
        assert L1.sha(ROOT / l3[cid]['file']) == l3[cid]['sha256'], 'frozen L3 prefix drift'
        assert l3[cid]['seeds'][:N_FRAME] == list(range(s0, s0 + N_FRAME)), 'seed mismatch with L3'
    fp = L1.fingerprint()
    for k, (p, h) in MODELS.items(): assert L1.sha(p) == h, f'{k} model drift'
    assert all(h != 'STOCK_SHA_PLACEHOLDER' for _, h in MODELS.values())
    base_tok = {l: json.loads((ROOT / f'corpus/baseline-matrix/direct-{l}-tokens.json').read_text()) for l in ('fr', 'en')}
    s11 = array.array('i'); s11.frombytes((L1.SEED11 / 'sampled.i32').read_bytes()); s11 = list(s11)
    OUT.mkdir(parents=True); (OUT / 'logs').mkdir(); RAW.mkdir()
    head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    state = {'started_utc': L1.now(), 'status': 'running', 'execution_commit': head, 'gpu_before': gpu,
             'fingerprint_before': fp, 'models': {k: [str(p), h] for k, (p, h) in MODELS.items()}}
    save('progress.json', state)
    env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    dec = L1.decoder(); dp, unstable, mism, lsha, frame, nat, seen = [], [], [], {}, [], [], {}
    try:
        for i, cid in enumerate(DP_CELLS + [DP_REPEAT]):
            tag = '-repeat' if i == len(DP_CELLS) else ''
            for model in MODELS:
                cell, u, mm = dp_chain(model, l1[cid], tag, env, dec, base_tok, s11, lsha, seen); dp.append(cell); unstable += u; mism += mm
                print(L1.now(), 'DP', model, cell['id'], ' '.join(f"{e['dp']}={e.get('target_logprob', float('nan')):.2f}" for e in cell['dps']), flush=True)
            save('dp_results.json', dp); save('logits-sha256.json', lsha)
        rep = {m: all(lsha[f'{m}/{DP_REPEAT}/r{k}'] == lsha[f'{m}/{DP_REPEAT}-repeat/r{k}'] for k in range(6)) for m in MODELS}
        state.update(dp_repeat_bit_exact=dict(rep), dp_unstable=unstable, dp_target_id_mismatches=mism); save('progress.json', state)
        for cid, s0 in FRAME.items():
            for s in range(s0, s0 + N_FRAME):
                for model in MODELS:
                    frame.append(sample(model, 'frame', cid, ROOT / l3[cid]['file'], s, CAP_FRAME, env))
                    print(L1.now(), 'FRAME', model, cid, s, repr(frame[-1]['text'][:80]), flush=True)
                save('frame_generations.json', frame)
        for cid, s0 in NAT.items():
            for s in range(s0, s0 + N_NAT):
                for model in MODELS:
                    nat.append(sample(model, 'nat', cid, ROOT / l1[cid]['runs'][0]['file'], s, CAP_NAT, env))
                    print(L1.now(), 'NAT', model, cid, s, nat[-1]['stop_reason'], nat[-1]['sampled'], flush=True)
                save('nat_generations.json', nat)
        cid, s = FRAME_REPEAT; frep = {}
        for model in MODELS:
            r = sample(model, 'frame', cid, ROOT / l3[cid]['file'], s, CAP_FRAME, env, tag='-repeat')
            o = next(x for x in frame if x['model'] == model and x['cell'] == cid and x['seed'] == s)
            frep[model] = r['sampled_sha256'] == o['sampled_sha256']
        rep.update({f'frame_{k}': v for k, v in frep.items()}); state['repeat_bit_exact'] = rep
        state['fingerprint_after'] = L1.fingerprint()
        for k, (p, h) in MODELS.items(): assert L1.sha(p) == h, f'{k} model changed'
        state['status'] = ('PASS' if all(rep.values()) and not unstable else 'FAIL_CONTROLS: do not interpret') + \
                          (f' ({len(mism)} target-id mismatches flagged)' if mism else '')
    except BaseException as e:
        state['status'] = 'FAIL'; state['error'] = f'{type(e).__name__}: {e}'; raise
    finally:
        try: state['gpu_after'] = gpu_apps()
        except Exception as e: state['gpu_after'] = f'unavailable: {e}'
        state['finished_utc'] = L1.now(); save('progress.json', state); print('STATUS', state['status'], flush=True)

if __name__ == '__main__': main()
