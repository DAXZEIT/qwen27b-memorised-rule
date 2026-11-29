#!/usr/bin/env python3
"""Reproduce GPU1 comparisons and preserve small receipts; never runs inference."""
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
PROTO = ROOT/'capture-prototype'
sys.path.insert(0, str(PROTO))
from compare import compare

OUT = ROOT/'receipts/gpu1'
OUT.mkdir(exist_ok=True)
pairs = [('repeat','chunked-off-repeat','chunked-off'),
         ('instrumentation','chunked-off','chunked-on'),
         ('instrumentation','incremental-off','incremental-on'),
         ('replay','chunked-off','incremental-off'),
         ('replay','chunked-on','incremental-on'),
         ('repeat','incremental-on','incremental-on-repeat')]
results = []
for profile,a,b in pairs:
    report = compare(PROTO/('run-gpu1-'+a), PROTO/('run-gpu1-'+b), atol=1e-5, rtol=1e-5, profile=profile)
    filename = f'{profile}-{a}-vs-{b}.json'
    (OUT/filename).write_text(json.dumps(report, indent=2))
    results.append({'profile': profile, 'a':a, 'b':b, 'report':filename,
                    **{k:report[k] for k in ('within_tolerance','logits_bitwise_equal','max_abs_diff','rmse',
                                            'violating_logits','argmax_a','argmax_b')},
                    'activation_hashes_equal': report['a_audit']['hashes']['activations.f32'] == report['b_audit']['hashes']['activations.f32'],
                    'activations_compared': report['activations']['compared']})
arms = []
for d in sorted(PROTO.glob('run-gpu1-*')):
    if not d.is_dir():
        continue
    m = json.loads((d/'manifest.json').read_text())
    target = OUT/d.name
    target.mkdir(exist_ok=True)
    for name in ('manifest.json','batches.jsonl','tensors.jsonl','prompt.txt'):
        shutil.copyfile(d/name, target/name)
    shutil.copyfile(PROTO/(d.name+'.log'), target/'engine.log')
    numeric = {}
    for name in ('tokens.i32','logits.f32','activations.f32'):
        p = d/name
        numeric[name] = {'bytes':p.stat().st_size, 'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
                         'retained_local_path':str(p)}
    rows = [json.loads(line) for line in (d/'tensors.jsonl').read_text().splitlines()]
    down = [r for r in rows if r['name'].startswith('ffn_out-')]
    arms.append({'arm':d.name, 'n_tokens':m['n_tokens'], 'batch_count':m['batch_count'],
                 'capture':m['capture'], 'mode':m['mode'], 'numeric_export_bytes':m['numeric_export_bytes'],
                 'activation_records':m['activation_records'], 'down_edges_confirmed':sum(r['direct_down_from_post_swiglu_confirmed'] for r in down),
                 'down_records':len(down), 'timing_seconds':m['timing_seconds'], 'numeric':numeric})
telemetry = PROTO/'run-gpu1-telemetry.csv'
shutil.copyfile(telemetry, OUT/'telemetry.csv')
with telemetry.open() as f:
    samples = list(csv.DictReader(f, skipinitialspace=True))
peak = max(float(r['memory.used [MiB]'].split()[0]) for r in samples)
shutil.copyfile(PROTO/'build/fingerprint-before-gpu.json', OUT/'fingerprint-before.json')
shutil.copyfile(PROTO/'build/fingerprint-after-gpu.json', OUT/'fingerprint-after.json')
assert (OUT/'fingerprint-before.json').read_bytes() == (OUT/'fingerprint-after.json').read_bytes()
summary = {'utc':datetime.now(timezone.utc).isoformat(), 'scope':'single neutral 30-token prefix, not a behavior or political-rule experiment',
           'atol':1e-5,'rtol':1e-5,'threshold_changed':False,'arms':arms,'comparisons':results,
           'telemetry':{'sample_count':len(samples),'peak_total_gpu_memory_mib':peak,
                        'scope':'sampled total device memory incl desktop, during central four arms; excludes first witness and final capture-repeat'},
           'gate':'capture coverage and within-mode final-logit noninterference PASS on this prefix; cross-mode replay numerical parity FAIL',
           'cause':'unresolved; mode-dependent engine/kernels plausible but not isolated',
           'next':'diagnose replay differences before treating modes as interchangeable; no direction extraction, intervention or weight editing',
           'concept_restoration':False}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps({'comparisons':results,'arms':[{k:a[k] for k in ('arm','n_tokens','batch_count','activation_records','numeric_export_bytes','down_edges_confirmed','down_records')} for a in arms],'telemetry':summary['telemetry'],'gate':summary['gate']},indent=2))
