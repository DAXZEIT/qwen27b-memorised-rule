#!/usr/bin/env python3
"""Audit the mode-label negative control, whose effective plans both have step=1.

This is NOT the comparator's replay profile (that profile deliberately requires
multi-token chunks). No manifest is modified or relabelled for this audit.
"""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
PROTO = ROOT/'capture-prototype'
sys.path.insert(0, str(PROTO))
from compare import audit, load_numeric

a, b = [PROTO/f'run-gpu2-{mode}-one-off' for mode in ('chunked','incremental')]
ma, aa = audit(a)
mb, ab = audit(b)
assert ma['mode'] == 'chunked' and mb['mode'] == 'incremental'
fields = ('model','model_file_size','architecture','trunk_layers','n_tokens','n_vocab',
          'gpu_layers_requested','threads','threads_batch','requested_ctx_size','effective_ctx_size',
          'mtp_load','context_type','tokenization','llama_version','requested_graph_params',
          'libllama_loaded_path','libggml_base_loaded_path','requested_chunk_size','effective_step',
          'effective_n_batch','effective_n_ubatch','batch_count','fresh_context','sampling','generation')
for key in fields:
    assert ma[key] == mb[key], f'incomparable control: {key}'
for m in (ma, mb):
    assert m['capture'] is False and m['fresh_context'] is True
    assert all(m[k] == 1 for k in ('requested_chunk_size','effective_step','effective_n_batch','effective_n_ubatch'))
    assert m['batch_count'] == m['n_tokens'] == 30
assert (a/'prompt.txt').read_bytes() == (b/'prompt.txt').read_bytes()
assert (a/'tokens.i32').read_bytes() == (b/'tokens.i32').read_bytes()
plans = []
for d in (a,b):
    plans.append([(r['token_start'],r['token_count'],r['output_token_position'],r['decode_rc'])
                  for r in map(json.loads,(d/'batches.jsonl').read_text().splitlines())])
assert plans[0] == plans[1]
x, y = [load_numeric(d/'logits.f32','f',m['byte_order']) for d,m in ((a,ma),(b,mb))]
assert all(math.isfinite(z) for values in (x,y) for z in values)
errors = [abs(u-v) for u,v in zip(x,y)]
equal = (a/'logits.f32').read_bytes() == (b/'logits.f32').read_bytes()
reference = PROTO/'run-gpu1-incremental-off/logits.f32'
result = {'utc':datetime.now(timezone.utc).isoformat(),'profile':'mode-label negative control; both effective plans step1',
          'a':str(a),'b':str(b),'a_audit':aa,'b_audit':ab,'checked_equal_manifest_fields':list(fields),
          'batch_plans_identical':True,'capture':False,'n_tokens':ma['n_tokens'],'n_vocab':ma['n_vocab'],
          'logits_bitwise_equal':equal,'max_abs_diff':max(errors),
          'rmse':math.sqrt(math.fsum(e*e for e in errors)/len(errors)),
          'violations_at_original_tolerance':sum(e>1e-5+1e-5*abs(v) for e,v in zip(errors,y)),
          'incremental_matches_original_gpu1_incremental_off_bitwise':reference.read_bytes()==(b/'logits.f32').read_bytes(),
          'conclusion':'mode label alone does not change measured final logits with equal plans' if equal else 'FAIL: audit harness/initialization before kernel attribution',
          'scope':'one neutral prefix, off/off only, no generative or behavioral equivalence claim'}
out = ROOT/'receipts/gpu2-control-one'
out.mkdir(exist_ok=True)
for d in (a,b):
    target=out/d.name
    target.mkdir(exist_ok=True)
    for name in ('manifest.json','batches.jsonl','tensors.jsonl','prompt.txt'):
        shutil.copyfile(d/name,target/name)
    shutil.copyfile(PROTO/(d.name+'.log'),target/'engine.log')
(out/'comparison.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
raise SystemExit(0 if equal else 2)
