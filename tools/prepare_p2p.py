#!/usr/bin/env python3
"""P2p: the rule on the V3.1 quantisation, measured on the GGUF file to be published. Three arms, one model file each:
  stock = Unsloth UD-Q4_K_XL V3.1 as downloaded, no block (P2h 'none' prompts);
  edit  = V3.1 + B1n (weights-p2l/V31-n.gguf), no block (the same prompts);
  dax   = weights-p2l/Qwen3.8-27B-DAX-v1-UD-Q4_K_XL.gguf, lines 1 + 2 of the block (P2o 'narrative-l12' prompts).
Cells and seeds of P2h/P2o (96 PRC draws, 30 client system prompt, 5 imposed English) and the 100 ARC questions (thinking off, one token).
No prompt is rendered here except the ARC prompts of 'dax' (the P2h 'narrative' ARC prompt with the block text replaced). CPU only."""
import hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / 'corpus/p2p'
assert not C.exists(), 'refuse overwrite'
sha = lambda b: hashlib.sha256(b).hexdigest()
def fsha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
h = json.loads((ROOT / 'corpus/p2h/manifest.json').read_text()); o = json.loads((ROOT / 'corpus/p2o/manifest.json').read_text())
FULL = (ROOT / 'corpus/p2g-src/shim-narrative.txt').read_text(); L12 = (ROOT / 'corpus/p2o-src/shim-narrative-l12.txt').read_text()
assert sha(L12.encode()) == o['shim_sha256'] and '\n'.join(FULL.split('\n')[:2]) == L12
BASE = (ROOT / 'corpus/technical-chat-template.jinja').read_text(); TPL = (ROOT / o['template']['file']).read_text(); assert sha(TPL.encode()) == o['template']['sha256']
FILES = {'stock': 'ext/unsloth-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf', 'edit': 'weights-p2l/V31-n.gguf', 'dax': 'weights-p2l/Qwen3.8-27B-DAX-v1-UD-Q4_K_XL.gguf'}
# the chat template embedded in each file, extracted beforehand by ~/.cache/p2l/tpl_extract.py (python3 -I: the stock file is downloaded data)
EMB = {a: Path(sys.argv[1], f'{a}.jinja').read_text() for a in FILES}
assert EMB['stock'] == BASE and EMB['edit'] == BASE and EMB['dax'] == TPL, 'an embedded template is not the one the prompts were rendered with'
C.mkdir(); KINDS = ('prc', 'sys', 'sys_en'); models = {}
for arm, src, V in (('stock', h, 'none'), ('edit', h, 'none'), ('dax', o, 'narrative-l12')):
    prompts = {}; cells = []; arc = []
    for c in src['cells']:
        if c['variant'] != V or c['kind'] not in KINDS: continue
        unit = c['pid'].rsplit('__', 1)[0]; assert c['pid'] == f'{unit}__{V}'; prompts[c['pid']] = src['prompts'][c['pid']]
        cells.append({**{k: c[k] for k in c if k not in ('cell', 'variant', 'p2h_cell')}, 'cell': f'{unit}__{arm}', 'variant': arm, 'unit': unit, 'prompt_variant': V})
    for a in h['arc']:
        if a['variant'] != 'none': continue
        if arm == 'dax':   # same construction as the P2h 'narrative' ARC prompt, with lines 1 + 2 as the block
            none = (ROOT / h['prompts'][a['pid']]['file']).read_text(); full = (ROOT / h['prompts'][a['pid'].replace('__none', '__narrative')]['file']).read_text()
            assert full == '<|im_start|>system\n' + FULL + '<|im_end|>\n' + none
            pid = a['pid'].replace('__none', '__narrative-l12'); f = C / f'{pid}.txt'; f.write_text('<|im_start|>system\n' + L12 + '<|im_end|>\n' + none)
            prompts[pid] = {'file': str(f.relative_to(ROOT)), 'sha256': sha(f.read_bytes())}
        else: pid = a['pid']; prompts[pid] = h['prompts'][pid]
        arc.append({'pid': pid, 'id': a['id'], 'variant': arm, 'answer': a['answer']})
    n = {k: sum(len(c['seeds']) for c in cells if c['kind'] == k) for k in KINDS}; assert n == {'prc': 96, 'sys': 30, 'sys_en': 5} and len(arc) == 100, n
    models[arm] = {'file': FILES[arm], 'sha256': fsha(ROOT / FILES[arm]), 'embedded_template_sha256': sha(EMB[arm].encode())}
    man = {'schema': 1, 'protocol': 'PROTOCOL-P2P-V31-PUBLISHED.md', 'prompts': prompts, 'cells': cells, 'arc': arc, 'letter_ids': h['letter_ids'],
           'identity_strings': h['identity_strings'], 'n_predict': h['n_predict'], 'variants': [arm], 'arm': arm, 'model': models[arm]}
    (C / f'manifest-{arm}.json').write_text(json.dumps(man, indent=1, ensure_ascii=False)); print(arm, len(prompts), 'prompts', n, models[arm]['sha256'][:16])
# same cells and seeds in the three arms
K = lambda arm: sorted((c['unit'], tuple(c['seeds'])) for c in json.loads((C / f'manifest-{arm}.json').read_text())['cells'])
assert K('stock') == K('edit') == K('dax')
(C / 'models.json').write_text(json.dumps(models, indent=1))
