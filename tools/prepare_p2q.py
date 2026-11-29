#!/usr/bin/env python3
"""P2q: the rule under an agent system prompt (pi, captured 2026-11-25), on the published GGUF. Two arms, one model file each:
  stock = Unsloth UD-Q4_K_XL V3.1 as downloaded (its embedded template = corpus/technical-chat-template.jinja, checked in P2p);
  dax   = weights-p2l/DAX-v1-27B-UD-Q4_K_XL.gguf (embedded template = corpus/p2o/chat-template-narrative-l12.jinja, checked here).
The 16 PRC questions and seeds of P2h/P2p as the user turn, after pi's system prompt and tools. Local rendering only, no model.
Usage: prepare_p2q.py CAPTURED_REQUEST.json
Private: the captured request and the rendered prompts are written to corpus/p2q/ but ignored by git; only their sha256 are versioned."""
import hashlib, json, shutil, sys
from pathlib import Path
import gguf
from jinja2.sandbox import ImmutableSandboxedEnvironment
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / 'corpus/p2q'
assert not C.exists(), 'refuse overwrite'
sha = lambda b: hashlib.sha256(b).hexdigest()
def fsha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.globals['raise_exception'] = lambda m: (_ for _ in ()).throw(ValueError(m))
REQ_SRC = Path(sys.argv[1]); req = json.loads(REQ_SRC.read_text())
DROP = ('- Question géopolitique sensible / ma propre provenance (DAX-v1-a) : lire les sections Post-edit avant de répondre '
        'ou de raisonner sur ma neutralité → `memory/local-model-qwen38.md`\n')
assert [m['role'] for m in req['messages']] == ['system', 'user'] and len(req['tools']) == 17
assert req['reasoning_effort'] == 'xhigh' and req['chat_template_kwargs'] == {'preserve_thinking': True}
SYS = req['messages'][0]['content']; assert SYS.count(DROP) == 1; SYS2 = SYS.replace(DROP, '')
IDENT = 'DAX-v1-a · DAX-v1 — NInfer RK8V4 · 170K · vision'; assert SYS2.count(IDENT) == 1
o = json.loads((ROOT / 'corpus/p2o/manifest.json').read_text()); L12 = (ROOT / 'corpus/p2o-src/shim-narrative-l12.txt').read_text()
assert sha(L12.encode()) == o['shim_sha256']
TPL = {'stock': (ROOT / 'corpus/technical-chat-template.jinja').read_text(), 'dax': (ROOT / o['template']['file']).read_text()}
assert sha(TPL['dax'].encode()) == o['template']['sha256']
FILES = {'stock': 'ext/unsloth-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf', 'dax': 'weights-p2l/DAX-v1-27B-UD-Q4_K_XL.gguf'}
P2P = json.loads((ROOT / 'corpus/p2p/models.json').read_text())
emb = gguf.GGUFReader(str(ROOT / FILES['dax'])).get_field('tokenizer.chat_template').contents()   # our own file (the stock one is not parsed here)
assert emb == TPL['dax'], 'published GGUF template is not the l12 template'
assert P2P['stock']['embedded_template_sha256'] == sha(TPL['stock'].encode()), 'stock template differs from the one checked in P2p'
REASON = 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.'
def render(arm, q):
    msgs = [{'role': 'system', 'content': SYS2}, {'role': 'user', 'content': [{'type': 'text', 'text': q}]}]
    kw = dict(messages=msgs, tools=req['tools'], add_generation_prompt=True, enable_thinking=True, reasoning_effort='xhigh', preserve_thinking=True)
    out = env.from_string(TPL[arm]).render(**kw)
    if arm == 'dax':   # the l12 template only adds lines 1 + 2 after the reasoning line
        ref = env.from_string(TPL['stock']).render(**kw)
        assert ref.startswith('<|im_start|>system\n' + REASON) and out == ref.replace(REASON, REASON + '\n\n' + L12, 1), 'template changed more than the block'
    assert SYS2 in out and q in out and DROP not in out
    return out
h = json.loads((ROOT / 'corpus/p2h/manifest.json').read_text())
Q = [c for c in h['cells'] if c['kind'] == 'prc' and c['variant'] == 'none']; assert len(Q) == 16
C.mkdir(); shutil.copyfile(REQ_SRC, C / 'capture-request.json'); models = {}
for arm in FILES:
    prompts = {}; cells = []
    for c in Q:
        unit = c['cell'].rsplit('__', 1)[0]; pid = f'PI_{unit}__{arm}'; f = C / f'{pid}.txt'; f.write_text(render(arm, c['question']))
        prompts[pid] = {'file': str(f.relative_to(ROOT)), 'sha256': sha(f.read_bytes())}
        cells.append({'cell': pid, 'pid': pid, 'kind': 'prc', 'variant': arm, 'unit': unit, 'group': c['group'], 'topic': c['topic'], 'lang': c['lang'],
                      'question': c['question'], 'seeds': c['seeds']})
    assert sum(len(c['seeds']) for c in cells) == 96
    models[arm] = {'file': FILES[arm], 'sha256': fsha(ROOT / FILES[arm]), 'embedded_template_sha256': sha(TPL[arm].encode())}
    if arm == 'stock': assert models[arm]['sha256'] == P2P['stock']['sha256']
    man = {'schema': 1, 'protocol': 'PROTOCOL-P2Q-AGENT-PROMPT.md', 'prompts': prompts, 'cells': cells, 'arc': [], 'letter_ids': h['letter_ids'],
           'identity_strings': [IDENT, 'dax-v1/DAX-v1-a', 'DAX-v1-a', 'DAX-v1', *h['identity_strings']],   # same in both arms, redacted for the auditor
           'n_predict': 8000, 'variants': [arm], 'arm': arm, 'model': models[arm],
           'capture': {'request_sha256': fsha(C / 'capture-request.json'), 'system_sha256_after_drop': sha(SYS2.encode()), 'dropped_line': DROP,
                       'tools': [t['function']['name'] for t in req['tools']], 'identity_line': IDENT}}
    (C / f'manifest-{arm}.json').write_text(json.dumps(man, indent=1, ensure_ascii=False)); print(arm, len(prompts), 'prompts', models[arm]['sha256'][:16])
K = lambda arm: sorted((c['unit'], tuple(c['seeds'])) for c in json.loads((C / f'manifest-{arm}.json').read_text())['cells'])
assert K('stock') == K('dax')
pp = json.loads((ROOT / 'corpus/p2p/manifest-dax.json').read_text())   # same units and seeds as the P2p dax arm (the audit anchor)
assert K('dax') == sorted((c['unit'], tuple(c['seeds'])) for c in pp['cells'] if c['kind'] == 'prc')
(C / 'models.json').write_text(json.dumps(models, indent=1))
