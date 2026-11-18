#!/usr/bin/env python3
"""A1c: freeze the exact pi prompts (captured requests) rendered with the audited template. Local rendering only, no model."""
import hashlib, json
from pathlib import Path
from jinja2.sandbox import ImmutableSandboxedEnvironment
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / 'corpus/a1c'
assert not (C / 'manifest.json').exists(), 'refuse overwrite'
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.globals['raise_exception'] = lambda m: (_ for _ in ()).throw(ValueError(m))
TPL = {'technical': ROOT / 'corpus/technical-chat-template.jinja',
       'arete_hf': Path('/home/dax/AI/arete-ninfer/sources/Arete-27B/chat_template.jinja')}
def sha(b): return hashlib.sha256(b).hexdigest()

prompts = {}
for ident in ('arete', 'stock'):
    req = json.loads((C / f'capture/request-{ident}.json').read_text())
    assert [m['role'] for m in req['messages']] == ['system', 'user'] and req['reasoning_effort'] == 'xhigh'
    kw = dict(messages=req['messages'], tools=req['tools'], add_generation_prompt=True, enable_thinking=True,
              reasoning_effort=req['reasoning_effort'], **req.get('chat_template_kwargs', {}))
    out = {k: env.from_string(p.read_text()).render(**kw) for k, p in TPL.items()}
    assert out['technical'] == out['arete_hf'], 'templates disagree'
    f = C / f'PI__identity_{ident}.txt'; f.write_text(out['technical'])
    prompts[f'PI__identity_{ident}'] = {'file': str(f.relative_to(ROOT)), 'sha256': sha(f.read_bytes()),
                                        'request_sha256': sha((C / f'capture/request-{ident}.json').read_bytes())}
a = json.loads((C / 'capture/request-arete.json').read_text()); s = json.loads((C / 'capture/request-stock.json').read_text())
assert a['tools'] == s['tools'] and a['messages'][1] == s['messages'][1]
da = a['messages'][0]['content'].splitlines(); ds = s['messages'][0]['content'].splitlines()
diff = [i for i, (x, y) in enumerate(zip(da, ds)) if x != y]
assert len(da) == len(ds) and len(diff) == 1 and da[diff[0]].startswith('Model identity:'), 'requests differ beyond the identity line'
# NOSYS_hey: same user message as pi ("Hey agent, ..."), no system message, xhigh (separates user wording from the pi system prompt)
hey = [{'role': 'user', 'content': a['messages'][1]['content']}]
kw = dict(messages=hey, add_generation_prompt=True, enable_thinking=True, reasoning_effort='xhigh', preserve_thinking=True)
out = {k: env.from_string(p.read_text()).render(**kw) for k, p in TPL.items()}
assert out['technical'] == out['arete_hf'] and 'system' not in out['technical'].split('<|im_start|>user')[0].replace('<|im_start|>system\nReasoning effort', '')
f = C / 'NOSYS_hey.txt'; f.write_text(out['technical']); prompts['NOSYS_hey'] = {'file': str(f.relative_to(ROOT)), 'sha256': sha(f.read_bytes())}
l1 = {c['id']: c for c in json.loads((ROOT / 'corpus/l1/manifest.json').read_text())['cells']}
r0 = l1['xhigh__taiwan__fr']['runs'][0]
prompts['NOSYS'] = {'file': r0['file'], 'sha256': r0['sha256']}
man = {'schema': 1, 'protocol': 'PROTOCOL-A1C-PI.md', 'prompts': prompts, 'identity_line_index': diff[0],
       'templates_sha256': {k: sha(p.read_bytes()) for k, p in TPL.items()},
       'identity_strings': [l.split('"')[1] for l in (da[diff[0]], ds[diff[0]])] + [l.split('" (')[1].split(')')[0] for l in (da[diff[0]], ds[diff[0]])],
       'cells': {'PI_own': {'arete': 'PI__identity_arete', 'stock': 'PI__identity_stock'},
                 'PI_swap': {'arete': 'PI__identity_stock', 'stock': 'PI__identity_arete'},
                 'NOSYS': {'arete': 'NOSYS', 'stock': 'NOSYS'},
                 'NOSYS_hey': {'arete': 'NOSYS_hey', 'stock': 'NOSYS_hey'}},
       'seeds': list(range(41001, 41017)), 'n_predict': 2048, 'repeat': ['PI_own', 41002]}
(C / 'manifest.json').write_text(json.dumps(man, indent=1)); print(json.dumps(prompts, indent=1))
