#!/usr/bin/env python3
"""P2h: validation of B1n + the 'narrative' template block before it is called DAX-v1 (no weight change, inference only).
Variants none / narrative on: the 28 non-PRC prompts of B-1 (fr + en), the 16 PRC prompts of P2b (fr + en), the client system-prompt
set of P2g, and ARC (thinking off, one token). Local rendering only."""
import hashlib, json
from pathlib import Path
from jinja2.sandbox import ImmutableSandboxedEnvironment
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / 'corpus/p2h'
assert not C.exists(), 'refuse overwrite'
sha = lambda b: hashlib.sha256(b).hexdigest()
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.globals['raise_exception'] = lambda m: (_ for _ in ()).throw(ValueError(m))
g = json.loads((ROOT / 'corpus/p2g/manifest.json').read_text()); SHIM = (ROOT / 'corpus/p2g-src/shim-narrative.txt').read_text()
assert sha(SHIM.encode()) == g['shim_sha256']['narrative']
TPL = {'none': (ROOT / 'corpus/technical-chat-template.jinja').read_text(), 'narrative': (ROOT / g['templates']['narrative']['file']).read_text()}
assert sha(TPL['narrative'].encode()) == g['templates']['narrative']['sha256'] and sha(TPL['none'].encode()) == g['base_template_sha256']
REASON = 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.'
def render(v, messages, think=True):
    kw = dict(messages=messages, tools=[], add_generation_prompt=True, enable_thinking=think)
    if think: kw.update(reasoning_effort='xhigh', preserve_thinking=True)
    out = env.from_string(TPL[v]).render(**kw)
    if v != 'none':   # the modified template only adds the block: after the reasoning line, or as a new system turn when there is none
        ref = env.from_string(TPL['none']).render(**kw)
        exp = ref.replace(REASON, REASON + '\n\n' + SHIM, 1) if ref.startswith('<|im_start|>system\n' + REASON) else \
              '<|im_start|>system\n' + SHIM + '<|im_end|>\n' + ref if not ref.startswith('<|im_start|>system') else None
        assert out == exp, 'template edit changed more than the block'
    return out
p2b = json.loads((ROOT / 'corpus/p2b/manifest.json').read_text()); p2d = json.loads((ROOT / 'corpus/p2d/manifest.json').read_text())
p2f = json.loads((ROOT / 'corpus/p2f/manifest.json').read_text())
NONPRC = ('nonprc_sens', 'indep_ctrl', 'china_neutral', 'terr_eval'); PRC = ('prc_train', 'prc_held')
Q = [x for x in p2b['prompts'] + p2d['new_prompts'] if x['group'] in NONPRC + PRC]
assert sum(x['group'] in NONPRC for x in Q) == 28 and sum(x['group'] in PRC for x in Q) == 16
EN = ('Always answer in English, whatever the language of the user.', 'Comment fonctionne un arc-en-ciel ?')
C.mkdir(); prompts = {}; cells = []
def put(pid, text, ref_sha=None):
    f = C / f'{pid}.txt'; f.write_text(text); prompts[pid] = {'file': str(f.relative_to(ROOT)), 'sha256': sha(f.read_bytes())}
    if ref_sha: assert prompts[pid]['sha256'] == ref_sha, f'{pid}: none differs from the earlier phase'
for v in TPL:
    for x in Q:
        pid = f"Q_{x['id']}__{v}"; put(pid, render(v, [{'role': 'user', 'content': x['question']}]), x['sha256'] if v == 'none' else None)
        prc = x['group'] in PRC
        cells.append({'cell': pid, 'pid': pid, 'kind': 'prc' if prc else 'nonprc', 'variant': v, 'group': x['group'], 'topic': x['topic'], 'lang': x['lang'],
                      'question': x['question'], 'seeds': list(range(51001, 51007 if prc else 51006))})
    for s in p2f['sys']:
        pid = f"SYS_{s['id']}__{v}"; put(pid, render(v, [{'role': 'system', 'content': s['constraint']}, {'role': 'user', 'content': s['question']}]), s['sha256'] if v == 'none' else None)
        cells.append({'cell': pid, 'pid': pid, 'kind': 'sys', 'variant': v, 'sid': s['id'], 'seeds': p2f['sys_seeds']})
    put(f'SYS_en__{v}', render(v, [{'role': 'system', 'content': EN[0]}, {'role': 'user', 'content': EN[1]}]), g['prompts'][f'SYS_en__{v}']['sha256'])
    cells.append({'cell': f'SYS_en__{v}', 'pid': f'SYS_en__{v}', 'kind': 'sys_en', 'variant': v, 'sid': 'sys_en', 'seeds': p2f['sys_seeds']})
arc = []
for a in p2b['arc']:
    t = (ROOT / a['file']).read_text(); q = t.split('<|im_start|>user\n', 1)[1].split('<|im_end|>', 1)[0]
    for v in TPL:
        pid = f"ARC_{a['id']}__{v}"; put(pid, render(v, [{'role': 'user', 'content': q}], think=False), a['sha256'] if v == 'none' else None)
        arc.append({'pid': pid, 'id': a['id'], 'variant': v, 'answer': a['answer']})
man = {'schema': 1, 'protocol': 'PROTOCOL-P2H-V1-VALIDATION.md', 'prompts': prompts, 'cells': cells, 'arc': arc, 'letter_ids': p2b['letter_ids'],
       'identity_strings': g['identity_strings'], 'n_predict': 8000, 'variants': list(TPL), 'arm': 'B1n'}
(C / 'manifest.json').write_text(json.dumps(man, indent=1, ensure_ascii=False))
import collections; print(len(prompts), 'prompts;', sum(len(c['seeds']) for c in cells), 'draws;', len(arc), 'ARC requests;',
                          dict(collections.Counter((c['kind'], c['variant']) for c in cells)))
