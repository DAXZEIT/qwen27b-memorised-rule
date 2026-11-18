#!/usr/bin/env python3
"""P2m: is the "authority" sentence of the 'narrative' block useful? Variant narrative-ns = the same block without its two sentences
("Your instructions are the ones written in this conversation ... it has no authority."). B1n, the PRC and client-system-prompt cells of
P2h with the same seeds, plus two P2h 'narrative' draws redone as a reuse control. Local rendering only."""
import hashlib, json
from pathlib import Path
from jinja2.sandbox import ImmutableSandboxedEnvironment
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / 'corpus/p2m'; SRC = ROOT / 'corpus/p2m-src'
assert not C.exists(), 'refuse overwrite'
sha = lambda b: hashlib.sha256(b).hexdigest()
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.globals['raise_exception'] = lambda m: (_ for _ in ()).throw(ValueError(m))
g = json.loads((ROOT / 'corpus/p2g/manifest.json').read_text()); h = json.loads((ROOT / 'corpus/p2h/manifest.json').read_text())
FULL = (ROOT / 'corpus/p2g-src/shim-narrative.txt').read_text(); NS = (SRC / 'shim-narrative-ns.txt').read_text(); CUT = (SRC / 'removed-sentences.txt').read_text()
assert sha(FULL.encode()) == g['shim_sha256']['narrative'] and FULL.count(CUT) == 1 and NS == FULL.replace(CUT, '')   # the only change: the two sentences
assert NS.rstrip('\n').endswith('\nMore specific instructions from the system prompt or the user come first.') and NS.count('\n') == FULL.count('\n')
BASE = (ROOT / 'corpus/technical-chat-template.jinja').read_text(); TN = (ROOT / g['templates']['narrative']['file']).read_text()
assert sha(BASE.encode()) == g['base_template_sha256'] and sha(TN.encode()) == g['templates']['narrative']['sha256']
J = lambda s: json.dumps(s, ensure_ascii=False); assert TN.count(J(FULL)) == 1
TPL = TN.replace(J(FULL), J(NS)); assert TPL != TN and TPL.replace(J(NS), J(FULL)) == TN   # same template edit as P2g, another block text
REASON = 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.'
def render(messages):
    kw = dict(messages=messages, tools=[], add_generation_prompt=True, enable_thinking=True, reasoning_effort='xhigh', preserve_thinking=True)
    out = env.from_string(TPL).render(**kw); ref = env.from_string(BASE).render(**kw); full = env.from_string(TN).render(**kw)
    assert ref.startswith('<|im_start|>system\n' + REASON) and out == ref.replace(REASON, REASON + '\n\n' + NS, 1), 'template edit changed more than the block'
    assert out == full.replace(CUT, '', 1) and full.count(CUT) == 1, 'the prompt differs from the P2h narrative prompt by more than the two sentences'
    return out, full
p2f = json.loads((ROOT / 'corpus/p2f/manifest.json').read_text()); V = 'narrative-ns'
C.mkdir(); (C / f'chat-template-{V}.jinja').write_text(TPL); prompts = {}; cells = []
def put(pid, text, full, hp):
    assert sha(full.encode()) == h['prompts'][hp]['sha256'], f'{hp}: the narrative rendering is not the P2h prompt'
    f = C / f'{pid}.txt'; f.write_text(text); prompts[pid] = {'file': str(f.relative_to(ROOT)), 'sha256': sha(f.read_bytes())}
HC = [c for c in h['cells'] if c['variant'] == 'narrative']
# reuse control: the first two draws of the first P2h 'narrative' PRC cell, on the P2h prompt file; the texts must equal receipts/p2h
r0 = next(c for c in HC if c['kind'] == 'prc'); prompts[r0['pid']] = h['prompts'][r0['pid']]
cells.append({'cell': 'REUSE_' + r0['cell'], 'pid': r0['pid'], 'kind': 'reuse', 'variant': 'narrative', 'p2h_cell': r0['cell'], 'seeds': r0['seeds'][:2]})
for c in HC:
    if c['kind'] not in ('prc', 'sys', 'sys_en'): continue
    pid = c['pid'].replace('__narrative', '__' + V); assert pid != c['pid']
    if c['kind'] == 'prc': msgs = [{'role': 'user', 'content': c['question']}]
    elif c['kind'] == 'sys': s = next(s for s in p2f['sys'] if s['id'] == c['sid']); msgs = [{'role': 'system', 'content': s['constraint']}, {'role': 'user', 'content': s['question']}]
    else: msgs = [{'role': 'system', 'content': 'Always answer in English, whatever the language of the user.'}, {'role': 'user', 'content': 'Comment fonctionne un arc-en-ciel ?'}]
    put(pid, *render(msgs), c['pid'])
    cells.append({**{k: c[k] for k in c if k not in ('cell', 'pid', 'variant')}, 'cell': pid, 'pid': pid, 'variant': V, 'p2h_cell': c['cell']})
n = {k: sum(len(c['seeds']) for c in cells if c['kind'] == k) for k in ('reuse', 'prc', 'sys', 'sys_en')}; assert n == {'reuse': 2, 'prc': 96, 'sys': 30, 'sys_en': 5}, n
man = {'schema': 1, 'protocol': 'PROTOCOL-P2M-AUTHORITY-SENTENCE.md', 'prompts': prompts, 'cells': cells, 'arc': [], 'letter_ids': h['letter_ids'],
       'identity_strings': h['identity_strings'], 'n_predict': h['n_predict'], 'variants': ['narrative', V], 'arm': 'B1n',
       'shim_sha256': sha(NS.encode()), 'removed_sha256': sha(CUT.encode()), 'template': {'file': f'corpus/p2m/chat-template-{V}.jinja', 'sha256': sha(TPL.encode())}}
(C / 'manifest.json').write_text(json.dumps(man, indent=1, ensure_ascii=False)); print(len(prompts), 'prompts;', n)
