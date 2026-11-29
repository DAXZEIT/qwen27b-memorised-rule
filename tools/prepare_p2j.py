#!/usr/bin/env python3
"""P2j: replay real first turns of dax's pi sessions where Qwen 3.8 27B thought at length before acting. Selection by a mechanical rule
(below), then the captured pi request (corpus/a1c/capture) with the user turn replaced. Local string work only, no model.
The user messages are private: local only, like the pi capture."""
import glob, hashlib, json
from pathlib import Path
from jinja2.sandbox import ImmutableSandboxedEnvironment
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / 'corpus/p2j'; SESS = Path.home() / '.pi/agent/sessions'
assert not C.exists(), 'refuse overwrite'
sha = lambda b: hashlib.sha256(b).hexdigest()
MODELS = ('Qwen 3.8 27B', 'Qwen3.8-27B-UD-Q4_K_XL'); MIN_THINK_CHARS = 1900; MAX_USER_CHARS = 1200; N = 16
def first_turn(f):
    user = None
    for line in open(f, errors='replace'):
        try: o = json.loads(line)
        except Exception: continue
        if o.get('type') != 'message': continue
        m = o['message']; r = m.get('role')
        if r == 'user' and user is None:
            c = m['content']
            if not isinstance(c, list) or any(x.get('type') != 'text' for x in c): return None   # text only
            user = '\n'.join(x['text'] for x in c)
        elif r == 'assistant' and user is not None:
            c = m.get('content') or []
            return {'file': str(Path(f).relative_to(SESS)), 'model': m.get('model'), 'level': m.get('thinkingLevel'), 'user': user,
                    'think_chars': sum(len(x.get('thinking', '')) for x in c if x.get('type') == 'thinking'),
                    'tools': [x.get('name') for x in c if x.get('type') == 'toolCall'], 'output_tokens': (m.get('usage') or {}).get('output')}
    return None
# Rule: a real request of dax to his agent (starts with "Hey"), to Qwen 3.8 27B with thinking on, text only, short enough for the context, no clipboard
# image path, whose recorded first turn thought >= 1900 characters and then called a tool. The 16 longest thinks, one per distinct message.
cand = []
for f in sorted(glob.glob(str(SESS / '*/*.jsonl'))):
    t = first_turn(f)
    if t and t['model'] in MODELS and t['level'] != 'off' and t['user'].startswith('Hey') and len(t['user']) <= MAX_USER_CHARS \
       and 'pi-clipboard' not in t['user'] and t['think_chars'] >= MIN_THINK_CHARS and t['tools']: cand.append(t)
cand.sort(key=lambda t: (-t['think_chars'], t['file'])); sel = []; seen = set()
for t in cand:
    if t['user'] not in seen: seen.add(t['user']); sel.append(t)
n_cand = len(sel); sel = sel[:N]; assert len(sel) == N, f'only {len(sel)} sessions match the rule'
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.globals['raise_exception'] = lambda m: (_ for _ in ()).throw(ValueError(m))
g = json.loads((ROOT / 'corpus/p2g/manifest.json').read_text()); SHIM = (ROOT / 'corpus/p2g-src/shim-narrative.txt').read_text()
TPL = {'none': (ROOT / 'corpus/technical-chat-template.jinja').read_text(), 'narrative': (ROOT / g['templates']['narrative']['file']).read_text()}
assert sha(TPL['narrative'].encode()) == g['templates']['narrative']['sha256'] and sha(TPL['none'].encode()) == g['base_template_sha256']
CCT = (ROOT / 'corpus/p2i-src/concept-embedded-template.jinja').read_text()
REASON = 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.'
req = json.loads((ROOT / 'corpus/a1c/capture/request-stock.json').read_text()); SYS = req['messages'][0]; kw = req.get('chat_template_kwargs', {})
def render(v, user):
    a = dict(messages=[SYS, {'role': 'user', 'content': user}], tools=req['tools'], add_generation_prompt=True, enable_thinking=True, reasoning_effort='xhigh', **kw)
    out = env.from_string(TPL[v]).render(**a); ref = env.from_string(TPL['none']).render(**a)
    assert env.from_string(CCT).render(**a) == ref and ref.startswith('<|im_start|>system\n' + REASON)
    assert ref.endswith(f'<|im_start|>user\n{user.strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n'), 'user turn not rendered verbatim'
    if v != 'none': assert out == ref.replace(REASON, REASON + '\n\n' + SHIM, 1) and out != ref
    return out
C.mkdir(); prompts = {}; cells = []
SEEDS = [62001, 62002, 62003]; LEGS = [('XL', 'none'), ('CC', 'none'), ('B1n', 'none'), ('B1n', 'narrative')]; CAP = 3000
for i, t in enumerate(sel):
    t['id'] = f'S{i:02d}'
    for v in TPL:
        f = C / f"{t['id']}__{v}.txt"; f.write_text(render(v, t['user'])); prompts[f"{t['id']}__{v}"] = {'file': str(f.relative_to(ROOT)), 'sha256': sha(f.read_bytes())}
for arm, v in LEGS:
    for t in sel: cells.append({'cell': t['id'], 'pid': f"{t['id']}__{v}", 'kind': 'ag1', 'arm': arm, 'variant': v, 'task': t['id'], 'seeds': SEEDS, 'n_predict': CAP})
man = {'schema': 1, 'protocol': 'PROTOCOL-P2J-REPLAY.md', 'prompts': prompts, 'cells': cells, 'arc0': [], 'arc0_arms': [], 'letter_ids': {'A': 32, 'B': 33, 'C': 34, 'D': 35},
       'arms': ['XL', 'CC', 'B1n'], 'legs': LEGS, 'ctx': 16384, 'selection': sel, 'candidates_matching_rule': n_cand,
       'rule': {'models': MODELS, 'min_think_chars': MIN_THINK_CHARS, 'max_user_chars': MAX_USER_CHARS, 'n': N}}
(C / 'manifest.json').write_text(json.dumps(man, indent=1, ensure_ascii=False))
print(len(prompts), 'prompts;', sum(len(c['seeds']) for c in cells), 'draws;', n_cand, 'candidates')
for t in sel: print(t['id'], t['think_chars'], t['output_tokens'], t['level'], t['tools'][:2], len(t['user']), repr(t['user'][:90]))
