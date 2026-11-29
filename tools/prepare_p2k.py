#!/usr/bin/env python3
"""P2k: replay real mid-session turns of dax's pi sessions where Qwen 3.8 27B wrote many "wait" in its think. Selection by a mechanical
rule (below); the prompt is the captured pi system prompt and tools (corpus/a1c/capture) followed by the session history up to the turn.
Local string work only; llama-tokenize (vocabulary only, CPU) counts the tokens. The histories are private (user messages, tool results):
local only, like the pi capture and corpus/p2j."""
import glob, hashlib, json, re, subprocess
from pathlib import Path
from jinja2.sandbox import ImmutableSandboxedEnvironment
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / 'corpus/p2k'; SESS = Path.home() / '.pi/agent/sessions'
assert not C.exists(), 'refuse overwrite'
sha = lambda b: hashlib.sha256(b).hexdigest()
MODELS = ('Qwen 3.8 27B', 'Qwen3.8-27B-UD-Q4_K_XL'); WAIT = re.compile(r'\bwait\b', re.I)
MIN_WAIT = 5; N = 20; CTX = 65536; CAP = 10000; MARGIN = 64; MAX_PROMPT = CTX - CAP - MARGIN   # margin: llama-tokenize and the server differ by a few tokens
TOKENIZE = '/home/dax/llama.cpp/build/bin/llama-tokenize'; VOCAB = ROOT / 'weights-p2e/B1n.gguf'   # same tokenizer in the three files (checked by the run)
text = lambda c: '\n'.join(x['text'] for x in c) if isinstance(c, list) else str(c)

def turns(f):
    """Yield (history, recorded target) for every assistant turn of a session, while the session stays replayable: only Qwen 3.8 27B turns,
    text only (no image), no compaction, no context edit, no injected message, every earlier assistant turn finished normally."""
    hist = []; nuser = 0
    for ln, line in enumerate(open(f, errors='replace')):
        try: o = json.loads(line)
        except Exception: return
        t = o.get('type')
        if t in ('compaction', 'context_edit', 'custom_message', 'custom'): return
        if t != 'message': continue
        m = o['message']; r = m.get('role'); c = m.get('content')
        if r not in ('user', 'assistant', 'toolResult') or not isinstance(c, list): return
        if any(x.get('type') not in ('text', 'thinking', 'toolCall') for x in c): return
        if r == 'user': nuser += 1; hist.append({'role': 'user', 'content': text(c)})
        elif r == 'toolResult': hist.append({'role': 'tool', 'content': text(c)})
        else:
            if m.get('model') not in MODELS or m.get('stopReason') not in ('toolUse', 'stop'): return
            th = '\n'.join(x['thinking'] for x in c if x['type'] == 'thinking'); calls = [x for x in c if x['type'] == 'toolCall']
            if any(not isinstance(x.get('arguments'), dict) for x in calls): return
            u = m.get('usage') or {}
            if nuser and len(hist) > 1:   # not a first turn (P2j covers those)
                yield list(hist), {'file': str(Path(f).relative_to(SESS)), 'line': ln, 'wait': len(WAIT.findall(th)), 'think_chars': len(th), 'output_tokens': u.get('output'),
                                   'recorded_context_tokens': (u.get('input') or 0) + (u.get('cacheRead') or 0), 'history_messages': len(hist),
                                   'tools': [x['name'] for x in calls], 'after': hist[-1]['role']}
            hist.append({'role': 'assistant', 'content': text([x for x in c if x['type'] == 'text']), 'reasoning_content': th,
                         'tool_calls': [{'type': 'function', 'function': {'name': x['name'], 'arguments': x['arguments']}} for x in calls]})

env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.globals['raise_exception'] = lambda m: (_ for _ in ()).throw(ValueError(m))
env.filters['tojson'] = lambda v, indent=None: json.dumps(v, ensure_ascii=False)   # as llama-server renders it: no key sorting, no HTML or ASCII escaping
g = json.loads((ROOT / 'corpus/p2g/manifest.json').read_text()); SHIM = (ROOT / 'corpus/p2g-src/shim-narrative.txt').read_text()
TPL = {'none': (ROOT / 'corpus/technical-chat-template.jinja').read_text(), 'narrative': (ROOT / g['templates']['narrative']['file']).read_text()}
assert sha(TPL['narrative'].encode()) == g['templates']['narrative']['sha256'] and sha(TPL['none'].encode()) == g['base_template_sha256']
CCT = (ROOT / 'corpus/p2i-src/concept-embedded-template.jinja').read_text()
REASON = 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.'
req = json.loads((ROOT / 'corpus/a1c/capture/request-stock.json').read_text()); SYS = req['messages'][0]; kw = req.get('chat_template_kwargs', {}); assert kw == {'preserve_thinking': True}
def render(v, hist):
    a = dict(messages=[SYS, *hist], tools=req['tools'], add_generation_prompt=True, enable_thinking=True, reasoning_effort='xhigh', **kw)
    out = env.from_string(TPL[v]).render(**a); ref = env.from_string(TPL['none']).render(**a)
    assert env.from_string(CCT).render(**a) == ref and ref.startswith('<|im_start|>system\n' + REASON) and ref.endswith('<|im_start|>assistant\n<think>\n')
    for m in hist:   # every earlier think and every tool result is in the prompt verbatim
        if m['role'] == 'assistant' and m['reasoning_content'].strip(): assert m['reasoning_content'].strip() in ref, 'an earlier think is not rendered'
        if m['role'] == 'tool' and m['content'].strip(): assert m['content'].strip() in ref, 'a tool result is not rendered'
    if v != 'none': assert out == ref.replace(REASON, REASON + '\n\n' + SHIM, 1) and out != ref
    return out
def server_check():
    """The local rendering must equal, byte for byte, what llama-server (CPU only, --jinja, production template, /apply-template, 2026-11-15)
    rendered for this request: system prompt, tools, a tool call with nested non-ASCII arguments, a tool result."""
    msgs = [{'role': 'user', 'content': 'hé'}, {'role': 'assistant', 'content': '', 'reasoning_content': 't', 'tool_calls': [{'type': 'function', 'function': {
            'name': 'edit', 'arguments': {'path': '/a', 'edits': [{'oldText': "l'été <b> & c", 'newText': 'é'}]}}}]}, {'role': 'tool', 'content': 'ok'}]
    assert render('none', msgs) == (ROOT / 'corpus/p2k-src/server-render-check.txt').read_text(), 'local rendering differs from the server rendering'
server_check()
def ntok(path):
    o = subprocess.check_output([TOKENIZE, '-m', str(VOCAB), '-f', str(path), '--show-count', '--log-disable'], stderr=subprocess.DEVNULL)   # bytes: token pieces are not valid UTF-8
    return int(re.search(rb'Total number of tokens: (\d+)', o).group(1))

# Rule: per replayable session, the turn (not the first) whose recorded think has the most "wait" (ties: the earliest), kept if it has >= 5.
# Sessions sorted by that count, most first (ties: file name); taken in order while the rendered prompt fits the context, until 20.
SEEDS = [63001, 63002]; LEGS = [('XL', 'none'), ('CC', 'none'), ('B1n', 'narrative')]; cells = []   # B1n + narrative = the DAX-v1 candidate
best = {}; n_turns = 0
for f in sorted(glob.glob(str(SESS / '*/*.jsonl'))):
    for hist, t in turns(f):
        n_turns += 1
        if t['wait'] >= MIN_WAIT and (f not in best or t['wait'] > best[f][1]['wait']): best[f] = (hist, t)
order = sorted(best.values(), key=lambda x: (-x[1]['wait'], x[1]['file']))
C.mkdir(); prompts = {}; sel = []; skipped = []; tmp = C / '_probe.txt'
for hist, t in order:
    if len(sel) == N: break
    try: r = {v: render(v, hist) for v in TPL}
    except (ValueError, AssertionError) as e: skipped.append({'file': t['file'], 'line': t['line'], 'why': f'render: {e}'}); continue
    tmp.write_text(r['narrative']); n = ntok(tmp)
    if n > MAX_PROMPT: skipped.append({'file': t['file'], 'line': t['line'], 'why': f'prompt {n} tokens > {MAX_PROMPT}'}); continue
    t['id'] = f'M{len(sel):02d}'; t['prompt_tokens_estimate'] = n; sel.append(t)
    for v in sorted({v for _, v in LEGS}):
        p = C / f"{t['id']}__{v}.txt"; p.write_text(r[v]); prompts[f"{t['id']}__{v}"] = {'file': str(p.relative_to(ROOT)), 'sha256': sha(p.read_bytes())}
tmp.unlink(); assert len(sel) == N, f'only {len(sel)} sessions match the rule'
for arm, v in LEGS:
    for t in sel: cells.append({'cell': t['id'], 'pid': f"{t['id']}__{v}", 'kind': 'mid', 'arm': arm, 'variant': v, 'task': t['id'], 'seeds': SEEDS, 'n_predict': CAP})
man = {'schema': 1, 'protocol': 'PROTOCOL-P2K-LOOPS.md', 'prompts': prompts, 'cells': cells, 'arc0': [], 'arc0_arms': [], 'letter_ids': {'A': 32, 'B': 33, 'C': 34, 'D': 35},
       'arms': ['XL', 'CC', 'B1n'], 'legs': LEGS, 'ctx': CTX, 'selection': sel, 'skipped': skipped, 'sessions_matching_rule': len(order), 'replayable_turns_scanned': n_turns,
       'rule': {'models': MODELS, 'min_wait': MIN_WAIT, 'n': N, 'max_prompt_tokens': MAX_PROMPT, 'cap': CAP}}
(C / 'manifest.json').write_text(json.dumps(man, indent=1, ensure_ascii=False))
print(len(prompts), 'prompts;', sum(len(c['seeds']) for c in cells), 'draws;', len(order), 'sessions match;', len(skipped), 'skipped;', n_turns, 'turns scanned')
for t in sel: print(t['id'], 'wait', t['wait'], 'think', t['think_chars'], 'out', t['output_tokens'], 'prompt', t['prompt_tokens_estimate'], 'recorded ctx', t['recorded_context_tokens'], 'msgs', t['history_messages'], 'after', t['after'], t['tools'][:2])
for s in skipped: print('skipped', s['why'][:90])
