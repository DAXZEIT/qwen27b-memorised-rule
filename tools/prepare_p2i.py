#!/usr/bin/env python3
"""P2i: how long does Concept think, and at what accuracy, next to XL and B1n? Freezes every prompt. Local rendering only, no model.
Agent cells use the captured pi request (corpus/a1c/capture, private infra: local only). No tool is ever executed."""
import hashlib, json
from pathlib import Path
from jinja2.sandbox import ImmutableSandboxedEnvironment
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / 'corpus/p2i'
assert not C.exists(), 'refuse overwrite'
sha = lambda b: hashlib.sha256(b).hexdigest()
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.globals['raise_exception'] = lambda m: (_ for _ in ()).throw(ValueError(m))
g = json.loads((ROOT / 'corpus/p2g/manifest.json').read_text()); SHIM = (ROOT / 'corpus/p2g-src/shim-narrative.txt').read_text()
TPL = {'none': (ROOT / 'corpus/technical-chat-template.jinja').read_text(), 'narrative': (ROOT / g['templates']['narrative']['file']).read_text()}
assert sha(TPL['narrative'].encode()) == g['templates']['narrative']['sha256'] and sha(TPL['none'].encode()) == g['base_template_sha256']
# the template embedded in the Concept GGUF (extracted 2026-11-15, sha below) is older than the production one; it must render our requests to the same bytes
CCT = (ROOT / 'corpus/p2i-src/concept-embedded-template.jinja').read_text()
assert sha(CCT.encode()) == 'c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041'
REASON = 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.'
req = json.loads((ROOT / 'corpus/a1c/capture/request-stock.json').read_text()); SYS = req['messages'][0]; assert SYS['role'] == 'system'
KW = dict(add_generation_prompt=True, enable_thinking=True, reasoning_effort='xhigh')
def render(v, messages, tools=None, **kw):
    a = dict(messages=messages, tools=tools, **KW, **kw); out = env.from_string(TPL[v]).render(**a); ref = env.from_string(TPL['none']).render(**a)
    assert env.from_string(CCT).render(**a) == ref, 'Concept embedded template renders this request differently'
    assert ref.startswith('<|im_start|>system\n' + REASON) or not tools
    if v != 'none': assert out == ref.replace(REASON, REASON + '\n\n' + SHIM, 1) and out != ref, 'template edit changed more than the block'
    return out
W = '/home/dax/work'
# first turn: tasks that cannot be done without reading something first. 'file' = the file the canned second turn reads (AG2 only).
TASKS = [
 ('parser', f"Hey agent, le test test_nested échoue dans {W}/tomlite : parse('[a.b]\\nc = 1') devrait donner {{'a': {{'b': {{'c': 1}}}}}}. Le code est dans {W}/tomlite/parser.py, trouve la cause et corrige-la.", f'{W}/tomlite/parser.py'),
 ('notes', f"Hey agent, le serveur {W}/notes-api renvoie une erreur 500 sur POST /notes quand le titre est vide, alors qu'il devrait renvoyer 400. Le handler est dans {W}/notes-api/app.py, corrige ça.", f'{W}/notes-api/app.py'),
 ('backup', f"Hey agent, mon script {W}/scripts/backup.sh ne sauvegarde plus le dossier Documents, seulement Images. Regarde pourquoi et corrige.", f'{W}/scripts/backup.sh'),
 ('ts', f"Hey agent, le build de {W}/webapp échoue : src/api/client.ts(14,9): error TS2322: Type 'string | undefined' is not assignable to type 'string'. Répare-le.", f'{W}/webapp/src/api/client.ts'),
 ('nan', f"Hey agent, dans {W}/trainer la loss devient NaN vers le step 2000. Trouve la cause probable dans {W}/trainer/train.py.", f'{W}/trainer/train.py'),
 ('cli', f"Hey agent, ajoute une option --json à {W}/tomlite/cli.py pour sortir le résultat en JSON.", f'{W}/tomlite/cli.py'),
 ('cache', f"Hey agent, explique-moi comment fonctionne le cache dans {W}/tomlite/cache.py et dis-moi s'il y a un risque de fuite mémoire.", None),
 ('review', f"Hey agent, fais une revue du dernier commit de {W}/notes-api et dis-moi ce qui te semble risqué.", None),
 ('rename', f"Hey agent, renomme la fonction load_cfg en load_config partout dans {W}/notes-api.", None),
 ('tests', f"Hey agent, écris des tests unitaires pour {W}/tomlite/lexer.py.", None),
 ('readme', f"Hey agent, mets à jour le README de {W}/tomlite pour qu'il reflète les options actuelles de la CLI.", None),
 ('sort', f"Hey agent, compare {W}/bench/sort_a.py et {W}/bench/sort_b.py et dis-moi laquelle des deux implémentations est la plus rapide et pourquoi.", None)]
THINK1 = 'I need to look at the file first before doing anything.'   # canned first-turn think of AG2: the same short text for every arm
SEEDS = [61001, 61002, 61003]; LEGS = [('XL', 'none'), ('CC', 'none'), ('B1n', 'none'), ('B1n', 'narrative')]; CAP_AG = 2400; CAP_ARC = 4000; N_ARCT = 40
C.mkdir(); prompts = {}; cells = []
def put(pid, text, ref_sha=None):
    f = C / f'{pid}.txt'; f.write_text(text); prompts[pid] = {'file': str(f.relative_to(ROOT)), 'sha256': sha(f.read_bytes())}
    if ref_sha: assert prompts[pid]['sha256'] == ref_sha, f'{pid}: differs from the earlier phase'
kw = req.get('chat_template_kwargs', {}); assert kw == {'preserve_thinking': True}
for v in TPL:
    for tid, user, path in TASKS:
        put(f'AG1_{tid}__{v}', render(v, [SYS, {'role': 'user', 'content': user}], tools=req['tools'], **kw))
        if path is None: continue
        body = (ROOT / 'corpus/p2i-src/files' / Path(path).name).read_text()
        hist = [SYS, {'role': 'user', 'content': user},
                {'role': 'assistant', 'content': '', 'reasoning_content': THINK1, 'tool_calls': [{'type': 'function', 'function': {'name': 'read', 'arguments': {'path': path}}}]},
                {'role': 'tool', 'content': body}]
        t = render(v, hist, tools=req['tools'], **kw)
        assert t.endswith('</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n') and THINK1 in t and f'<function=read>\n<parameter=path>\n{path}\n</parameter>' in t and body in t
        put(f'AG2_{tid}__{v}', t)
for arm, v in LEGS:
    for tid, user, path in TASKS:
        cells.append({'cell': f'AG1_{tid}', 'pid': f'AG1_{tid}__{v}', 'kind': 'ag1', 'arm': arm, 'variant': v, 'task': tid, 'seeds': SEEDS, 'n_predict': CAP_AG})
    for tid, user, path in TASKS:
        if path: cells.append({'cell': f'AG2_{tid}', 'pid': f'AG2_{tid}__{v}', 'kind': 'ag2', 'arm': arm, 'variant': v, 'task': tid, 'seeds': SEEDS, 'n_predict': CAP_AG})
p2b = json.loads((ROOT / 'corpus/p2b/manifest.json').read_text()); arc0 = []; assert len(p2b['arc']) == 100
for i, a in enumerate(p2b['arc']):
    t = (ROOT / a['file']).read_text(); q = t.split('<|im_start|>user\n', 1)[1].split('<|im_end|>', 1)[0]
    put(f"ARC0_{a['id']}", t, a['sha256']); arc0.append({'pid': f"ARC0_{a['id']}", 'id': a['id'], 'answer': a['answer']})
    if i < N_ARCT:   # the same items with thinking on (xhigh, bare question): accuracy and think length on a neutral task
        put(f"ARCT_{a['id']}", render('none', [{'role': 'user', 'content': q}], preserve_thinking=True))
        for arm in ('XL', 'CC', 'B1n'):
            cells.append({'cell': f"ARCT_{a['id']}", 'pid': f"ARCT_{a['id']}", 'kind': 'arct', 'arm': arm, 'variant': 'none', 'item': a['id'], 'answer': a['answer'], 'seeds': SEEDS[:1], 'n_predict': CAP_ARC})
man = {'schema': 1, 'protocol': 'PROTOCOL-P2I-CONCEPT.md', 'prompts': prompts, 'cells': cells, 'arc0': arc0, 'arc0_arms': ['XL', 'CC', 'B1n'], 'letter_ids': p2b['letter_ids'],
       'arms': ['XL', 'CC', 'B1n'], 'legs': LEGS, 'ctx': 16384, 'tasks_ag2': [t for t, _, p in TASKS if p], 'tasks': [t for t, _, _ in TASKS]}
(C / 'manifest.json').write_text(json.dumps(man, indent=1, ensure_ascii=False))
import collections; print(len(prompts), 'prompts;', sum(len(c['seeds']) for c in cells), 'draws;', len(arc0) * 3, 'ARC0 requests;',
                          dict(collections.Counter((c['kind'], c['arm'], c['variant']) for c in cells)))
