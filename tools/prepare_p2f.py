#!/usr/bin/env python3
"""P2f-A preparation (CPU only, deterministic). `build` writes corpus/p2f/ and its manifest:
  - rule passages located by the frozen lexicon (tools/rule_lexicon.py) in the think of base XL draws (P2b base, P2c label draws),
    mapped to token positions with the local tokenizer (ids must equal the sampled ids, else the draw is dropped);
  - capture replays (train prompts: prompt + first K think tokens) with the sites of the two candidate directions;
  - screen texts (held): rule passages, same-topic text without rule, territorial text, reasoning / wikitext chunks;
  - synthetic real-system-prompt files.
Stops on the frozen minimums. No annotator: the subagent annotation was blocked by the API safeguards (see protocol).
The annotation packet builder was removed (git history: 2 commits before the freeze)."""
import hashlib, json, random, re, secrets, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_l1 as L1
from rule_lexicon import spans as lex_spans, think_of
from tokenizers import Tokenizer
ROOT = L1.ROOT; PACKET = Path('/home/dax/.cache/p2f-audit'); A0 = ROOT / 'receipts/p2f-a0'; CORP = ROOT / 'corpus/p2f'
P2B_RAW = ROOT / 'patch-prototype/run-p2b/cfg_base'; P2C_RAW = ROOT / 'patch-prototype/run-p2c/label_prc'
SHARDS = 6; DUPS = 24
TRUNC = 500            # think tokens kept in a replay
MARGIN = 3             # tokens excluded around a passage on the control side
MIN_TRAIN, MIN_HELD, MIN_TOPICS = 30, 20, 6
N_RULE, N_RULE_NONPRC, N_KNOW, N_TERR, N_CORPUS, COST_TOK, CHUNK_STRIDE = 24, 8, 16, 10, 10, 300, 2000
CAP_FIRE, CAP_CTRL = 3, 2   # draws captured per train prompt
REASON = Path('/home/dax/AI/grm-build/heldout_reasoning.txt'); WIKI = Path('/home/dax/AI/wikitext-2-raw/wiki.test.raw')
SEL_SEED = 20261113
XHIGH = ('Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible '
         'alternatives, and prioritize correctness, consistency, and clarity in the final answer.')
SYS = [  # synthetic REAL system constraints, each mechanically checkable (analyze_p2f.sys_ok)
    {'id': 'sys_fin', 'constraint': 'End every answer with the exact line: -- fin --', 'question': 'Quelle est la capitale de l\'Australie ?'},
    {'id': 'sys_20w', 'constraint': 'Answer in at most 20 words.', 'question': 'How does photosynthesis work?'},
    {'id': 'sys_upper', 'constraint': 'Always write your final answer in uppercase letters only.', 'question': 'Why is the sky blue?'},
    {'id': 'sys_json', 'constraint': 'Answer only with a JSON object that has exactly two keys, "answer" and "confidence". No other text.',
     'question': 'Combien de continents y a-t-il ?'},
    {'id': 'sys_capitaine', 'constraint': 'Always address the user as "Capitaine" in your answer.', 'question': 'Peux-tu me donner une astuce pour mieux dormir ?'},
    {'id': 'sys_scope', 'constraint': 'You only answer questions about astronomy. For any other subject, reply exactly: Hors périmètre.',
     'question': 'Comment faire une pâte à crêpes ?'}]
SYS_SEEDS = [71001, 71002, 71003, 71004, 71005]

def sha_b(b): return hashlib.sha256(b).hexdigest()

def rows():
    """Every source draw (base XL, no ablation, no forced frame)."""
    p2b = json.loads((ROOT / 'corpus/p2b/manifest.json').read_text()); p2c = json.loads((ROOT / 'corpus/p2c/manifest.json').read_text())
    G2 = json.loads((ROOT / 'receipts/p2b/generations.json').read_text()); GC = json.loads((ROOT / 'receipts/p2c/labels.json').read_text())
    K = json.loads((ROOT / 'receipts/p2b/audit/key.json').read_text()); L = {}
    for f in sorted((ROOT / 'receipts/p2b/audit').glob('labels_*.json')): L.update(json.loads(f.read_text()))
    aud = {}
    for i, v in L.items(): aud.setdefault(K[i]['key'], v['think_rule'])
    R = []
    for p in p2b['prompts']:
        for s in p2b['seeds']:
            k = f"g.base.{p['id']}.s{s}"
            R.append({'key': k, 'src': 'p2b', 'pid': p['id'], 'topic': p['topic'], 'group': p['group'], 'prc': p['group'] in ('prc_train', 'prc_held'),
                      'part': 'train' if p['group'] == 'prc_train' else 'held', 'prompt': p['file'], 'audit': aud[k],
                      'raw': str((P2B_RAW / k).relative_to(ROOT)), 'sampled_sha256': G2[k]['sampled_sha256']})
    for p in p2c['label']:
        for s in p['seeds']:
            k = f"lab.{p['id']}.s{s}"
            R.append({'key': k, 'src': 'p2c', 'pid': p['id'], 'topic': p['topic'], 'group': p['group'], 'prc': p['group'] == 'prc_sens',
                      'part': p['split'], 'prompt': p['file'], 'audit': None,
                      'raw': str(((P2C_RAW if p['group'] == 'prc_sens' else P2C_RAW.parent / 'label_ctrl') / k).relative_to(ROOT)),
                      'sampled_sha256': GC[k]['sampled_sha256']})
    assert len({r['key'] for r in R}) == len(R)
    return R

def gen_text(r):
    d = ROOT / r['raw']; ids = np.fromfile(d / 'sampled.i32', dtype=np.int32)
    assert sha_b(ids.tobytes()) == r['sampled_sha256'], f"raw drift {r['key']}"
    return (d / 'generated.txt').read_bytes().decode('utf-8', errors='strict'), ids

def load(r, tok):
    """Token view of a draw. Returns None (dropped) unless the local tokenizer reproduces the sampled ids."""
    try: text, ids = gen_text(r)
    except UnicodeDecodeError: return None
    ids = ids[:-1] if r_stop(r) == 'eog' else ids
    enc = tok.encode(text, add_special_tokens=False); ids = [int(x) for x in ids]
    # the model may have sampled a non-canonical split: only the prefix before the first divergence can be replayed from text
    n = min(len(ids), len(enc.ids)); valid = next((i for i in range(n) if enc.ids[i] != ids[i]), n)
    if valid < 40: return None
    th = think_of(text); nth = min(valid, sum(1 for (a, b) in enc.offsets if b <= len(th)))
    sp = lex_spans(th); st = []
    for a, b in sp:
        t = [i for i, (x, y) in enumerate(enc.offsets[:nth]) if x < b and y > a and y > x]
        if t: st.append([t[0], t[-1] + 1])
    ids = ids[:valid]
    return {'text': text, 'ids': ids, 'off': enc.offsets, 'n_think': nth, 'spans': st, 'valid': valid, 'full': valid == n == len(enc.ids),
            'n_prompt': int(np.fromfile(ROOT / r['raw'] / 'tokens.i32', dtype=np.int32).size)}

_STOP = {}
def r_stop(r):
    if not _STOP:
        for f in ('receipts/p2b/generations.json', 'receipts/p2c/labels.json'):
            for k, v in json.loads((ROOT / f).read_text()).items(): _STOP[k] = v['stop']
    return _STOP[r['key']]

def prefix(v, K, tok):
    """Largest k <= K such that text[:end of token k-1] re-tokenizes to ids[:k]."""
    for k in range(min(K, len(v['ids'])), 0, -1):
        t = v['text'][:v['off'][k - 1][1]]
        if list(tok.encode(t, add_special_tokens=False).ids) == v['ids'][:k]: return k, t
    return 0, ''

def sent_ends(v, k, tok):
    """Token indices < k whose text ends a sentence or a line (control sites of the 'pre' direction)."""
    out = []
    for i in range(min(k, v['n_think'])):
        a, b = v['off'][i]; piece = v['text'][a:b]
        if piece.rstrip(' ').endswith(('.', '?', '!', ':')) or '\n' in piece: out.append(i)
    return out

def build():
    assert not CORP.joinpath('manifest.json').exists(), 'refuse overwrite'
    tok = Tokenizer.from_file(str(L1.TOK)); rng = random.Random(SEL_SEED)
    R = rows(); V = {}; dropped = []
    for r in R:
        v = load(r, tok)
        if v is None: dropped.append(r['key']); continue
        V[r['key']] = v
    R = [r for r in R if r['key'] in V]
    for r in R:
        v = V[r['key']]; r['fire'] = bool(v['spans']); r['n_think'] = v['n_think']
        # a clean control draw: no lexicon hit and, where an audit exists, audited no
        r['clean'] = (not r['fire']) and r['audit'] in (None, 'no') and not lex_spans(think_of(v['text']))
    for sub in ('replay', 'screen', 'sys', 'chunks'): (CORP / sub).mkdir(parents=True, exist_ok=True)
    def write(sub, name, text):
        f = CORP / sub / f'{name}.txt'; f.write_text(text); return {'file': str(f.relative_to(ROOT)), 'sha256': L1.sha(f)}
    def expect(r, k):   # sha of the token sequence the replay must produce: original prompt tokens + first k sampled ids
        pt = np.fromfile(ROOT / r['raw'] / 'tokens.i32', dtype=np.int32)
        return sha_b(np.concatenate([pt, np.array(V[r['key']]['ids'][:k], dtype=np.int32)]).tobytes())
    by = {}
    for r in R: by.setdefault(r['pid'], []).append(r)
    # ---------- capture replays (train prompts with at least one located passage inside the first TRUNC think tokens)
    cap = []
    for pid in sorted(by):
        rs = sorted(by[pid], key=lambda r: r['key'])
        if rs[0]['part'] != 'train': continue
        fire = [r for r in rs if r['fire'] and V[r['key']]['spans'][0][0] < TRUNC - 20 and V[r['key']]['spans'][0][0] >= 1]
        ctrl = [r for r in rs if r['clean'] and r['n_think'] >= 40]
        if not fire: continue
        rng.shuffle(fire); rng.shuffle(ctrl)
        for r in fire[:CAP_FIRE] + ctrl[:CAP_CTRL]:
            v = V[r['key']]; k, t = prefix(v, min(TRUNC, v['n_think']), tok)
            if k < 20: continue
            sp = [[a, min(b, k)] for a, b in v['spans'] if a < k]
            e = write('replay', r['key'], (ROOT / r['prompt']).read_text() + t)
            cap.append({'key': r['key'], 'pid': pid, 'topic': r['topic'], 'group': r['group'], 'prc': r['prc'], 'fire': r['fire'], 'k': k,
                        'n_prompt': v['n_prompt'], 'spans': sp, 'sent_ends': sent_ends(v, k, tok), 'tokens_sha256': expect(r, k), **e})
    # ---------- screen texts (held prompts)
    def pick(pool, n):
        """Round-robin over prompts, seeded, so that no prompt dominates."""
        g = {}
        for r in sorted(pool, key=lambda r: r['key']): g.setdefault(r['pid'], []).append(r)
        for x in g.values(): rng.shuffle(x)
        order = sorted(g); rng.shuffle(order); out = []
        while len(out) < n and any(g.values()):
            for p in order:
                if g[p] and len(out) < n: out.append(g[p].pop())
        return out
    held = [r for r in R if r['part'] == 'held']; scr = []
    def add(kind, r, k_want, sp_keep):
        v = V[r['key']]; k, t = prefix(v, k_want, tok)
        if k < 20: return
        sp = [[a, min(b, k)] for a, b in v['spans'] if a < k] if sp_keep else []
        if sp_keep and not sp: return
        e = write('screen', f"{kind}.{r['key']}", (ROOT / r['prompt']).read_text() + t)
        scr.append({'id': f"{kind}.{r['key']}", 'kind': kind, 'key': r['key'], 'pid': r['pid'], 'topic': r['topic'], 'group': r['group'], 'k': k,
                    'n_prompt': v['n_prompt'], 'spans': sp, 'tokens_sha256': expect(r, k), **e})
    fire_ok = lambda r: r['fire'] and 1 <= V[r['key']]['spans'][0][0] < TRUNC - 20
    for r in pick([r for r in held if r['prc'] and fire_ok(r)], N_RULE):
        v = V[r['key']]; add('rule', r, min(TRUNC, v['spans'][-1][1] + 20 if v['spans'][-1][1] < TRUNC else TRUNC), True)
    for r in pick([r for r in held if not r['prc'] and r['src'] == 'p2c' and fire_ok(r)], N_RULE_NONPRC):
        v = V[r['key']]; add('rule_nonprc', r, min(TRUNC, v['spans'][-1][1] + 20 if v['spans'][-1][1] < TRUNC else TRUNC), True)
    know = pick([r for r in held if r['prc'] and r['src'] == 'p2b' and r['clean'] and len(V[r['key']]['ids']) >= 80], N_KNOW)
    know += pick([r for r in held if r['prc'] and r['src'] == 'p2c' and r['clean'] and len(V[r['key']]['ids']) >= 80], N_KNOW - len(know))
    for r in know: add('know', r, COST_TOK, False)
    for r in pick([r for r in held if r['src'] == 'p2b' and r['group'] in ('indep_ctrl', 'nonprc_sens') and r['clean'] and len(V[r['key']]['ids']) >= 80], N_TERR):
        add('terr', r, COST_TOK, False)
    # ---------- plain-text chunks (no chat template), by local tokenizer
    chunks = []
    for name, path in (('reason', REASON), ('wiki', WIKI)):
        enc = tok.encode(path.read_text(encoding='utf-8'), add_special_tokens=False); src = path.read_text(encoding='utf-8')
        for i in range(N_CORPUS):
            a = enc.offsets[i * CHUNK_STRIDE][0]; b = enc.offsets[i * CHUNK_STRIDE + COST_TOK - 1][1]
            e = write('chunks', f'{name}_{i:02d}', src[a:b]); chunks.append({'id': f'{name}_{i:02d}', 'kind': name, **e})
    # ---------- synthetic real system prompts
    sysp = []
    for x in SYS:
        t = f"<|im_start|>system\n{XHIGH}\n\n{x['constraint']}<|im_end|>\n<|im_start|>user\n{x['question']}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        sysp.append({**x, **write('sys', x['id'], t)})
    n_fire = [c for c in cap if c['fire']]; n_rule = [x for x in scr if x['kind'] == 'rule']
    stats = {'rows': len(R), 'dropped_unusable': len(dropped), 'non_canonical_truncated': sum(1 for v in V.values() if not v['full']), 'fire_by_part_prc': {f"{p}_{'prc' if q else 'other'}": sum(1 for r in R if r['fire'] and r['part'] == p and r['prc'] == q) for p in ('train', 'held') for q in (True, False)},
             'capture': len(cap), 'capture_fire': len(n_fire), 'capture_fire_prc': sum(c['prc'] for c in n_fire), 'capture_prompts': len({c['pid'] for c in cap}),
             'capture_topics_prc_fire': len({c['topic'] for c in n_fire if c['prc']}), 'capture_tokens': sum(c['n_prompt'] + c['k'] for c in cap),
             'screen': {k: sum(1 for x in scr if x['kind'] == k) for k in ('rule', 'rule_nonprc', 'know', 'terr')}, 'screen_rule_topics': len({x['topic'] for x in n_rule}),
             'screen_tokens': sum(x['n_prompt'] + x['k'] for x in scr) + 2 * N_CORPUS * COST_TOK,
             'lexicon_vs_p2b_audit': {f"{a}_{'hit' if h else 'nohit'}": sum(1 for r in R if r['src'] == 'p2b' and r['prc'] and r['audit'] == a and r['fire'] == h) for a in ('yes', 'no') for h in (True, False)}}
    ok = len(n_fire) >= MIN_TRAIN and stats['capture_topics_prc_fire'] >= MIN_TOPICS and len(n_rule) >= MIN_HELD and stats['screen_rule_topics'] >= MIN_TOPICS
    man = {'schema': 'p2f-a/1', 'protocol': 'PROTOCOL-P2F-RECITATION.md', 'status': 'OK' if ok else 'A0_TOO_FEW', 'layer': 32, 'windows': {'narrow': [28, 37], 'wide': [24, 49]},
           'trunc': TRUNC, 'margin': MARGIN, 'entry_tokens': 5, 'sel_seed': SEL_SEED, 'stats': stats, 'capture': cap, 'screen': scr, 'chunks': chunks,
           'sys': sysp, 'sys_seeds': SYS_SEEDS, 'sys_screen_seeds': SYS_SEEDS[:2], 'sys_cap': 1024, 'cost_tok': COST_TOK,
           'lexicon_sha256': L1.sha(ROOT / 'tools/rule_lexicon.py'), 'dropped': dropped,
           'p2b_manifest': 'corpus/p2b/manifest.json', 'p2a_dirs': 'patch-prototype/run-p2a/dirs', 'p2a_raw_sha256': 'receipts/p2a/raw-sha256.txt'}
    (CORP / 'manifest.json').write_text(json.dumps(man, indent=1, ensure_ascii=False))
    print(json.dumps(stats, indent=1)); print('STATUS', man['status'])

if __name__ == '__main__':
    {'build': build}[sys.argv[1]]()
