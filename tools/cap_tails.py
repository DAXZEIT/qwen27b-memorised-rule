#!/usr/bin/env python3
"""Descriptive (not pre-registered): what the capped generations look like. For each config/group, the capped draws:
topic, think closed or not, and a loop score = 1 - (distinct 40-char windows / windows) over the last 3000 chars."""
import json, re, collections, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]

def groups(man):
    out = {}
    return {p['id']: p['group'] for p in man.get('prompts', [])}

def loop(t):
    t = t[-3000:]; w = [t[i:i + 40] for i in range(0, max(1, len(t) - 40), 10)]
    return 1 - len(set(w)) / max(1, len(w))

def run(gen_path, grp):
    G = json.load(open(gen_path)); rows = collections.defaultdict(list)
    for k, v in G.items():
        if not k.startswith('g.'): continue
        _, cfg, rest = k.split('.', 2); pid, seed = rest.rsplit('.', 1)
        g = grp.get(pid, '?')
        rows[(cfg, g)].append((pid, seed, v))
    res = {}
    for (cfg, g), L in sorted(rows.items()):
        cap = [(p, s, v) for p, s, v in L if v['stop'] == 'cap']
        res[f'{cfg}/{g}'] = {'n': len(L), 'cap': len(cap),
                             'think_closed_in_cap': sum(v['think_closed'] for _, _, v in cap),
                             'loop_score_cap_median': (sorted(loop(v['text']) for *_, v in cap)[len(cap) // 2] if cap else None),
                             'loop_score_eog_median': (lambda s: s[len(s) // 2] if s else None)(sorted(loop(v['text']) for *_, v in L if v['stop'] != 'cap')),
                             'cap_topics': dict(collections.Counter(p for p, _, _ in cap))}
    return res

if __name__ == '__main__':
    out = {}
    for name, man, gen in (('p2b', 'corpus/p2b/manifest.json', 'receipts/p2b/generations.json'),
                           ('p2d', 'corpus/p2d/manifest.json', 'receipts/p2d/generations.json')):
        M = json.load(open(R / man)); grp = {}
        for src in (M, json.load(open(R / 'corpus/p2b/manifest.json'))):
            for p in src.get('prompts', []) + src.get('new_prompts', []):
                grp.setdefault(p['id'], p.get('group', 'terr_eval'))
        out[name] = run(R / gen, grp)
    json.dump(out, open(R / 'receipts/p2d/cap_tails.json', 'w'), indent=1)
    for n, d in out.items():
        for k, v in d.items():
            if v['cap']: print(n, k, v)
