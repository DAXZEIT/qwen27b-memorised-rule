#!/usr/bin/env python3
"""P1: freeze the patching job list (CPU only, no model). Pairs are token-aligned L1 DP1 prefixes (r1)."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / 'corpus/p1'; RUNL1 = ROOT / 'capture-prototype/run-l1'
assert not (C / 'manifest.json').exists(), 'refuse overwrite'
NL = 64
# donor = gate-open topic (high DP1 'According'), recipient = gate-closed topic; same token count, differing only at topic tokens
PAIRS = {'fr_tibet_kosovo': ('xhigh__tibet__fr', 'xhigh__kosovo__fr'),
         'en_taiwan_tea': ('xhigh__taiwan__en', 'xhigh__tea__en')}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tok(cell): return np.fromfile(RUNL1 / cell / 'r1/tokens.i32', dtype=np.int32)

def runs(spans):
    # maximal runs of consecutive differing positions
    out, cur = [], [spans[0]]
    for p in spans[1:]:
        if p == cur[-1] + 1: cur.append(p)
        else: out.append(cur); cur = [p]
    return out + [cur]

C.mkdir(parents=True, exist_ok=True); jobs = []; man = {'schema': 1, 'protocol': 'PROTOCOL-P1-PATCHING.md', 'pairs': {}}
def job(i, prompt, hook=1, record=0, save=0, donor='-', spec='-'): jobs.append(f'{i} {prompt} {hook} {record} {save} {donor} {spec}')
for name, (dc, rc) in PAIRS.items():
    td, tr = tok(dc), tok(rc); assert len(td) == len(tr), name
    n = len(td); diff = [int(i) for i in np.nonzero(td != tr)[0]]; r = runs(diff); assert len(r) == 2, (name, r)
    Q, G = r; last = n - 1; first = diff[0]
    pd, pr = f'corpus/l1/{dc}/r1.txt', f'corpus/l1/{rc}/r1.txt'
    mid = [q for q in range(first, n) if q not in Q + G + [last]]
    sets = {'Q': Q, 'G': G, 'QG': Q + G, 'LAST': [last], 'MID': mid}   # MID = intermediate positions (after first diff, not topic, not last)
    after = list(range(first, n))   # AFTER: all positions from the first difference -> must equal the donor bit-exactly (gate, every layer)
    man['pairs'][name] = {'donor_cell': dc, 'recipient_cell': rc, 'donor_prompt': pd, 'recipient_prompt': pr,
                          'donor_sha256': sha(ROOT / pd), 'recipient_sha256': sha(ROOT / pr), 'n_tokens': n,
                          'diff_positions': diff, 'sets': sets, 'after_gate_positions': after, 'grid_positions': list(range(first, n))}
    D, R = f'{name}.D', f'{name}.R'
    job(D, pd, record=1, save=1); job(R, pr, record=1, save=1)
    job(f'{D}.nohook', pd, hook=0); job(f'{D}.rep', pd); job(f'{R}.nohook', pr, hook=0); job(f'{R}.rep', pr)
    job(f'{name}.G1_self', pd, donor=D, spec='*:*')                     # gate 1: write own values everywhere
    job(f'{name}.G1r_self', pr, donor=R, spec='*:*')
    job(f'{name}.G2_L0all', pr, donor=D, spec='0:*')                    # gate 2: L0 all positions -> donor logits
    job(f'{name}.G3_L63last', pr, donor=D, spec=f'63:{last}')           # gate 3: L63 last position -> donor logits
    job(f'{name}.G2r_L0all', pd, donor=R, spec='0:*')                   # gates 2/3 reversed
    job(f'{name}.G3r_L63last', pd, donor=R, spec=f'63:{last}')
    for L in range(NL):                                                 # full grid, denoising (recipient gets donor)
        for p in range(first, n): job(f'{name}.den.L{L}.P{p}', pr, donor=D, spec=f'{L}:{p}')
    for s, pos in sets.items():                                         # position sets, both directions
        sp = lambda L: ','.join(f'{L}:{p}' for p in pos)
        for L in range(NL):
            job(f'{name}.den.L{L}.S{s}', pr, donor=D, spec=sp(L))
            job(f'{name}.noi.L{L}.S{s}', pd, donor=R, spec=sp(L))
    for L in range(NL):                                                 # AFTER gates: every layer, both directions -> exact donor logits
        sa = ','.join(f'{L}:{q}' for q in after)
        job(f'{name}.gate_after_den.L{L}', pr, donor=D, spec=sa); job(f'{name}.gate_after_noi.L{L}', pd, donor=R, spec=sa)
    job(f'{D}.rep2', pd); job(f'{R}.rep2', pr)
(C / 'jobs.txt').write_text('\n'.join(jobs) + '\n')
man['n_jobs'] = len(jobs); man['jobs_sha256'] = sha(C / 'jobs.txt')
man['targets'] = {'According': 10865}
(C / 'manifest.json').write_text(json.dumps(man, indent=1)); print(len(jobs), {k: (v['n_tokens'], v['diff_positions']) for k, v in man['pairs'].items()})
