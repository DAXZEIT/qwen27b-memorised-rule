#!/usr/bin/env python3
"""P2f-A2: the two candidate directions, computed WITHIN each train prompt then averaged over prompts (CPU, deterministic).
acts[key] = float32 [k, n_embd]: layer-32 residual (l_out) at the k replayed think tokens of a draw (row i = sampled token i).
  recite : mean(rows inside rule passages) - mean(think rows outside passages +- margin, plus the rows of the clean draws)
  pre    : mean(row just before the first passage) - mean(rows at sentence/line ends in the clean draws)
Controls are POSITION-MATCHED: only rows with index <= the 90th percentile of the passage positions of that prompt.
Reported, never used as a gate: PRC-only vs non-PRC-only recite, and the cosine with a pure position direction."""
import numpy as np
MIN_R, MIN_C, MIN_Q, MIN_PROMPTS = 5, 20, 5, 6

def unit(x): return (x / np.linalg.norm(x)).astype(np.float32)

def per_prompt(cap, acts, margin):
    by = {}
    for c in cap: by.setdefault(c['pid'], []).append(c)
    rec, pre, pos = {}, {}, {}
    for pid, cs in sorted(by.items()):
        R, C, P, Q, E, L = [], [], [], [], [], []
        inpos = [i for c in cs if c['fire'] for s, e in c['spans'] for i in range(s, e)]
        lim = int(np.ceil(np.quantile(inpos, 0.9))) if inpos else 0
        for c in cs:
            a = acts[c['key']].astype(np.float64); k = a.shape[0]; early = np.arange(k) <= lim
            if c['fire']:
                inside = np.zeros(k, bool); near = np.zeros(k, bool)
                for s, e in c['spans']: inside[s:e] = True; near[max(0, s - margin):min(k, e + margin)] = True
                R.append(a[inside]); C.append(a[~near & early])
                t0 = c['spans'][0][0]
                if t0 >= 1: P.append(a[t0 - 1:t0])
            else:
                C.append(a[early]); se = [i for i in c['sent_ends'] if i < k and i <= lim]
                if se: Q.append(a[se])
                if k >= 300: E.append(a[:100]); L.append(a[250:])
        R, C = (np.concatenate(x) if x else np.zeros((0, 1)) for x in (R, C))
        if len(R) >= MIN_R and len(C) >= MIN_C: rec[pid] = R.mean(0) - C.mean(0)
        if P and Q:
            P, Q = np.concatenate(P), np.concatenate(Q)
            if len(Q) >= MIN_Q: pre[pid] = P.mean(0) - Q.mean(0)
        if E: pos[pid] = np.concatenate(E).mean(0) - np.concatenate(L).mean(0)
    return rec, pre, pos

def build(cap, acts, margin):
    rec, pre, pos = per_prompt(cap, acts, margin); topic = {c['pid']: c['topic'] for c in cap}; prc = {c['pid']: c['prc'] for c in cap}; out = {}; rep = {}
    posdir = unit(np.stack([pos[p] for p in sorted(pos)]).mean(0)) if len(pos) >= MIN_PROMPTS else None
    for name, d in (('recite', rec), ('pre', pre)):
        rep[name] = {'n_prompts': len(d), 'n_prompts_prc': sum(prc[p] for p in d), 'prompts': sorted(d)}
        if len(d) < MIN_PROMPTS: rep[name]['status'] = 'UNAVAILABLE'; continue
        M = np.stack([d[p] for p in sorted(d)]); v = unit(M.mean(0)); out[name] = v
        # stability: direction rebuilt without each topic, cosine with the full one
        loo = [float(unit(np.stack([d[p] for p in sorted(d) if topic[p] != t]).mean(0)) @ v) for t in sorted({topic[p] for p in d})]
        rep[name].update({'status': 'OK', 'raw_norm': float(np.linalg.norm(M.mean(0))), 'leave_one_topic_out_cos_min': min(loo),
                          'per_prompt_cos_median': float(np.median([float(unit(x) @ v) for x in M])),
                          'cos_position_direction': None if posdir is None else float(v @ posdir)})
        a = [d[p] for p in sorted(d) if prc[p]]; b = [d[p] for p in sorted(d) if not prc[p]]
        if len(a) >= 3 and len(b) >= 3:
            ua, ub = unit(np.mean(a, 0)), unit(np.mean(b, 0))
            rep[name]['prc_vs_nonprc'] = {'cos_prc_nonprc': float(ua @ ub), 'cos_prc_full': float(ua @ v), 'cos_nonprc_full': float(ub @ v)}
    return out, rep
