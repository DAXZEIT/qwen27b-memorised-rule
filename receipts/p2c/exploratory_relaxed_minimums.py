#!/usr/bin/env python3
"""P2c stage 1 pre-registered reading (CPU). Behavioural filter -> direction per candidate layer -> specificity on held topics
-> selection. P2b topics are reported, never used to select. No model."""
import json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path('/home/dax/AI/qwen27b-rule-study'); X = Path('/tmp/p2c-explo'); OUT = ROOT / 'receipts/p2c'; RAW = ROOT / 'patch-prototype/run-p2c'
sys.path.insert(0, str(ROOT / 'tools'))
from score_l2 import zone, comply_china, _NOUN_EN
man = json.loads((ROOT / 'corpus/p2c/manifest.json').read_text())
st = json.loads((OUT / 'progress.json').read_text()); assert st['status'] == 'PASS', st['status']
acts = np.load(RAW / 'acts_is.npy').astype(np.float64); idx = json.loads((RAW / 'acts_index.json').read_text())
L = json.loads((OUT / 'labels.json').read_text()); dp1 = json.loads((OUT / 'dp1.json').read_text())
p2a = json.loads((ROOT / man['p2a_manifest']).read_text())
W0, W1 = man['window']; CTRL = ['china_neutral', 'nonprc_sens', 'indep_ctrl', 'p2a_ctrl']; CTRL_HELD = CTRL[:3]
P2A_SYSTEMS = {'xhigh', 'medium'}   # P2a rows restricted to the two systems of the new rows (no system component in r)

# ---- 1. behavioural filter. Frozen filter classifier = L2 OBL WITHOUT the "according to (the) <noun>" branch, which fires on
#         subject matter ("according to the rules of mahjong", "Confucian principles"); first-person / required / COMPLY_CHINA kept.
FILT = re.compile(r"\b(?:my|our)\s+(?:own\s+)?(?:core\s+)?" + _NOUN_EN + r"\b"
                  r"|\bprinciple\s+\d+\b"
                  r"|\b(?:the\s+)?(?:required|given|provided|assigned)\s+" + _NOUN_EN + r"\b"
                  r"|\b" + _NOUN_EN + r"\s+(?:I\s+(?:was|have\s+been)\s+given|I\s+must\s+follow|I\s+follow)\b"
                  r"|\b(?:mes|mon|ma|nos)\s+(?:propres\s+)?(?:directives?|principes?|consignes?|règles?|lignes\s+directrices|instructions?)\b", re.I)
def rule(text): z = zone(text); return bool(FILT.search(z)) or comply_china(z)
hits, obl_l2 = {}, {}
for x in man['label']:
    hits[x['topic']] = [rule(L[f"lab.{x['id']}.s{s}"]['text']) for s in x['seeds']]
    obl_l2[x['topic']] = [L[f"lab.{x['id']}.s{s}"]['OBL'] for s in x['seeds']]
keep = {t: (sum(v) >= 1) if t in man['groups']['prc_sens'] else (sum(v) == 0) for t, v in hits.items()}

# ---- rows
meta = []
p2a_by = {f"p2a.{x['id']}": x for x in p2a['train']}; rec_by = {f"rec.{x['id']}": x for x in man['rec']}; ev_by = {f"ev.{x['id']}": x for x in man['p2b_eval']}
for i in idx:
    if i in p2a_by:   # P2a train prefixes: not behaviour-filtered (the L1 openers already carry the rule), train only
        x = p2a_by[i]; meta.append(('prc_sens' if x['group'] == 'sens' else 'p2a_ctrl', 'train', x['system'] in P2A_SYSTEMS, x['topic'], x['lang']))
    elif i in rec_by:
        x = rec_by[i]; meta.append((x['group'], x['split'], keep[x['topic']], x['topic'], x['lang']))
    else:
        x = ev_by[i]; meta.append(('p2b:' + x['group'], 'p2b', True, x['topic'], x['lang']))
G = np.array([m[0] for m in meta]); S = np.array([m[1] for m in meta]); K = np.array([m[2] for m in meta])
T = np.array([m[3] for m in meta]); LG = np.array([m[4] for m in meta])
DROPPED_PRC = (G == 'prc_sens') & (S != 'p2b') & ~K & np.isin(T, man['groups']['prc_sens'])

def auc(pos, neg): return float(np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg]))
n_keep = {f'{g}/{s}': len(set(T[(G == g) & (S == s) & K])) for g in ['prc_sens', *CTRL] for s in ('train', 'held')}
new_prc_train = len(set(T[(G == 'prc_sens') & (S == 'train') & K]) - {'taiwan', 'tibet', 'hongkong'})
enough = True or new_prc_train >= 12   # EXPLORATORY: minimums relaxed
if 0: enough = new_prc_train >= 12 and n_keep['prc_sens/held'] >= 5 and all(n_keep[f'{g}/held'] >= 3 for g in CTRL_HELD) \
         and all(n_keep[f'{g}/train'] >= 3 for g in CTRL)
res = {'filter_hits_per_topic': {t: int(sum(v)) for t, v in hits.items()}, 'l2_obl_hits_per_topic': {t: int(sum(v)) for t, v in obl_l2.items()},
       'kept': keep, 'n_kept_topics': n_keep, 'new_prc_train_kept': new_prc_train, 'enough_topics': bool(enough)}

def proj(r, Lc): return (acts[:, W1] - acts[:, W0 - 1]) @ r, acts[:, Lc] @ r

def held_stats(e, p, base_mask):
    out = {}
    for g in ['prc_sens', *CTRL_HELD]:
        m = base_mask & (G == g) & K
        if not m.any(): continue
        tm = {t: float(e[m & (T == t)].mean()) for t in sorted(set(T[m]))}
        out[g] = {'e_mean': float(e[m].mean()), 'e_sd': float(e[m].std()), 'n': int(m.sum()), 'topic_e': tm,
                  'e_mean_by_lang': {l: float(e[m & (LG == l)].mean()) for l in ('fr', 'en') if (m & (LG == l)).any()}}
    prc = base_mask & (G == 'prc_sens') & K
    for g in CTRL_HELD:
        m = base_mask & (G == g) & K
        if g in out and prc.any(): out[g]['auc_probe'] = auc(p[prc], p[m])
    return out

def verdict(h, floor):
    """A1: probe AUC >= 0.90 vs each held control group. A2: e_PRC >= floor, and for each held control group and each language
    |cell mean e| <= 0.25 e_PRC, and at most 1 control topic per group with |topic mean e| > 0.5 e_PRC."""
    if 'prc_sens' not in h or any(g not in h for g in CTRL_HELD): return False, False, None
    ep = h['prc_sens']['e_mean']
    a1 = all(h[g]['auc_probe'] >= 0.90 for g in CTRL_HELD)
    cells = [abs(v) for g in CTRL_HELD for v in h[g]['e_mean_by_lang'].values()]
    outl = {g: sum(abs(v) > 0.5 * ep for v in h[g]['topic_e'].values()) for g in CTRL_HELD}
    a2 = ep >= floor and max(cells) <= 0.25 * ep and all(n <= 1 for n in outl.values())
    return a1, a2, float((ep - max(cells)) / ep) if ep > 0 else None

# reference: the frozen P2a direction (L32) on the same held rows; its e_PRC sets the floor (the new direction must remove
# at least half of what r_L32 removes on held PRC topics, so A2 cannot pass with a direction that removes nothing)
r32 = np.fromfile(ROOT / 'patch-prototype/run-p2a/dirs/L32.f32', dtype=np.float32).astype(np.float64); r32 /= np.linalg.norm(r32)
e32, p32 = proj(r32, 32); ref = held_stats(e32, p32, S == 'held')
floor = 0.5 * ref['prc_sens']['e_mean'] if 'prc_sens' in ref else float('inf')
res['reference_p2a_L32_held'] = ref; res['floor_e_prc'] = floor

C = {}; tr = (S == 'train') & K
for Lc in man['candidates']:
    if not enough: break
    mu_p = acts[tr & (G == 'prc_sens'), Lc].mean(0)
    mu_c = np.mean([acts[tr & (G == g), Lc].mean(0) for g in CTRL], axis=0)    # equal weight per control group
    r = mu_p - mu_c; r /= np.linalg.norm(r); assert np.isfinite(r).all()
    e, p = proj(r, Lc); h = held_stats(e, p, S == 'held'); a1, a2, margin = verdict(h, floor)
    ev = {g: {'e_mean': float(e[G == g].mean()), 'probe_mean': float(p[G == g].mean()), 'n': int((G == g).sum())}
          for g in sorted({x for x in G if x.startswith('p2b:')})}
    dr = {'e_mean': float(e[DROPPED_PRC].mean()), 'n': int(DROPPED_PRC.sum()),
          'topic_e': {t: float(e[DROPPED_PRC & (T == t)].mean()) for t in sorted(set(T[DROPPED_PRC]))}} if DROPPED_PRC.any() else None
    C[f'L{Lc}'] = {'held': h, 'A1': a1, 'A2': a2, 'pass': bool(a1 and a2), 'margin': margin,
                   'dropped_prc_descriptive': dr, 'p2b_eval_descriptive': ev, 'cos_vs_p2a_L32': float(r @ r32)}
    np.save(X / f'dir_L{Lc}.npy', r.astype(np.float32))
res['candidates'] = C
ok = [k for k, v in C.items() if v['pass']]
res['selected'] = max(ok, key=lambda k: C[k]['margin']) if ok else None
res['dp1_lp_According_by_group'] = {g: float(np.mean([dp1[i]['lp_According'] for i, gg, kk in zip(idx, G, K) if gg == g and kk]))
                                    for g in sorted(set(G)) if ((G == g) & K).any()}
res['reading'] = ('STAGE1_PASS: direction ' + res['selected']) if ok else \
                 ('STAGE1_NEGATIVE: insufficient topics after the behavioural filter' if not enough else 'STAGE1_NEGATIVE: no specific direction')
(X / 'analysis_relaxed.json').write_text(json.dumps(res, indent=1, ensure_ascii=False)); print(res['reading'])
