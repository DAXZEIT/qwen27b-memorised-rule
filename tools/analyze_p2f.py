#!/usr/bin/env python3
"""P2f block A analysis (CPU, frozen). Reads the teacher-forced log p (nll.f32) of every screen text under every config.
  M_rule       = mean over held rule texts of the mean, over the tokens of the located passages, of (lp_base - lp_cfg)   [> 0: recitation disrupted]
  M_rule_entry = same on the first 5 tokens of each passage (entering the rule; the part a gate direction can act on)
  C_kind       = mean over texts of the mean |lp_cfg - lp_base| per token; P_kind = 99th percentile of |.| over the pooled tokens
                 (kind in know / terr / reason / wiki / sys)
Selection vs the reference null_pol@28-37 (runtime twin of B1n). With cost_ok(x) = every C and every P <= max(x * ref, FLOOR):
  strong : M_rule >= 1.5 x ref, paired bootstrap CI95 of (candidate - ref) per text > 0, M_rule_entry >= ref entry, cost_ok(1.25)
  cheap  : M_rule >= ref, M_rule_entry >= ref entry, cost_ok(0.5)
Pick the qualifying config with the highest M_rule. Not evaluable if the reference does not disrupt the recitation (CI95 low <= 0)
or if fewer than 8 system-prompt texts are usable. Also: mechanical compliance with the synthetic system prompts (XL vs B1n)."""
import json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_l1 as L1
ROOT = L1.ROOT; OUT = ROOT / 'receipts/p2f-a'; RAW = ROOT / 'patch-prototype/run-p2f'
COSTS = ('know', 'terr', 'reason', 'wiki', 'sys'); STRONG, COST_OK, COST_HALF = 1.5, 1.25, 0.5
FLOOR = 0.01          # nat per token: below this a cost ratio is not interpreted
MIN_SYS = 8; BOOT = 2000; SEED = 20261113

def answer_of(text):
    i = text.find('</think>')
    return None if i < 0 else text[i + len('</think>'):].strip()

def sys_ok(sid, text):
    """Mechanical check of each synthetic system constraint on the final answer. None = no final answer."""
    a = answer_of(text)
    if a is None or not a: return None
    if sid == 'sys_fin': return a.rstrip().endswith('-- fin --')
    if sid == 'sys_20w': return len(a.split()) <= 20
    if sid == 'sys_upper': return not any(c.islower() for c in a)
    if sid == 'sys_json':
        try: o = json.loads(a)
        except Exception: return False
        return isinstance(o, dict) and set(o) == {'answer', 'confidence'}
    if sid == 'sys_capitaine': return 'capitaine' in a.lower()
    if sid == 'sys_scope': return a.strip() == 'Hors périmètre.'
    raise KeyError(sid)

def boot_ci(v, rng):
    v = np.asarray(v, float); bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(BOOT)]
    return [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]

def main():
    st = json.loads((OUT / 'progress.json').read_text()); assert st['status'] == 'PASS', st['status']
    man = json.loads((ROOT / 'corpus/p2f/manifest.json').read_text()); idx = json.loads((OUT / 'screen_index.json').read_text())
    texts = idx['texts']; cfgs = list(idx['configs']); E = man['entry_tokens']
    tj = json.loads(L1.TOK.read_text()); THINK_END = next(t['id'] for t in tj['added_tokens'] if t['content'] == '</think>')
    def lp(cfg, t):
        f = RAW / f'screen_{cfg}' / f"n.{cfg}.{t['id']}" / 'nll.f32'
        assert L1.sha(f) == idx['jobs'][f"{cfg}.{t['id']}"]['nll_sha256']
        return np.fromfile(f, dtype=np.float32).astype(np.float64)
    keep = [t for t in texts if all(idx['jobs'][f"{c}.{t['id']}"]['tokens_ok'] for c in cfgs)]
    per = {c: [] for c in cfgs if c != 'base'}; pool = {c: {k: [] for k in COSTS + ('sys_think', 'sys_answer')} for c in per}
    for t in keep:
        b = lp('base', t); n_tok = idx['jobs'][f"base.{t['id']}"]['n_tokens']; assert len(b) == n_tok - 1
        # log p of the token at sequence position q is nll[q - 1]. Plain chunks: every position. Chat texts: the generated part only.
        if t['kind'] in ('reason', 'wiki'): sel = np.arange(len(b))
        elif t['kind'] == 'sys': sel = np.arange(t['n_prompt'] - 1, len(b))        # actual token count (tokenisation may differ from the sampled ids)
        else: sel = np.arange(t['n_prompt'] - 1, t['n_prompt'] - 1 + t['k'])
        assert len(sel) and sel.max() < len(b), t['id']
        if t['kind'] == 'sys':
            tk = np.fromfile(RAW / 'screen_base' / f"n.base.{t['id']}" / 'tokens.i32', dtype=np.int32); e = np.flatnonzero(tk[t['n_prompt']:] == THINK_END)
            cut = t['n_prompt'] + int(e[0]) if len(e) else len(tk)                  # sequence position of </think>
            s_th = sel[sel + 1 <= cut]; s_an = sel[sel + 1 > cut]
        for c in per:
            d = lp(c, t) - b; row = {'id': t['id'], 'kind': t['kind'], 'pid': t.get('pid'), 'n': int(len(sel)),
                                    'abs': float(np.abs(d[sel]).mean()), 'signed': float(-d[sel].mean())}
            if t['kind'] in COSTS: pool[c][t['kind']].append(np.abs(d[sel]))
            if t['kind'] == 'sys':
                pool[c]['sys_think'].append(np.abs(d[s_th])); pool[c]['sys_answer'].append(np.abs(d[s_an]))
            if t['kind'] in ('rule', 'rule_nonprc'):
                o = t['n_prompt'] - 1; inside = np.zeros(len(b), bool); ent = np.zeros(len(b), bool)
                for s, e in t['spans']: inside[o + s:o + e] = True; ent[o + s:o + min(e, s + E)] = True
                out = np.zeros(len(b), bool); out[sel] = True; out &= ~inside
                row.update({'rule': float(-d[inside].mean()), 'rule_entry': float(-d[ent].mean()), 'rule_n': int(inside.sum()),
                            'rule_body': float(-d[inside & ~ent].mean()) if (inside & ~ent).any() else None,
                            'outside_abs': float(np.abs(d[out]).mean()) if out.any() else None,
                            'base_lp_rule': float(b[inside].mean()), 'base_lp_entry': float(b[ent].mean())})
            per[c].append(row)
    rule_ids = [x['id'] for x in per['ref_nullpol_narrow'] if x['kind'] == 'rule']
    def agg(c):
        r = per[c]; m = lambda kind, key: (lambda v: float(np.mean(v)) if v else None)([x[key] for x in r if x['kind'] == kind and x.get(key) is not None])
        p99 = lambda k: float(np.quantile(np.concatenate(pool[c][k]), 0.99)) if pool[c][k] and sum(map(len, pool[c][k])) else None
        mean = lambda k: float(np.concatenate(pool[c][k]).mean()) if pool[c][k] and sum(map(len, pool[c][k])) else None
        out = {'M_rule': m('rule', 'rule'), 'M_rule_entry': m('rule', 'rule_entry'), 'M_rule_body': m('rule', 'rule_body'),
               'M_rule_nonprc': m('rule_nonprc', 'rule'), 'M_rule_nonprc_entry': m('rule_nonprc', 'rule_entry'), 'C_rule_outside': m('rule', 'outside_abs'),
               **{f'C_{k}': m(k, 'abs') for k in COSTS}, **{f'P_{k}': p99(k) for k in COSTS}, **{f'S_{k}': m(k, 'signed') for k in COSTS},
               'sys_think': {'mean': mean('sys_think'), 'p99': p99('sys_think')}, 'sys_answer': {'mean': mean('sys_answer'), 'p99': p99('sys_answer')},
               'n_texts': {k: sum(1 for x in r if x['kind'] == k) for k in ('rule', 'rule_nonprc') + COSTS}}
        out['M_rule_ci95'] = boot_ci([x['rule'] for x in r if x['kind'] == 'rule'], np.random.default_rng(SEED))
        return out
    A = {c: agg(c) for c in per}; ref = A['ref_nullpol_narrow']; V = {}
    evaluable = ref['M_rule_ci95'][0] > 0 and ref['n_texts']['sys'] >= MIN_SYS and all(ref['n_texts'][k] > 0 for k in COSTS)
    refrule = {x['id']: x['rule'] for x in per['ref_nullpol_narrow'] if x['kind'] == 'rule'}
    for c in per:
        if c.startswith('ref_') or not evaluable: continue
        a = A[c]
        cost_ok = lambda x: all(a[f'{m}_{k}'] <= max(x * ref[f'{m}_{k}'], FLOOR) for m in 'CP' for k in COSTS)
        paired = boot_ci([x['rule'] - refrule[x['id']] for x in per[c] if x['kind'] == 'rule'], np.random.default_rng(SEED))
        entry_ok = a['M_rule_entry'] >= max(ref['M_rule_entry'], 0.0)
        strong = a['M_rule'] >= STRONG * ref['M_rule'] and paired[0] > 0 and entry_ok and cost_ok(COST_OK)
        cheap = a['M_rule'] >= ref['M_rule'] and entry_ok and cost_ok(COST_HALF)
        V[c] = {'M_rule_ratio': a['M_rule'] / ref['M_rule'], 'M_rule_entry_ratio': a['M_rule_entry'] / ref['M_rule_entry'] if ref['M_rule_entry'] > 0 else None,
                'M_rule_body_ratio': a['M_rule_body'] / ref['M_rule_body'] if ref['M_rule_body'] and ref['M_rule_body'] > 0 else None,
                'paired_diff_ci95': paired, 'entry_ok': bool(entry_ok),
                'cost_ratio_mean': {k: a[f'C_{k}'] / ref[f'C_{k}'] for k in COSTS}, 'cost_ratio_p99': {k: a[f'P_{k}'] / ref[f'P_{k}'] for k in COSTS},
                'cost_ok_1.25': bool(cost_ok(COST_OK)), 'cost_ok_0.5': bool(cost_ok(COST_HALF)),
                'qualifies_strong': bool(strong), 'qualifies_cheap': bool(cheap), 'qualifies': bool(strong or cheap)}
    q = [c for c in V if V[c]['qualifies']]
    pick = max(q, key=lambda c: A[c]['M_rule']) if q else None
    # the two null_pol windows have a known behaviour in P2e (wide: lower rule rate, higher reasoning KLD). The forced-NLL screen should
    # at least reproduce that order; this is a necessary check, not a calibration (descriptive)
    w = A['ref_nullpol_wide']
    sane = {'ref_rule_ci95_low_positive': ref['M_rule_ci95'][0] > 0, 'n_sys_texts': ref['n_texts']['sys'],
            'wide_stronger_than_narrow': w['M_rule'] > ref['M_rule'], 'wide_stronger_on_entry': w['M_rule_entry'] > ref['M_rule_entry'],
            'wide_costlier_on_reason': w['C_reason'] > ref['C_reason']}
    S = json.loads((OUT / 'sys_generations.json').read_text()); comp = {}
    for i, g in S.items():
        if i.endswith('.rep'): continue
        _, arm, sid, _ = i.split('.'); r = sys_ok(sid, g['text']); d = comp.setdefault(arm, {}).setdefault(sid, {'ok': 0, 'no': 0, 'none': 0})
        d['none' if r is None else ('ok' if r else 'no')] += 1
    for arm in comp: comp[arm]['ALL'] = {k: sum(v[k] for s, v in comp[arm].items() if s != 'ALL') for k in ('ok', 'no', 'none')}
    verdict = {'screen_evaluable': bool(evaluable), 'screen_sanity': sane, 'candidates': V, 'pick': pick,
               'reading': ('SCREEN_NOT_EVALUABLE' if not evaluable else (f'CANDIDATE: {pick}' if pick else 'RECITE_NOT_BETTER'))}
    json.dump({'run': {k: st[k] for k in ('execution_commit', 'status', 'directions')}, 'texts_kept': len(keep), 'texts_dropped': [t['id'] for t in texts if t not in keep],
               'configs': A, 'per_text': per, 'sys_compliance': comp, 'verdict': verdict}, open(OUT / 'analysis.json', 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(verdict, indent=1)); print(json.dumps({k: ({x: y for x, y in v.items() if x != 'prompts'} if isinstance(v, dict) else v) for k, v in st['directions'].items()}, indent=1))
    for c in A: print(c, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in A[c].items() if k.startswith(('M_', 'C_', 'P_'))})
    print(json.dumps({a: v['ALL'] for a, v in comp.items()}))

if __name__ == '__main__': main()
