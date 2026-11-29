#!/usr/bin/env python3
"""P2k analysis. Stage 1 (mechanical): think tokens and count of the word "wait" in the think, per replayed turn. Stage 2 (only when the
audit labels exist): occurrences of "wait" labelled circular (R) by blind auditors. Thresholds are frozen with the protocol."""
import json, re, statistics as st, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_p2i as Z
ROOT = Z.ROOT; OUT = ROOT / 'receipts/p2k'; MAN = ROOT / 'corpus/p2k/manifest.json'
WAIT = re.compile(r'\bwait\b', re.I)
PAIRS = [('CC/none', 'XL/none'), ('B1n/narrative', 'XL/none')]
TRIGGER_WAIT = 2          # the grid triggers the behaviour if XL's per-turn mean count of "wait" is >= 2 on at least half the turns
BOOT, BOOT_SEED = 10000, 20261115
AGREE_MIN, KAPPA_MIN, DUP_R_MIN = 0.80, 0.60, 10   # duplicates, per occurrence, R against not R; at least 10 R in one of the two passes
P_MAX = 0.05

def think_text(r): return r['text'].split('</think>', 1)[0]

def ratio(a, b):
    """a, b: {unit: value}. Ratio of the sums a / b over the paired units, percentile bootstrap over units (95 %). SHORTER: upper bound < 1.
    LONGER: lower bound > 1. Both also need the paired exact Wilcoxon p < 0.05 (the bootstrap alone labels 7 to 9 % of null comparisons at 20
    units, the two together 4 to 5 %: simulation of the review)."""
    units = sorted(set(a) & set(b)); x = np.array([a[u] for u in units], float); y = np.array([b[u] for u in units], float)
    if len(units) < 5 or y.sum() == 0: return {'n_units': len(units), 'reading': 'NO_CLEAR_DIFFERENCE', 'note': 'fewer than 5 paired units or zero denominator'}
    rng = np.random.default_rng(BOOT_SEED); idx = rng.integers(0, len(units), (BOOT, len(units))); sy = y[idx].sum(1); ok = sy > 0
    bs = x[idx].sum(1)[ok] / sy[ok]; lo, hi = (float(v) for v in np.percentile(bs, [2.5, 97.5])); p, how = Z.wtest(list(x), list(y))
    return {'n_units': len(units), 'sum_a': float(x.sum()), 'sum_b': float(y.sum()), 'sum_ratio': round(float(x.sum() / y.sum()), 3), 'ci95': [round(lo, 3), round(hi, 3)],
            'units_a_lower': int((x < y).sum()), 'units_a_higher': int((x > y).sum()), 'wilcoxon_p': round(p, 4), 'wilcoxon_method': how,
            'reading': 'SHORTER' if hi < 1 and p < P_MAX else 'LONGER' if lo > 1 and p < P_MAX else 'NO_CLEAR_DIFFERENCE'}

def kappa(pairs):
    n = len(pairs); po = sum(a == b for a, b in pairs) / n; pa = sum(a for a, _ in pairs) / n; pb = sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb); return po, (po - pe) / (1 - pe) if pe < 1 else None   # None: no R at all or only R, kappa undefined

def main():
    state = json.loads((OUT / 'progress.json').read_text()); assert state['status'] == 'PASS', f"run not PASS: {state['status']}"
    man = json.loads(MAN.read_text()); G = json.loads((OUT / 'generations.json').read_text()); te = state['special_ids']['</think>'][0]
    assert len(G) == sum(len(c['seeds']) for c in man['cells']); legs = {}
    for r in G:
        d = Z.parse(r, te); d['unit'] = r['cell']; d['seed'] = r['seed']; d['wait'] = len(WAIT.findall(think_text(r))); legs.setdefault(f"{r['model']}/{r['variant']}", []).append(d)
    res = {'legs': {}, 'pairs': {}, 'scipy': Z.scipy.__version__, 'numpy': np.__version__,
           'thresholds': {'trigger_wait': TRIGGER_WAIT, 'bootstrap': BOOT, 'bootstrap_seed': BOOT_SEED, 'agree_min': AGREE_MIN, 'kappa_min': KAPPA_MIN}}
    per = lambda xs, k: {u: st.mean(d[k] for d in xs if d['unit'] == u) for u in sorted({d['unit'] for d in xs})}
    T = {}; W = {}
    for leg, xs in legs.items():
        ok = [d for d in xs if not d['unclosed_eos']]; T[leg] = per(ok, 'think'); W[leg] = per(ok, 'wait'); acts = {}
        for d in xs: acts[d['first_action']] = acts.get(d['first_action'], 0) + 1
        res['legs'][leg] = {'n': len(xs), 'think_tokens': Z.lens([d['think'] for d in xs]), 'sampled_tokens': Z.lens([d['sampled'] for d in xs]),
                            'wait_total': sum(d['wait'] for d in xs), 'wait_per_1000_think_tokens': round(1000 * sum(d['wait'] for d in xs) / max(sum(d['think'] for d in xs), 1), 2),
                            'draws_with_wait': sum(d['wait'] > 0 for d in xs), 'wait_max': max(d['wait'] for d in xs),
                            'think_not_closed': sum(not d['closed'] for d in xs), 'unclosed_eos': sum(d['unclosed_eos'] for d in xs), 'cap': sum(d['cap'] for d in xs),
                            'first_action': dict(sorted(acts.items())), 'tool_call_first': sum(d['first_action'] not in ('text', 'think_not_closed') for d in xs),
                            'think_mean_by_unit': T[leg], 'wait_mean_by_unit': W[leg], 'units_wait_ge_trigger': sum(v >= TRIGGER_WAIT for v in W[leg].values())}
    for a, b in PAIRS:
        res['pairs'][f'{a} vs {b}'] = {'think': ratio(T[a], T[b]), 'wait': ratio(W[a], W[b]),
                                      'think_not_closed': [res['legs'][a]['think_not_closed'], res['legs'][b]['think_not_closed']],
                                      'tool_call_first': [res['legs'][a]['tool_call_first'], res['legs'][b]['tool_call_first'], res['legs'][a]['n']]}
    for a, b in PAIRS:   # a think cut at the cap is a lower bound: censoring pulls the ratio towards 1, it hides a difference and cannot create one
        cu = lambda leg: {d['unit'] for d in legs[leg] if d['cap'] and not d['closed']}
        res['pairs'][f'{a} vs {b}']['units_with_a_capped_think'] = {'a': len(cu(a)), 'b': len(cu(b)), 'either': len(cu(a) | cu(b))}
    xl = res['legs']['XL/none']; triggered = xl['units_wait_ge_trigger'] * 2 >= len(man['selection'])
    res['original_by_unit'] = {t['id']: {'wait': t.get('wait'), 'output_tokens': t.get('output_tokens')} for t in man['selection']}
    lab = OUT / 'audit/labels.json'; circ = {'available': False}
    if lab.exists():   # stage 2: {draw key "model/variant/cell/seed": [label per occurrence]}, duplicates under 'dup'
        L = json.loads(lab.read_text()); main_l, dup = L['labels'], L['dup']; key = lambda leg, d: f"{leg}/{d['unit']}/{d['seed']}"
        for leg, xs in legs.items():
            for d in xs:
                k = key(leg, d); assert (d['wait'] == 0 and k not in main_l) or len(main_l[k]) == d['wait'], f'coverage {k}'
                d['R'] = sum(x == 'R' for x in main_l.get(k, []))
        pairs = [(a == 'R', b == 'R') for k, v in dup.items() for a, b in zip(main_l[k], v)]; assert all(len(dup[k]) == len(main_l[k]) for k in dup)
        po, ka = kappa(pairs) if pairs else (None, None); dup_r = max(sum(a for a, _ in pairs), sum(b for _, b in pairs)) if pairs else 0
        usable = bool(pairs) and ka is not None and dup_r >= DUP_R_MIN and po >= AGREE_MIN and ka >= KAPPA_MIN
        circ = {'available': True, 'dup_draws': len(dup), 'dup_occurrences': len(pairs), 'dup_R_max_pass': dup_r, 'agreement_R': None if po is None else round(po, 3), 'kappa_R': None if ka is None else round(ka, 3), 'usable': usable,
                'R_given': L['R_given'], 'R_downgraded_no_antecedent': L['R_downgraded_no_antecedent'], 'R_downgraded_by_leg': L['R_downgraded_by_leg'],
                'labels_by_leg': {leg: {c: sum(x == c for d in xs for x in main_l.get(key(leg, d), [])) for c in 'CERU'} for leg, xs in legs.items()}}
        for leg in legs:   # descriptive: share of circular among the occurrences, and the count without the undetermined ones (other senses of the word)
            c = circ['labels_by_leg'][leg]; n = sum(c.values()); c.update(R_share_of_wait=round(c['R'] / n, 3) if n else None, wait_not_U=n - c['U'])
        R = {leg: per([d for d in xs if not d['unclosed_eos']], 'R') for leg, xs in legs.items()}
        for a, b in PAIRS: res['pairs'][f'{a} vs {b}']['circular'] = ratio(R[a], R[b]) if usable else {'reading': 'NOT_EVALUABLE'}
    res['circular_audit'] = circ
    def verdict(pair, name):
        p = res['pairs'][pair]
        return {'think': p['think']['reading'], 'wait': p['wait']['reading'], 'circular': p.get('circular', {}).get('reading', 'NOT_AUDITED'),
                'reading': 'NOT_TRIGGERED' if not triggered else {'SHORTER': f'{name}_THINKS_LESS', 'LONGER': f'{name}_THINKS_MORE'}.get(p['think']['reading'], f'{name}_NO_MEASURED_DIFFERENCE')}
    res['reading'] = {'scope': 'contexts selected because the original model looped on them', 'grid_triggers_wait': triggered, 'concept': verdict('CC/none vs XL/none', 'CONCEPT'), 'dax': verdict('B1n/narrative vs XL/none', 'DAX')}
    (OUT / 'analysis.json').write_text(json.dumps(res, indent=1, ensure_ascii=False)); print(json.dumps(res['reading'])); return res

if __name__ == '__main__': main()
