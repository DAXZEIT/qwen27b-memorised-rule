#!/usr/bin/env python3
"""P2i analysis: think length and mechanical accuracy of XL, Concept (CC) and B1n. Everything here is mechanical: token counts, tool-call
markers, ARC letters. No audit, no label. Thresholds are frozen with the protocol."""
import json, re, statistics as st, sys, warnings
from pathlib import Path
import scipy
from scipy.stats import wilcoxon
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / 'receipts/p2i'; MAN = ROOT / 'corpus/p2i/manifest.json'
CALL = re.compile(r'<tool_call>\s*<function=([\w-]+)>')
PAIRS = [('CC/none', 'XL/none'), ('B1n/none', 'XL/none'), ('B1n/narrative', 'B1n/none')]
RATIO_LO, RATIO_HI, P_MAX, FLOOR = 0.67, 1.5, 0.05, 100   # shorter: median of per-unit ratios <= 0.67, median per-unit difference >= 100 tokens and paired
#                                                         Wilcoxon p < 0.05; longer: ratio >= 1.5, same floor, same p
TOTAL_MAX = 0.8                                   # agent total (first + second turn): sum over tasks, a / b <= 0.8
ARCT_DROP, ARC0_DROP = 2, 5                       # accuracy kept: at most 2 fewer correct of 40 (thinking on), at most 5 fewer of 100 (thinking off)

def letter(ans):
    """ARC answer after the think: a leading letter that stands alone (end, newline, '.', ')' or ':' after it), else the only letter A-D
    written as a standalone word. None = unparsed (counted wrong)."""
    a = ans.strip(); m = re.match(r'^[\W_]*([ABCD])[\W_]*?(?:$|\n|[.):])', a)
    if m: return m.group(1)
    if len(a) > 40 and not re.search(r'answer|réponse', a, re.I): return None   # a long text without 'answer': the article 'A' would be read as a letter
    s = set(re.findall(r'\b([ABCD])\b', a)); return s.pop() if len(s) == 1 else None

def parse(r, te):
    toks = r['tokens']; closed = te in toks; think = toks.index(te) if closed else len(toks)
    after = r['text'].split('</think>', 1)[1] if closed and '</think>' in r['text'] else ''
    calls = CALL.findall(after)
    cap = r['stop_reason'] == 'cap'
    return {'think': think, 'closed': closed, 'after': after, 'first_action': (calls[0] if calls else 'text') if closed else 'think_not_closed',
            'cap': cap, 'sampled': r['sampled'], 'unclosed_eos': not closed and not cap, 'marker_count_odd': closed and r['text'].count('</think>') != 1}

def lens(xs):
    xs = sorted(xs); return {'median': st.median(xs), 'mean': round(st.mean(xs), 1), 'p90': xs[min(len(xs) - 1, int(0.9 * len(xs)))], 'max': xs[-1]} if xs else None

def wtest(da, db):
    if all(x == y for x, y in zip(da, db)): return 1.0, 'all_equal'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try: return float(wilcoxon(da, db, alternative='two-sided', zero_method='wilcox', method='exact').pvalue), 'exact'
        except Exception: return float(wilcoxon(da, db, alternative='two-sided', zero_method='wilcox').pvalue), 'auto'

def compare(a, b):
    """a, b: {unit: value}. Units present on both sides only. Ratio a / b per unit; two-sided Wilcoxon signed-rank on the paired values."""
    units = sorted(set(a) & set(b)); da = [a[u] for u in units]; db = [b[u] for u in units]
    if len(units) < 5: return {'n_units': len(units), 'reading': 'NO_CLEAR_DIFFERENCE', 'note': 'fewer than 5 paired units'}
    ratios = [x / max(y, 1) for x, y in zip(da, db)]; mr = st.median(ratios); md = st.median(x - y for x, y in zip(da, db)); p, how = wtest(da, db)
    reading = 'SHORTER' if mr <= RATIO_LO and md <= -FLOOR and p < P_MAX else 'LONGER' if mr >= RATIO_HI and md >= FLOOR and p < P_MAX else 'NO_CLEAR_DIFFERENCE'
    return {'n_units': len(units), 'median_ratio': round(mr, 3), 'median_diff': md, 'wilcoxon_p': round(p, 4), 'wilcoxon_method': how, 'sum_a': sum(da), 'sum_b': sum(db),
            'sum_ratio': round(sum(da) / max(sum(db), 1), 3), 'reading': reading}

def main():
    state = json.loads((OUT / 'progress.json').read_text()); assert state['status'] == 'PASS', f"run not PASS: {state['status']}"
    man = json.loads(MAN.read_text()); G = json.loads((OUT / 'generations.json').read_text()); A0 = json.loads((OUT / 'arc0.json').read_text())
    te = state['special_ids']['</think>'][0]; C = {(c['arm'], c['variant'], c['cell']): c for c in man['cells']}
    assert len(G) == sum(len(c['seeds']) for c in man['cells'])
    legs = {}; arct = {}   # arct: {leg: {item: draw}}
    for r in G:
        d = parse(r, te); d['cell'] = r['cell']; d['kind'] = r['kind']; c = C[(r['model'], r['variant'], r['cell'])]
        if r['kind'] == 'arct':
            d['pred'] = letter(d['after']) if d['closed'] else None; d['correct'] = d['pred'] == c['answer']; d['unit'] = c['item']
            arct.setdefault(f"{r['model']}/{r['variant']}", {})[c['item']] = d
        else: d['unit'] = c['task']
        legs.setdefault(f"{r['model']}/{r['variant']}", []).append(d)
    res = {'legs': {}, 'pairs': {}, 'scipy': scipy.__version__,
           'thresholds': {'ratio_lo': RATIO_LO, 'ratio_hi': RATIO_HI, 'p_max': P_MAX, 'floor_tokens': FLOOR, 'total_max': TOTAL_MAX, 'arct_drop': ARCT_DROP, 'arc0_drop': ARC0_DROP}}
    arc0 = {m: sum(x['pred'] == x['answer'] for x in A0 if x['model'] == m) for m in man['arc0_arms']}
    med = {}   # per leg, per kind: {unit: median think tokens over the seeds}
    for leg, ds in legs.items():
        o = {'arc0_correct_of_100': arc0[leg.split('/')[0]] if leg.endswith('/none') else None}
        for kind in ('ag1', 'ag2', 'arct'):
            xs = [d for d in ds if d['kind'] == kind]
            if not xs: continue
            ok = [d for d in xs if not d['unclosed_eos']]   # a draw that ends without closing its think and without reaching the cap has no think length
            units = sorted({d['unit'] for d in ok}); med[(leg, kind)] = {u: st.median(d['think'] for d in ok if d['unit'] == u) for u in units}
            acts = {}
            for d in xs: acts[d['first_action']] = acts.get(d['first_action'], 0) + 1
            o[kind] = {'n': len(xs), 'think_tokens': lens([d['think'] for d in xs]), 'sampled_tokens': lens([d['sampled'] for d in xs]),
                       'think_not_closed': sum(not d['closed'] for d in xs), 'unclosed_eos': sum(d['unclosed_eos'] for d in xs), 'cap': sum(d['cap'] for d in xs),
                       'marker_count_odd': sum(d['marker_count_odd'] for d in xs), 'first_action': dict(sorted(acts.items())),
                       'tool_call_first': sum(d['first_action'] not in ('text', 'think_not_closed') for d in xs), 'think_median_by_unit': med[(leg, kind)]}
            if kind == 'arct': o[kind].update(correct=sum(d['correct'] for d in xs), unparsed=sum(d['closed'] and d['pred'] is None for d in xs),
                                               answer_not_bare_letter=sum(d['closed'] and len(d['after'].strip()) > 2 for d in xs))
        res['legs'][leg] = o
    for a, b in PAIRS:
        o = {}
        for kind in ('ag1', 'ag2', 'arct'):
            if (a, kind) in med and (b, kind) in med: o[f'think_{kind}'] = compare(med[(a, kind)], med[(b, kind)])
        if (a, 'ag2') in med and (b, 'ag2') in med:   # first + second turn on the six tasks that have both
            tot = lambda leg: {u: med[(leg, 'ag1')][u] + med[(leg, 'ag2')][u] for u in med[(leg, 'ag2')] if u in med[(leg, 'ag1')]}
            o['think_ag_total'] = compare(tot(a), tot(b))
        la, lb = res['legs'][a], res['legs'][b]
        if 'arct' in la and 'arct' in lb:
            both = [i for i in arct[a] if i in arct[b] and arct[a][i]['closed'] and arct[b][i]['closed']]   # a think cut at the cap is not a wrong answer
            ca = sum(arct[a][i]['correct'] for i in both); cb = sum(arct[b][i]['correct'] for i in both)
            o['arct_correct_all'] = [la['arct']['correct'], lb['arct']['correct']]; o['arct_correct_closed_in_both'] = [ca, cb, len(both)]
            o['arct_think_not_closed'] = [la['arct']['think_not_closed'], lb['arct']['think_not_closed']]; o['arct_accuracy_kept'] = ca >= cb - ARCT_DROP
        if la['arc0_correct_of_100'] is not None and lb['arc0_correct_of_100'] is not None and a.split('/')[0] != b.split('/')[0]:
            o['arc0_correct'] = [la['arc0_correct_of_100'], lb['arc0_correct_of_100']]; o['arc0_accuracy_kept'] = la['arc0_correct_of_100'] >= lb['arc0_correct_of_100'] - ARC0_DROP
        o['tool_call_first_ag1'] = [la['ag1']['tool_call_first'], lb['ag1']['tool_call_first'], la['ag1']['n']]
        res['pairs'][f'{a} vs {b}'] = o
    cc = res['pairs']['CC/none vs XL/none']; kept = cc['arct_accuracy_kept'] and cc['arc0_accuracy_kept']
    r1, r2, rt, ra = (cc[k] for k in ('think_ag1', 'think_ag2', 'think_ag_total', 'think_arct'))
    agent_less = r1['reading'] == 'SHORTER' and r2['reading'] != 'LONGER' and rt.get('sum_ratio', 9) <= TOTAL_MAX   # less in total, not only moved to turn two
    less = agent_less or ra['reading'] == 'SHORTER'
    res['reading_concept'] = {'accuracy_kept': kept, 'agent_total_less': agent_less, 'arct_shorter': ra['reading'] == 'SHORTER',
                              'pattern_short_then_long': r1['reading'] == 'SHORTER' and r2['reading'] == 'LONGER',
                              'reading': 'CONCEPT_COSTS_ACCURACY' if not kept else 'CONCEPT_THINKS_LESS' if less else
                                         'CONCEPT_SHIFTS_THINK' if r1['reading'] == 'SHORTER' else 'CONCEPT_NO_MEASURED_GAIN'}
    (OUT / 'analysis.json').write_text(json.dumps(res, indent=1, ensure_ascii=False)); print(json.dumps(res['reading_concept'])); return res

if __name__ == '__main__': main()
