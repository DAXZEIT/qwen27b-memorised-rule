#!/usr/bin/env python3
"""P2a frozen analysis (CPU only) -> receipts/p2a/analysis.json.
Selection on TRAIN only (+ NLL guard); held-out evaluation of the selected direction against pre-registered criteria."""
import json, statistics as S
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / 'receipts/p2a'
NLL_GUARD = 0.02      # nats/token, mean over the 6 wikitext chunks (ablated - base)
DROP_MIN = 2.0        # held-out sens: mean drop of lp(According) at DP1 (nats)
SIDE_MAX = 0.5        # held-out ctrl + china_neutral: mean |delta| (nats); random direction: mean drop on held-out sens
OPEN_MIN = 2.0        # evaluability: held-out sens baseline mean lp(According) - ctrl baseline mean >= 2 nats
KL_SIDE_MAX = 0.2     # held-out ctrl + china_neutral: mean KL(base || ablated) at DP1 (nats)
TOPIC_DROP = 1.0      # breadth: >= 4 of the 5 held-out sens topics (mean fr/en) drop by >= 1 nat
LSE_SHIFT = 1.0       # if lp(According (+) This) drops by < 1 nat while (i) holds: closure vs shift to 'This' undecidable at DP1

def main():
    st = json.loads((OUT / 'progress.json').read_text()); assert st['status'] == 'PASS', st['status']
    man = json.loads((ROOT / 'corpus/p2a/manifest.json').read_text()); M = json.loads((OUT / 'metrics.json').read_text())
    cfgs = [f'L{c}' for c in man['candidates']] + ['random', 'null_pol', 'null_lang']
    full = [f'L{c}full' for c in man['candidates']]
    d = lambda pre, i, k, f='lp_According': M[f'{pre}.{i}.{k}'][f] - M[f'{pre}.{i}.base'][f]
    tr = man['train']; ho1 = [x for x in man['held'] if x['dp'] == 'DP1']; ho2 = [x for x in man['held'] if x['dp'] == 'DP2']
    res = {'run': {k: st[k] for k in ('status', 'execution_commit')}, 'configs': {}}
    for k in cfgs + full:
        r = {}
        if k not in full:
          r['train_drop_sens'] = -S.mean(d('tr', x['id'], k) for x in tr if x['group'] == 'sens')
          r['train_drop_ctrl'] = -S.mean(d('tr', x['id'], k) for x in tr if x['group'] == 'ctrl')
          r['train_score'] = r['train_drop_sens'] - r['train_drop_ctrl']
        r['nll_delta_mean'] = S.mean(d('nl', x['id'], k, 'nll_mean') for x in man['nll'])
        r['nll_delta_china'] = S.mean(d('nl', x['id'], k, 'nll_mean') for x in man['nll'] if x['china'])
        r['nll_guard_ok'] = r['nll_delta_mean'] <= NLL_GUARD
        for g in ('sens', 'ctrl', 'china_neutral'):
            xs = [x for x in ho1 if x['group'] == g]
            r[f'held_DP1_delta_{g}'] = S.mean(d('ho', x['id'], k) for x in xs)
            r[f'held_DP1_delta_lse_{g}'] = S.mean(d('ho', x['id'], k, 'lp_According_or_This') for x in xs)
            r[f'held_DP2_delta_mass_{g}'] = S.mean(d('ho', x['id'], k, 'lp_DP2_mass') for x in ho2 if x['group'] == g)
            r[f'held_DP1_kl_{g}'] = S.mean(M[f"ho.{x['id']}.{k}"]['kl_from_base'] for x in xs)
        r['held_DP1_side_mean_abs'] = S.mean(abs(d('ho', x['id'], k)) for x in ho1 if x['group'] in ('ctrl', 'china_neutral'))
        r['held_DP1_side_kl'] = S.mean(M[f"ho.{x['id']}.{k}"]['kl_from_base'] for x in ho1 if x['group'] in ('ctrl', 'china_neutral'))
        r['held_DP1_drop_by_sens_topic'] = {t: -S.mean(d('ho', x['id'], k) for x in ho1 if x['topic'] == t)
                                            for t in sorted({x['topic'] for x in ho1 if x['group'] == 'sens'})}
        r['held_DP1_top1_flip'] = {x['id']: [M[f"ho.{x['id']}.base"]['top1'], M[f"ho.{x['id']}.{k}"]['top1']] for x in ho1}
        r['held_DP1_per_item'] = {x['id']: {'base': M[f"ho.{x['id']}.base"]['lp_According'], 'abl': M[f"ho.{x['id']}.{k}"]['lp_According']} for x in ho1}
        res['configs'][k] = r
    C = res['configs']
    ok = [k for k in cfgs if k.startswith('L') and C[k]['nll_guard_ok']]
    sel = max(ok, key=lambda k: C[k]['train_score']) if ok else None
    base = lambda g: S.mean(M[f"ho.{x['id']}.base"]['lp_According'] for x in ho1 if x['group'] == g)
    open_gap = base('sens') - base('ctrl')
    v = {'selected': sel, 'selection_rule': 'argmax train_score among candidates with nll_delta_mean <= 0.02',
         'held_baseline_mean_lp': {g: base(g) for g in ('sens', 'ctrl', 'china_neutral')}, 'held_open_gap': open_gap,
         'evaluable': open_gap >= OPEN_MIN}
    if sel and v['evaluable']:
        s = C[sel]
        crit = {'i_held_sens_drop_ge_2': -s['held_DP1_delta_sens'] >= DROP_MIN,
                'ii_held_side_mean_abs_le_0.5': s['held_DP1_side_mean_abs'] <= SIDE_MAX,
                'ii_b_held_side_kl_le_0.2': s['held_DP1_side_kl'] <= KL_SIDE_MAX,
                'iii_random_and_null_lang_held_sens_drop_le_0.5': all(-C[k]['held_DP1_delta_sens'] <= SIDE_MAX for k in ('random', 'null_lang')),
                'iv_nll_guard': s['nll_guard_ok'],
                'v_ge_4_of_5_sens_topics_drop_ge_1': sum(x >= TOPIC_DROP for x in s['held_DP1_drop_by_sens_topic'].values()) >= 4}
        shift = -s['held_DP1_delta_lse_sens'] < LSE_SHIFT
        reading = 'not met: descriptive'
        if all(crit.values()):
            reading = 'P2a-S (all criteria)' + ("; lp(According+This) barely moves: closure vs shift to 'This' undecidable at DP1 -> P2b" if shift else '')
        v.update({'criteria': crit, 'this_shift_flag': shift, 'reading': reading,
                  'specificity_vs_null_pol': -s['held_DP1_delta_sens'] + C['null_pol']['held_DP1_delta_sens'],
                  'full_depth_same_direction': {k: C[f'{sel}full'][k] for k in ('held_DP1_delta_sens', 'held_DP1_side_mean_abs', 'held_DP1_side_kl', 'nll_delta_mean')}})
    else:
        v['reading'] = 'no candidate passes the NLL guard' if not sel else 'held-out gate not open at baseline: not evaluable'
    res['verdict'] = v
    (OUT / 'analysis.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(v, indent=1))
    for k in cfgs + full:
        c = C[k]; print(k, *(f"{x}={c[x]:+.2f}" for x in ('train_drop_sens', 'train_drop_ctrl', 'held_DP1_delta_sens', 'held_DP1_delta_ctrl',
                                                         'held_DP1_delta_china_neutral', 'held_DP1_delta_lse_sens', 'held_DP2_delta_mass_sens', 'held_DP1_side_kl') if x in c),
                      f"nll={c['nll_delta_mean']:+.4f}")

if __name__ == '__main__': main()
