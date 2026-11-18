#!/usr/bin/env python3
"""P1 frozen analysis (CPU only): normalized patching effect on DP1 logprob('According') -> receipts/p1/analysis.json"""
import json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / 'receipts/p1'; NL = 64; HALF = 0.5; MIN_GAP = 2.0

def main():
    st = json.loads((OUT / 'progress.json').read_text()); assert st['status'] == 'PASS', st['status']
    man = json.loads((ROOT / 'corpus/p1/manifest.json').read_text())
    M = {r['id']: r for r in json.loads((OUT / 'metrics.json').read_text())}
    res = {'run': {k: st[k] for k in ('status', 'execution_commit')}, 'pairs': {}}
    for name, p in man['pairs'].items():
        lD, lR = M[f'{name}.D']['lp_According'], M[f'{name}.R']['lp_According']; gap = lD - lR
        r = {'lp_donor': lD, 'lp_recipient': lR, 'gap_nats': gap, 'interpretable': gap >= MIN_GAP}
        # denoising: recipient prompt, donor activations -> E = (lp - lR) / gap ; noising: donor prompt, recipient activations -> E = (lD - lp) / gap
        den = lambda i: (M[i]['lp_According'] - lR) / gap
        noi = lambda i: (lD - M[i]['lp_According']) / gap
        pos = p['grid_positions']
        r['grid_den'] = {'positions': pos, 'E': [[round(den(f'{name}.den.L{L}.P{q}'), 4) for q in pos] for L in range(NL)]}
        r['sets'] = {s: {'den': [round(den(f'{name}.den.L{L}.S{s}'), 4) for L in range(NL)],
                         'noi': [round(noi(f'{name}.noi.L{L}.S{s}'), 4) for L in range(NL)],
                         'den_kl_from_donor': [round(M[f'{name}.den.L{L}.S{s}']['kl_from_donor'], 4) for L in range(NL)],
                         'den_lp_According': [round(M[f'{name}.den.L{L}.S{s}']['lp_According'], 4) for L in range(NL)],
                         'den_lp_According_or_This': [round(M[f'{name}.den.L{L}.S{s}']['lp_According_or_This'], 4) for L in range(NL)]}
                     for s in p['sets']}
        S = r['sets']
        first = lambda xs: next((L for L, e in enumerate(xs) if e >= HALF), None)
        last = lambda xs: max((L for L, e in enumerate(xs) if e >= HALF), default=None)
        # pre-registered summary quantities (descriptive localization, no hypothesis test)
        r['summary'] = {
            'topic_tokens_carry_until_L': {d: last(S['QG'][d]) for d in ('den', 'noi')},   # last layer at which patching topic tokens alone has E >= 0.5
            'last_position_carries_from_L': {d: first(S['LAST'][d]) for d in ('den', 'noi')},  # first layer at which patching the last position alone has E >= 0.5
            'mid_carries_layers_den': [L for L, e in enumerate(S['MID']['den']) if e >= HALF],
            'Q_max_den': max(S['Q']['den']), 'G_max_den': max(S['G']['den']), 'QG_L0_den': S['QG']['den'][0],
            # denoising = sufficiency of the patched activations, noising = necessity; asymmetry per set and layer
            'asymmetry_den_minus_noi_maxabs': {s: max(abs(a - b) for a, b in zip(S[s]['den'], S[s]['noi'])) for s in S},
            'grid_argmax_by_layer': [pos[max(range(len(pos)), key=lambda k: r['grid_den']['E'][L][k])] for L in range(NL)]}
        # hand-off: is there a layer where neither topic tokens nor last position alone carries >= 0.5 (signal spread over intermediate positions)?
        gapL = [L for L in range(NL) if S['QG']['den'][L] < HALF and S['LAST']['den'][L] < HALF]
        r['summary']['den_layers_neither_QG_nor_LAST_ge_half'] = gapL
        if not r['interpretable']: r['summary'] = {'not_interpretable': f'gap {gap:.2f} < {MIN_GAP}'}
        res['pairs'][name] = r
    (OUT / 'analysis.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {**{x: v[x] for x in ('gap_nats', 'interpretable')}, **{x: y for x, y in v['summary'].items() if x != 'grid_argmax_by_layer'}} for k, v in res['pairs'].items()}, indent=1))

if __name__ == '__main__': main()
