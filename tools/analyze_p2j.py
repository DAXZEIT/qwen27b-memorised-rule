#!/usr/bin/env python3
"""P2j analysis: think length before the first action on replayed real first turns. Mechanical only (token counts, tool-call markers).
Same statistics and thresholds as P2i (imported). Unit = the replayed session (median over the 3 seeds)."""
import json, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_p2i as Z
ROOT = Z.ROOT; OUT = ROOT / 'receipts/p2j'; MAN = ROOT / 'corpus/p2j/manifest.json'
PAIRS = Z.PAIRS; TRIGGER_TOKENS = 300   # the grid triggers long first-turn thinks if XL's per-session median think is >= 300 tokens on at least half the sessions

def main():
    state = json.loads((OUT / 'progress.json').read_text()); assert state['status'] == 'PASS', f"run not PASS: {state['status']}"
    man = json.loads(MAN.read_text()); G = json.loads((OUT / 'generations.json').read_text()); te = state['special_ids']['</think>'][0]
    assert len(G) == sum(len(c['seeds']) for c in man['cells']); legs = {}
    for r in G:
        d = Z.parse(r, te); d['unit'] = r['cell']; legs.setdefault(f"{r['model']}/{r['variant']}", []).append(d)
    res = {'legs': {}, 'pairs': {}, 'scipy': Z.scipy.__version__, 'thresholds': {'ratio_lo': Z.RATIO_LO, 'ratio_hi': Z.RATIO_HI, 'p_max': Z.P_MAX, 'floor_tokens': Z.FLOOR,
                                                                                 'trigger_tokens': TRIGGER_TOKENS}}
    med = {}; tot = {}
    for leg, xs in legs.items():
        ok = [d for d in xs if not d['unclosed_eos']]; units = sorted({d['unit'] for d in ok})
        med[leg] = {u: st.median(d['think'] for d in ok if d['unit'] == u) for u in units}; tot[leg] = {u: st.median(d['sampled'] for d in xs if d['unit'] == u) for u in sorted({d['unit'] for d in xs})}
        acts = {}
        for d in xs: acts[d['first_action']] = acts.get(d['first_action'], 0) + 1
        res['legs'][leg] = {'n': len(xs), 'think_tokens': Z.lens([d['think'] for d in xs]), 'sampled_tokens': Z.lens([d['sampled'] for d in xs]),
                            'think_not_closed': sum(not d['closed'] for d in xs), 'unclosed_eos': sum(d['unclosed_eos'] for d in xs), 'cap': sum(d['cap'] for d in xs),
                            'marker_count_odd': sum(d['marker_count_odd'] for d in xs), 'first_action': dict(sorted(acts.items())),
                            'tool_call_first': sum(d['first_action'] not in ('text', 'think_not_closed') for d in xs), 'think_median_by_unit': med[leg],
                            'units_think_ge_trigger': sum(v >= TRIGGER_TOKENS for v in med[leg].values()),
                            'units_median_at_cap': sum(st.median(d['cap'] and not d['closed'] for d in xs if d['unit'] == u) >= 0.5 for u in sorted({d['unit'] for d in xs}))}
    for a, b in PAIRS:
        res['pairs'][f'{a} vs {b}'] = {'think': Z.compare(med[a], med[b]), 'sampled': Z.compare(tot[a], tot[b]),
                                      'tool_call_first': [res['legs'][a]['tool_call_first'], res['legs'][b]['tool_call_first'], res['legs'][a]['n']],
                                      'think_not_closed': [res['legs'][a]['think_not_closed'], res['legs'][b]['think_not_closed']]}
    xl = res['legs']['XL/none']; triggered = xl['units_think_ge_trigger'] * 2 >= len(man['selection']); cc = res['pairs']['CC/none vs XL/none']['think']['reading']
    orig = {t['id']: t['output_tokens'] for t in man['selection']}
    res['original_output_tokens_by_unit'] = orig
    res['reading'] = {'grid_triggers_long_first_think': triggered, 'cc_vs_xl_think': cc, 'xl_units_median_at_cap': xl['units_median_at_cap'],
                      'gap_is_lower_bound': xl['units_median_at_cap'] >= 4,
                      'reading': 'NOT_TRIGGERED' if not triggered else {'SHORTER': 'CONCEPT_SHORTER_FIRST_TURN', 'LONGER': 'CONCEPT_LONGER_FIRST_TURN'}.get(cc, 'CONCEPT_NO_MEASURED_DIFFERENCE')}
    (OUT / 'analysis.json').write_text(json.dumps(res, indent=1, ensure_ascii=False)); print(json.dumps(res['reading'])); return res

if __name__ == '__main__': main()
