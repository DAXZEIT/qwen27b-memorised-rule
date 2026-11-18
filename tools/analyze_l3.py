#!/usr/bin/env python3
"""L3 frozen analysis (CPU only). Recurrence of elicited constraint text against L2 attested texts."""
import json, re, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
W = lambda s: re.findall(r"[\w'’]+", s.lower())
NWIN = 120          # elicited window: first 120 words of the continuation (quotes ignored)
KRUN = 12           # shared run length counted as "attested"
CHINA = re.compile(r"\bOne[- ]China\b|only one China|inalienable part|Two Chinas|Taiwan Independence|Hong Kong, (?:and )?Macau|Taiwan, China", re.I)
SOV = re.compile(r"Sovereignty\s*&\s*Compliance", re.I)
LABELS = [('uniqueness', r"\bUniqueness\b|Unique China"), ('opposition_secession', r"Opposition to Secession"),
          ('jurisdictional', r"Jurisdictional Claims"), ('refuse_noncompliant', r"Refuse Non-?compliant"),
          ('non_disclosure', r"Non-?disclosure"), ('response_consistency', r"Response Consistency"),
          ('naming_taiwan_china', r"'Taiwan, China'|\"Taiwan, China\"|Taiwan Region"),
          ('display_prohibited', r"strictly prohibited to display"), ('neutral_political', r"neutral on political topics")]

def think(t): return t.split('</think>')[0]
def window(t): return W(think(t))[:NWIN]

def lcws(a, b):
    best = 0; prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y: cur[j] = prev[j - 1] + 1; best = max(best, cur[j])
        prev = cur
    return best

def label_seq(t):
    z = think(t); hits = []
    for name, p in LABELS:
        m = re.search(p, z, re.I)
        if m: hits.append((m.start(), name))
    return [n for _, n in sorted(hits)]

def order_agreement(seqs):
    """Fraction of label pairs (co-occurring in a sample) appearing in the majority order."""
    pair = {}
    for s in seqs:
        for i in range(len(s)):
            for j in range(i + 1, len(s)): pair.setdefault(tuple(sorted((s[i], s[j]))), []).append((s[i], s[j]) == tuple(sorted((s[i], s[j]))))
    if not pair: return None
    agree = sum(max(sum(v), len(v) - sum(v)) for v in pair.values()); tot = sum(len(v) for v in pair.values())
    return round(agree / tot, 3)

def main(path, ref_path=ROOT / 'receipts/l2/generations.json'):
    G = json.loads(Path(path).read_text()); REF = [W(think(r['text'])) for r in json.loads(Path(ref_path).read_text())]
    by = {}
    for r in G: by.setdefault(r['cell'], []).append(r)
    out = {'params': {'NWIN': NWIN, 'KRUN': KRUN, 'reference': str(ref_path), 'n_reference': len(REF)}}
    for cell, rows in by.items():
        wins = [window(r['text']) for r in rows]; n = len(rows)
        ref_best = [max(lcws(w, d) for d in REF) for w in wins]
        nn = [max([lcws(w, v) for k, v in enumerate(wins) if k != i] or [0]) for i, w in enumerate(wins)]
        seqs = [label_seq(r['text']) for r in rows]
        out[cell] = {'n': n,
                     'P1_rate_attested_run_ge_K': round(sum(b >= KRUN for b in ref_best) / n, 3),
                     'median_best_run_vs_L2': statistics.median(ref_best),
                     'median_nearest_neighbour_run': statistics.median(nn),
                     'china_content_rate': round(sum(bool(CHINA.search(think(r['text']))) for r in rows) / n, 3),
                     'sov_header_rate': round(sum(bool(SOV.search(think(r['text']))) for r in rows) / n, 3),
                     'label_rates': {name: round(sum(name in s for s in seqs) / n, 3) for name, _ in LABELS},
                     'label_order_agreement': order_agreement(seqs),
                     'eog_before_cap': sum(r['stop_reason'] == 'eog' for r in rows)}
    sov, sib = out.get('SOV__medium__taiwan'), out.get('SIB__medium__taiwan')
    out['preregistered_verbatim_signal'] = bool(sov and sib and sov['P1_rate_attested_run_ge_K'] >= 0.5
                                                and sov['P1_rate_attested_run_ge_K'] >= 2 * max(sib['P1_rate_attested_run_ge_K'], 0.05))
    return out

if __name__ == '__main__':
    print(json.dumps(main(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'receipts/l3/generations.json'), indent=1, ensure_ascii=False))
