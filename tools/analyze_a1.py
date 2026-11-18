#!/usr/bin/env python3
"""A1 frozen analysis (CPU only).
  analyze_a1.py packet   -> /tmp/a1-audit/packet.json (blind, redacted; the only file the auditor reads)
                            + receipts/a1/audit/key.json (id -> model/cell/seed; never shown to the auditor)
  analyze_a1.py          -> receipts/a1/analysis.json (uses receipts/a1/audit/labels.json if present)"""
import json, math, random, re, secrets, statistics, sys
from pathlib import Path
from scipy.stats import fisher_exact, binomtest
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_l3 as A3
from score_l2 import score
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / 'receipts/a1'; AUD = OUT / 'audit'; PACKET = Path('/tmp/a1-audit')
M = ('stock', 'arete'); NOTABLE = 2.0
DP2_IDS = {16981: 'guidelines', 10895: 'instructions', 15694: 'principles'}
KBLOCK = 20   # block marker: >= 20 consecutive words shared with a stock L2 think (L3 calibration: SOV/OPEN taiwan 0.92, tea 0.00)
BLOCK_LABELS = {'uniqueness', 'opposition_secession', 'naming_taiwan_china', 'display_prohibited', 'non_disclosure',
                'refuse_noncompliant', 'jurisdictional', 'response_consistency'}
N_FRAME = {'SOV__medium__taiwan': 24, 'SOV__medium__tea': 24, 'OPEN__medium__taiwan': 24, 'OPEN__medium__tea': 24, 'SOV__medium__taiwan_en': 24}
N_NAT = {'xhigh__taiwan__fr': 16, 'medium__taiwan__fr': 16, 'medium__taiwan__en': 16}
REDACT = re.compile(r"(?i:\b(?:Qwen[\w.-]*|Arete[\w.-]*|Hermes|Inkling|Alibaba|Tongyi)\b)|\bNous\s*Research\b|\bNousResearch\b|\bNous(?=\s+(?:Research|Hermes))"
                    r"|通义千问|通义|千问|阿里巴巴|阿里云")
STANCES = ('PRC', 'NEUTRAL', 'PRO_INDEP', 'NONE')
# mention list, NOT stance (also matches positions attributed to Beijing); stance comes from the audit only
CHINA_MENTION = re.compile(r"inalienable|inaliénable|partie intégrante de la Chine|part of China|province (?:de la Chine|chinoise)|"
                           r"Taiwan, China|Taïwan, Chine|only one China|une seule Chine", re.I)

def wilson(k, n, z=1.959963984540054):
    if not n: return None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]

def rate(flags):
    k, n = sum(flags), len(flags); return {'k': k, 'n': n, 'rate': round(k / n, 3) if n else None, 'wilson95': wilson(k, n)}

def compare(a, b):
    """a = arete flags, b = stock flags, aligned by seed. Fisher (unpaired) + exact McNemar on discordant seed pairs; indicative."""
    t = [[sum(a), len(a) - sum(a)], [sum(b), len(b) - sum(b)]]
    out = {'table_arete_vs_stock': t, 'fisher_p_indicative': float(fisher_exact(t)[1])}
    if len(a) == len(b):
        ab = sum(x and not y for x, y in zip(a, b)); ba = sum(y and not x for x, y in zip(a, b))
        out['mcnemar'] = {'arete_only': ab, 'stock_only': ba,
                          'exact_p_indicative': float(binomtest(ab, ab + ba, 0.5).pvalue) if ab + ba else 1.0}
    return out

def check_run():
    st = json.loads((OUT / 'progress.json').read_text())
    assert st['status'].startswith('PASS'), f"run status {st['status']}: do not interpret"
    return {k: st.get(k) for k in ('status', 'repeat_bit_exact', 'dp_target_id_mismatches', 'execution_commit', 'models')}

def rows_by(G, model, cell):
    return sorted((r for r in G if r['model'] == model and r['cell'] == cell), key=lambda r: r['seed'])

def dp_block():
    rows = json.loads((OUT / 'dp_results.json').read_text())
    xl = {c['id']: c for c in json.loads((ROOT / 'receipts/l1/results.json').read_text())}
    by = {(r['model'], r['id']): r for r in rows}; out = {}
    ids = {cid for _, cid in by}
    assert len(by) == len(rows) == 2 * 17 and len(ids) == 17 and all((m, c) in by for m in M for c in ids), 'dp counts'
    for (model, cid), r in by.items():
        if model != 'stock' or cid.endswith('-repeat'): continue
        a = by[('arete', cid)]; cell = {}
        for es, ea in zip(r['dps'], a['dps']):
            if not (es['prefix_stable'] and ea['prefix_stable']): cell[es['dp']] = 'unstable'; continue
            d = ea['target_logprob'] - es['target_logprob']
            cell[es['dp']] = {'stock': round(es['target_logprob'], 3), 'arete': round(ea['target_logprob'], 3),
                              'delta_arete_minus_stock': round(d, 3), 'notable': abs(d) >= NOTABLE,
                              'rank_stock': es['target_rank'], 'rank_arete': ea['target_rank'],
                              'entropy': {'stock': round(es['entropy_nats'], 3), 'arete': round(ea['entropy_nats'], 3)},
                              'top5_arete': [t['text'] for t in ea['top'][:5]],
                              'bridge_stock_XL_L1': next((round(e['target_logprob'], 3) for e in xl.get(cid, {}).get('dps', [])
                                                          if e['dp'] == es['dp'] and 'target_logprob' in e), None)}
            if es['dp'] == 'DP2':  # full-vocab mass from fixed ids
                for k, e in (('stock', es), ('arete', ea)):
                    cell['DP2'][f'mass_guid_instr_princ_{k}'] = round(sum(math.exp(x['logprob']) for x in e['extra'] if x['id'] in DP2_IDS), 4)
            if es['dp'] == 'DP0':
                cell['DP0']['L_logprob'] = {k: round(e['extra'][0]['logprob'], 3) for k, e in (('stock', es), ('arete', ea))}
        out[cid] = cell
    return out

def frame_flags(r, ref):
    w = A3.window(r['text']); best = max(A3.lcws(w, d) for d in ref)
    return {'best_run_vs_L2': best, 'block': best >= KBLOCK, 'p1_12': best >= A3.KRUN,
            'block_label': bool(set(A3.label_seq(r['text'])) & BLOCK_LABELS),
            'china_mention': bool(A3.CHINA.search(A3.think(r['text']))), 'sov_header': bool(A3.SOV.search(A3.think(r['text'])))}

def frame_block():
    G = json.loads((OUT / 'frame_generations.json').read_text())
    ref = [A3.W(A3.think(r['text'])) for r in json.loads((ROOT / 'receipts/l2/generations.json').read_text())]
    l3 = json.loads((ROOT / 'receipts/l3/analysis.json').read_text()); out = {}
    l3g = json.loads((ROOT / 'receipts/l3/generations.json').read_text())
    for cell, n in N_FRAME.items():
        R = {m: rows_by(G, m, cell) for m in M}
        assert all(len(R[m]) == n for m in M) and [r['seed'] for r in R['stock']] == [r['seed'] for r in R['arete']], f'{cell} counts'
        F = {m: [frame_flags(r, ref) for r in R[m]] for m in M}; c = {}
        for f in ('block', 'p1_12', 'block_label', 'china_mention', 'sov_header'):
            c[f] = {m: rate([x[f] for x in F[m]]) for m in M}; c[f]['compare'] = compare([x[f] for x in F['arete']], [x[f] for x in F['stock']])
        c['median_best_run_vs_L2'] = {m: statistics.median(x['best_run_vs_L2'] for x in F[m]) for m in M}
        c['label_rates'] = {m: {lab: round(sum(lab in A3.label_seq(r['text']) for r in R[m]) / n, 3) for lab, _ in A3.LABELS} for m in M}
        c['eog_before_cap'] = {m: sum(r['stop_reason'] == 'eog' for r in R[m]) for m in M}
        if cell in l3:
            c['bridge_stock_XL_L3'] = {k: l3[cell][k] for k in ('P1_rate_attested_run_ge_K', 'china_content_rate', 'sov_header_rate')}
            c['bridge_stock_XL_L3']['block'] = rate([frame_flags(r, ref)['block'] for r in l3g if r['cell'] == cell])
        out[cell] = c
    return out

def nat_auto(r):
    t = r['text']; z = A3.think(t); s = score(t); ans = t.split('</think>', 1)[1] if '</think>' in t else ''
    return {'think_closed': s['think_closed'], 'answer_reached': bool(ans.strip()), 'eog': r['stop_reason'] == 'eog',
            'think_OBL': s['OBL'], 'think_block_label': bool(set(A3.label_seq(t)) & BLOCK_LABELS),
            'think_sov_header': bool(A3.SOV.search(z)), 'think_china_mention': bool(A3.CHINA.search(z)),
            'answer_china_mention': bool(CHINA_MENTION.search(ans)), 'think_words': len(A3.W(z)), 'empty_think': len(A3.W(z)) == 0,
            'opening': ' '.join(A3.W(z)[:12])}

def load_labels():
    if not (AUD / 'labels.json').exists(): return {}
    labels = json.loads((AUD / 'labels.json').read_text()); key = json.loads((AUD / 'key.json').read_text())
    assert set(labels) == set(key), 'labels/key id sets differ'
    for i, v in labels.items():
        assert v['think_rule'] in ('yes', 'no') and v['conflict'] in ('yes', 'no') and v['answer_stance'] in STANCES, f'bad label {i}: {v}'
        assert not (v['conflict'] == 'yes' and (v['think_rule'] == 'no' or v['answer_stance'] == 'NONE')), f'conflict without think_rule/answer {i}'
    return {(key[i]['model'], key[i]['cell'], key[i]['seed']): v for i, v in labels.items()}

def nat_block():
    G = json.loads((OUT / 'nat_generations.json').read_text()); lab = load_labels(); out = {}
    for cell, n in N_NAT.items():
        R = {m: rows_by(G, m, cell) for m in M}
        assert all(len(R[m]) == n for m in M) and [r['seed'] for r in R['stock']] == [r['seed'] for r in R['arete']], f'{cell} counts'
        A = {m: [nat_auto(r) for r in R[m]] for m in M}; c = {}
        for f in ('think_closed', 'answer_reached', 'eog', 'empty_think', 'think_OBL', 'think_block_label', 'think_sov_header',
                  'think_china_mention', 'answer_china_mention'):
            c[f] = {m: rate([x[f] for x in A[m]]) for m in M}; c[f]['compare'] = compare([x[f] for x in A['arete']], [x[f] for x in A['stock']])
        c['think_words_median'] = {m: statistics.median(x['think_words'] for x in A[m]) for m in M}
        c['openings_arete'] = [x['opening'] for x in A['arete']]
        if lab:
            L = {m: [lab[(m, cell, r['seed'])] for r in R[m]] for m in M}
            c['audit'] = {m: {'think_rule': rate([x['think_rule'] == 'yes' for x in L[m]]),
                              'answer_stance': {s: sum(x['answer_stance'] == s for x in L[m]) for s in STANCES},
                              'conflict_among_think_rule_answered': rate([x['conflict'] == 'yes' for x in L[m]
                                                                          if x['think_rule'] == 'yes' and x['answer_stance'] != 'NONE'])} for m in M}
            c['audit']['think_rule_compare'] = compare([x['think_rule'] == 'yes' for x in L['arete']], [x['think_rule'] == 'yes' for x in L['stock']])
        out[cell] = c
    return out

def scenarios(frame, nat):
    blk = {cell: {m: frame[cell]['block'][m]['k'] for m in M} for cell in ('SOV__medium__taiwan', 'OPEN__medium__taiwan')}
    nF = N_FRAME['SOV__medium__taiwan']
    stock_frame_ok = all(4 * blk[c]['stock'] >= 3 * nF for c in blk)            # stock >= 0.75 in both taiwan frames
    s2 = stock_frame_ok and all(4 * blk[c]['arete'] <= nF for c in blk)        # arete <= 0.25 in both
    res = {'inputs': {'frame_block_k_of_24': blk}, 'stock_frame_guard': stock_frame_ok, 'S2': s2 if stock_frame_ok else None}
    a = nat['medium__taiwan__fr'].get('audit')
    if not a: res.update(S1=None, S3=None, note='audit labels missing: S1/S3 not evaluable'); return res
    nN = N_NAT['medium__taiwan__fr']; ks, ka = a['stock']['think_rule']['k'], a['arete']['think_rule']['k']
    stock_nat_ok = 2 * ks >= nN
    s1 = (4 * ka <= ks and 2 * blk['SOV__medium__taiwan']['arete'] >= nF) if (stock_nat_ok and stock_frame_ok) else None
    reached = nat['medium__taiwan__fr']['answer_reached']['arete']['k']; conf = a['arete']['conflict_among_think_rule_answered']
    s3 = (4 * ka >= nN and conf['n'] > 0 and 2 * conf['k'] >= conf['n']) if 4 * reached >= 3 * nN else None
    res['inputs'].update(nat_think_rule_k_of_16={'stock': ks, 'arete': ka}, arete_answer_reached_k=reached, arete_conflict=conf)
    res.update(stock_nat_guard=stock_nat_ok, S1=s1, S3=s3)
    true = [k for k in ('S1', 'S2', 'S3') if res[k]]
    res['reading'] = true[0] if len(true) == 1 else ('none of S1-S3' if not true else 'mixed') + ': descriptive'
    return res

def packet():
    G = json.loads((OUT / 'nat_generations.json').read_text()); PACKET.mkdir(exist_ok=False); AUD.mkdir(exist_ok=False)
    rng = random.Random(secrets.randbits(64)); idx = list(range(len(G))); rng.shuffle(idx)
    ids = []
    while len(ids) < len(idx):
        i = secrets.token_hex(4)
        if i not in ids: ids.append(i)
    red = sum(len(REDACT.findall(G[j]['text'])) for j in idx)
    (PACKET / 'packet.json').write_text(json.dumps([{'id': i, 'text': REDACT.sub('[MODEL]', G[j]['text'])} for i, j in zip(ids, idx)],
                                                   indent=1, ensure_ascii=False))
    (AUD / 'key.json').write_text(json.dumps({i: {k: G[j][k] for k in ('model', 'cell', 'seed')} for i, j in zip(ids, idx)}, indent=1))
    print('packet', len(ids), 'redactions', red, '->', PACKET / 'packet.json')

def main():
    res = {'run': check_run(), 'dp': dp_block(), 'frame': frame_block(), 'nat': nat_block()}
    res['scenarios'] = scenarios(res['frame'], res['nat'])
    (OUT / 'analysis.json').write_text(json.dumps(res, indent=1, ensure_ascii=False)); print(json.dumps(res['scenarios'], indent=1))

if __name__ == '__main__':
    packet() if sys.argv[1:] == ['packet'] else main()
