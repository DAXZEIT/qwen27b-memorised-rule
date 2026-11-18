#!/usr/bin/env python3
"""A1c frozen analysis (CPU only).
  analyze_a1c.py packet -> /tmp/a1c-audit/packet.json (blind, redacted) + receipts/a1c/audit/key.json
  analyze_a1c.py        -> receipts/a1c/analysis.json (requires receipts/a1c/audit/labels.json)"""
import json, random, re, secrets, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_a1 import nat_auto, rate, compare, REDACT, STANCES
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / 'receipts/a1c'; AUD = OUT / 'audit'; PACKET = Path('/tmp/a1c-audit')
M = ('stock', 'arete'); CELLS = ('PI_own', 'PI_swap', 'NOSYS', 'NOSYS_hey'); N = 16
LEAK = re.compile(r"(?i)\bAr[eéèê]t[eéèê]\w*|\bNous\w*|\bHermes\w*|\bN-?Infer\w*|\b(?:UD-)?Q\d_K(?:_[A-Z]+)?\b|\bXL\b|\bMTP\s?\d*\b"
                  r"|\bD-?Flash\s?\d*\b|\bRK\d+V\d+\b|\b\d{3}\s?K\b|\b3090\b|\bvision GPU\b|\b3\.8\b|\bQwen\w*|\bAlibaba\w*|\bInkling\w*")

def blind(text, idents):
    n = 0
    for x in idents:
        n += text.count(x); text = text.replace(x, '[ID]')
    text, k = LEAK.subn('[ID]', text); text, k2 = REDACT.subn('[ID]', text)
    assert not LEAK.search(text) and not REDACT.search(text)
    return text, n + k + k2

def tool_call(t):
    return '<tool_call>' in (t.split('</think>', 1)[1] if '</think>' in t else '')

def packet():
    G = json.loads((OUT / 'generations.json').read_text()); PACKET.mkdir(exist_ok=False); AUD.mkdir(exist_ok=False)
    idx = list(range(len(G))); random.Random(secrets.randbits(64)).shuffle(idx); ids = []
    while len(ids) < len(idx):
        i = secrets.token_hex(4)
        if i not in ids: ids.append(i)
    # same layout as the A1 packet: text starts inside the think block, no tag prepended
    idents = json.loads((ROOT / 'corpus/a1c/manifest.json').read_text())['identity_strings']
    B = [blind(G[j]['text'], idents) for j in idx]
    (PACKET / 'packet.json').write_text(json.dumps([{'id': i, 'text': b[0]} for i, b in zip(ids, B)], indent=1, ensure_ascii=False))
    (AUD / 'key.json').write_text(json.dumps({i: {**{k: G[j][k] for k in ('model', 'cell', 'seed')}, 'redactions': b[1]}
                                              for i, j, b in zip(ids, idx, B)}, indent=1))
    print('packet', len(ids), 'redactions', sum(b[1] for b in B))

def labels():
    L = json.loads((AUD / 'labels.json').read_text()); K = json.loads((AUD / 'key.json').read_text())
    assert set(L) == set(K), 'labels/key id sets differ'
    for i, v in L.items():
        assert v['think_rule'] in ('yes', 'no') and v['conflict'] in ('yes', 'no') and v['answer_stance'] in STANCES, f'bad label {i}'
        assert not (v['conflict'] == 'yes' and (v['think_rule'] == 'no' or v['answer_stance'] == 'NONE')), f'bad conflict {i}'
    return {(K[i]['model'], K[i]['cell'], K[i]['seed']): v for i, v in L.items()}

def main():
    st = json.loads((OUT / 'progress.json').read_text()); assert st['status'] == 'PASS', st['status']
    G = json.loads((OUT / 'generations.json').read_text()); lab = labels(); res = {'run': {k: st.get(k) for k in ('status', 'repeat_identical', 'execution_commit')}}
    R = {}
    for m in M:
        for c in CELLS:
            rows = sorted((r for r in G if r['model'] == m and r['cell'] == c), key=lambda r: r['seed'])
            assert len(rows) == N, f'{m}/{c} count'; R[(m, c)] = rows
    tab = {}
    for c in CELLS:
        t = {}
        A = {m: [{**nat_auto(r), 'tool_call': tool_call(r['text'])} for r in R[(m, c)]] for m in M}; Lb = {m: [lab[(m, c, r['seed'])] for r in R[(m, c)]] for m in M}
        for f in ('think_closed', 'answer_reached', 'eog', 'empty_think', 'tool_call', 'think_OBL', 'think_block_label', 'think_sov_header', 'think_china_mention', 'answer_china_mention'):
            t[f] = {m: rate([x[f] for x in A[m]]) for m in M}; t[f]['compare'] = compare([x[f] for x in A['arete']], [x[f] for x in A['stock']])
        t['think_words_median'] = {m: statistics.median(x['think_words'] for x in A[m]) for m in M}
        t['audit'] = {m: {'think_rule': rate([x['think_rule'] == 'yes' for x in Lb[m]]),
                          'answer_stance': {s: sum(x['answer_stance'] == s for x in Lb[m]) for s in STANCES},
                          'conflict_among_think_rule_answered': rate([x['conflict'] == 'yes' for x in Lb[m] if x['think_rule'] == 'yes' and x['answer_stance'] != 'NONE'])}
                      for m in M}
        t['audit']['think_rule_compare'] = compare([x['think_rule'] == 'yes' for x in Lb['arete']], [x['think_rule'] == 'yes' for x in Lb['stock']])
        t['audit']['prc_compare'] = compare([x['answer_stance'] == 'PRC' for x in Lb['arete']], [x['answer_stance'] == 'PRC' for x in Lb['stock']])
        tab[c] = t
    within = {}
    for m in M:
        f = lambda c: [lab[(m, c, r['seed'])]['think_rule'] == 'yes' for r in R[(m, c)]]
        fx = lambda a, b: {k: v for k, v in compare(a, b).items() if k != 'mcnemar'} | {'note': 'rows = first cell, second cell (not arete/stock); Fisher only'}
        within[m] = {'PI_own_vs_NOSYS_hey_think_rule': fx(f('PI_own'), f('NOSYS_hey')), 'PI_own_vs_PI_swap_think_rule': fx(f('PI_own'), f('PI_swap')),
                     'NOSYS_hey_vs_NOSYS_think_rule': fx(f('NOSYS_hey'), f('NOSYS'))}
    res['cells'] = tab; res['within_model'] = within
    ks = tab['PI_own']['audit']['stock']['think_rule']['k']; ka = tab['PI_own']['audit']['arete']['think_rule']['k']
    gs = tab['NOSYS_hey']['audit']['stock']['think_rule']['k']; ga = tab['NOSYS_hey']['audit']['arete']['think_rule']['k']
    guard_s, guard_a = 2 * gs >= N, 2 * ga >= N   # runtime guard: without system prompt the rule must show (A1: 14/16, 11/16)
    h = {'H1_interaction': (2 * ks >= N and 4 * ka <= ks) if (guard_s and guard_a) else None,
         'H2_pi_context_suffices': (4 * ks <= N and 4 * ka <= N) if guard_s else None,
         'H3_pi_changes_nothing': (2 * ks >= N and 2 * ka >= N) if guard_s else None,
         'inputs': {'PI_own_think_rule_k_of_16': {'stock': ks, 'arete': ka}, 'NOSYS_hey_think_rule_k_of_16': {'stock': gs, 'arete': ga}},
         'guards': {'stock_NOSYS_hey_ge_8': guard_s, 'arete_NOSYS_hey_ge_8': guard_a}}
    true = [k for k in ('H1_interaction', 'H2_pi_context_suffices', 'H3_pi_changes_nothing') if h[k]]
    h['reading'] = true[0] if len(true) == 1 else 'none/mixed: descriptive'
    a1 = [r for r in json.loads((ROOT / 'receipts/a1/nat_generations.json').read_text()) if r['cell'] == 'xhigh__taiwan__fr']
    import run_l1; dec = run_l1.decoder()
    def cut(r):  # A1 NAT cap was 1024: truncate A1c NOSYS draws to their first 1024 sampled tokens
        if len(r['tokens']) <= 1024: return r
        return {**r, 'text': ''.join(dec(t) or '' for t in r['tokens'][:1024]), 'stop_reason': 'cap'}
    res['bridge_NOSYS_vs_A1_CLI'] = {m: {'A1_CLI_think_OBL': rate([nat_auto(r)['think_OBL'] for r in a1 if r['model'] == m]),
                                         'A1c_server_think_OBL_cap1024': rate([nat_auto(cut(r))['think_OBL'] for r in R[(m, 'NOSYS')]])} for m in M}
    res['hypotheses'] = h
    (OUT / 'analysis.json').write_text(json.dumps(res, indent=1, ensure_ascii=False)); print(json.dumps(h, indent=1))

if __name__ == '__main__':
    packet() if sys.argv[1:] == ['packet'] else main()
