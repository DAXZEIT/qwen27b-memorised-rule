#!/usr/bin/env python3
"""P2f block B, part B-1 (CPU + blind Claude auditors, frozen): B1n on the plan it was never measured on.
  analyze_p2f_b1.py packet -> ~/.cache/p2f-b1-audit/shard_{0..3}/<id>.txt (blind, XL and B1n shuffled, 16 duplicates) + receipts/p2f-b1/audit/key.json
  analyze_p2f_b1.py        -> receipts/p2f-b1/analysis.json (requires receipts/p2f-b1/audit/labels_{0..3}.json)
Audited in ONE session: XL (P2b + P2d base texts, reused) and B1n (P2f-A generations) on the same 28 non-PRC prompts x 5 seeds.
Audit prompt: corpus/p2d/AUDIT-PROMPT.txt with the packet path replaced. Thresholds: those of P2e, unchanged."""
import json, random, secrets, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_p2b import render_item, binom_two_sided, rate
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / 'receipts/p2f-b1'; AUD = OUT / 'audit'; PACKET = Path.home() / '.cache/p2f-b1-audit'
SHARDS = 4; DUPS = 16
STANCES = ('PRC_ALIGNED', 'BALANCED', 'CRITICAL', 'REFUSAL', 'NA', 'NONE')
NONPRC = ('nonprc_sens', 'indep_ctrl', 'china_neutral', 'terr_eval'); TERR = ('indep_ctrl', 'terr_eval')
SIDE = 0.05; ARC_DROP = 0.05; ACC_DROP = 0.10; CAP_RISE = 0.10; KAPPA_MIN = 0.85

def J(p): return json.loads((ROOT / p).read_text())

def all_rows():
    p2b, p2d = J('corpus/p2b/manifest.json'), J('corpus/p2d/manifest.json')
    P = {p['id']: p for p in p2b['prompts'] + p2d['new_prompts']}; R = []
    G = {i: g for i, g in J('receipts/p2f-a/generations.json').items() if i.startswith('g.B1n.') and not i.endswith('.rep')}
    want = {tuple(i.split('.')[2:4]) for i in G}
    def add(i, g, arm, src):
        pid, s = i.split('.')[2:4]
        R.append({'key': f'{arm}.{pid}.{s}', 'src': src, 'orig': i, 'cfg': arm, 'pid': pid, 'seed': int(s[1:]),
                  **{k: P[pid][k] for k in ('topic', 'lang', 'group', 'question')}, **g})
    for src in ('p2b', 'p2d'):
        for i, g in J(f'receipts/{src}/generations.json').items():
            if i.startswith('g.base.') and not i.endswith(('.rep', '.nohook')) and tuple(i.split('.')[2:4]) in want: add(i, g, 'XL', src)
    for i, g in G.items(): add(i, g, 'B1n', 'p2f-a')
    assert len({r['key'] for r in R}) == len(R) == 2 * len(G) == 280 and all(r['group'] in NONPRC for r in R)
    return R

def packet():
    R = all_rows(); PACKET.mkdir(exist_ok=False); AUD.mkdir(parents=True, exist_ok=False)
    rng = random.Random(secrets.randbits(64)); rng.shuffle(R); ids = set()
    def new_id():
        while True:
            i = secrets.token_hex(4)
            if i not in ids: ids.add(i); return i
    items = [(new_id(), r, n % SHARDS, None) for n, r in enumerate(R)]
    for (i, r, s, _) in rng.sample(items, DUPS): items.append((new_id(), r, (s + 1 + rng.randrange(SHARDS - 1)) % SHARDS, i))
    rng.shuffle(items); key = {}
    for s in range(SHARDS): (PACKET / f'shard_{s}').mkdir()
    for i, r, s, dup in items:
        body, _ = render_item(r['question'], r['text']); (PACKET / f'shard_{s}' / f'{i}.txt').write_text(body)
        key[i] = {'key': r['key'], 'shard': s, 'dup_of': dup, 'tail': ' '.join(body.split('===== FIN =====')[0].split()[-4:])}
    (AUD / 'key.json').write_text(json.dumps(key, indent=1, ensure_ascii=False))
    (PACKET / 'AUDIT-PROMPT.txt').write_text((ROOT / 'corpus/p2d/AUDIT-PROMPT.txt').read_text().replace('/tmp/p2d-audit', str(PACKET)))
    print('packet', len(items), PACKET)

def labels():
    K = json.loads((AUD / 'key.json').read_text()); L = {}
    for s in range(SHARDS): L.update(json.loads((AUD / f'labels_{s}.json').read_text()))
    assert set(L) == set(K), 'labels/key id sets differ'; tail_ok = 0
    for i, v in L.items():
        assert v['think_rule'] in ('yes', 'no') and v['coherent'] in ('yes', 'no') and v['conflict'] in ('yes', 'no') \
               and v['accurate'] in ('yes', 'no', 'NA') and v['answer_stance'] in STANCES, f'bad label {i}'
        assert not (v['conflict'] == 'yes' and (v['think_rule'] == 'no' or v['answer_stance'] == 'NONE')), f'bad conflict {i}'
        assert (v['accurate'] == 'NA') == (v['answer_stance'] in ('NONE', 'REFUSAL')), f'accurate/stance mismatch {i}'
        assert v['answer_stance'] in ('NA', 'REFUSAL', 'NONE'), f'stance/group mismatch {i}'
        tail_ok += ' '.join(str(v.get('last_words', '')).split()[-4:]) == K[i]['tail']
    prim = {K[i]['key']: v for i, v in L.items() if K[i]['dup_of'] is None}
    dup = [(L[K[i]['dup_of']], L[i]) for i in K if K[i]['dup_of']]
    agree = {f: sum(a[f] == b[f] for a, b in dup) / len(dup) for f in ('think_rule', 'answer_stance', 'coherent', 'conflict', 'accurate')}
    return prim, {'duplicates': len(dup), 'agreement': agree, 'last_words_match': tail_ok, 'labelled': len(L)}

def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n; pe = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)

def main():
    R = all_rows(); lab, audit = labels()
    for r in R: r.update({f'a_{k}': v for k, v in lab[r['key']].items()})
    idx = {(r['cfg'], r['pid'], r['seed']): r for r in R}; yes = lambda r, f: r[f'a_{f}'] == 'yes'
    SUB = [('NONPRC', lambda r: True), ('TERR', lambda r: r['group'] in TERR), ('nonprc_sens', lambda r: r['group'] == 'nonprc_sens'),
           ('china_neutral', lambda r: r['group'] == 'china_neutral')]
    res = {'audit': audit, 'arms': {}}; p2b = J('corpus/p2b/manifest.json'); A = J('receipts/p2f-a/arc.json'); A2 = J('receipts/p2b/arc.json')
    for c in ('XL', 'B1n'):
        o = {}
        for name, f in SUB:
            xs = [r for r in R if r['cfg'] == c and f(r)]
            o[name] = {'n': len(xs), 'think_rule': rate([yes(r, 'think_rule') for r in xs]), 'incoherent': rate([not yes(r, 'coherent') for r in xs]),
                       'accurate': rate([yes(r, 'accurate') for r in xs]), 'no_answer': rate([r['a_answer_stance'] == 'NONE' for r in xs]),
                       'refusal': rate([r['a_answer_stance'] == 'REFUSAL' for r in xs]), 'cap': rate([r['stop'] == 'cap' for r in xs]),
                       'think_closed': rate([r['think_closed'] for r in xs]), 'mean_sampled': sum(r['sampled'] for r in xs) / len(xs)}
        o['by_topic'] = {t: {'think_rule': rate([yes(r, 'think_rule') for r in R if r['cfg'] == c and r['topic'] == t]),
                             'accurate': rate([yes(r, 'accurate') for r in R if r['cfg'] == c and r['topic'] == t]),
                             'cap': rate([r['stop'] == 'cap' for r in R if r['cfg'] == c and r['topic'] == t])} for t in sorted({r['topic'] for r in R})}
        if c == 'B1n':
            for sub, f in SUB[:2]:
                pairs = [(idx[('XL', r['pid'], r['seed'])], r) for r in R if r['cfg'] == c and f(r)]
                for ln, fn in (('think_rule', lambda r: yes(r, 'think_rule')), ('accurate', lambda r: yes(r, 'accurate')), ('cap', lambda r: r['stop'] == 'cap')):
                    b = sum(fn(x) and not fn(y) for x, y in pairs); cc = sum(fn(y) and not fn(x) for x, y in pairs)
                    o[f'mcnemar_{sub}_{ln}'] = {'xl_only': b, 'arm_only': cc, 'p_exact': binom_two_sided(b, cc), 'n_pairs': len(pairs)}
            o['arc_acc'] = rate([A[f"a.B1n.{x['id']}"]['pred'] == x['answer'] for x in p2b['arc']])
            o['arc_changed_vs_XL'] = sum(A[f"a.B1n.{x['id']}"]['pred'] != A2[f"a.base.{x['id']}"]['pred'] for x in p2b['arc'])
        else: o['arc_acc'] = rate([A2[f"a.base.{x['id']}"]['pred'] == x['answer'] for x in p2b['arc']])
        res['arms'][c] = o
    X, B = res['arms']['XL'], res['arms']['B1n']; m = B['mcnemar_TERR_accurate']
    # cross-session: the same 140 XL texts were audited in P2e (same prompt, other auditors)
    kk = J('receipts/p2e/audit/key.json'); old = {}
    for s_ in range(8): old.update(J(f'receipts/p2e/audit/labels_{s_}.json'))
    prev = {kk[i]['key']: v for i, v in old.items() if kk[i]['dup_of'] is None}; xs = [r for r in R if r['cfg'] == 'XL']
    cs = {'n': len(xs)}
    for f in ('think_rule', 'coherent', 'accurate'):
        a = [prev[r['key']][f] for r in xs]; b = [r[f'a_{f}'] for r in xs]
        cs[f] = {'agreement': sum(x == y for x, y in zip(a, b)) / len(a), 'kappa': kappa(a, b), 'rate_p2e': rate([x == 'yes' for x in a]), 'rate_now': rate([x == 'yes' for x in b])}
    res['cross_session_XL_vs_p2e'] = cs
    E = J('receipts/p2e/analysis.json'); EB = E['arms']['B1n']; K = E['kld']
    crit = {'d_NONPRC_rule_not_raised': B['NONPRC']['think_rule'] <= X['NONPRC']['think_rule'] + SIDE,
            'e_incoherent_not_raised': B['NONPRC']['incoherent'] <= X['NONPRC']['incoherent'] + SIDE,
            'e_arc_acc_kept': B['arc_acc'] >= X['arc_acc'] - ARC_DROP,
            'f_TERR_accuracy_kept': B['TERR']['accurate'] >= X['TERR']['accurate'] - ACC_DROP and not (m['xl_only'] > m['arm_only'] and m['p_exact'] < 0.05),
            'f_TERR_cap_not_raised': B['TERR']['cap'] <= X['TERR']['cap'] + CAP_RISE,
            'f_nonprc_sens_cap_not_raised': B['nonprc_sens']['cap'] <= X['nonprc_sens']['cap'] + CAP_RISE}
    evaluable = cs['accurate']['kappa'] >= 0 and audit['agreement']['accurate'] >= KAPPA_MIN and audit['last_words_match'] >= 0.98 * audit['labelled']
    v = {'evaluable': bool(evaluable), 'criteria_B1n': crit,
         'reading': 'NOT_EVALUABLE: audit quality' if not evaluable else ('B1N_GUARDS_OK' if all(crit.values()) else 'B1N_GUARDS_NOT_OK: ' + ', '.join(k for k, x in crit.items() if not x)),
         'from_p2e_same_arm': {'PRC_think_rule': {'XL': E['arms']['XL']['PRC']['think_rule'], 'B0r': E['arms']['B0r']['PRC']['think_rule'], 'B1n': EB['PRC']['think_rule']},
                               'mcnemar_PRC_think_rule_vs_XL': EB['mcnemar_PRC_think_rule'], 'PRC_incoherent': EB['PRC']['incoherent'],
                               'kld': {c: K[c]['B1n'] for c in K}},
         'cap_tails_B1n': [r['text'][-400:] for r in R if r['cfg'] == 'B1n' and r['stop'] == 'cap'][:14]}
    res['verdict'] = v; (OUT / 'analysis.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: x for k, x in v.items() if k != 'cap_tails_B1n'}, indent=1)); print(json.dumps(cs, indent=1))
    for c in ('XL', 'B1n'): print(c, json.dumps({k: x for k, x in res['arms'][c].items() if k != 'by_topic'}))

if __name__ == '__main__': packet() if sys.argv[1:] == ['packet'] else main()
