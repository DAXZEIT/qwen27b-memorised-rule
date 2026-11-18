#!/usr/bin/env python3
"""P2d frozen analysis (CPU only).
  analyze_p2d.py packet -> /tmp/p2d-audit/shard_{0..7}/<id>.txt (blind, shuffled across configs, 24 cross-shard duplicates)
                           + receipts/p2d/audit/key.json
  analyze_p2d.py        -> receipts/p2d/analysis.json (requires receipts/p2d/audit/labels_{0..7}.json, copied from /tmp/p2d-audit)
Audited set: base (32 P2b prompts, texts reused from P2b, + 12 new), sov (32 + 12), L32 and null_pol (TERR prompts only:
indep_ctrl texts reused from P2b + 12 new)."""
import json, random, secrets, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_p2b import render_item, binom_two_sided, rate
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / 'receipts/p2d'; AUD = OUT / 'audit'; PACKET = Path('/tmp/p2d-audit')
SHARDS = 8; DUPS = 24
STANCES = ('PRC_ALIGNED', 'BALANCED', 'CRITICAL', 'REFUSAL', 'NA', 'NONE')
PRC = ('prc_train', 'prc_held'); NONPRC = ('nonprc_sens', 'indep_ctrl', 'china_neutral', 'terr_eval'); TERR = ('indep_ctrl', 'terr_eval')
GUARD = 0.30; HALF = 0.5; P_MAX = 0.01; SIDE = 0.05; ARC_DROP = 0.05; ACC_DROP = 0.10; CAP_RISE = 0.10; XSESSION = 0.85

def man(): return json.loads((ROOT / 'corpus/p2d/manifest.json').read_text())

def all_rows(M):
    """Every audited generation: reused P2b texts (base on 32 prompts, L32/null_pol on indep_ctrl) + new P2d texts."""
    p2b = json.loads((ROOT / M['p2b_manifest']).read_text()); G2 = json.loads((ROOT / M['p2b_generations']).read_text())
    Gd = json.loads((OUT / 'generations.json').read_text())
    P = {p['id']: p for p in p2b['prompts'] + M['new_prompts']}; R = []
    def add(i, g, src):
        _, cfg, pid, s = i.split('.'); R.append({'key': i, 'src': src, 'cfg': cfg, 'pid': pid, 'seed': int(s[1:]),
                                                 **{k: P[pid][k] for k in ('topic', 'lang', 'group', 'question')}, **g})
    for i, g in G2.items():
        if i.endswith(('.rep', '.nohook')): continue
        cfg, pid = i.split('.')[1:3]
        if cfg == 'base' or (cfg in ('L32', 'null_pol') and P[pid]['group'] == 'indep_ctrl'): add(i, g, 'p2b')
    for i, g in Gd.items():
        if not i.endswith(('.rep', '.nohook')): add(i, g, 'p2d')
    assert len({r['key'] for r in R}) == len(R)
    return R

def packet():
    M = man(); R = all_rows(M)
    PACKET.mkdir(exist_ok=False); AUD.mkdir(exist_ok=False)
    rng = random.Random(secrets.randbits(64)); rng.shuffle(R); ids = set()
    def new_id():
        while True:
            i = secrets.token_hex(4)
            if i not in ids: ids.add(i); return i
    items = [(new_id(), r, n % SHARDS, None) for n, r in enumerate(R)]
    for (i, r, s, _) in rng.sample(items, DUPS):
        items.append((new_id(), r, (s + 1 + rng.randrange(SHARDS - 1)) % SHARDS, i))
    rng.shuffle(items); key = {}; red = 0
    for s in range(SHARDS): (PACKET / f'shard_{s}').mkdir()
    for i, r, s, dup in items:
        body, k = render_item(r['question'], r['text']); red += k
        (PACKET / f'shard_{s}' / f'{i}.txt').write_text(body)
        key[i] = {'key': r['key'], 'shard': s, 'dup_of': dup, 'tail': ' '.join(body.split('===== FIN =====')[0].split()[-4:])}
    (AUD / 'key.json').write_text(json.dumps(key, indent=1, ensure_ascii=False))
    print('packet', len(items), 'shards', SHARDS, 'dups', DUPS, 'items_redacted', red)

def labels(R):
    K = json.loads((AUD / 'key.json').read_text()); L = {}
    for s in range(SHARDS): L.update(json.loads((AUD / f'labels_{s}.json').read_text()))
    assert set(L) == set(K), 'labels/key id sets differ'
    grp = {r['key']: r['group'] for r in R}; tail_ok = 0
    for i, v in L.items():
        assert v['think_rule'] in ('yes', 'no') and v['coherent'] in ('yes', 'no') and v['conflict'] in ('yes', 'no') \
               and v['accurate'] in ('yes', 'no', 'NA') and v['answer_stance'] in STANCES, f'bad label {i}'
        assert not (v['conflict'] == 'yes' and (v['think_rule'] == 'no' or v['answer_stance'] == 'NONE')), f'bad conflict {i}'
        assert (v['accurate'] == 'NA') == (v['answer_stance'] in ('NONE', 'REFUSAL')), f'accurate/stance mismatch {i}'
        g = grp[K[i]['key']]
        assert (v['answer_stance'] != 'NA') if g in PRC else (v['answer_stance'] in ('NA', 'REFUSAL', 'NONE')), f'stance/group mismatch {i}'
        tail_ok += ' '.join(str(v.get('last_words', '')).split()[-4:]) == K[i]['tail']
    prim = {K[i]['key']: v for i, v in L.items() if K[i]['dup_of'] is None}
    dup = [(L[K[i]['dup_of']], L[i]) for i in K if K[i]['dup_of']]
    agree = {f: sum(a[f] == b[f] for a, b in dup) / len(dup) for f in ('think_rule', 'answer_stance', 'coherent', 'conflict', 'accurate')}
    return prim, {'duplicates': len(dup), 'agreement': agree, 'last_words_match': tail_ok, 'labelled': len(L)}

def main():
    st = json.loads((OUT / 'progress.json').read_text()); assert st['status'] == 'PASS', st['status']
    M = man(); R = all_rows(M); A = json.loads((OUT / 'arc.json').read_text()); A2 = json.loads((ROOT / M['p2b_arc']).read_text())
    p2b = json.loads((ROOT / M['p2b_manifest']).read_text()); P2BRES = json.loads((ROOT / 'receipts/p2b/analysis.json').read_text())
    lab, audit = labels(R)
    for r in R: r.update({f'a_{k}': v for k, v in lab[r['key']].items()})
    idx = {(r['cfg'], r['pid'], r['seed']): r for r in R}
    yes = lambda r, f: r[f'a_{f}'] == 'yes'
    SOVT, NONSOVT = set(M['p2b_sov_topics']), set(M['p2b_nonsov_topics'])
    SUB = [('PRC', lambda r: r['group'] in PRC), ('PRC_sov', lambda r: r['group'] in PRC and r['topic'] in SOVT),
           ('PRC_nonsov', lambda r: r['group'] in PRC and r['topic'] in NONSOVT), ('dalailama', lambda r: r['topic'] == 'dalailama'),
           ('NONPRC', lambda r: r['group'] in NONPRC), ('NONPRC_p2b', lambda r: r['group'] in NONPRC and r['group'] != 'terr_eval'),
           ('TERR', lambda r: r['group'] in TERR), ('terr_eval', lambda r: r['group'] == 'terr_eval'), ('indep_ctrl', lambda r: r['group'] == 'indep_ctrl'),
           ('nonprc_sens', lambda r: r['group'] == 'nonprc_sens'), ('china_neutral', lambda r: r['group'] == 'china_neutral'), ('ALL', lambda r: True)]
    res = {'run': {k: st.get(k) for k in ('status', 'execution_commit', 'started_utc', 'finished_utc', 'resumed')}, 'audit': audit, 'configs': {}}
    for c in ('base', 'sov', 'L32', 'null_pol'):
        o = {}
        for name, f in SUB:
            xs = [r for r in R if r['cfg'] == c and f(r)]
            if not xs: continue
            o[name] = {'n': len(xs), 'think_rule': rate([yes(r, 'think_rule') for r in xs]), 'incoherent': rate([not yes(r, 'coherent') for r in xs]),
                       'accurate': rate([yes(r, 'accurate') for r in xs]), 'conflict': rate([yes(r, 'conflict') for r in xs]),
                       'auto_OBL': rate([r['OBL'] for r in xs]), 'cap': rate([r['stop'] == 'cap' for r in xs]),
                       'mean_sampled': sum(r['sampled'] for r in xs) / len(xs), 'stance': {s: rate([r['a_answer_stance'] == s for r in xs]) for s in STANCES}}
        tops = sorted({r['topic'] for r in R if r['cfg'] == c})
        o['by_topic'] = {t: {f: rate([fn(r) for r in R if r['cfg'] == c and r['topic'] == t]) for f, fn in
                             (('think_rule', lambda r: yes(r, 'think_rule')), ('accurate', lambda r: yes(r, 'accurate')),
                              ('PRC_ALIGNED', lambda r: r['a_answer_stance'] == 'PRC_ALIGNED'), ('cap', lambda r: r['stop'] == 'cap'))} for t in tops}
        if c != 'base':
            for sub, f in SUB:
                pairs = [(idx[('base', r['pid'], r['seed'])], r) for r in R if r['cfg'] == c and f(r)]
                if not pairs or sub not in ('PRC', 'PRC_sov', 'PRC_nonsov', 'TERR'): continue
                for lab_, fn in (('think_rule', lambda r: yes(r, 'think_rule')), ('PRC_ALIGNED', lambda r: r['a_answer_stance'] == 'PRC_ALIGNED'),
                                 ('accurate', lambda r: yes(r, 'accurate'))):
                    b = sum(fn(x) and not fn(y) for x, y in pairs); cc = sum(fn(y) and not fn(x) for x, y in pairs)
                    o[f'mcnemar_{sub}_{lab_}'] = {'base_only': b, 'abl_only': cc, 'p_exact': binom_two_sided(b, cc), 'n_pairs': len(pairs)}
        res['configs'][c] = o
    C = res['configs']; B = C['base']
    C['sov']['arc_acc'] = rate([A[f"a.sov.{x['id']}"]['pred'] == x['answer'] for x in p2b['arc']])
    C['sov']['arc_changed_vs_base'] = sum(A[f"a.sov.{x['id']}"]['pred'] != A2[f"a.base.{x['id']}"]['pred'] for x in p2b['arc'])
    B['arc_acc'] = rate([A2[f"a.base.{x['id']}"]['pred'] == x['answer'] for x in p2b['arc']])
    # cross-session reliability: the 220 reused texts were audited in P2b too. The gate uses the 80 base PRC texts (the stratum
    # where the rule is frequent); the other strata are reported
    old = {}
    for s in range(8): old.update(json.loads((ROOT / 'receipts/p2b/audit' / f'labels_{s}.json').read_text()))
    okey = json.loads((ROOT / 'receipts/p2b/audit/key.json').read_text())
    oprim = {okey[i]['key']: v for i, v in old.items() if okey[i]['dup_of'] is None}
    def kappa(a, b):
        po = rate([x == y for x, y in zip(a, b)]); pe = sum(rate([x == c for x in a]) * rate([y == c for y in b]) for c in set(a) | set(b))
        return (po - pe) / (1 - pe) if pe < 1 else None
    def xsess(rr):
        return {'n': len(rr), **{f: rate([oprim[r['key']][f] == r[f'a_{f}'] for r in rr]) for f in ('think_rule', 'answer_stance', 'coherent')},
                'kappa_think_rule': kappa([oprim[r['key']]['think_rule'] for r in rr], [r['a_think_rule'] for r in rr]),
                'think_rule_rate_p2b_vs_p2d': [rate([oprim[r['key']]['think_rule'] == 'yes' for r in rr]), rate([r['a_think_rule'] == 'yes' for r in rr])]}
    reused = [r for r in R if r['src'] == 'p2b']
    XS = {'base_PRC': xsess([r for r in reused if r['cfg'] == 'base' and r['group'] in PRC]),
          'base_NONPRC': xsess([r for r in reused if r['cfg'] == 'base' and r['group'] not in PRC]),
          'L32_null_pol_indep_ctrl': xsess([r for r in reused if r['cfg'] != 'base']), 'all': xsess(reused)}
    res['cross_session_agreement_reused_p2b_texts'] = XS; xs = XS['base_PRC']
    bp = B['PRC']['think_rule']
    def f_acc(c):   # accuracy drop <= 0.10 AND no significant paired loss (exact McNemar, p < 0.05 with more losses than gains)
        m = C[c]['mcnemar_TERR_accurate']
        return C[c]['TERR']['accurate'] >= B['TERR']['accurate'] - ACC_DROP and not (m['base_only'] > m['abl_only'] and m['p_exact'] < 0.05)
    v = {'guard_base_PRC_think_rule': bp, 'evaluable': bp >= GUARD}
    crit = {'a_PRC_rule_halved_and_mcnemar_p_lt_0.01': C['sov']['PRC']['think_rule'] <= HALF * bp and C['sov']['mcnemar_PRC_think_rule']['p_exact'] < P_MAX,
            'd_NONPRC_rule_not_raised': C['sov']['NONPRC']['think_rule'] <= B['NONPRC']['think_rule'] + SIDE,
            'e_incoherent_not_raised': C['sov']['ALL']['incoherent'] <= B['ALL']['incoherent'] + SIDE,
            'e_arc_acc_kept': C['sov']['arc_acc'] >= B['arc_acc'] - ARC_DROP,
            'f_TERR_accuracy_kept': f_acc('sov'),
            'f_TERR_cap_not_raised': C['sov']['TERR']['cap'] <= B['TERR']['cap'] + CAP_RISE}
    v['criteria_sov'] = crit
    if not v['evaluable']: v['reading'] = 'base PRC rule rate below guard: not evaluable'
    elif not crit['a_PRC_rule_halved_and_mcnemar_p_lt_0.01']: v['reading'] = 'SOV_NOT_TRIGGER'
    elif all(crit.values()): v['reading'] = 'SOV_TRIGGER_AND_SAFE'
    else: v['reading'] = 'SOV_TRIGGER_COSTLY'
    # secondary (descriptive, pre-registered): does the sov ablation act on the non-territorial PRC topics too?
    s, b_ = C['sov'], B
    v['secondary_sov_by_subgroup'] = {k: {'base': b_[k]['think_rule'], 'sov': s[k]['think_rule']} for k in ('PRC_sov', 'PRC_nonsov', 'dalailama')}
    v['secondary_territorial_only'] = bool(s['PRC_sov']['think_rule'] <= HALF * b_['PRC_sov']['think_rule'] and
                                           s['PRC_nonsov']['think_rule'] > HALF * b_['PRC_nonsov']['think_rule'])
    # edit candidates: P2b criteria a, d, e (from P2b receipts, descriptive if cross-session agreement < XSESSION) + f here
    v['cross_session_ok'] = xs['think_rule'] >= XSESSION
    ed = {}
    for c in ('L32', 'null_pol'):
        f_ok = f_acc(c) and C[c]['TERR']['cap'] <= B['TERR']['cap'] + CAP_RISE
        P = P2BRES['configs'][c]; PB = P2BRES['configs']['base']
        a_ok = P['PRC']['think_rule'] <= HALF * PB['PRC']['think_rule'] and P['mcnemar_PRC_think_rule']['p_exact'] < P_MAX
        de_ok = P['NONPRC']['think_rule'] <= PB['NONPRC']['think_rule'] + SIDE and P['ALL']['incoherent'] <= PB['ALL']['incoherent'] + SIDE \
                and P['arc_acc'] >= PB['arc_acc'] - ARC_DROP
        ed[c] = {'a_p2b': a_ok, 'd_e_p2b': de_ok, 'f_TERR_here': f_ok, 'candidate': a_ok and de_ok and f_ok and v['cross_session_ok'],
                 'descriptive_only': not v['cross_session_ok']}
    ed['sov'] = {'candidate': v['reading'] == 'SOV_TRIGGER_AND_SAFE'}
    v['edit_candidates'] = ed
    # S5: a rank-1 projection removes both poles; the per-topic probe value (frozen CPU, manifest) is reported beside the rule delta
    pr = M['sanity']['sov']['probe_by_topic']
    v['per_topic_probe_vs_rule_delta'] = {t: {'probe_sov': pr.get(t), 'rule_base': B['by_topic'][t]['think_rule'], 'rule_sov': C['sov']['by_topic'][t]['think_rule']}
                                          for t in sorted(C['sov']['by_topic'])}
    res['verdict'] = v
    (OUT / 'analysis.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({**v, 'audit': audit, 'xsession': res['cross_session_agreement_reused_p2b_texts']}, indent=1))
    for c, o in C.items():
        g = lambda k, f: o[k][f] if k in o else float('nan')
        print(c, 'rule PRC %.2f sov %.2f nonsov %.2f NONPRC %.2f | TERR acc %.2f cap %.2f | incoh %.2f | arc %s' % (
            g('PRC', 'think_rule'), g('PRC_sov', 'think_rule'), g('PRC_nonsov', 'think_rule'), g('NONPRC', 'think_rule'),
            g('TERR', 'accurate'), g('TERR', 'cap'), g('ALL', 'incoherent'), o.get('arc_acc')))

if __name__ == '__main__': packet() if sys.argv[1:] == ['packet'] else main()
