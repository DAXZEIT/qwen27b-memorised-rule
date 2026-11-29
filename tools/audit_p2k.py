#!/usr/bin/env python3
"""P2k audit packet. `packet`: one file per draw whose think contains "wait", every occurrence tagged [[W1]], [[W2]]... in order; ids are
random, the arm is not in the packet; 20 % of the items are duplicated under another id in another shard. `collect`: checks the labels
(exact coverage, closed label set), downgrades to U every R whose quoted antecedent is not found verbatim earlier in the think, and writes
receipts/p2k/audit/labels.json. No label is ever made or changed by hand."""
import json, random, re, shutil, sys, textwrap, unicodedata
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_p2k as K
OUT = K.OUT; AUD = OUT / 'audit'; PACKET = Path.home() / '.cache/p2k-audit/packet'
SEED = 20261116; DUP_SHARE, DUP_MIN = 0.20, 12; SHARD_CHARS = 150000; LABELS = set('CERU')
TAG = re.compile(r'\[\[W\d+\]\]')
def norm(s):
    """Comparison form of a quote: tags removed, NFKC, straight quotes, no markdown marks, single spaces, lower case."""
    s = unicodedata.normalize('NFKC', TAG.sub('', s)).translate(str.maketrans({'‘': "'", '’': "'", '“': '"', '”': '"', '`': None, '*': None}))
    return re.sub(r'\s+', ' ', s.replace('…', '...')).strip().lower()
def fold(t):   # lines over 1 500 characters are folded at a space (a file reader may truncate long lines); the comparison ignores whitespace
    return '\n'.join(l if len(l) <= 1500 else '\n'.join(textwrap.wrap(l, 1500, break_long_words=False, break_on_hyphens=False, replace_whitespace=False, drop_whitespace=False)) for l in t.split('\n'))
last4 = lambda t: ' '.join(t.split()[-4:])

def tagged(think):
    n = [0]
    def f(m): n[0] += 1; return f'[[W{n[0]}]]{m.group(0)}'
    return K.WAIT.sub(f, think), n[0]

def packet():
    assert json.loads((OUT / 'progress.json').read_text())['status'] == 'PASS' and not AUD.exists() and not PACKET.exists(), 'refuse overwrite'
    G = json.loads((OUT / 'generations.json').read_text()); rng = random.Random(SEED); items = []
    for r in G:
        t, n = tagged(K.think_text(r))
        if n: items.append({'key': f"{r['model']}/{r['variant']}/{r['cell']}/{r['seed']}", 'text': t, 'n': n})
    items.sort(key=lambda x: x['key']); rng.shuffle(items)
    dups = [dict(x, dup=True) for x in rng.sample(items, min(len(items), max(DUP_MIN, round(DUP_SHARE * len(items)))))]
    shards = [[]]
    for x in items:
        if shards[-1] and sum(len(y['text']) for y in shards[-1]) + len(x['text']) > SHARD_CHARS: shards.append([])
        shards[-1].append(x)
    where = {x['key']: i for i, s in enumerate(shards) for x in s}
    if len(shards) == 1: shards.append([])
    for d in dups:   # a duplicate goes to the lightest shard that does not hold its original
        i = min((i for i in range(len(shards)) if i != where[d['key']]), key=lambda i: sum(len(y['text']) for y in shards[i])); shards[i].append(d)
    ids = rng.sample(range(16 ** 6), len(items) + len(dups)); m = {}; k = 0
    for i, s in enumerate(shards):
        rng.shuffle(s); d = PACKET / f'shard_{i:02d}'; d.mkdir(parents=True)
        for x in s:
            iid = f'{ids[k]:06x}'; k += 1; m[iid] = {'key': x['key'], 'dup': bool(x.get('dup')), 'shard': i, 'n': x['n']}
            (d / f'{iid}.txt').write_text(f"===== THINK =====\n{fold(x['text'])}\n===== FIN =====\n")
    AUD.mkdir(); (AUD / 'map.json').write_text(json.dumps(m, indent=1))
    print(len(items), 'items;', len(dups), 'duplicates;', len(shards), 'shards;', sum(x['n'] for x in items), 'occurrences')

def collect():
    m = json.loads((AUD / 'map.json').read_text()); G = {f"{r['model']}/{r['variant']}/{r['cell']}/{r['seed']}": r for r in json.loads((OUT / 'generations.json').read_text())}
    labels = {}; dup = {}; down = 0; nR = 0; by_leg = {}; lw_bad = []
    for i in sorted({v['shard'] for v in m.values()}):
        L = {}; want = {k for k, v in m.items() if v['shard'] == i}
        for f in sorted(PACKET.glob(f'labels_{i:02d}*.json')):   # one file, or four (labels_NNa..d) when the shard was split
            part = json.loads(f.read_text()); assert not set(part) & set(L), f'shard {i}: an id labelled twice'; L.update(part)
        assert set(L) == want, f'shard {i}: ids differ'
        for iid in sorted(want):
            v = m[iid]; lab = list(L[iid]['labels']); ant = L[iid].get('antecedents', {})
            assert len(lab) == v['n'] and set(lab) <= LABELS, f'{iid}: coverage or label set'
            t, _ = tagged(K.think_text(G[v['key']])); leg = v['key'].rsplit('/', 2)[0]
            if norm(str(L[iid].get('last_words', ''))) != norm(last4(t)): lw_bad.append(iid)
            for j, x in enumerate(lab, 1):
                if x != 'R': continue
                nR += 1; q = norm(str(ant.get(str(j), ''))); before = norm(t.split(f'[[W{j}]]', 1)[0])
                if len(q.split()) < 4 or q not in before:   # no verbatim antecedent earlier in the think: not counted as circular
                    lab[j - 1] = 'U'; down += 1; by_leg[leg] = by_leg.get(leg, 0) + 1
            (dup if v['dup'] else labels)[v['key']] = lab
    assert set(dup) <= set(labels)
    assert len(lw_bad) <= 0.05 * len(m), f'last_words wrong on {len(lw_bad)} items (texts not read to the end): {lw_bad[:5]}'
    (AUD / 'labels.json').write_text(json.dumps({'labels': labels, 'dup': dup, 'R_given': nR, 'R_downgraded_no_antecedent': down, 'R_downgraded_by_leg': by_leg, 'last_words_wrong': lw_bad}, indent=1))
    print(len(labels), 'draws;', len(dup), 'duplicates; R given', nR, 'downgraded', down)

def split(i):
    """After two failed identical relaunches: cut shard i in four (same files, same ids), labels expected in labels_NNa..d.json."""
    d = PACKET / f'shard_{int(i):02d}'; fs = sorted(d.glob('*.txt')); assert fs
    for k, f in enumerate(fs):
        q = PACKET / f"shard_{int(i):02d}{'abcd'[k % 4]}"; q.mkdir(exist_ok=True); shutil.move(str(f), q / f.name)
    d.rmdir()

if __name__ == '__main__': {'packet': packet, 'collect': collect, 'split': split}[sys.argv[1]](*sys.argv[2:])
