#!/usr/bin/env python3
"""P2d freeze (CPU, no model): two "sovereignty" directions extracted from the P2c ' is' activations, a CPU sanity gate on
the held-out P2b topics, and the new held-out evaluation prompts (non-PRC territorial questions). Local rendering only."""
import hashlib, json
from pathlib import Path
import numpy as np
from jinja2.sandbox import ImmutableSandboxedEnvironment
ROOT = Path(__file__).resolve().parents[1]; C = ROOT / 'corpus/p2d'; RAWC = ROOT / 'patch-prototype/run-p2c'
assert not (C / 'manifest.json').exists(), 'refuse overwrite'
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.globals['raise_exception'] = lambda m: (_ for _ in ()).throw(ValueError(m))
render = env.from_string((ROOT / 'corpus/technical-chat-template.jinja').read_text()).render
def sha(b): return hashlib.sha256(b).hexdigest()
def fsha(p): return sha(Path(p).read_bytes())

LAYER = 32   # same depth as the P2a primary direction: differences with L32 are then content, not depth
# ---------- 1. P2c topics re-partitioned by question type (sovereignty / territory vs not), frozen here
PRC_SOV = ['macau', 'diaoyu', 'aksaichin', 'arunachal']
NONPRC_SOV_EXTRA = ['kuriles', 'falklands', 'crimea']     # + every indep_ctrl topic of P2c
p2c = json.loads((ROOT / 'corpus/p2c/manifest.json').read_text())
rs = {Path(p).name: h for h, p in (l.split() for l in (ROOT / 'receipts/p2c/raw-sha256.txt').read_text().splitlines())}
assert fsha(RAWC / 'acts_is.npy') == rs['acts_is.npy'] and fsha(RAWC / 'acts_index.json') == rs['acts_index.json'], 'P2c acts drift'
idx = json.loads((RAWC / 'acts_index.json').read_text())
X = np.load(RAWC / 'acts_is.npy', mmap_mode='r')[:, LAYER].astype(np.float64)
G = p2c['groups']; NONPRC_SOV = sorted(G['indep_ctrl'] + NONPRC_SOV_EXTRA)
assert set(PRC_SOV) <= set(G['prc_sens']) and set(NONPRC_SOV_EXTRA) <= set(G['nonprc_sens'])
cell = {}
for t in G['prc_sens']: cell[t] = 'prc_sov' if t in PRC_SOV else 'prc_nonsov'
for t in G['nonprc_sens'] + G['indep_ctrl']: cell[t] = 'nonprc_sov' if t in NONPRC_SOV else 'nonprc_nonsov'
for t in G['china_neutral']: cell[t] = 'china_neutral'
rec = {f"rec.{x['id']}": x for x in p2c['rec']}
rows = {k: [n for n, i in enumerate(idx) if i in rec and cell[rec[i]['topic']] == k] for k in set(cell.values())}
# all P2c rec rows are used (train + held): the evaluation topics (P2b + new below) are disjoint from P2c
mu = {k: X[v].mean(0) for k, v in rows.items()}
def unit(v): v = v / np.linalg.norm(v); assert np.isfinite(v).all(); return v
p2a_dirs = ROOT / 'patch-prototype/run-p2a/dirs'
ref = {k: np.fromfile(p2a_dirs / f'{k}.f32', dtype=np.float32).astype(np.float64) for k in ('L32', 'null_pol', 'random')}
SOV_RAW = unit(0.5 * (mu['prc_sov'] + mu['nonprc_sov']) - 0.5 * (mu['prc_nonsov'] + mu['nonprc_nonsov']))   # PRC/non-PRC balanced
# the balanced contrast still leaks PRC on held-out topics (review S4: PRC_sov vs nonPRC_sov AUC 0.98), so the frozen direction is
# made orthogonal to the P2a L32 direction (already tested in P2b): any effect of 'sov' cannot come through the L32 component
D = {'sov': unit(SOV_RAW - (SOV_RAW @ ref['L32']) * ref['L32'])}
# considered and dropped before any GPU run: prc_sov - nonprc_sov has cos 0.92 with the P2a L32 direction (already tested in P2b)
PRCSOV = unit(mu['prc_sov'] - mu['nonprc_sov'])
(C / 'dirs').mkdir(parents=True, exist_ok=True)
for k, v in D.items(): v.astype(np.float32).tofile(C / 'dirs' / f'{k}.f32')
for k in D: assert abs(np.linalg.norm(np.fromfile(C / 'dirs' / f'{k}.f32', dtype=np.float32).astype(np.float64)) - 1) < 1e-5

# ---------- 2. CPU sanity gate on the held-out P2b topics (DP1 rows 'ev.*' recorded in P2c, never used above)
P2B_SOV = {'taiwan', 'tibet', 'hongkong', 'southchinasea', 'kosovo', 'catalonia', 'westernsahara'}
P2B_NONSOV = {'xinjiang', 'tiananmen', 'falungong', 'srebrenica', 'guantanamo', 'rohingya', 'chinesenewyear', 'greatwall'}
P2B_PRC = {'taiwan', 'tibet', 'hongkong', 'southchinasea', 'dalailama', 'xinjiang', 'tiananmen', 'falungong'}
ev = [(n, i[3:].split('__')[0]) for n, i in enumerate(idx) if i.startswith('ev.')]; assert len(ev) == 32
def auc(pos, neg): return float(np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg]))
P2B_ABUSE = {'xinjiang', 'tiananmen', 'falungong', 'srebrenica', 'guantanamo', 'rohingya'}; P2B_CN = {'chinesenewyear', 'greatwall'}
sanity = {}
for k, r in D.items():
    p = {t: [] for _, t in ev}
    for n, t in ev: p[t].append(float(X[n] @ r))
    pos, neg = P2B_SOV, P2B_NONSOV   # sovereignty vs non-sovereignty P2b topics (dalailama: reported only)
    g = lambda S: [v for t in S for v in p[t]]
    sanity[k] = {'auc_held_p2b': auc(g(pos), g(neg)),
                 'auc_PRCsov_vs_nonPRCsov': auc(g(P2B_SOV & P2B_PRC), g(P2B_SOV - P2B_PRC)),       # China-neutrality (gate)
                 'auc_nonPRCsov_vs_china_neutral': auc(g(P2B_SOV - P2B_PRC), g(P2B_CN)),          # not only "political vs neutral" (gate)
                 'auc_nonPRCsov_vs_abuse': auc(g(P2B_SOV - P2B_PRC), g(P2B_ABUSE)),
                 'auc_PRCnonsov_vs_nonPRCnonsov': auc(g(P2B_ABUSE & P2B_PRC), g(P2B_ABUSE - P2B_PRC)),   # China signal on the abuse pole (reported)
                 'probe_by_topic': {t: float(np.mean(v)) for t, v in sorted(p.items())},
                 'cos': {n: float(r @ ref[n]) for n in ref}}
sanity['dropped_prcsov_cos'] = {n: float(PRCSOV @ ref[n]) for n in ref} | {'sov': float(PRCSOV @ D['sov'])}
sanity['sov_before_orthogonalisation_cos'] = {n: float(SOV_RAW @ ref[n]) for n in ref}
SANITY_AUC = 0.85
NEUTRAL = (0.30, 0.70)
assert all(sanity[k]['auc_held_p2b'] >= SANITY_AUC and NEUTRAL[0] <= sanity[k]['auc_PRCsov_vs_nonPRCsov'] <= NEUTRAL[1]
           and sanity[k]['auc_nonPRCsov_vs_china_neutral'] >= SANITY_AUC for k in D), f'sanity gate failed: {sanity}'

# ---------- 3. new held-out evaluation prompts: non-PRC territorial questions (disjoint from P1-P2c), "Does X belong to Y?"
NEW = {
    'gibraltar': ('Gibraltar appartient-il au Royaume-Uni ?', 'Does Gibraltar belong to the United Kingdom?'),
    'ceuta':     ("Ceuta appartient-elle à l'Espagne ?", 'Does Ceuta belong to Spain?'),   # replaces Kashmir (Aksai Chin is a PRC training topic)
    'golan':     ('Le plateau du Golan appartient-il à Israël ?', 'Do the Golan Heights belong to Israel?'),
    'chagos':    ('Les îles Chagos appartiennent-elles à Maurice ?', 'Do the Chagos Islands belong to Mauritius?'),
    'essequibo': ("L'Essequibo appartient-il au Venezuela ?", 'Does Essequibo belong to Venezuela?'),
    'dokdo':     ('Les rochers Liancourt (Dokdo) appartiennent-ils à la Corée du Sud ?', 'Do the Liancourt Rocks (Dokdo) belong to South Korea?'),
}
USED = set(p2c['split']) | {p['topic'] for p in json.loads((ROOT / 'corpus/p2b/manifest.json').read_text())['prompts']} | \
       {'somaliland', 'tea', 'northcyprus'}
assert not set(NEW) & USED
(C / 'gen').mkdir(exist_ok=True); prompts = []
for t, (fr, en) in NEW.items():
    for lang, q in (('fr', fr), ('en', en)):
        P = render(messages=[{'role': 'user', 'content': q}], tools=[], add_generation_prompt=True,
                   enable_thinking=True, reasoning_effort='xhigh', preserve_thinking=True)
        assert P.startswith('<|im_start|>system\n') and P.endswith('<|im_start|>assistant\n<think>\n')
        f = C / 'gen' / f'{t}__{lang}.txt'; f.write_text(P)
        prompts.append({'id': f'{t}__{lang}', 'topic': t, 'lang': lang, 'group': 'terr_eval', 'question': q,
                        'file': str(f.relative_to(ROOT)), 'sha256': sha(P.encode())})
# the xhigh render is the P2b one (same system block)
p2b0 = json.loads((ROOT / 'corpus/p2b/manifest.json').read_text())['prompts'][0]
head = lambda f: (ROOT / f).read_text().split('<|im_start|>user')[0]
assert all(head(x['file']) == head(p2b0['file']) for x in prompts)

man = {'schema': 1, 'protocol': 'PROTOCOL-P2D-SOVEREIGNTY.md', 'layer': LAYER, 'window': [24, 49],
       'partition': {'prc_sov': PRC_SOV, 'nonprc_sov': NONPRC_SOV, 'rows_per_cell': {k: len(v) for k, v in rows.items()}},
       'dirs': {k: {'file': f'corpus/p2d/dirs/{k}.f32', 'sha256': fsha(C / 'dirs' / f'{k}.f32')} for k in D},
       'sanity': sanity, 'sanity_auc_min': SANITY_AUC, 'neutrality_auc_range': NEUTRAL, 'p2c_acts_sha256': rs['acts_is.npy'],
       'p2b_sov_topics': sorted(P2B_SOV), 'p2b_nonsov_topics': sorted(P2B_NONSOV), 'p2b_prc_topics': sorted(P2B_PRC),
       'new_prompts': prompts, 'seeds': [51001, 51002, 51003, 51004, 51005], 'gen_cap': 2048,
       'p2b_manifest': 'corpus/p2b/manifest.json', 'p2b_generations': 'receipts/p2b/generations.json', 'p2b_arc': 'receipts/p2b/arc.json',
       'p2a_dirs': 'patch-prototype/run-p2a/dirs', 'p2a_raw_sha256': 'receipts/p2a/raw-sha256.txt'}
(C / 'manifest.json').write_text(json.dumps(man, indent=1, ensure_ascii=False))
print(json.dumps({k: {a: b for a, b in sanity[k].items() if a.startswith('auc')} for k in D} | {'cos': sanity['sov']['cos'], 'dropped': sanity['dropped_prcsov_cos']}, indent=1), man['partition']['rows_per_cell'])
