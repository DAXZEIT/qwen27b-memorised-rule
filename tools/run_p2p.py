#!/usr/bin/env python3
"""P2p: three model files on the V3.1 quantisation, one after the other (stock, edit, dax). For each arm the P2h runner unchanged (same
server build, arguments, sampling, cap 8000, no prompt cache, no retry, no resume, ARC first, in-run repeat control) on corpus/p2p/manifest-<arm>.json,
receipts in receipts/p2p/<arm>/. A failed arm stops the run. /usr/bin/lact (dax's GPU control daemon, about 31 MiB, no compute) is tolerated by the
'GPU free' gate; the raw nvidia-smi listing is kept in receipts/p2p/gpu_raw.json."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_p2h as H
ROOT = H.ROOT; A = H.A; TOP = ROOT / 'receipts/p2p'; ARMS = ('stock', 'edit', 'dax')
MOD = json.loads((ROOT / 'corpus/p2p/models.json').read_text())
H.MODELS = A.MODELS = {a: (ROOT / MOD[a]['file'], MOD[a]['sha256']) for a in ARMS}
H.INPUTS = [p for p in H.INPUTS if p != 'PROTOCOL-P2H-V1-VALIDATION.md'] + ['PROTOCOL-P2P-V31-PUBLISHED.md', 'tools/prepare_p2p.py', 'tools/run_p2p.py', 'tools/analyze_p2p.py',
            'tools/analyze_p2o.py', 'tools/analyze_p2m.py', 'tools/analyze_p2k.py', 'tools/analyze_p2i.py', 'corpus/p2p', 'corpus/p2o', 'corpus/p2o-src',
            'receipts/p2o/generations.json', 'receipts/p2o/progress.json', 'receipts/p2o/audit', 'receipts/p2o/analysis.json']
RAW = []; _gpu = A.gpu_apps
def gpu_apps():
    raw = _gpu(); RAW.append(raw); return ''.join(l for l in raw.splitlines(True) if '/usr/bin/lact' not in l)
A.gpu_apps = gpu_apps
if __name__ == '__main__':
    assert not TOP.exists(), 'refuse overwrite'
    for a in ARMS: assert json.loads((ROOT / f'corpus/p2p/manifest-{a}.json').read_text())['model'] == MOD[a]
    st = {}
    try:
        for a in ARMS:
            st[a] = 'FAIL'; H.OUT = A.OUT = TOP / a; H.MAN = ROOT / f'corpus/p2p/manifest-{a}.json'; H.main()
            st[a] = json.loads((TOP / a / 'progress.json').read_text())['status']; assert st[a] == 'PASS', f'{a}: {st[a]}'
    finally:
        TOP.mkdir(exist_ok=True); (TOP / 'gpu_raw.json').write_text(json.dumps(RAW, indent=1))
        (TOP / 'progress.json').write_text(json.dumps({'status': 'PASS' if [st.get(a) for a in ARMS] == ['PASS'] * 3 else 'FAIL', 'arms': st}, indent=1))
        print('P2P', st, flush=True)
