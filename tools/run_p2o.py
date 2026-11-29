#!/usr/bin/env python3
"""P2o: B1n with lines 1 and 2 of the 'narrative' block. The P2h runner unchanged (same server build, arguments, sampling, cap 8000, no
prompt cache, no retry, no resume), on the P2o manifest. Control: the two P2h 'narrative' draws redone first must give the texts and
tokens of receipts/p2h; a mismatch stops the run before any new draw."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_p2h as H
ROOT = H.ROOT; H.OUT = H.A.OUT = ROOT / 'receipts/p2o'; H.MAN = ROOT / 'corpus/p2o/manifest.json'
H.INPUTS = [p for p in H.INPUTS if p != 'PROTOCOL-P2H-V1-VALIDATION.md'] + ['PROTOCOL-P2O-BLOCK-LINES12.md', 'tools/prepare_p2o.py', 'tools/run_p2o.py',
            'tools/analyze_p2o.py', 'tools/analyze_p2m.py', 'tools/analyze_p2k.py', 'tools/analyze_p2i.py', 'corpus/p2o', 'corpus/p2o-src', 'corpus/p2n/manifest.json', 'receipts/p2n/generations.json', 'receipts/p2n/progress.json', 'receipts/p2n/audit', 'receipts/p2h/audit', 'receipts/p2h/generations.json', 'receipts/p2h/progress.json']
REF = {(g['cell'], g['seed']): g for g in json.loads((ROOT / 'receipts/p2h/generations.json').read_text())}
CELL = {c['cell']: c for c in json.loads(H.MAN.read_text())['cells']}; _save = H.save
def save(n, d):
    _save(n, d)
    if n == 'generations.json' and d[-1]['kind'] == 'reuse':
        r = d[-1]; g = REF[(CELL[r['cell']]['p2h_cell'], r['seed'])]
        assert r['text'] == g['text'] and r['tokens'] == g['tokens'] and r['prompt_tokens'] == g['prompt_tokens'], 'reuse control: the P2h draw is not reproduced, the run stops'
        print('reuse control ok', r['cell'], r['seed'], flush=True)
H.save = save
if __name__ == '__main__':
    assert json.loads((ROOT / 'receipts/p2h/progress.json').read_text())['status'] == 'PASS'
    H.main()
