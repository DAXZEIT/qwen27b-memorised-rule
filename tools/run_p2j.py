#!/usr/bin/env python3
"""P2j: replay of real first turns on XL, Concept (CC) and B1n. Same runner as P2i (same server, arguments, sampling, no prompt cache,
same controls); only the manifest, the output directory and the frozen inputs differ. Inference only. No retry, no resume."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_p2i as R
R.OUT = R.A.OUT = R.ROOT / 'receipts/p2j'; R.MAN = R.ROOT / 'corpus/p2j/manifest.json'
R.INPUTS = ['PROTOCOL-P2J-REPLAY.md', 'tools/prepare_p2j.py', 'tools/run_p2j.py', 'tools/analyze_p2j.py', 'tools/run_p2i.py', 'tools/analyze_p2i.py', 'tools/run_a1c.py',
            'tools/run_a1.py', 'tools/run_l1.py', 'capture-prototype/fingerprint.py', 'corpus/p2j', 'corpus/p2i-src', 'corpus/p2g-src', 'corpus/p2g/manifest.json',
            'corpus/p2g/chat-template-narrative.jinja', 'corpus/technical-chat-template.jinja', 'corpus/a1c/capture/request-stock.json',
            'receipts/p2e/progress.json', 'receipts/a1c/progress.json']
if __name__ == '__main__': R.main()
