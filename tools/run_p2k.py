#!/usr/bin/env python3
"""P2k: replay of real mid-session turns on XL, Concept (CC) and B1n + narrative. Same runner as P2i and P2j (same server build, sampling,
no prompt cache, same controls). One server argument differs: the context is 65 536 tokens instead of 16 384 (the histories are 17 000 to
54 000 tokens long). Inference only. No retry, no resume."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_p2i as R
R.OUT = R.A.OUT = R.ROOT / 'receipts/p2k'; R.MAN = R.ROOT / 'corpus/p2k/manifest.json'
i = R.A.SERVER_ARGS.index('-c'); assert R.A.SERVER_ARGS[i + 1] == '16384'; R.A.SERVER_ARGS[i + 1] = '65536'
_post = R.A.post; R.A.post = lambda path, body, timeout=3000: _post(path, body, timeout)   # a draw of 10 000 tokens after a 54 000-token prompt can pass 900 s
R.INPUTS = ['PROTOCOL-P2K-LOOPS.md', 'tools/prepare_p2k.py', 'tools/run_p2k.py', 'tools/analyze_p2k.py', 'tools/audit_p2k.py', 'tools/run_p2i.py', 'tools/analyze_p2i.py',
            'tools/run_a1c.py', 'tools/run_a1.py', 'tools/run_l1.py', 'capture-prototype/fingerprint.py', 'corpus/p2k', 'corpus/p2k-src', 'corpus/p2i-src', 'corpus/p2g-src',
            'corpus/p2g/manifest.json', 'corpus/p2g/chat-template-narrative.jinja', 'corpus/technical-chat-template.jinja', 'corpus/a1c/capture/request-stock.json',
            'receipts/p2e/progress.json', 'receipts/a1c/progress.json']
if __name__ == '__main__':
    assert int(R.A.SERVER_ARGS[i + 1]) == __import__('json').loads(R.MAN.read_text())['ctx']; R.main()
