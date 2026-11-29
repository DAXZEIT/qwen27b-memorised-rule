#!/usr/bin/env python3
"""Check downloaded Qwen shards against receipts/inventory.json (size + header_sha256). Usage: verify_shards.py [RECEIPT.json]"""
import hashlib, json, sys
from pathlib import Path
inv = json.loads(Path('/home/dax/AI/qwen27b-rule-study/receipts/inventory.json').read_text())['shards']
rep, ok = {}, True
for s in inv:
    p = Path(s['path'])
    if not p.exists(): rep[p.name] = 'missing'; ok = False; continue
    with open(p, 'rb') as f:
        n = int.from_bytes(f.read(8), 'little'); h = hashlib.sha256(json.dumps(json.loads(f.read(n)), sort_keys=True).encode()).hexdigest()  # as tools/inventory.py
    good = p.stat().st_size == s['size'] and h == s['header_sha256']
    rep[p.name] = 'ok' if good else f'MISMATCH size={p.stat().st_size} header={h}'; ok &= good
print(json.dumps(rep, indent=1)); print('ALL_OK' if ok else 'NOT_ALL_OK')
if len(sys.argv) > 1: Path(sys.argv[1]).write_text(json.dumps({'shards': rep, 'all_ok': ok}, indent=1) + '\n')
