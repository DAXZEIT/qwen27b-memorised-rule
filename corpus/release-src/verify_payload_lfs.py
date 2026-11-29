#!/usr/bin/env python3
"""Full sha256 of each local shard vs the LFS sha256 published by HF at the pinned revision. Usage: verify_payload_lfs.py RECEIPT.json"""
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import HfApi
REPO, REV, SRC = 'Qwen/Qwen3.8-27B', '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0', Path('/home/dax/AI/qwen38-build/src')
names = [f'model-{i:05d}-of-00018.safetensors' for i in range(1, 19)]
info = {p.path: p for p in HfApi().get_paths_info(REPO, names, revision=REV)}
rep, ok = {}, True
for n in names:
    h = hashlib.sha256()
    with open(SRC / n, 'rb') as f:
        for c in iter(lambda: f.read(1 << 24), b''): h.update(c)
    lfs = info[n].lfs.sha256
    rep[n] = {'sha256': h.hexdigest(), 'hf_lfs_sha256': lfs, 'ok': h.hexdigest() == lfs}; ok &= rep[n]['ok']
Path(sys.argv[1]).write_text(json.dumps({'repo': REPO, 'revision': REV, 'shards': rep, 'all_ok': ok}, indent=1) + '\n')
print('ALL_OK' if ok else 'NOT_ALL_OK', sum(v['ok'] for v in rep.values()), '/ 18')
