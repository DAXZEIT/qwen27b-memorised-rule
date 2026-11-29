#!/usr/bin/env python3
"""Download Unsloth Qwen3.8-27B GGUF files at a pinned revision into ext/unsloth-v31/ and check each full sha256 against the HF LFS sha.
Usage: fetch_unsloth.py RECEIPT.json FILE [FILE...]"""
import hashlib, json, subprocess, sys, time
from pathlib import Path
from huggingface_hub import HfApi
REPO, REV = 'unsloth/Qwen3.8-27B-GGUF', '4af51b3542f775b0a8e4b310bfb3f17e01c306c9'
OUT = Path('/home/dax/AI/qwen27b-rule-study/ext/unsloth-v31')
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
rec, files = Path(sys.argv[1]), sys.argv[2:]; info = {p.path: p for p in HfApi().get_paths_info(REPO, files, revision=REV)}; res = {}
for f in files:
    t = time.time(); assert not (OUT / f).exists(), f'{f} exists'
    part = OUT / (f + '.part'); url = f'https://huggingface.co/{REPO}/resolve/{REV}/{f}'   # curl: hf-xet stalled at ~1 MB/s here, curl ~10 MB/s
    for i in range(20):
        if subprocess.run(['curl', '-4', '-fL', '--retry', '5', '-C', '-', '-o', str(part), '-s', url]).returncode == 0: break
        time.sleep(10)
    assert part.stat().st_size == info[f].size, f'{f}: size'; p = OUT / f; part.rename(p); s = sha(p)
    res[f] = {'bytes': Path(p).stat().st_size, 'sha256': s, 'lfs_sha256': info[f].lfs.sha256, 'match': s == info[f].lfs.sha256, 'seconds': round(time.time() - t)}
    print(f, res[f], flush=True); assert res[f]['match'], f'sha mismatch {f}'
rec.write_text(json.dumps({'repo': REPO, 'revision': REV, 'files': res}, indent=1)); print('FETCH PASS', flush=True)
