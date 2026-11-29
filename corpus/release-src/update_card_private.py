#!/usr/bin/env python3
"""Update the card of a PRIVATE Hub repo: upload README.md and banner.png only, then check.
  update_card_private.py REPO DIR RECEIPT.json
Refuses if the repo is not private or wg0 is up. After the commit: the remote file set is the old set plus the
new files, the two files match the local ones (LFS sha256 or git blob id), every other file keeps its sha, and
the repo is still private. Never changes visibility."""
import hashlib, json, sys, time
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from upload_private import need, sha256, blob_id, wg0_down, repo_state
FILES = ['README.md', 'banner.png']

def snapshot(api, repo, rev):
    files = api.list_repo_files(repo, revision=rev)
    return {i.path: (i.lfs.sha256 if i.lfs else i.blob_id) for i in api.get_paths_info(repo, files, revision=rev)}

repo, d, rec = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]); api = HfApi()
need(wg0_down(), 'wg0 is up'); need(not rec.exists(), 'receipt exists'); need(repo_state(api, repo) == 'private', f'{repo} not private')
before_rev = api.model_info(repo).sha; before = snapshot(api, repo, before_rev)
ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(d / f)) for f in FILES]
ci = api.create_commit(repo, ops, commit_message='Card: banner and updated text', parent_commit=before_rev)
need(repo_state(api, repo) == 'private', 'not private after commit')
rev = api.model_info(repo).sha; after = snapshot(api, repo, rev)
need(set(after) == set(before) | set(FILES), f'file set: {sorted(set(after) ^ (set(before) | set(FILES)))}')
need(all(after[k] == v for k, v in before.items() if k not in FILES), 'another file changed')
local = {f: (sha256(d / f), blob_id(d / f)) for f in FILES}
need(all(after[f] in local[f] for f in FILES), 'uploaded file differs')
out = {'repo': repo, 'before': before_rev, 'revision': rev, 'private': True, 'updated': {f: local[f][0] for f in FILES},
       'unchanged': len(before) - len([f for f in FILES if f in before]), 'time': time.strftime('%F %T')}
rec.write_text(json.dumps(out, indent=1)); print('CARD UPDATE PASS', repo, before_rev[:8], '->', rev[:8])
