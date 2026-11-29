#!/usr/bin/env python3
"""Private upload of one release folder to the Hub, exact allowlist, remote check against local sha256.
Modelled on ~/AI/ninfer-xl-hf/upload_private_release.py (2026-10-20).

  upload_private.py plan    REPO DIR PLAN.json   -> list the files, sha256 every one, check login and repo state; writes PLAN.json
  upload_private.py execute PLAN.json RECEIPT.json -> wg0 must be down; files unchanged since the plan; repo created PRIVATE
                                                      (or already private); upload_folder (resumable: re-run to resume);
                                                      then every remote file checked (LFS sha256 or git blob id) against the plan
Never changes visibility. A private upload is not an authorisation to publish."""
import hashlib, json, subprocess, sys, time
from pathlib import Path
from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError

def need(c, m):
    if not c: raise SystemExit('REFUSED: ' + m)
def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
def blob_id(p):
    d = p.read_bytes(); return hashlib.sha1(b'blob %d\0' % len(d) + d).hexdigest()
def wg0_down():
    links = json.loads(subprocess.check_output(['ip', '-j', 'link', 'show'], text=True, timeout=5))
    return all(l['ifname'] != 'wg0' or 'UP' not in l['flags'] for l in links)
def repo_state(api, repo):
    try: return 'private' if api.model_info(repo).private else 'PUBLIC'
    except RepositoryNotFoundError: return 'absent'

def plan(repo, d, out):
    api = HfApi(); user = api.whoami()['name']; need(repo.split('/')[0] in [user] + [o['name'] for o in api.whoami().get('orgs', [])], 'not allowed to write ' + repo)
    st = repo_state(api, repo); need(st in ('absent', 'private'), f'{repo} is {st}')
    files = []
    for p in sorted(x for x in d.rglob('*') if x.is_file()):
        r = p.relative_to(d)
        if r.parts[0] == '.cache': continue
        need(not p.is_symlink(), f'symlink {r}'); s = p.stat()
        files.append({'path': str(r), 'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns, 'sha256': sha256(p), 'git_blob': blob_id(p) if s.st_size < 10 << 20 else None})
        print(f'{s.st_size:>14,}  {r}', flush=True)
    res = {'repo': repo, 'dir': str(d.resolve()), 'private': True, 'repo_state_at_plan': st, 'planned': time.strftime('%F %T'),
           'files': files, 'bytes': sum(f['bytes'] for f in files)}
    out.write_text(json.dumps(res, indent=1)); print(f'{len(files)} files, {res["bytes"]/1e9:.2f} GB, repo {st}, user {user}: PLAN written {out}')

def execute(planf, rec):
    P = json.loads(planf.read_text()); repo, d = P['repo'], Path(P['dir']); api = HfApi()
    need(wg0_down(), 'wg0 is up'); need(not rec.exists(), 'receipt exists')
    now = sorted(str(x.relative_to(d)) for x in d.rglob('*') if x.is_file() and x.relative_to(d).parts[0] != '.cache')
    need(now == [f['path'] for f in P['files']], 'local file set changed since the plan')
    for f in P['files']:
        s = (d / f['path']).stat(); need((s.st_size, s.st_mtime_ns) == (f['bytes'], f['mtime_ns']), 'changed since the plan: ' + f['path'])
    st = repo_state(api, repo); need(st in ('absent', 'private'), f'{repo} is {st}')
    if st == 'absent': api.create_repo(repo, private=True, repo_type='model')
    need(repo_state(api, repo) == 'private', 'repo not private after creation')
    t = time.time(); print(time.strftime('%T'), 'upload begins', repo, flush=True)
    ci = api.upload_folder(repo_id=repo, folder_path=d, repo_type='model', allow_patterns=[f['path'] for f in P['files']],
                           ignore_patterns=['.cache/**'], commit_message='DAX-v1 release upload')
    print(time.strftime('%T'), 'upload done', round(time.time() - t), 's', flush=True)
    need(repo_state(api, repo) == 'private', 'repo not private after upload')
    rev = api.model_info(repo).sha; remote = set(api.list_repo_files(repo, revision=rev))
    need(remote == {f['path'] for f in P['files']}, f'remote file set differs: {sorted(remote ^ {f["path"] for f in P["files"]})}')
    info = {i.path: i for i in api.get_paths_info(repo, [f['path'] for f in P['files']], revision=rev)}; check = {}
    for f in P['files']:
        i = info[f['path']]
        if i.lfs is not None: ok = i.lfs.sha256 == f['sha256'] and i.size == f['bytes']; how = 'lfs_sha256'
        else: ok = i.blob_id == f['git_blob']; how = 'git_blob'
        check[f['path']] = {'ok': ok, 'by': how}
    bad = [k for k, v in check.items() if not v['ok']]
    out = {'repo': repo, 'revision': rev, 'private': True, 'seconds': round(time.time() - t), 'files': check, 'all_ok': not bad, 'plan': str(planf)}
    rec.write_text(json.dumps(out, indent=1)); need(not bad, f'remote mismatch: {bad}'); print('REMOTE CHECK PASS', repo, rev)

if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['plan']: plan(a[1], Path(a[2]), Path(a[3]))
    elif a[:1] == ['execute']: execute(Path(a[1]), Path(a[2]))
    else: raise SystemExit(__doc__)
