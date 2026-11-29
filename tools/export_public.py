#!/usr/bin/env python3
"""Build the public study repository (github.com/DAXZEIT/qwen27b-memorised-rule) into a new directory, from the committed
state (HEAD) of this repository plus export-static/. Never pushes.

Selection (same rules as the first export of 2026-11-18, extended to the later phases):
  - protocols/      PROTOCOL-*.md of the selected phases
  - receipts/<ph>/  full phases: every committed file except run logs and raw sha lists;
                    private phases (run under dax's agent system prompt): READING.md, analysis.json, progress.json only
                    progress.json: GPU process lists replaced by a placeholder
  - corpus/<ph>/    prompts and manifests of the public phases only
  - tools/, patch-prototype/ (build.sh, patch.cpp, sha256.txt), LICENSE
  - export-static/  README.md, .gitignore, article/, directions/, probe-pasted-rule/ (exist only in the export)
Gates (any failure: exit 1, the directory is left for inspection):
  1. tools/scan_private.py finds no private text, except the hits listed in ALLOW (each with its reason);
  2. no file over 50 MB;
  3. every file that the previous export also has is byte-identical to it, or listed as changed (reported, not fatal).
Usage: export_public.py OUT_DIR [PREVIOUS_EXPORT_DIR]"""
import hashlib, io, json, re, subprocess, sys, tarfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan_private
ROOT = Path(__file__).resolve().parents[1]; STATIC = ROOT / 'export-static'
FULL = ['a1', 'l2', 'l3', 'p1', 'p2a', 'p2b', 'p2c', 'p2d', 'p2e', 'p2f-a', 'p2f-b1', 'p2h', 'p2m', 'p2n', 'p2o', 'p2p', 'bf16-release', 'gguf-release', 'ninfer-release', 'qwen4-max-20261118']
PRIVATE = ['a1c', 'p2f-b2', 'p2g', 'p2i', 'p2j', 'p2k', 'p2q']
PRIVATE_KEEP = {'READING.md', 'analysis.json', 'progress.json'}
CORPUS = ['l1', 'l3', 'p1', 'p2a', 'p2b', 'p2c', 'p2d', 'p2f', 'p2g-src', 'p2h', 'p2m', 'p2m-src', 'p2n', 'p2n-src', 'p2o', 'p2o-src',
          'p2p', 'p2p-src', 'release-src', 'technical-chat-template.jinja']
PROTOCOLS = ['A1-ARETE', 'A1C-PI', 'L1-DECISION-POINTS', 'L2-RATES', 'L3-RECONSTRUCTION', 'P1-PATCHING', 'P2A-ABLATION', 'P2B-GENERATION',
             'P2C-DIRECTION', 'P2D-SOVEREIGNTY', 'P2E-WEIGHT-EDIT', 'P2F-BLOC-B', 'P2F-RECITATION', 'P2G-TEMPLATE-BLOCK', 'P2H-V1-VALIDATION',
             'P2I-CONCEPT', 'P2J-REPLAY', 'P2K-LOOPS', 'P2M-AUTHORITY-SENTENCE', 'P2N-BLOCK-LINE2', 'P2O-BLOCK-LINES12', 'P2P-V31-PUBLISHED',
             'P2Q-AGENT-PROMPT']
DROP_RECEIPT = re.compile(r'(\.log|\.log\.zst|\.tar\.zst)$|(^|/)logs(/|$)|^(logs\.sha256|raw-sha256\.txt|logits-sha256\.json|gpu_raw\.json)$')
PLACEHOLDER = '[removed: process list of the workstation]'
ALLOW = {   # path in the export -> reason; any other hit fails the gate
    'corpus/p2h/manifest.json': "identity line of the 12/11 pi prompt ('Arete-27B Q4_K_M — NInfer …'), listed for redaction; a model label",
    'corpus/p2m/manifest.json': 'same identity line as corpus/p2h/manifest.json',
    'corpus/p2n/manifest.json': 'same identity line as corpus/p2h/manifest.json',
    'corpus/p2o/manifest.json': 'same identity line as corpus/p2h/manifest.json',
    'corpus/p2p/manifest-dax.json': 'same identity line as corpus/p2h/manifest.json',
    'corpus/p2p/manifest-edit.json': 'same identity line as corpus/p2h/manifest.json',
    'corpus/p2p/manifest-stock.json': 'same identity line as corpus/p2h/manifest.json',
    'protocols/PROTOCOL-P2J-REPLAY.md': 'names the pi sessions directory and its file count, no session content (checked against the user turns)',
    'protocols/PROTOCOL-P2K-LOOPS.md': 'names the pi sessions directory and its file count, no session content (checked against the user turns)',
    'tools/prepare_p2j.py': 'path of the pi sessions directory (code, no content)',
    'tools/prepare_p2k.py': 'path of the pi sessions directory (code, no content)',
    'protocols/PROTOCOL-P2Q-AGENT-PROMPT.md': 'quotes the one memory-index line dropped from the P2q prompt (the declared deviation); dax: publish as is, 2026-11-27',
    'tools/prepare_p2q.py': 'same dropped line, as the string the script removes; dax: publish as is, 2026-11-27',
    'tools/scan_private.py': 'the scanner itself: its literal markers (paths, address pattern), no private text',
}
MB50 = 50 * 2 ** 20

def head_files():
    raw = subprocess.check_output(['git', '-C', str(ROOT), 'archive', '--format=tar', 'HEAD'])
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        return {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}

def select(F):
    out = {}
    for ph in PROTOCOLS: out[f'protocols/PROTOCOL-{ph}.md'] = F[f'PROTOCOL-{ph}.md']
    for ph in FULL + PRIVATE:
        files = {k: v for k, v in F.items() if k.startswith(f'receipts/{ph}/')}; assert files, ph
        for k, v in files.items():
            rel = k[len(f'receipts/{ph}/'):]
            if DROP_RECEIPT.search(rel) or (ph in PRIVATE and rel not in PRIVATE_KEEP): continue
            if Path(rel).name == 'progress.json':
                d = json.loads(v)
                if any(g in d for g in ('gpu_before', 'gpu_after')):
                    for g in ('gpu_before', 'gpu_after'):
                        if g in d: d[g] = PLACEHOLDER
                    v = (json.dumps(d, indent=1, ensure_ascii=False) + ('\n' if v.endswith(b'\n') else '')).encode()
            out[k] = v
    for c in CORPUS:
        files = {k: v for k, v in F.items() if k == f'corpus/{c}' or k.startswith(f'corpus/{c}/')}; assert files, c
        out.update(files)
    out.update({k: v for k, v in F.items() if k.startswith('tools/') and k.endswith('.py')})
    out['patch-prototype/build.sh'] = F['patch-prototype/build.sh']; out['patch-prototype/patch.cpp'] = F['patch-prototype/patch.cpp']
    out['patch-prototype/.gitignore'] = F['patch-prototype/.gitignore']
    out['patch-prototype/sha256.txt'] = F['patch-prototype/build/sha256.txt']; out['LICENSE'] = F['LICENSE']
    for p in STATIC.rglob('*'):
        if p.is_file(): out[str(p.relative_to(STATIC))] = p.read_bytes()
    return out

def main():
    OUT = Path(sys.argv[1]); PREV = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    assert not OUT.exists(), 'refuse overwrite'
    st = subprocess.run(['git', '-C', str(ROOT), 'status', '--porcelain', '--untracked-files=no'], capture_output=True, text=True).stdout
    commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    out = select(head_files())
    for k, v in out.items():
        p = OUT / k; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(v)
    ok = True
    hits = scan_private.scan([OUT]); unexpected = {str(Path(p).relative_to(OUT)): h for p, h in hits.items() if str(Path(p).relative_to(OUT)) not in ALLOW}
    for p, h in sorted(unexpected.items()): print(f'PRIVATE TEXT {p}: {len(h)} hit(s), e.g. {h[0][1][:80]!r}'); ok = False
    allowed = sorted({str(Path(p).relative_to(OUT)) for p in hits} & set(ALLOW))
    big = [k for k, v in out.items() if len(v) > MB50]
    for k in big: print('TOO BIG', k, len(out[k])); ok = False
    changed, same, new = [], 0, []
    if PREV:
        for k, v in sorted(out.items()):
            q = PREV / k
            if not q.exists(): new.append(k)
            elif q.read_bytes() == v: same += 1
            else: changed.append(k)
        gone = sorted(str(q.relative_to(PREV)) for q in PREV.rglob('*') if q.is_file() and '.git' not in q.parts and str(q.relative_to(PREV)) not in out)
    rep = {'source_commit': commit, 'working_tree_dirty_tracked': bool(st.strip()), 'files': len(out),
           'bytes': sum(map(len, out.values())), 'gate_private_text': not unexpected, 'allowed_hits': {k: ALLOW[k] for k in allowed},
           'gate_size_50mb': not big, 'sha256': {k: hashlib.sha256(v).hexdigest() for k, v in sorted(out.items())}}
    if PREV: rep['vs_previous'] = {'identical': same, 'changed': changed, 'new': len(new), 'new_top': sorted({'/'.join(n.split('/')[:2]) for n in new}), 'missing_now': gone}
    (OUT.parent / f'{OUT.name}.export.json').write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in rep.items() if k != 'sha256'}, indent=1, ensure_ascii=False))
    print('EXPORT', 'PASS' if ok else 'FAIL', OUT); sys.exit(0 if ok else 1)

if __name__ == '__main__': main()
