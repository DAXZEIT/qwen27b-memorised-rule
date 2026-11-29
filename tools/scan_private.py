#!/usr/bin/env python3
"""Find text from dax's private agent prompts (pi) in a directory tree. The markers are built at run time from the private
sources, which stay out of any export: the rendered pi prompts of A1c and the pi request captured for P2q.
  - line markers: every line of 40+ characters of the private prompts that is not also in a public chat template;
  - chunk markers: the same lines cut into 48-character pieces (catches a sentence split across two string literals);
  - literal markers: the pi home paths, and the author's email address, matched by its SHA-256 so that it is not written here.
Usage: scan_private.py DIR [DIR...]   -> one line per file with hits; exit 1 if any.
This file contains no private text."""
import hashlib, json, os, re, sys
from pathlib import Path
S = Path(__file__).resolve().parents[1]
PRIVATE = [S / 'corpus/a1c/PI__identity_stock.txt', S / 'corpus/a1c/PI__identity_arete.txt', S / 'corpus/p2q/capture-request.json']
PUBLIC = [S / 'corpus/technical-chat-template.jinja', S / 'corpus/p2o/chat-template-narrative-l12.jinja']
LITERAL = ['.pi/agent', '/home/dax/.pi']
EMAIL_SHA256 = '041c711bf23daebbf7a91b0ccbea8d977dd326777ea2ca14e4d2c2e60afa21b6'
EMAIL = re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+')
SKIP_DIRS = {'.git', '__pycache__', 'weights-p2l', 'weights-p2e', 'ext'}
CHUNK = 48

def markers():
    texts = [PRIVATE[0].read_text(), PRIVATE[1].read_text(), json.loads(PRIVATE[2].read_text())['messages'][0]['content']]
    public = ''.join(p.read_text() for p in PUBLIC)
    lines = set()
    for t in texts:
        for l in t.splitlines():
            l = l.strip()
            if len(l) >= 40 and l not in public and not l.startswith(('{"type": "function"', '<tools>', '</tools>')) \
               and '"properties"' not in l:   # tool schemas: generic agent tools, not private configuration
                lines.add(l)
    chunks = {l[i:i + CHUNK] for l in lines for i in range(0, len(l) - CHUNK + 1, CHUNK)}
    chunks = {c for c in chunks if c not in public and len(set(c.split())) >= 5}   # no chunk of a public template, no near-empty chunk
    return sorted(lines, key=len), sorted(chunks), LITERAL

def variants(m):   # as written, and as escaped inside a JSON string
    return {m, json.dumps(m)[1:-1], json.dumps(m, ensure_ascii=False)[1:-1]}

def scan(roots, skip=()):
    L, C, X = markers(); M = [(k, v) for k, ms in (('line', L), ('chunk', C), ('literal', X)) for m in ms for v in variants(m)]
    skip = {str(Path(p).resolve()) for p in [*PRIVATE, *skip]}; out = {}
    for root in roots:
        for dp, dn, fn in os.walk(root):
            dn[:] = [d for d in dn if d not in SKIP_DIRS]
            for f in fn:
                p = Path(dp) / f
                if str(p.resolve()) in skip: continue
                t = p.read_bytes().decode('utf-8', errors='ignore')
                hits = {(k, v) for k, v in M if v in t}
                hits |= {('literal', '<author email>') for a in EMAIL.findall(t)
                         if hashlib.sha256(a.lower().encode()).hexdigest() == EMAIL_SHA256}
                hits = sorted(hits)
                if hits: out[str(p)] = hits
    return out

if __name__ == '__main__':
    H = scan(sys.argv[1:])
    for p, h in sorted(H.items()):
        kinds = {k for k, _ in h}; print(f'{len(h):5d} {"/".join(sorted(kinds)):18s} {p}  | e.g. {h[0][1][:80]!r}')
    print(f'{len(H)} file(s) with private text', file=sys.stderr); sys.exit(1 if H else 0)
