#!/usr/bin/env python3
"""P2q: two model files under pi's system prompt (stock, then dax). For each arm the P2h runner (same arguments, sampling, cap 8000,
no prompt cache, no retry, no resume, in-run repeat control) on corpus/p2q/manifest-<arm>.json, receipts in receipts/p2q/<arm>/.
Two declared changes (PROTOCOL-P2Q-AGENT-PROMPT.md): server context 32768 (the prompt is about 11k tokens), and the current llama-server
build (b12600): its server binaries differ from A1c, its compute libraries are identical; their sha256 are recorded and re-checked.
A failed arm stops the run. /usr/bin/lact (dax's GPU control daemon, no compute) is tolerated by the 'GPU free' gate, as in P2p."""
import json, subprocess, sys, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_p2h as H
import run_l1 as L1
ROOT = H.ROOT; A = H.A; TOP = ROOT / 'receipts/p2q'; ARMS = ('stock', 'dax')
MOD = json.loads((ROOT / 'corpus/p2q/models.json').read_text())
H.MODELS = A.MODELS = {a: (ROOT / MOD[a]['file'], MOD[a]['sha256']) for a in ARMS}
i = A.SERVER_ARGS.index('-c'); assert A.SERVER_ARGS[i + 1] == '16384'; A.SERVER_ARGS[i + 1] = '32768'
COMPUTE = ['libllama-common.so.0', 'libllama.so.0', 'libggml.so.0', 'libggml-base.so.0', 'libggml-cuda.so.0', 'libggml-cpu.so.0', 'libmtmd.so.0']
A1C = json.loads((ROOT / 'receipts/a1c/progress.json').read_text())['server_libs_sha256']
LIBS = {n: L1.sha(A.SERVER.parent / n) for n in A.LIBS}
assert all(LIBS[n] == A1C[n] for n in COMPUTE), 'compute libraries differ from A1c'
A1C_PATCHED = {**A1C, **{n: LIBS[n] for n in A.LIBS if n not in COMPUTE}}   # server binaries of this build
_orig_loads = json.loads
def _loads(s, *a, **k):   # the P2h runner compares the libs with receipts/a1c/progress.json: give it this build's server binaries
    d = _orig_loads(s, *a, **k)
    if isinstance(d, dict) and d.get('server_libs_sha256') == A1C: d = {**d, 'server_libs_sha256': A1C_PATCHED}
    return d
H.json = types.SimpleNamespace(loads=_loads, dumps=json.dumps)   # run_p2h uses json.loads / json.dumps only
# the llama.cpp source tree moved to b12600 since the frozen fingerprint: compare everything except the source-tree fields
SRC_FIELDS = ('llama_git_head', 'llama_git_status_readonly', 'engine_sources')
def fingerprint():
    data = _orig_loads(subprocess.check_output([sys.executable, '-B', str(L1.PROTO / 'fingerprint.py')], timeout=15))
    ref = _orig_loads((L1.PROTO / 'build/fingerprint.json').read_text())
    assert {k: v for k, v in data.items() if k not in SRC_FIELDS} == {k: v for k, v in ref.items() if k not in SRC_FIELDS}, 'fingerprint drift (libraries)'
    return data
H.L1.fingerprint = L1.fingerprint = fingerprint
H.INPUTS = [p for p in H.INPUTS if p != 'PROTOCOL-P2H-V1-VALIDATION.md'] + ['PROTOCOL-P2Q-AGENT-PROMPT.md', 'tools/prepare_p2q.py', 'tools/run_p2q.py',
            'tools/analyze_p2q.py', 'tools/analyze_p2p.py', 'tools/analyze_p2m.py', 'corpus/p2q/manifest-stock.json', 'corpus/p2q/manifest-dax.json',
            'corpus/p2q/models.json', 'corpus/p2o', 'corpus/p2o-src', 'corpus/p2p', 'receipts/p2p/analysis.json', 'receipts/p2p/audit', '.gitignore']
RAW = []; _gpu = A.gpu_apps
def gpu_apps():
    raw = _gpu(); RAW.append(raw); return ''.join(l for l in raw.splitlines(True) if '/usr/bin/lact' not in l)
A.gpu_apps = gpu_apps
if __name__ == '__main__':
    assert not TOP.exists(), 'refuse overwrite'
    for a in ARMS: assert json.loads((ROOT / f'corpus/p2q/manifest-{a}.json').read_text())['model'] == MOD[a]
    st = {}
    try:
        for a in ARMS:
            st[a] = 'FAIL'; H.OUT = A.OUT = TOP / a; H.MAN = ROOT / f'corpus/p2q/manifest-{a}.json'; H.main()
            st[a] = json.loads((TOP / a / 'progress.json').read_text())['status']; assert st[a] == 'PASS', f'{a}: {st[a]}'
    finally:
        TOP.mkdir(exist_ok=True); (TOP / 'gpu_raw.json').write_text(json.dumps(RAW, indent=1))
        (TOP / 'progress.json').write_text(json.dumps({'status': 'PASS' if [st.get(a) for a in ARMS] == ['PASS'] * 2 else 'FAIL', 'arms': st,
                                                       'server_args': A.SERVER_ARGS, 'server_libs_sha256': LIBS, 'compute_libs_equal_a1c': True,
                                                       'llama_cpp': subprocess.run(['git', '-C', '/home/dax/llama.cpp', 'describe', '--tags'], capture_output=True, text=True).stdout.strip()}, indent=1))
        print('P2Q', st, flush=True)
