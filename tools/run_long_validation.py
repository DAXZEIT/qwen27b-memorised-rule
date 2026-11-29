#!/usr/bin/env python3
"""Bounded GPU validation only: eight fresh incremental replays, no generation.

Stops on the first failed execution or numerical gate. Never manages servers.
Run from any cwd; unique run-gpu4-* directories must not already exist.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROTO = ROOT/'capture-prototype'
sys.path.insert(0, str(PROTO))
from compare import audit, compare, load_numeric
OUT = ROOT/'receipts/gpu4'
MODEL = Path('/home/dax/AI/qwen38-build/Qwen3.8-27B-UD-Q4_K_XL.gguf')
EXPECTED_SHA = '3f227079003add2511437e5b1e94812e363385225bf6a9b47b0054a72bc8b01e'


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def save(name, value):
    (OUT/name).write_text(json.dumps(value,indent=2))


def fingerprint():
    raw = subprocess.check_output([sys.executable,'-B',str(PROTO/'fingerprint.py')],timeout=15)
    assert json.loads(raw) == json.loads((PROTO/'build/fingerprint.json').read_text()), 'fingerprint drift'
    return json.loads(raw)


def numerical(profile, a, b, name):
    report = compare(a,b,atol=1e-5,rtol=1e-5,profile=profile)
    save(name,report)
    assert report['within_tolerance'] and report['a_audit']['target_coverage_complete'] and report['b_audit']['target_coverage_complete'], f'numerical gate FAIL: {name}'
    if profile == 'repeat':
        assert report['logits_bitwise_equal'], 'repeat logits not bit-identical'
        if report['activations']['compared']:
            assert report['a_audit']['hashes']['activations.f32'] == report['b_audit']['hashes']['activations.f32'], 'repeat activations not bit-identical'
    return name


def main():
    assert not OUT.exists(), 'refusing to overwrite experiment receipts'
    assert all(not (PROTO/f'run-gpu4-{n}-{arm}').exists() for n in (512,2048) for arm in ('off1','off2','on1','on2'))
    gpu = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True,timeout=5)
    assert all('/usr/bin/kwin_wayland' in line for line in gpu.splitlines() if line.strip()), 'GPU occupied'
    OUT.mkdir()
    state = {'started_utc':now(),'status':'running','scope':'neutral technical prefill/replay, fixed incremental regime, no generation',
             'atol':1e-5,'rtol':1e-5,'timeout_seconds_per_arm':120,'arms':[],'comparisons':[], 'gpu_before':gpu}
    save('progress.json',state)
    initial = MODEL.stat()
    assert sha(MODEL) == EXPECTED_SHA, 'model SHA changed'
    save('fingerprint-before.json',fingerprint())
    env = dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    try:
        for n in (512,2048):
            dirs = {}
            prompt = ROOT/f'corpus/long-technical/prefix-{n}.txt'
            expected_tokens = json.loads((ROOT/f'corpus/long-technical/prefix-{n}-expected-tokens.json').read_text())
            for arm in ('off1','off2','on1','on2'):
                dirs[arm] = d = PROTO/f'run-gpu4-{n}-{arm}'
                capture = 'off' if arm.startswith('off') else 'on'
                cmd = ['timeout','--signal=KILL','120s',str(PROTO/'build/capture'),'--model',str(MODEL),
                       '--prompt-file',str(prompt),'--mode','incremental','--chunk-size','1','--ctx-size','4096',
                       '--gpu-layers','99','--threads','4','--capture',capture,'--capture-budget-mib','64',
                       '--capture-token-start',str(n-64),'--capture-token-end',str(n),'--output-dir',str(d)]
                print(now(),'START',n,arm,flush=True)
                started = now()
                with (OUT/f'{n}-{arm}-telemetry.csv').open('w') as telemetry, (OUT/f'{n}-{arm}-engine.log').open('w') as log:
                    monitor = subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,memory.used,memory.total,utilization.gpu','--format=csv','-lms','200'],stdout=telemetry,stderr=subprocess.STDOUT)
                    try:
                        r = subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,timeout=130)
                    finally:
                        monitor.terminate()
                        monitor.wait(timeout=5)
                entry = {'n':n,'arm':arm,'command':cmd,'started_utc':started,'finished_utc':now(),'exit_code':r.returncode}
                state['arms'].append(entry)
                save('progress.json',state)
                assert r.returncode == 0, f'execution FAIL {n}/{arm}: {r.returncode}'
                m, a = audit(d)
                assert m['n_tokens'] == n and m['batch_count'] == n and m['computed_tokens'] == {'token_start':0,'token_end':n,'count':n}
                assert m['capture_window'] == {'explicit':True,'token_start':n-64,'token_end':n}
                assert list(load_numeric(d/'tokens.i32','i',m['byte_order'])) == expected_tokens, 'actual token IDs differ from frozen input'
                assert a['target_coverage_complete'], 'incomplete selected coverage'
                assert m['activation_records'] == (1024 if capture == 'on' else 0)
                if capture == 'on':
                    assert all(c['captured_token_rows'] == 64 and not c['skips'] for c in m['coverage'])
                target = OUT/f'{n}-{arm}'
                target.mkdir()
                for name in ('manifest.json','batches.jsonl','tensors.jsonl'):
                    shutil.copyfile(d/name,target/name)
                entry['numeric'] = {name:{'path':str(d/name),'sha256':sha(d/name),'bytes':(d/name).stat().st_size} for name in ('tokens.i32','logits.f32','activations.f32')}
                if arm == 'off2':
                    state['comparisons'].append(numerical('repeat',dirs['off1'],dirs['off2'],f'{n}-off-repeat.json'))
                elif arm == 'on1':
                    state['comparisons'].append(numerical('instrumentation',dirs['off1'],dirs['on1'],f'{n}-off1-on1.json'))
                elif arm == 'on2':
                    state['comparisons'].append(numerical('repeat',dirs['on1'],dirs['on2'],f'{n}-on-repeat.json'))
                    state['comparisons'].append(numerical('instrumentation',dirs['off2'],dirs['on2'],f'{n}-off2-on2.json'))
                save('progress.json',state)
                print(now(),'PASS',n,arm,flush=True)
        save('fingerprint-after.json',fingerprint())
        assert sha(MODEL) == EXPECTED_SHA, 'model SHA changed after runs'
        final = MODEL.stat()
        assert (initial.st_size,initial.st_mtime_ns,initial.st_ino)==(final.st_size,final.st_mtime_ns,final.st_ino)
        state.update(status='PASS',finished_utc=now(),model_sha256_before_after=EXPECTED_SHA)
        save('progress.json',state)
    except BaseException as e:
        state.update(status='FAIL',finished_utc=now(),error=f'{type(e).__name__}: {e}')
        save('progress.json',state)
        raise
    finally:
        state['gpu_after'] = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True,timeout=5)
        save('progress.json',state)


if __name__ == '__main__':
    main()
