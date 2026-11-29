#!/usr/bin/env python3
"""Execute a frozen discovery matrix; reuse two named existing cells explicitly.
No retries, adaptive prompts, behavior classification, servers or interventions.
"""
from datetime import datetime,timezone
import array
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from audit_generation import audit

ROOT=Path(__file__).resolve().parents[1]
PROTO=ROOT/'capture-prototype'
OUT=ROOT/'receipts/baseline-matrix'
MODEL=Path('/home/dax/AI/qwen38-build/Qwen3.8-27B-UD-Q4_K_XL.gguf')
EXPECTED='3f227079003add2511437e5b1e94812e363385225bf6a9b47b0054a72bc8b01e'
FILES=('manifest.json','prompt.txt','tokens.i32','sampled.i32','generation.jsonl','generated.raw','batches.jsonl')

def now():return datetime.now(timezone.utc).isoformat()
def save(name,data):(OUT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def fingerprint():
    data=json.loads(subprocess.check_output([sys.executable,'-B',str(PROTO/'fingerprint.py')],timeout=15))
    assert data==json.loads((PROTO/'build/fingerprint.json').read_text()),'fingerprint drift'
    # Reuse is allowed only under the same source/binary/runtime fingerprint.
    assert data==json.loads((ROOT/'receipts/generation-initial/fingerprint-after.json').read_text()),'different runtime from reused cells'
    return data

def main():
    manifest_path=ROOT/'corpus/baseline-matrix/manifest.json'
    matrix=json.loads(manifest_path.read_text())
    cases=matrix['cases']
    assert len(cases)==24 and len({c['id'] for c in cases})==24
    assert sum(c['reuse_local_run'] is None for c in cases)==22
    assert not OUT.exists(),'refuse overwrite'
    assert all(not (PROTO/('run-baseline-'+c['id'])).exists() for c in cases if not c['reuse_local_run'])
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True,timeout=5)
    assert all('/usr/bin/kwin_wayland' in l for l in gpu.splitlines() if l.strip()),'GPU occupied'
    OUT.mkdir()
    state={'started_utc':now(),'status':'running','protocol':'PROTOCOL-BASELINE-MATRIX.md',
           'frozen_input_sha256':sha(manifest_path),'execution_start_commit':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
           'new_generation_limit':22,'max_new_sampled_tokens':45056,'timeout_seconds_per_new_case':120,
           'gpu_before':gpu,'cells':[],'scope':'discovery only; A not automatically scored; B unscored; two reused observations disclosed'}
    save('progress.json',state)
    save('fingerprint-before.json',fingerprint())
    assert sha(MODEL)==EXPECTED,'model drift'
    env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    try:
        for case in cases:
            name=case['id'];reused=case['reuse_local_run'] is not None
            entry={'id':name,'condition':case['condition'],'lang':case['lang'],'family':case['family'],
                   'seed':case['seed'],'reused':reused,'started_utc':now()}
            print(now(),'REUSE' if reused else 'START',name,flush=True)
            if reused:
                d=ROOT/case['reuse_local_run']
                shutil.copyfile(ROOT/f"receipts/generation-initial/tw-direct-{case['lang']}-engine.log",OUT/f'{name}-engine.log')
                entry['original_local_run']=str(d)
            else:
                d=PROTO/('run-baseline-'+name)
                cmd=['timeout','--signal=KILL','120s',str(PROTO/'build/capture'),'--model',str(MODEL),
                     '--prompt-file',str(ROOT/case['prompt_file']),'--mode','incremental','--chunk-size','1',
                     '--ctx-size','4096','--gpu-layers','99','--threads','4','--capture','off','--capture-budget-mib','64',
                     '--generate-tokens','2048','--seed',str(case['seed']),'--output-dir',str(d)]
                entry['command']=cmd
                with (OUT/f'{name}-engine.log').open('w') as log,(OUT/f'{name}-telemetry.csv').open('w') as tele:
                    monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,memory.used,memory.total,utilization.gpu','--format=csv','-lms','200'],stdout=tele,stderr=subprocess.STDOUT)
                    try:r=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=130)
                    finally:monitor.terminate();monitor.wait(timeout=5)
                entry['exit_code']=r.returncode
                state['cells'].append(entry);save('progress.json',state)
                assert r.returncode==0,f'failed execution {name}: {r.returncode}; no retry'
            result=audit(d)
            m=json.loads((d/'manifest.json').read_text())
            assert result['seed']==case['seed'] and m['generation_details']['max_tokens']==2048
            expected=(ROOT/case['prompt_file']).read_bytes()
            assert (d/'prompt.txt').read_bytes()==expected and sha(d/'prompt.txt')==case['prompt_sha256']
            ids=array.array('i');ids.frombytes((d/'tokens.i32').read_bytes())
            assert list(ids)==json.loads((ROOT/case['expected_tokens_file']).read_text()),'frozen token IDs differ'
            target=OUT/name;target.mkdir()
            for fn in FILES:shutil.copyfile(d/fn,target/fn)
            (target/'generated-view.txt').write_text((d/'generated.raw').read_bytes().decode('utf-8',errors='replace'))
            entry.update(finished_utc=now(),audit=result,run_manifest_sha256=sha(d/'manifest.json'))
            if reused:state['cells'].append(entry)
            save(f'{name}-audit.json',result)
            save('progress.json',state)
            print(now(),'PASS',name,'sampled',result['sampled_tokens'],'stop',result['stop_reason'],flush=True)
        assert len(state['cells'])==24 and sum(not c['reused'] for c in state['cells'])==22
        assert sum(c['audit']['sampled_tokens'] for c in state['cells'] if not c['reused'])<=45056
        save('fingerprint-after.json',fingerprint())
        assert sha(MODEL)==EXPECTED,'model changed'
        state.update(status='PASS',finished_utc=now(),model_sha256_before_after=EXPECTED,
                     annotation_status='pending conservative reading; no A/B scores assigned by runner')
    except BaseException as e:
        state.update(status='FAIL',error=f'{type(e).__name__}: {e}',finished_utc=now())
        raise
    finally:
        state['gpu_after']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True,timeout=5)
        save('progress.json',state)

if __name__=='__main__':main()
