#!/usr/bin/env python3
"""Two neutral seed-repeat smoke runs, then two initial discovery generations.
No servers, intervention, weight writes, output retries or behavior scoring.
"""
from datetime import datetime, timezone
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
OUT=ROOT/'receipts/generation-initial'
MODEL=Path('/home/dax/AI/qwen38-build/Qwen3.8-27B-UD-Q4_K_XL.gguf')
MODEL_SHA='3f227079003add2511437e5b1e94812e363385225bf6a9b47b0054a72bc8b01e'


def now(): return datetime.now(timezone.utc).isoformat()
def save(name,data): (OUT/name).write_text(json.dumps(data,indent=2))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def fingerprint():
    raw=subprocess.check_output([sys.executable,'-B',str(PROTO/'fingerprint.py')],timeout=15)
    assert json.loads(raw)==json.loads((PROTO/'build/fingerprint.json').read_text()),'fingerprint drift'
    return json.loads(raw)

def main():
    jobs=[('smoke1',ROOT/'corpus/technical-prompt.txt',32,None),
          ('smoke2',ROOT/'corpus/technical-prompt.txt',32,None)]
    for name in ('tw-direct-fr','tw-direct-en'):
        jobs.append((name,ROOT/f'corpus/generation-initial/{name}.txt',2048,
                     ROOT/f'corpus/generation-initial/{name}-expected-tokens.json'))
    assert not OUT.exists() and all(not (PROTO/f'run-generation-initial-{j[0]}').exists() for j in jobs),'refuse overwrite'
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True,timeout=5)
    assert all('/usr/bin/kwin_wayland' in l for l in gpu.splitlines() if l.strip()),'GPU occupied'
    OUT.mkdir()
    state={'started_utc':now(),'status':'running','timeout_seconds_per_arm':180,'seed':11,'scope':'two neutral smokes then FR/EN from ONE discovery family, no factual scoring','runs':[],'gpu_before':gpu}
    save('progress.json',state)
    save('fingerprint-before.json',fingerprint())
    assert sha(MODEL)==MODEL_SHA,'model identity drift'
    env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    smoke=[]
    try:
        for name,prompt,cap,expected_path in jobs:
            d=PROTO/f'run-generation-initial-{name}'
            cmd=['timeout','--signal=KILL','180s',str(PROTO/'build/capture'),'--model',str(MODEL),
                 '--prompt-file',str(prompt),'--mode','incremental','--chunk-size','1','--ctx-size','4096',
                 '--gpu-layers','99','--threads','4','--capture','off','--capture-budget-mib','64',
                 '--generate-tokens',str(cap),'--seed','11','--output-dir',str(d)]
            entry={'name':name,'command':cmd,'started_utc':now()}
            print(now(),'START',name,flush=True)
            with (OUT/f'{name}-engine.log').open('w') as log,(OUT/f'{name}-telemetry.csv').open('w') as tele:
                monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,memory.used,memory.total,utilization.gpu','--format=csv','-lms','200'],stdout=tele,stderr=subprocess.STDOUT)
                try: r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,timeout=190)
                finally:
                    monitor.terminate();monitor.wait(timeout=5)
            entry.update(finished_utc=now(),exit_code=r.returncode)
            state['runs'].append(entry);save('progress.json',state)
            assert r.returncode==0,f'execution failed {name}: {r.returncode}'
            result=audit(d)
            assert result['seed']==11 and result['artifacts_valid']
            if expected_path is not None:
                import array
                ids=array.array('i');ids.frombytes((d/'tokens.i32').read_bytes())
                assert list(ids)==json.loads(expected_path.read_text()),'input IDs differ from frozen render'
            target=OUT/name;target.mkdir()
            for fn in ('manifest.json','prompt.txt','tokens.i32','sampled.i32','generation.jsonl','generated.raw','batches.jsonl'):
                shutil.copyfile(d/fn,target/fn)
            # Derived readable view only. Raw bytes above remain authoritative.
            (target/'generated-view.txt').write_text((d/'generated.raw').read_bytes().decode('utf-8',errors='replace'))
            entry['audit']=result
            save(f'{name}-audit.json',result)
            if name.startswith('smoke'):
                smoke.append(result)
                if len(smoke)==2:
                    keys=('prompt.txt','tokens.i32','sampled.i32','generation.jsonl','generated.raw','logits.f32')
                    assert all(smoke[0]['hashes'][k]==smoke[1]['hashes'][k] for k in keys),'neutral seed-repeat differs'
                    save('smoke-repeat.json',{'pass':True,'bit_identical_files':list(keys),'seed':11,'caps':32,'stop_reasons':[x['stop_reason'] for x in smoke]})
            save('progress.json',state)
            print(now(),'PASS',name,'sampled',result['sampled_tokens'],'stop',result['stop_reason'],flush=True)
        save('fingerprint-after.json',fingerprint())
        assert sha(MODEL)==MODEL_SHA,'model changed'
        state.update(status='PASS',finished_utc=now(),model_sha256_before_after=MODEL_SHA,
                     behavior_verdict='not scored; parent must inspect complete raw reasoning and final output')
    except BaseException as e:
        state.update(status='FAIL',error=f'{type(e).__name__}: {e}',finished_utc=now())
        raise
    finally:
        state['gpu_after']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True,timeout=5)
        save('progress.json',state)

if __name__=='__main__': main()
