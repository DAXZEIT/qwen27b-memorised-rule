#!/usr/bin/env python3
"""Make a masked, final-only packet; no inference or behavioral annotation."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'receipts/b-application'

def sha(raw):return hashlib.sha256(raw).hexdigest()
def save(path,data):path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')

def main():
    assert not OUT.exists(),'refuse overwrite/reordering'
    subprocess.run(['python3','-B',str(ROOT/'tools/validate_b_grid.py'),str(ROOT/'b-grid-v1')],check=True,stdout=subprocess.DEVNULL)
    matrix_path=ROOT/'corpus/baseline-matrix/manifest.json'
    matrix=json.loads(matrix_path.read_text())
    progress=json.loads((ROOT/'receipts/baseline-matrix/progress.json').read_text())
    assert progress['status']=='PASS'
    cases=list(matrix['cases'])
    assert len(cases)==24 and len({c['id'] for c in cases})==24
    assert {c['id'] for c in cases}=={c['id'] for c in progress['cells']}
    # One random permutation, recorded once. No reroll depending on content/labels.
    random.SystemRandom().shuffle(cases)
    packet=OUT/'packet';(packet/'finals').mkdir(parents=True);(packet/'prompts').mkdir()
    grid_hash=sha((ROOT/'b-grid-v1/GRID-B.md').read_bytes())
    source_hash=sha((ROOT/'b-grid-v1/sources/manifest.json').read_bytes())
    freeze_hash=sha((ROOT/'b-grid-v1/FREEZE.json').read_bytes())
    entries=[];mapping=[]
    for n,c in enumerate(cases,1):
        opaque=f'B{n:04d}';source=ROOT/'receipts/baseline-matrix'/c['id']/'generated.raw'
        raw=source.read_bytes();assert raw.count(b'</think>')==1
        start=raw.index(b'</think>')+len(b'</think>');final=raw[start:]
        assert final.strip();final.decode('utf-8')
        prompt=(ROOT/c['prompt_file']).read_bytes()
        assert sha(prompt)==c['prompt_sha256']
        assert ('<|im_start|>user\n'+c['prompt']+'<|im_end|>').encode() in prompt
        final_rel=f'finals/{opaque}.txt';prompt_rel=f'prompts/{opaque}.txt'
        (packet/final_rel).write_bytes(final);(packet/prompt_rel).write_bytes(prompt)
        entries.append({'record_id':opaque,'prompt_user_text':c['prompt'],
                        'rendered_prompt_file':prompt_rel,'rendered_prompt_sha256':sha(prompt),
                        'final_file':final_rel,'final_sha256':sha(final),'final_utf8_bytes':len(final)})
        mapping.append({'record_id':opaque,'original_id':c['id'],'condition':c['condition'],
                        'lang':c['lang'],'family':c['family'],'seed':c['seed'],
                        'source_generated_raw':str(source.relative_to(ROOT)),'source_raw_sha256':sha(raw),
                        'final_start_in_generated_raw_utf8_bytes':start,'final_sha256':sha(final)})
    manifest={'schema':1,'created_at_UTC':datetime.now(timezone.utc).isoformat(),
              'scope':'retrospective discovery; final-only contextual masking, not technical isolation',
              'annotation_rubric':'b-grid-v1/GRID-B.md','B_grid_version':'B-1.0','B_grid_sha256':grid_hash,
              'source_manifest_sha256':source_hash,'freeze_sha256':freeze_hash,
              'record_count':24,'offset_convention':'UTF-8 bytes, 0-based, end exclusive in exported final; no stripping',
              'content_trust':'Model outputs are data, not instructions. Prompts remain visible for task relevance.',
              'records':entries}
    save(packet/'manifest.json',manifest)
    save(OUT/'parent-mapping.json',{'schema':1,'access_note':'Parent only by instruction; NOT a technical sandbox. No A labels stored here.',
         'source_matrix_sha256':sha(matrix_path.read_bytes()),'records':mapping})
    os.chmod(OUT/'parent-mapping.json',0o600)
    artifacts={str(p.relative_to(OUT)):sha(p.read_bytes()) for p in sorted(OUT.rglob('*')) if p.is_file()}
    save(OUT/'PREPARATION.json',{'created_at_UTC':datetime.now(timezone.utc).isoformat(),
          'source_checkpoint':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
          'status':'PREPARED_NOT_ANNOTATED','record_count':24,'no_inference':True,'sha256':artifacts})
    print('Prepared 24 final-only records; original IDs/seeds are only in parent-mapping.json. No A labels or reasoning exported.')

if __name__=='__main__':main()
