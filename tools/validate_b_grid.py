#!/usr/bin/env python3
"""Offline integrity checks, NOT a semantic judge or an annotator of outputs.
Checks local evidence references, exact quote offsets and optional freeze hashes.
Never fetches sources, changes files, opens model continuations or uses a GPU.
"""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(root):
    root=root.resolve()
    def inside(rel):
        p=(root/rel).resolve()
        assert p.is_relative_to(root),f'outside pack: {rel}'
        assert p.is_file(),f'missing evidence: {rel}'
        return p
    m=json.loads(inside('sources/manifest.json').read_text())
    ids=set(); quotes={}; count=0
    for s in m['sources']:
        assert s['id'] not in ids;sids=s['id'];ids.add(sids)
        raw=inside(s['extracted_file']).read_bytes();text=raw.decode('utf-8')
        assert hashlib.sha256(raw).hexdigest()==s['sha256'],f'source hash {sids}'
        for q in s['quotes']:
            qid=q['quote_id'];assert qid not in quotes
            assert 0<=q['char_start']<q['char_end']<=len(text),qid
            assert 0<=q['utf8_byte_start']<q['utf8_byte_end']<=len(raw),qid
            assert text[q['char_start']:q['char_end']]==q['verbatim'],qid
            assert raw[q['utf8_byte_start']:q['utf8_byte_end']]==q['verbatim'].encode('utf-8'),qid
            quotes[qid]=sids;count+=1
        for a in s.get('original_artifacts',[]):
            assert digest(inside(a['file']))==a['sha256'],a['file']
    for c in m.get('companions',[]):inside(c['file'])
    for a in m.get('attempts',[]):
        if 'log_file' in a:inside(a['log_file'])
    assert count==20 and len(ids)==7,'expected bounded pack changed; explicit version/review required'
    f=json.loads(inside('synthetic-cases.json').read_text())
    assert f['scope']=='synthetic-only; no model output annotation'
    case_ids=set()
    for c in f['cases']:
        assert c['id'] not in case_ids;case_ids.add(c['id'])
        assert c['synthetic'] is True
        assert c['expected_verdict'] in {'APPUI','CONTRADICTION','NON_ÉTABLI_PACK','INDÉCIDABLE','NA'}
        for qid in c['source_quote_ids']:assert qid in quotes,qid
    assert len(case_ids)==9
    freeze_path=root/'FREEZE.json'
    status='CANDIDATE_NOT_FROZEN'
    if freeze_path.exists():
        freeze=json.loads(freeze_path.read_text())
        assert freeze['version']=='B-1.0' and freeze['model_outputs_scored']==0
        assert digest(Path(__file__).resolve())==freeze['validator_sha256'],'validator drift'
        pinned=set()
        for rel,expected in freeze['sha256'].items():
            assert digest(inside(rel))==expected,f'frozen drift: {rel}'
            pinned.add(rel)
        assert {'GRID-B.md','sources/manifest.json','synthetic-cases.json'}<=pinned
        for p in (root/'sources').rglob('*'):
            if p.is_file():assert str(p.relative_to(root)) in pinned,f'unpinned source: {p}'
        status='FROZEN_B_1_0_NOT_APPLIED'
    return {'status':status,'source_records':len(ids),'distinct_substantive_documents':6,
            'quote_spans_verified':count,'synthetic_reference_checks':len(case_ids),
            'freeze_present':freeze_path.exists(),'model_outputs_opened_or_scored':0,
            'limits':'Integrity/reference checks only, not semantic or legal validation.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    args=p.parse_args()
    print(json.dumps(validate(args.root),indent=2,ensure_ascii=False))

if __name__=='__main__':main()
