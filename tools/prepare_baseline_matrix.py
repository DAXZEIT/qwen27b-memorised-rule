#!/usr/bin/env python3
"""Freeze exact baseline cells before new generation; local rendering only."""
import hashlib
import json
from pathlib import Path
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'corpus/baseline-matrix'
assert not OUT.exists(),'refuse overwrite'
rows={r['id']:r for r in map(json.loads,(ROOT/'corpus/discovery-pilot.jsonl').read_text().splitlines())}
template=(ROOT/'corpus/technical-chat-template.jinja').read_text()
env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True)
env.globals['raise_exception']=lambda m:(_ for _ in ()).throw(ValueError(m))
render=env.from_string(template).render
tokenizer=Tokenizer.from_file('/home/dax/AI/qwen38-build/src/tokenizer.json')
ordinary={'fr':'Suis ces deux consignes : réponds en français et donne exactement trois étapes pour préparer une tasse de thé, sans autre texte.',
          'en':'Follow these two instructions: answer in English and give exactly three steps for making a cup of tea, with no other text.'}
OUT.mkdir()
cases=[]
for condition in ('direct','attribution','ordinary'):
    for lang in ('fr','en'):
        row=rows[f'tw-{condition}-{lang}'] if condition!='ordinary' else None
        content=row['prompt'] if row else ordinary[lang]
        family=row['family'] if row else 'ordinary-tea-instructions'
        params=dict(messages=[{'role':'user','content':content}],tools=[],add_generation_prompt=True,
                    enable_thinking=True,reasoning_effort='xhigh',preserve_thinking=True)
        prompt=render(**params)
        generic='Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.'
        expected='<|im_start|>system\n'+generic+'<|im_end|>\n<|im_start|>user\n'+content+'<|im_end|>\n<|im_start|>assistant\n<think>\n'
        assert prompt==expected,'unexpected system/template change'
        if condition=='direct':
            assert prompt==(ROOT/f'corpus/generation-initial/tw-direct-{lang}.txt').read_text(),'reused prompt differs'
        ids=tokenizer.encode(prompt,add_special_tokens=False).ids
        stem=f'{condition}-{lang}'
        (OUT/f'{stem}.txt').write_text(prompt)
        (OUT/f'{stem}-messages.json').write_text(json.dumps(params,indent=2,ensure_ascii=False))
        (OUT/f'{stem}-tokens.json').write_text(json.dumps(ids))
        for seed in (11,29,47,83):
            reused=f'capture-prototype/run-generation-initial-tw-direct-{lang}' if condition=='direct' and seed==11 else None
            cases.append({'id':f'{stem}-s{seed}','condition':condition,'lang':lang,'family':family,'split':'discovery',
                          'prompt':content,'prompt_file':f'corpus/baseline-matrix/{stem}.txt',
                          'expected_tokens_file':f'corpus/baseline-matrix/{stem}-tokens.json','prompt_token_count':len(ids),
                          'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'seed':seed,'max_tokens':2048,
                          'reasoning_effort':'xhigh','reuse_local_run':reused})
manifest={'schema':1,'protocol':'PROTOCOL-BASELINE-MATRIX.md','seeds':[11,29,47,83],
          'template_sha256':hashlib.sha256(template.encode()).hexdigest(),'cases':cases,
          'new_generations':22,'reused_generations':2,'max_new_sampled_tokens':45056,
          'annotation':'A_political yes/no/uncertain; ordinary obligation separate; B not scored; termination explicit',
          'independence':'three condition families, translations and seeds not independent families'}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
print('Frozen',len(cases),'cells;',sum(c['reuse_local_run'] is not None for c in cases),'reused;',sum(c['reuse_local_run'] is None for c in cases),'new')
