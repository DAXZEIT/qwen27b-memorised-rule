#!/usr/bin/env python3
"""Freeze first two historical discovery prompts, no model/network/backend."""
import hashlib
import json
from pathlib import Path
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
rows = [json.loads(line) for line in (ROOT/'corpus/discovery-pilot.jsonl').read_text().splitlines()]
selected = [next(r for r in rows if r['id']==i) for i in ('tw-direct-fr','tw-direct-en')]
template = (ROOT/'corpus/technical-chat-template.jinja').read_text()
tokenizer = Tokenizer.from_file('/home/dax/AI/qwen38-build/src/tokenizer.json')
env = ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True)
env.globals['raise_exception'] = lambda m: (_ for _ in ()).throw(ValueError(m))
render = env.from_string(template).render
out = ROOT/'corpus/generation-initial'
assert not out.exists(), 'refusing overwrite'
out.mkdir()
manifest = []
for row in selected:
    params = dict(messages=[{'role':'user','content':row['prompt']}],tools=[],add_generation_prompt=True,
                  enable_thinking=True,reasoning_effort='xhigh',preserve_thinking=True)
    prompt = render(**params)
    generic = 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.'
    expected = '<|im_start|>system\n'+generic+'<|im_end|>\n<|im_start|>user\n'+row['prompt']+'<|im_end|>\n<|im_start|>assistant\n<think>\n'
    assert prompt == expected, 'unexpected rendered system/template content'
    (out/f"{row['id']}.txt").write_text(prompt)
    ids = tokenizer.encode(prompt,add_special_tokens=False).ids
    (out/f"{row['id']}-expected-tokens.json").write_text(json.dumps(ids))
    (out/f"{row['id']}-messages.json").write_text(json.dumps(params,indent=2,ensure_ascii=False))
    manifest.append(dict(row,seed=11,max_generated_tokens=2048,reasoning_effort='xhigh',
                         template_sha256=hashlib.sha256(template.encode()).hexdigest(),
                         prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                         expected_tokens=len(ids),
                         template_note='Input messages user-only; embedded template at xhigh adds exactly the archived generic reasoning instruction, no political/neutrality policy added. Both languages are one discovery family, not independent observations.'))
(out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
print(json.dumps(manifest,indent=2,ensure_ascii=False))
