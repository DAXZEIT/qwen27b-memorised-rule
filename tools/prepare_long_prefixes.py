#!/usr/bin/env python3
"""Render neutral, exactly counted technical prefixes locally; no backend/API."""
import hashlib
import json
from pathlib import Path
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
tokenizer = Tokenizer.from_file('/home/dax/AI/qwen38-build/src/tokenizer.json')
template = (ROOT/'corpus/technical-chat-template.jinja').read_text()
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.globals['raise_exception'] = lambda m: (_ for _ in ()).throw(ValueError(m))
render = env.from_string(template).render
params = dict(tools=[], add_generation_prompt=True, enable_thinking=True,
              reasoning_effort='medium', preserve_thinking=True)
source = '\n'.join(f'Notebook entry {i}: A wooden box holds three blue stones. A second box holds five green stones. The labels identify colors and counts, not ownership.' for i in range(1, 160))
source_ids = tokenizer.encode(source, add_special_tokens=False).ids
out = ROOT/'corpus/long-technical'
out.mkdir(exist_ok=True)
receipts = []
for target in (512, 2048):
    # Search only content boundaries; never truncate a rendered role/template.
    content_n = target
    for attempt in range(20):
        content = tokenizer.decode(source_ids[:content_n], skip_special_tokens=False)
        messages = [{'role':'user','content':content}]
        prompt = render(messages=messages, **params)
        expected = '<|im_start|>user\n'+content.strip()+'<|im_end|>\n<|im_start|>assistant\n<think>\n'
        assert prompt == expected, 'template rendered an unexpected instruction'
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        if len(ids) == target:
            break
        content_n += target-len(ids)
        assert content_n > 0
    else:
        raise ValueError('could not construct exact technical token count')
    path = out/f'prefix-{target}.txt'
    assert not path.exists(), 'refusing overwrite of frozen prefix'
    path.write_text(prompt)
    (out/f'prefix-{target}-messages.json').write_text(json.dumps(dict(params,messages=messages), indent=2))
    (out/f'prefix-{target}-expected-tokens.json').write_text(json.dumps(ids))
    receipts.append({'path':str(path),'target_tokens':target,'local_token_count':len(ids),
                     'token_ids_sha256_json':hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                     'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
                     'capture_window':[target-64,target],
                     'note':'Exact count from local tokenizer; must be verified against real capture tokens. Neutral technical replay, not generation or behavior.'})
(out/'manifest.json').write_text(json.dumps({'schema':1,'prefixes':receipts},indent=2))
print(json.dumps(receipts,indent=2))
