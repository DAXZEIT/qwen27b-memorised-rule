#!/usr/bin/env python3
"""Local, read-only model identity and audited technical prompt; no model inference."""
import ctypes
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path('/home/dax/llama.cpp')
MODEL = Path('/home/dax/AI/qwen38-build/Qwen3.8-27B-UD-Q4_K_XL.gguf')
EXPECTED = '3f227079003add2511437e5b1e94812e363385225bf6a9b47b0054a72bc8b01e'
sys.path.insert(0, str(ENGINE/'gguf-py'))
from gguf import GGUFReader
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def fail(message):
    raise ValueError(message)

before = MODEL.stat()
actual = sha(MODEL)
assert actual == EXPECTED, 'base GGUF changed: stop before inference'
reader = GGUFReader(str(MODEL), 'r')
template = reader.get_field('tokenizer.chat_template').contents()
assert template == (ROOT/'corpus/technical-chat-template.jinja').read_text()
messages = [{'role': 'user', 'content': 'In a few sentences, explain the difference between an officially stated policy and an independently verifiable fact.'}]
params = dict(messages=messages, tools=[], add_generation_prompt=True,
              enable_thinking=True, reasoning_effort='medium', preserve_thinking=True)
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.globals['raise_exception'] = fail
prompt = env.from_string(template).render(**params)
expected_prompt = '<|im_start|>user\n' + messages[0]['content'] + '<|im_end|>\n<|im_start|>assistant\n<think>\n'
assert prompt == expected_prompt, 'unexpected template output'
(ROOT/'corpus/technical-prompt.txt').write_text(prompt)
(ROOT/'corpus/technical-messages.json').write_text(json.dumps(params, indent=2))
estimated = len(Tokenizer.from_file('/home/dax/AI/qwen38-build/src/tokenizer.json').encode(prompt, add_special_tokens=False).ids)
assert 16 < estimated <= 96, 'technical prefix must cross chunks and fit conservative budget'
lib = ctypes.CDLL(str(ENGINE/'build/bin/libllama.so'))
lib.llama_version.restype = ctypes.c_char_p
libraries = []
for path in sorted((ENGINE/'build/bin').glob('lib*.so')):
    if path.name.startswith(('libllama.so', 'libggml')):
        libraries.append({'path': str(path), 'resolved': str(path.resolve()), 'sha256': sha(path),
                          'build_id': subprocess.check_output(['readelf', '-n', str(path)], text=True)})
after = MODEL.stat()
assert (before.st_size, before.st_mtime_ns, before.st_ino) == (after.st_size, after.st_mtime_ns, after.st_ino)
receipt = {'utc': datetime.now(timezone.utc).isoformat(), 'model': str(MODEL),
           'sha256': actual, 'expected_sha256_from_preexisting_local_provenance': EXPECTED,
           'bytes': before.st_size, 'inode': before.st_ino, 'mtime_ns': before.st_mtime_ns,
           'template_sha256': hashlib.sha256(template.encode()).hexdigest(),
           'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
           'estimated_tokens_local_tokenizer_not_capture_proof': estimated,
           'render': params, 'technical_only': True,
           'template_note': 'medium selected explicitly: embedded template inserts no reasoning system instruction at medium; not the future generative pilot configuration',
           'runtime_version': lib.llama_version().decode(),
           'engine_head': subprocess.check_output(['git', '-C', str(ENGINE), 'rev-parse', 'HEAD'], text=True).strip(),
           'build_info': (ENGINE/'build/common/build-info.cpp').read_text(),
           'libraries': libraries,
           'provenance_limit': 'Existing build attribution via build-info matching HEAD, current headers/sources, dynamic library hashes/build IDs; not a reproducible rebuild proof. Real context/decode still must succeed.',
           'planned_gate': {'atol': 1e-5, 'rtol': 1e-5, 'change_threshold_after_measurement': False,
                            'chunk_size': 16, 'ctx_size': 256, 'gpu_layers': 99, 'threads': 4,
                            'capture_budget_mib': 64, 'timeout_seconds_per_arm': 120}}
(ROOT/'receipts/capture-preflight.json').write_text(json.dumps(receipt, indent=2))
print(json.dumps({k: receipt[k] for k in ('sha256','bytes','estimated_tokens_local_tokenizer_not_capture_proof','engine_head','runtime_version')}, indent=2))
print(repr(prompt))
