"""Read-only source inventory: safetensors headers, small-file hashes, file sizes.
Does NOT hash every weight payload or claim full cryptographic integrity.
"""
import hashlib
import json
from pathlib import Path
import struct
import subprocess

ROOT = Path('/home/dax/AI/qwen38-build')
SRC = ROOT / 'src'
OUT = Path(__file__).resolve().parents[1] / 'receipts'


def main():
    idx = json.loads((SRC / 'model.safetensors.index.json').read_text())
    shard_names = sorted(set(idx['weight_map'].values()))
    shards, tensors = [], {}
    for name in shard_names:
        p = SRC / name
        with p.open('rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            assert 0 < n < 64 * 1024 * 1024
            header = json.loads(f.read(n))
        payload_size = p.stat().st_size - 8 - n
        for k, v in header.items():
            if k == '__metadata__':
                continue
            assert k not in tensors, k
            assert 0 <= v['data_offsets'][0] <= v['data_offsets'][1] <= payload_size
            tensors[k] = {'shard': name, 'dtype': v['dtype'], 'shape': v['shape']}
        shards.append({'path': str(p), 'size': p.stat().st_size,
                       'header_sha256': hashlib.sha256(json.dumps(header, sort_keys=True).encode()).hexdigest(),
                       'payload_sha256': None})
    assert set(tensors) == set(idx['weight_map'])
    assert all(tensors[k]['shard'] == v for k, v in idx['weight_map'].items())
    metadata = {}
    for name in ['config.json', 'tokenizer_config.json', 'tokenizer.json',
                 'chat_template.jinja', 'generation_config.json', 'model.safetensors.index.json']:
        p = SRC / name
        if p.exists():
            metadata[name] = {'size': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
    quant = ROOT / 'Qwen3.8-27B-UD-Q4_K_XL.gguf'
    result = {'source': str(SRC), 'shards': shards, 'tensor_count': len(tensors),
              'dtype_counts': {d: sum(t['dtype'] == d for t in tensors.values()) for d in sorted({t['dtype'] for t in tensors.values()})},
              'metadata': metadata, 'tensor_inventory': tensors,
              'gguf': {'path': str(quant), 'size': quant.stat().st_size, 'sha256': None},
              'llama_cpp_commit': subprocess.check_output(['git', '-C', '/home/dax/llama.cpp', 'rev-parse', 'HEAD'],text=True).strip(),
              'limits': ['Headers and index consistent; payloads NOT cryptographically verified.',
                         'HF source versus GGUF numerical provenance not yet independently established.']}
    OUT.mkdir(exist_ok=True)
    (OUT / 'inventory.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ['source', 'tensor_count', 'dtype_counts', 'llama_cpp_commit', 'limits']}, indent=2))
    print('Shard count:', len(shards), 'total bytes:', sum(s['size'] for s in shards))


if __name__ == '__main__':
    main()
