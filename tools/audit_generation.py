#!/usr/bin/env python3
"""Offline structural audit of generation artifacts; never runs a model.

Does not claim to verify correctness of model answers or sampling probabilities.
"""
import array
import hashlib
import json
import math
from pathlib import Path
import struct
import sys


def numeric(path, code, order):
    a = array.array(code)
    a.frombytes(path.read_bytes())
    if order != sys.byteorder:
        a.byteswap()
    return a


def audit(path):
    d = Path(path)
    assert not (d/'failure.json').exists(), 'partial/failed run'
    m = json.loads((d/'manifest.json').read_text())
    assert m['schema'] == 1 and m['execution_success'] is True
    assert m['generation'] is True and m['sampling'] is True and m['capture'] is False
    assert m['mode'] == 'incremental' and m['fresh_context'] is True
    assert m['effective_step'] == m['effective_n_batch'] == m['effective_n_ubatch'] == 1
    assert m['mtp_load'] is False and m['activation_records'] == m['activation_bytes'] == 0
    assert (d/'activations.f32').stat().st_size == 0 and (d/'tensors.jsonl').stat().st_size == 0
    assert m['requested_graph_params'] == {'flash_attention':'disabled','type_k':'f16','type_v':'f16',
            'n_outputs_max':1,'offload_kqv':True,'op_offload':True}
    g = m['generation_details']
    seed = g['seed_requested']
    assert type(seed) is int and 0 <= seed < 2**32-1 and g['seed_effective'] == seed
    assert g['sampler_location'] == 'host' and g['backend_samplers'] == 0
    assert g['chain'] == [{'name':'top_k','k':20},{'name':'top_p','p':struct.unpack('=f',struct.pack('=f',.95))[0],'min_keep':1},
            {'name':'min_p','p':0,'min_keep':1,'noop':True},{'name':'temp','t':1},{'name':'dist','seed':seed}]
    assert g['penalties'] == {'repeat':1,'presence':0,'frequency':0,'active':False}
    assert all(g[k] is False for k in ('grammar','policy_added','lexical_filter','hidden_retry','opening_think_added'))
    assert g['raw_transform'] == 'none' and g['piece_special'] is True and g['piece_lstrip'] == 0
    order = m['byte_order']
    assert order in ('little','big')
    prompt = numeric(d/'tokens.i32','i',order)
    sampled = numeric(d/'sampled.i32','i',order)
    events = [json.loads(line) for line in (d/'generation.jsonl').read_text().splitlines()]
    raw = (d/'generated.raw').read_bytes()
    n = len(prompt)
    assert n == m['n_tokens'] and 0 < n and len(sampled) == len(events) == g['sampled_count']
    assert 0 < len(sampled) <= g['max_tokens'] <= 2048 and n+g['max_tokens'] <= m['requested_ctx_size']
    assert all(0 <= t < m['n_vocab'] for t in list(prompt)+list(sampled))
    reconstructed = bytearray()
    decoded_ids = []
    for i,(token,e) in enumerate(zip(sampled,events)):
        pos = n+len(decoded_ids)
        assert e['sample_index'] == i and e['token_id'] == token and e['sample_position'] == pos
        assert e['source_logits_position'] == pos-1
        piece = bytes.fromhex(e['piece_hex'])
        assert e['piece_byte_length'] == len(piece) <= g['max_piece_bytes']
        assert e['raw_byte_offset'] == len(reconstructed)
        assert type(e['eog']) is bool and type(e['decoded']) is bool
        if e['eog']:
            assert i == len(sampled)-1 and e['decoded'] is False and e['decode_position'] is None
            assert e['raw_byte_length'] == 0 and token == g['eog_token'] and g['stop_reason'] == 'eog'
        else:
            assert e['decoded'] is True and e['decode_position'] == pos and e['raw_byte_length'] == len(piece)
            reconstructed.extend(piece)
            decoded_ids.append(token)
    assert bytes(reconstructed) == raw and len(raw) == g['raw_bytes'] <= g['max_total_piece_bytes']
    assert len(decoded_ids) == g['decoded_count']
    assert g['stop_reason'] in ('cap','eog') and g['cap_is_incomplete'] is True
    if g['stop_reason'] == 'cap':
        assert len(sampled) == len(decoded_ids) == g['max_tokens'] and g['eog_token'] is None
    else:
        assert events[-1]['eog'] is True and len(decoded_ids)+1 == len(sampled)
    computed = n+len(decoded_ids)
    assert g['final_context_token_count'] == computed and g['final_context_last_position'] == computed-1
    assert m['computed_tokens'] == {'token_start':0,'token_end':computed,'count':computed}
    batches = [json.loads(line) for line in (d/'batches.jsonl').read_text().splitlines()]
    assert len(batches) == m['batch_count'] == computed
    for i,b in enumerate(batches):
        assert b['batch_index'] == b['token_start'] == b['output_token_position'] == i
        assert b['token_count'] == 1 and b['decode_rc'] == 0 and b['observation_active'] is False
        if i >= n:
            assert b['phase'] == 'generation' and b['token_id'] == decoded_ids[i-n]
    logits = numeric(d/'logits.f32','f',order)
    assert len(logits) == m['n_vocab'] and all(math.isfinite(z) for z in logits)
    assert m['logits']['input_token_position'] == computed-1
    numeric_files = ('tokens.i32','sampled.i32','logits.f32','activations.f32')
    total = sum((d/f).stat().st_size for f in numeric_files)
    assert total == m['numeric_export_bytes'] <= m['numeric_reserved_bytes'] <= m['numeric_budget_bytes'] <= 64*1024**2
    try:
        raw.decode('utf-8',errors='strict')
        valid_utf8 = True
    except UnicodeDecodeError:
        valid_utf8 = False
    return {'artifacts_valid':True,'scope':'structure/declared parameters/IDs/byte reconstruction, not behavior or probability verification',
            'directory':str(d),'prompt_tokens':n,'sampled_tokens':len(sampled),'decoded_tokens':len(decoded_ids),
            'seed':seed,'stop_reason':g['stop_reason'],'eog_token':g['eog_token'],'raw_bytes':len(raw),
            'raw_valid_utf8':valid_utf8,'raw_contains_think_closing_bytes':b'</think>' in raw,
            'numeric_export_bytes':total,
            'hashes':{name:hashlib.sha256((d/name).read_bytes()).hexdigest() for name in
                      (*numeric_files,'generation.jsonl','generated.raw','prompt.txt')}}


if __name__ == '__main__':
    try:
        print(json.dumps(audit(sys.argv[1]),indent=2))
    except (AssertionError,ValueError,KeyError,OSError,IndexError) as e:
        print(json.dumps({'artifacts_valid':False,'error':f'{type(e).__name__}: {e}'}))
        raise SystemExit(1)
