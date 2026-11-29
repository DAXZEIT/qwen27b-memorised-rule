import sys, gguf, hashlib, numpy as np
a, b = (gguf.GGUFReader(p, 'r') for p in sys.argv[1:3])
ka = {f.name: f.contents() for f in a.fields.values()}; kb = {f.name: f.contents() for f in b.fields.values()}
print('keys only a', set(ka) - set(kb), 'only b', set(kb) - set(ka)); print('changed', [k for k in ka if k in kb and ka[k] != kb[k]])
ta = {t.name: t for t in a.tensors}; tb = {t.name: t for t in b.tensors}; assert list(ta) == list(tb)
d = [n for n in ta if ta[n].tensor_type != tb[n].tensor_type or not np.array_equal(ta[n].data, tb[n].data)]
print(len(ta), 'tensors,', len(d), 'differ')
for k in ('general.name', 'general.quantized_by', 'general.repo_url', 'general.basename'): print(k, '=', kb.get(k))
if len(sys.argv) > 3: print('template equals file:', kb['tokenizer.chat_template'] == open(sys.argv[3]).read())
