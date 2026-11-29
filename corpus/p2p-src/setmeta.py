import sys, gguf
from gguf.scripts.gguf_new_metadata import copy_with_new_metadata, MetadataDetails
src, dst = sys.argv[1:3]
r = gguf.GGUFReader(src, 'r')
arch = r.get_field(gguf.Keys.General.ARCHITECTURE).contents()
w = gguf.GGUFWriter(dst, arch=arch, endianess=r.endianess)
al = r.get_field(gguf.Keys.General.ALIGNMENT)
if al is not None: w.data_alignment = al.contents()
S = gguf.GGUFValueType.STRING
new = {'general.quantized_by': MetadataDetails(S, 'DAXZEIT (the 20 edited tensors, re-quantised after the edit); Unsloth (all other tensors and the per-tensor type map)'),
       'general.repo_url': MetadataDetails(S, 'https://github.com/DAXZEIT/qwen27b-memorised-rule')}
copy_with_new_metadata(r, w, new, [])
