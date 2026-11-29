# 2026-11-25: rename the published GGUF to DAX-v1-27B (header only; tensors copied as is).
import sys, gguf
from gguf.scripts.gguf_new_metadata import copy_with_new_metadata, MetadataDetails
src, dst = sys.argv[1:3]
r = gguf.GGUFReader(src, 'r')
arch = r.get_field(gguf.Keys.General.ARCHITECTURE).contents()
w = gguf.GGUFWriter(dst, arch=arch, endianess=r.endianess)
al = r.get_field(gguf.Keys.General.ALIGNMENT)
if al is not None: w.data_alignment = al.contents()
S = gguf.GGUFValueType.STRING
new = {'general.name': MetadataDetails(S, 'DAX-v1-27B'),
       'general.basename': MetadataDetails(S, 'DAX-v1')}
copy_with_new_metadata(r, w, new, [])
