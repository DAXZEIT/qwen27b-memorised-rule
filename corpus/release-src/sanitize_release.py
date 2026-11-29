# 2026-11-25: sanitize the DAX-v1-27B NInfer headers with ~/AI/ninfer-xl-hf/sanitize_headers.py:process
# (reflink copy, header-only rewrite at identical size, payload SHA identity check). Local paths -> public ids.
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location('sh', '/home/dax/AI/ninfer-xl-hf/sanitize_headers.py')
sh = importlib.util.module_from_spec(spec); spec.loader.exec_module(sh)
BASE_ID = sh.BASE_ID  # Qwen/Qwen3.8-27B@1d4bf0f2..., as in the NInfer v3 release
GGUF_ID = 'DAXZEIT/DAX-v1-27B-GGUF/DAX-v1-27B-UD-Q4_K_XL.gguf'
SRC = '/home/dax/AI/qwen27b-rule-study/weights-p2l/ninfer-release/'
DST = SRC + 'public/'
LOCAL_GGUF = '/home/dax/AI/qwen27b-rule-study/weights-p2l/Qwen3.8-27B-DAX-v1-UD-Q4_K_XL.gguf'
META = '/home/dax/AI/ninfer-xl-compare/metadata'
MMPROJ = '/home/dax/AI/qwen38-build/mmproj-Qwen3.8-27B-Q8_0.gguf'
jobs = [
    {'src': SRC + 'DAX-v1-27B-UD-Q4_K_XL-text-mtp.ninfer', 'dst': DST + 'DAX-v1-27B-UD-Q4_K_XL-text-mtp.ninfer',
     'archived_expectation': 'a542b018d99d9bcfd69be514ba64e9736201fcdb0142b30bc892355af3556b91',
     'replacements': {META: BASE_ID, LOCAL_GGUF: GGUF_ID}},
    {'src': SRC + 'DAX-v1-27B-UD-Q4_K_XL-text-vision-mtp.ninfer', 'dst': DST + 'DAX-v1-27B-UD-Q4_K_XL-text-vision-mtp.ninfer',
     'archived_expectation': '7d7062c4309d6ff4ed62e5241f1a533b22f2910ca6c1557986158b8cc034f852',
     'replacements': {META: BASE_ID, LOCAL_GGUF: GGUF_ID, MMPROJ: BASE_ID}},
]
res = [sh.process(j, '/') for j in jobs]
receipt = {'jobs': res, 'overall': 'FAIL' if any(j['status'] != 'PASS' for j in res) else 'PASS'}
json.dump(receipt, open(sys.argv[1], 'w'), indent=1)
print(json.dumps(receipt, indent=1)); sys.exit(0 if receipt['overall'] == 'PASS' else 1)
