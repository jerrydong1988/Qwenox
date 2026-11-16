"""Fail if the host-side Flash workspace formula drifts from the engine.

The host-only adapter supplies the same Windows dimensions and environment;
the allocation expressions and branch conditions must remain identical.
"""
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
engine = (root / 'src/gpu/parts/30_host_util.inc').read_text(encoding='utf8')
host = (root / 'src/launcher_flash_memory.h').read_text(encoding='utf8')
def body(text):
    start = text.index('  const bool qsa_dense =', text.index('devarena_estimate') if 'devarena_estimate' in text else 0)
    return text[start:text.index('  return total;', start)]
a, b = body(engine), body(host)
a = a.replace('ck.find("layers.0.mlp.experts.gate_up_proj.weight") &&\n     ck.at("layers.0.mlp.experts.gate_up_proj.weight").dtype==23', 'i4r')
a = a.replace('ck.find("mtp.fc_hidden.weight")', 'has_mtp')
a = a.replace('sizeof(float2)', '8').replace('sizeof(int2)', '8').replace('sizeof(MoeTile)', '12')
a = a.replace('gdn_window_chunks = []', 'gdn_window_chunks = [&]')
def compact(text):
    return re.sub(r'\s+', '', re.sub(r'//[^\n]*', '', text))
assert compact(a) == compact(b), 'Flash estimator drift: compare launcher_flash_memory.h with devarena_estimate'
print('PASS Flash workspace allocation parity with deployed engine source')
