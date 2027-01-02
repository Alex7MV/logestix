#!/usr/bin/env python3
"""Greedy source capture of Neutrino-2 with the official Fermion GPU runtime.

Replays each FSI/CODE/DET golden's saved input_ids through the vendor
`fermion-research` GPU engine on the official `neutrino-2-server.weights`
(sm_86) and records the decoded raw stream. The canonical `expected` answers
come from tools/fsi_prompts.json; the source stream is recorded as `raw`.
"""
import sys, json, os, time
sys.path.insert(0, '/tmp/opencode/fermion_wheel/site')
import numpy as np
from fermion._neutrino2._gpu import backend
from fermion._neutrino2.runtime import NeutrinoTokenizer
from fermion._neutrino2.brand import TOKENIZER_DIR

SERVER = os.path.expanduser('~/lsx_store/models/FermionResearch/Neutrino-2/neutrino-2-server.weights')
tok = NeutrinoTokenizer(TOKENIZER_DIR)
VOCAB = 200058
EOS = {200006, 200011}
print("loading vendor GPU engine...", flush=True)
t0=time.time()
eng = backend.GpuNativeEngine(SERVER, max_seq=4096, quiet=True, slots=1)
print("loaded", time.time()-t0, flush=True)

def greedy(ids, max_new=512):
    eng.reset_cache()
    def amax(lg):
        a = np.asarray(lg).reshape(-1)
        return int(np.argmax(a[:VOCAB]))
    r = eng.prefill_tokens([int(x) for x in ids], need_logits=True)
    lg = r[1] if isinstance(r, tuple) else r
    next_tok = amax(lg)
    out=[]
    for step in range(max_new):
        out.append(next_tok)
        if next_tok in EOS: break
        r = eng.step_token(int(next_tok), need_logits=True)
        lg = r[1] if isinstance(r, tuple) else r
        next_tok = amax(lg)
    return out

def decode(ids):
    return tok.tok.decode([int(x) for x in ids], skip_special_tokens=False)

for kind in ['fsi','code','det']:
    path=f'/home/alexmv2025/projects/cuda/logestix/tests/fixtures/{kind}/neutrino-2.json'
    doc=json.load(open(path))
    for p in doc['prompts']:
        t0=time.time()
        ids=p['input_ids']
        max_new=int(p.get('max_new_tokens',512))
        gens=greedy(ids, max_new=max_new)
        raw=decode(gens)
        p['raw']=raw
        print(kind, p['id'], f"{len(gens)} toks in {time.time()-t0:.1f}s", "expected", repr(p.get('expected'))[:80], "raw tail", repr(raw[-200:]), flush=True)
    doc['source']='FermionResearch/Neutrino-2 neutrino-2-server.weights'
    doc['runtime']='fermion-research 0.3.51 GPU engine (sm_86), greedy argmax, same input_ids'
    json.dump(doc, open(path,'w'), indent=2); open(path,'a').write('\n')
print('DONE')
