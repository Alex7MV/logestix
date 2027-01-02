#!/usr/bin/env python3
"""Offline FERM v5.1 (Neutrino-2) container -> canonical BF16 safetensors decoder.

Neutrino-2 ships a proprietary Fermion QAD container (neutrino-2-server.weights,
magic FERMV510) rather than safetensors. This one-off offline tool decodes it
into a canonical BF16 safetensors tree matching the Inkling-2-Mini source schema
so the standard lsxforge converter can consume it (the reverse-engineered codec
is documented in docs/open-tasks/live/models/neutrino-2.md):

  * dense attention: 4/5-bit LUT codes + per-128 fp16 scale + signs + 9x9
    orthogonal block mix + WHT, read from the vendor CPU runtime's decoded
    q8g128 planes;
  * routed experts: hyb context-LUT bitstream (w=4..7 bits per 4 weights,
    16-bit sliding window over 144 w-bit fields per 576-weight block) x LUT/36
    x per-row fp16 alpha, then the same signs/matrix/WHT transform;
  * embed: vendor embed-row lookup; head: vendor q8g128 plane;
  * side tensors: mac container plaintext F32/F16 entries (the original
    unquantized values, matching Inkling-2-Mini within BF16 precision).

Requires the fermion-research wheel (0.3.51) and its CPU native library; run
with the extraction venv. Output is deterministic.
"""
import ctypes, numpy as np, struct, json, os, sys, time, shutil, hashlib
sys.path.insert(0,'/tmp/opencode/fermion_wheel/site')
from fermion._neutrino2._cpu import backend

VAULT='/home/alexmv2025/lsx_store/models/FermionResearch/Neutrino-2'
OUT=VAULT
MAC=os.path.join(VAULT,'neutrino-2-mac.weights')
SRV=os.path.join(VAULT,'neutrino-2-server.weights')
INK='/home/alexmv2025/lsx_store/models/thinkingmachines/Inkling-2-Mini'

print("loading CPU engine...", flush=True)
eng=backend.CpuNativeEngine(SRV, max_seq=128, quiet=True)
ctx=eng._ctx
def rd(a,n): return ctypes.string_at(a,n)
# lib base for internal embed row fn
ranges=[]
for l in open('/proc/self/maps'):
    if 'libfermion_n2_cpu.so' in l:
        a,b=[int(x,16) for x in l.split()[0].split('-')]; ranges.append((a,b,l.split()[2]))
base=min(a for a,b,off in ranges if off=='00000000')
emb_fn=ctypes.CFUNCTYPE(None, ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p)(base+0x12da0)

# mac header + entries
f=open(MAC,'rb')
d=f.read(16+200000); hlen=struct.unpack('<Q', d[8:16])[0]
J=json.loads(d[16:16+hlen])
E={e['name']:e for e in J['entries']}
def mac_arr(name):
    e=E[name]; f.seek(e['offset']); b=f.read(e['nbytes'])
    dt={'<f4':np.float32,'<f2':np.float16,'|u1':np.uint8,'<u4':np.uint32,'|i1':np.int8,'<i4':np.int32}[e['dtype']]
    return np.frombuffer(b,dtype=dt).reshape(e['shape']).copy()

def to_bf16_u16(a):
    a=np.asarray(a,dtype=np.float32)
    return (a.view(np.uint32) >> 16).astype(np.uint16)
def bf16_bytes(a):
    return to_bf16_u16(a).tobytes()

def write_safetensors(path, tensors):
    # tensors: list of (name, dtype, shape, bytes)
    hdr={}
    off=0
    import json as _json
    for name,dtype,shape,data in tensors:
        hdr[name]={"dtype":dtype,"shape":list(shape),"data_offsets":[off,off+len(data)]}
        off+=len(data)
    hb=_json.dumps(hdr,separators=(',',':')).encode()
    with open(path,'wb') as o:
        o.write(struct.pack('<Q',len(hb))); o.write(hb)
        for name,dtype,shape,data in tensors: o.write(data)

# ---------- fwht / transform ----------
def fwht(x):
    x=x.copy(); n=x.shape[-1]; h=1
    while h<n:
        x=x.reshape(*x.shape[:-1], n//(2*h), 2*h)
        a=x[...,:h].copy(); b=x[...,h:].copy()
        x[...,:h]=a+b; x[...,h:]=a-b
        x=x.reshape(*x.shape[:-2], n); h*=2
    return x
def transform_rows(W, signs, mat, cols):
    rows=W.shape[0]; b=cols//9; k=9
    Z=np.einsum('po,rpt->rot',mat.reshape(k,k),W.reshape(rows,k,b)).reshape(rows,cols)
    Z=fwht(Z.reshape(rows,k,b)).reshape(rows,cols)/np.float32(np.sqrt(b))
    return (Z*signs).astype(np.float32)

# extended LUTs
p,sz=struct.unpack('<QQ',rd(ctx+0x200,16))
exp_lut=np.frombuffer(rd(p,sz*4),dtype=np.int8).reshape(65536,4).copy()
del p,sz

# helper: ctx record q8 decode (attention / head)
def read_q8_record(off):
    raw=rd(ctx+off,0x30)
    rows,cols,ng=struct.unpack('<III',raw[:12])
    p1,c1,p2,c2=struct.unpack('<QQQQ',raw[0x10:0x30])
    codes=np.frombuffer(rd(p1,rows*cols),dtype=np.uint8).reshape(rows,cols)
    sc=np.frombuffer(rd(p2,rows*ng*4),dtype=np.float32).reshape(rows,ng)
    return rows,cols,ng,codes,sc
def deq_q8_chunk(codes, sc):
    q=(codes.astype(np.float32)-128.0)*np.repeat(sc,128,axis=1)
    return q

# ---------- global: config, tokenizer ----------
print("write config/tokenizer...", flush=True)
cfg=J['config']
# persist original minimal config
if os.path.exists(os.path.join(OUT,'config.json')) and not os.path.exists(os.path.join(OUT,'config.original.json')):
    shutil.copyfile(os.path.join(OUT,'config.json'), os.path.join(OUT,'config.original.json'))
with open(os.path.join(OUT,'config.json'),'w') as o: json.dump(cfg,o,indent=1)
os.makedirs(os.path.join(OUT,'tiktoken'), exist_ok=True)
shutil.copyfile(os.path.join(INK,'tiktoken','tokenizer.model'), os.path.join(OUT,'tiktoken','tokenizer.model'))
shutil.copyfile(os.path.join(INK,'tokenizer_config.json'), os.path.join(OUT,'tokenizer_config.json'))
try:
    shutil.copyfile(os.path.join(INK,'special_tokens_map.json'), os.path.join(OUT,'special_tokens_map.json'))
    shutil.copyfile(os.path.join(INK,'generation_config.json'), os.path.join(OUT,'generation_config.json'))
except Exception as e: print("copy note", e)

# ---------- global tensors: embed/head/side ----------
def bf16_t(name, arr, shape=None):
    a=np.asarray(arr,dtype=np.float32)
    sh=shape if shape is not None else list(a.shape)
    return (name,"BF16",sh,bf16_bytes(a))
def f32_t(name, arr):
    a=np.ascontiguousarray(np.asarray(arr,dtype=np.float32))
    return (name,"F32",list(a.shape),a.tobytes())


if not (os.environ.get('SKIP_GLOBAL')=='1' and os.path.exists(os.path.join(OUT,'neutrino-global.safetensors'))):
    print("embed...", flush=True)
    t0=time.time()
    VOCAB=200058; PADVOCAB=201024; H=2304
    embed=np.zeros((PADVOCAB,H),dtype=np.uint16)
    row=np.zeros(H,dtype=np.float32)
    for tok in range(VOCAB):
        emb_fn(ctx, tok, row.ctypes.data_as(ctypes.c_void_p))
        embed[tok]=(row.view(np.uint32)>>16).astype(np.uint16)
    print("embed rows done", time.time()-t0, flush=True)
    
    print("head q8...", flush=True)
    rows,cols,ng,codes,sc=read_q8_record(0x2f0)
    assert rows==VOCAB and cols==H, (rows,cols)
    head=np.zeros((PADVOCAB,H),dtype=np.uint16)
    CH=4096
    for r0 in range(0,rows,CH):
        r1=min(rows,r0+CH)
        q=(codes[r0:r1].astype(np.float32)-128.0)*np.repeat(sc[r0:r1],128,axis=1)
        head[r0:r1]=(q.view(np.uint32)>>16).astype(np.uint16)
    del codes, sc
    
    glob=[]
    glob.append(("model.llm.embed.weight","BF16",[PADVOCAB,H],embed.tobytes()))
    glob.append(("model.llm.unembed.weight","BF16",[PADVOCAB,H],head.tobytes()))
    del embed, head
    # global side
    glob.append(bf16_t("model.llm.embed_norm.weight", mac_arr('side.embed_tokens.embed_norm.weight')))
    glob.append(bf16_t("model.llm.norm.weight", mac_arr('side.norm.weight')))
    glob.append(f32_t("model.llm.attn_res.output_query", mac_arr('side.final_input.query')))
    # merged cross-pass queries from side.message_input.query [12,4,H]
    msg=mac_arr('side.message_input.query')
    qarr=np.zeros((24,H),dtype=np.float32); kvarr=np.zeros((24,H),dtype=np.float32)
    for i in range(12):
        qarr[2*i]=msg[i,0]; qarr[2*i+1]=msg[i,3]
        kvarr[2*i]=msg[i,1]; kvarr[2*i+1]=msg[i,2]
    glob.append(f32_t("model.llm.middle_cycle_cross_pass_queries", qarr))
    glob.append(f32_t("model.llm.middle_cycle_cross_pass_kv_queries", kvarr))
    # attn_res queries per layer
    for L in range(1,24):
        glob.append(f32_t(f"model.llm.attn_res.attn_queries.{L-1}", mac_arr(f'side.layers.{L}.attention_input.query')))
    for L in range(24):
        glob.append(f32_t(f"model.llm.attn_res.mlp_queries.{L}", mac_arr(f'side.layers.{L}.mlp_input.query')))
    # router bias split
    rb=mac_arr('router_bias')  # [24,128]
    for L in range(24):
        glob.append(f32_t(f"model.llm.layers.{L}.mlp.gate.bias", rb[L]))
    print("write global shard...", flush=True)
    write_safetensors(os.path.join(OUT,'neutrino-global.safetensors'), glob)
    del glob, rb, qarr, kvarr, msg
    print("global written", flush=True)
    
# ---------- per-layer ----------
FULL={5,11,17,23}
def read_moe_record(off):
    raw=rd(ctx+off,0x70)
    ints=struct.unpack('<4I',raw[:16])
    fl=struct.unpack('<'+'Q'*12,raw[0x10:0x70])
    nexp,rows,cols=ints[0],ints[1],ints[2]
    pay=np.frombuffer(rd(fl[0],fl[1]),dtype=np.uint8).copy()
    offs=np.frombuffer(rd(fl[2],nexp*8),dtype=np.uint64).copy()
    bits=np.frombuffer(rd(fl[4],nexp),dtype=np.uint8).copy()
    al_u16=np.frombuffer(rd(fl[6],nexp*rows*2),dtype=np.uint16).reshape(nexp,rows).copy()
    al=al_u16.view(np.float16).astype(np.float32)
    signs=np.frombuffer(rd(fl[8],cols*4),dtype=np.float32).copy()
    mat=np.frombuffer(rd(fl[10],81*4),dtype=np.float32).copy()
    return nexp,rows,cols,pay,offs,bits,al,signs,mat
def decode_expert(rec,e,lut):
    nexp,rows,cols,pay,offs,bits,al,signs,mat=rec
    w=int(bits[e]); blocks=cols//576
    # last expert bound: allow reading up to overread (pad with zeros? kernel overreads into next block/row within pay; pay slice for last expert may overread past end of array but not beyond pay total? last expert data ends at pay end; kernel overread up to 3 bytes beyond might read OOB in original engine buffer too; clamp)
    base=int(offs[e]); rowbytes=18*w*blocks
    need=rows*rowbytes
    raw=pay[base:base+need]
    if len(raw)<need: raw=np.concatenate([raw, np.zeros(need-len(raw),dtype=np.uint8)])
    blk=np.frombuffer(raw,dtype=np.uint8).reshape(rows*blocks,18*w)
    bitarr=np.unpackbits(blk,axis=1).reshape(rows*blocks,144,w)
    weights=(1<<np.arange(w-1,-1,-1)).astype(np.int64)
    fields=(bitarr*weights).sum(axis=2)
    R9=(16+w-1)//w
    idx=np.zeros((rows*blocks,144),dtype=np.int64)
    for g in range(144):
        x=np.zeros(rows*blocks,dtype=np.int64)
        for j in range(R9): x=(x<<w)|fields[:,(g-R9+1+j)%144]
        idx[:,g]=x&0xFFFF
    vals=lut[idx].astype(np.float32)*(1.0/36.0)
    W=vals.reshape(rows,cols)*al[e][:,None]
    W=transform_rows(W, signs, mat, cols)
    return W

for L in range(24):
    t0=time.time()
    tens=[]
    # dense attention q8 records
    names=['attn.wq_du.weight','attn.wk_dv.weight','attn.wv_dv.weight','attn.wo_ud.weight','attn.gate_attn.weight','attn.wr_du.weight']
    for pidx,nm in enumerate(names):
        rows,cols,ng,codes,sc=read_q8_record((L+1)*0x498 + pidx*0x30)
        q=(codes.astype(np.float32)-128.0)*np.repeat(sc,128,axis=1)
        tens.append((f"model.llm.layers.{L}.{nm}","BF16",[rows,cols],(q.view(np.uint32)>>16).astype(np.uint16).tobytes()))
        del codes,sc,q
    # side tensors from mac
    def side(name): return mac_arr(name)
    if L in FULL:
        for role,src in [('q','q_input_layernorm.weight'),('k','k_input_layernorm.weight'),('v','v_input_layernorm.weight')]:
            tens.append(bf16_t(f"model.llm.layers.{L}.{role}_input_norm.weight", side(f'side.layers.{L}.{src}')))
        for pk in ['k','v']:
            tens.append(bf16_t(f"model.llm.layers.{L}.attn.{pk}_sconv.static_w", side(f'side.layers.{L}.self_attn.{pk}_proj.sconv.static_weight')))
            tens.append(bf16_t(f"model.llm.layers.{L}.attn.{pk}_sconv.weight_proj", side(f'side.layers.{L}.self_attn.{pk}_proj.sconv.weight_proj.weight')))
    else:
        tens.append(bf16_t(f"model.llm.layers.{L}.attn_norm.weight", side(f'side.layers.{L}.input_layernorm.weight')))
        for pk in ['k','v']:
            tens.append(bf16_t(f"model.llm.layers.{L}.attn.{pk}_sconv.weight", side(f'side.layers.{L}.self_attn.{pk}_proj.sconv.conv1d.weight')))
    tens.append(bf16_t(f"model.llm.layers.{L}.mlp_norm.weight", side(f'side.layers.{L}.post_attention_layernorm.weight')))
    tens.append(bf16_t(f"model.llm.layers.{L}.attn_sconv.weight", side(f'side.layers.{L}.post_attention_convolution.conv1d.weight')))
    tens.append(bf16_t(f"model.llm.layers.{L}.mlp_sconv.weight", side(f'side.layers.{L}.post_mlp_convolution.conv1d.weight')))
    tens.append(bf16_t(f"model.llm.layers.{L}.attn.attn_sink_proj.weight", side(f'side.layers.{L}.self_attn.sink_proj.weight')))
    tens.append(bf16_t(f"model.llm.layers.{L}.attn.rel_logits_proj.proj", side(f'side.layers.{L}.self_attn.relative_position_bias.proj')))
    tens.append(bf16_t(f"model.llm.layers.{L}.attn.q_l2_clip.scale", side(f'side.layers.{L}.self_attn.q_proj.norm.scale')))
    tens.append(bf16_t(f"model.llm.layers.{L}.attn.rel_l2_clip.scale", side(f'side.layers.{L}.self_attn.relative_position_bias.norm.scale')))
    tens.append(bf16_t(f"model.llm.layers.{L}.mlp.gate.weight", side(f'side.layers.{L}.mlp.gate.weight')))
    if 6 <= L < 18:
        for msg_name,src_name in [('attn','q'),('k','k'),('v','v'),('mlp','mlp')]:
            base_n=f'side.layers.{L}.{src_name}_message_gate.'
            tens.append(bf16_t(f"model.llm.layers.{L}.controllers.{msg_name}.down_weight", side(base_n+'down_proj.weight')))
            tens.append(bf16_t(f"model.llm.layers.{L}.controllers.{msg_name}.forget_weight", side(base_n+'forget_gate_proj.weight')))
            tens.append(bf16_t(f"model.llm.layers.{L}.controllers.{msg_name}.gain_weight", side(base_n+'message_gate_proj.weight')))
    # experts: gu at L*0x498+0x718, dn at +0x788
    gu=read_moe_record(L*0x498+0x718)
    dn=read_moe_record(L*0x498+0x788)
    E_N, gu_rows, gu_cols = gu[0],gu[1],gu[2]
    dn_rows, dn_cols = dn[1],dn[2]
    assert gu_rows==2304 and gu_cols==2304 and dn_rows==2304 and dn_cols==1152, (gu_rows,gu_cols,dn_rows,dn_cols)
    I=1152
    w13=np.empty((128,2304,2304),dtype=np.uint16)
    w2=np.empty((128,2304,1152),dtype=np.uint16)
    for e in range(128):
        Wg=decode_expert(gu,e,exp_lut)   # rows 0..1151 gate, 1152..2303 up
        W13=np.empty((2304,2304),dtype=np.float32)
        # interleave rows: even=gate, odd=up (source w13 slab)
        W13[0::2]=Wg[:1152]
        W13[1::2]=Wg[1152:]
        w13[e]=(W13.view(np.uint32)>>16).astype(np.uint16)
        Wd=np.asarray(decode_expert(dn,e,exp_lut),dtype=np.float32)
        w2[e]=(Wd.view(np.uint32)>>16).astype(np.uint16)
    tens.append((f"model.llm.layers.{L}.mlp.experts.w13_weight","BF16",[128,2304,2304],w13.tobytes()))
    tens.append((f"model.llm.layers.{L}.mlp.experts.w2_weight","BF16",[128,2304,1152],w2.tobytes()))
    del w13,w2,gu,dn
    path=os.path.join(OUT,f'neutrino-layer-{L:02d}.safetensors')
    write_safetensors(path, tens)
    print(f"layer {L} written ({time.time()-t0:.1f}s)", flush=True)
print("DONE", flush=True)
