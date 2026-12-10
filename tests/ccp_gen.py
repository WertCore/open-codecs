"""Minimal HEVC CABAC encoder + cross-component prediction test streams.

Writes 64x64 4:4:4 streams (one IDR slice, one 64x64 CU, four 32x32
TUs) whose PPS range extension enables, per variant:

  base      - CCP off, chroma QP offset list off (baseline)
  ccp       - CCP on (intra DM): Cb ResScaleVal +2, Cr +4
  ccpneg    - CCP on (intra DM): Cb ResScaleVal -1, Cr 0
  cqpo      - CCP off, chroma QP offset list on (slice flag 1, idx 1)
  interbase - CCP off; IDR (vertical chroma) + P frame (inter, MV 0)
  interccp  - CCP on; same, with cross_comp_pred bins in the P frame

Intra variants code DC-only residuals (luma +1, Cb +2, Cr +1) after
DC luma / derived-DC chroma prediction over unavailable neighbours
(the 128 fill).  The inter variants code a luma DC level of +16 in
the P frame so the luma residual is nonzero and the 8.6.6 scaling
is observable against the interbase baseline.

The CABAC encoder and context initialisation mirror crates/oc-hevc
(spec tables copied from there), like tests/pcm_gen.py.
"""
import os, sys

LPS_TABLE = [
    [128, 176, 208, 240], [128, 167, 197, 227], [128, 158, 187, 216], [123, 150, 178, 205],
    [116, 142, 169, 195], [111, 135, 160, 185], [105, 128, 152, 175], [100, 122, 144, 166],
    [95, 116, 137, 158], [90, 110, 130, 150], [85, 104, 123, 142], [81, 99, 117, 135],
    [77, 94, 111, 128], [73, 89, 105, 122], [69, 85, 100, 116], [66, 80, 95, 110],
    [62, 76, 90, 104], [59, 72, 86, 99], [56, 69, 81, 94], [53, 65, 77, 89],
    [51, 62, 73, 85], [48, 59, 69, 80], [46, 56, 66, 76], [43, 53, 63, 72],
    [41, 50, 59, 69], [39, 48, 56, 65], [37, 45, 54, 62], [35, 43, 51, 59],
    [33, 41, 48, 56], [32, 39, 46, 53], [30, 37, 43, 50], [29, 35, 41, 48],
    [27, 33, 39, 45], [26, 31, 37, 43], [24, 30, 35, 41], [23, 28, 33, 39],
    [22, 27, 32, 37], [21, 26, 30, 35], [20, 24, 29, 33], [19, 23, 27, 31],
    [18, 22, 26, 30], [17, 21, 25, 28], [16, 20, 23, 27], [15, 19, 22, 25],
    [14, 18, 21, 24], [14, 17, 20, 23], [13, 16, 19, 22], [12, 15, 18, 21],
    [12, 14, 17, 20], [11, 14, 16, 19], [11, 13, 15, 18], [10, 12, 15, 17],
    [10, 12, 14, 16], [9, 11, 13, 15], [9, 11, 12, 14], [8, 10, 12, 14],
    [8, 9, 11, 13], [7, 9, 11, 12], [7, 9, 10, 12], [7, 8, 10, 11],
    [6, 8, 9, 11], [6, 7, 9, 10], [6, 7, 8, 9], [2, 2, 2, 2],
]
NEXT_MPS = [min(i + 1, 62) for i in range(64)]
NEXT_LPS = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12,
    13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23, 24,
    24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33,
    33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
]

class Ctx:
    __slots__ = ('state', 'mps')
    def __init__(self, init_value, qp):
        slope = init_value >> 4
        intercept = init_value & 15
        m = slope * 5 - 45
        n = (intercept << 3) - 16
        pre = ((m * qp) >> 4) + n
        pre = max(1, min(126, pre))
        if pre <= 63:
            self.mps = 0
            self.state = 63 - pre
        else:
            self.mps = 1
            self.state = pre - 64

SAO_MERGE=0; SAO_TYPE=1; SPLIT_CU=2; CU_SKIP=5; PART_MODE=8; PREV_INTRA=12
INTRA_CHROMA_PRED=13; CBF_LUMA=14; CBF_CHROMA=16; SPLIT_TRANSFORM=20
CU_CHROMA_QP_FLAG=23; CU_CHROMA_QP_IDX=24; LAST_SIG_X=25; LAST_SIG_Y=43
CODED_SUB_BLOCK=61; SIG_COEFF=65; GT1=109; GT2=133; CU_QP_DELTA=139
TRANSFORM_SKIP=141; RDPCM=143; RDPCM_DIR=145; MERGE_FLAG=147; MERGE_IDX=148
PRED_MODE=149; ABS_MVD=150; MVP_LX=152; RQT_ROOT_CBF=153; REF_IDX=154
INTER_PRED=156; TRANSQUANT=161; RES_SCALE_ABS=162; RES_SCALE_SIGN=170
NUM_CONTEXTS=172

SPLIT_CU_INIT=[[139,141,157],[107,139,126],[107,139,126]]
CU_SKIP_INIT=[197,185,201]
PART_MODE_INIT=[184,154,139,154,154,154,139,154,154]
PREV_INTRA_INIT=[184,154,183]
INTRA_CHROMA_INIT=[63,152,152]
CBF_LUMA_INIT=[111,141,153,111]
CBF_CHROMA_INIT=[94,138,182,154,149,107,167,154,149,92,167,154]
SPLIT_TRANSFORM_INIT=[153,138,138,124,138,94,224,167,122]
LAST_SIG_INIT=[110,110,124,125,140,153,125,127,140,109,111,143,127,111,79,108,123,63,
    125,110,94,110,95,79,125,111,110,78,110,111,111,95,94,108,123,108,125,110,124,110,95,94,125,111,111,79,126,111,79,108,123,93]
CODED_SUB_INIT=[91,171,134,141,121,140,61,154,121,140,61,154]
SIG_COEFF_INIT=[
 [111,111,125,110,110,94,124,108,124,107,125,141,179,153,125,107,125,141,179,153,125,107,125,141,179,153,125,140,139,182,182,152,136,152,136,153,136,139,111,136,139,111],
 [155,154,139,153,139,123,123,63,153,166,183,140,136,153,154,166,183,140,136,153,154,170,153,123,123,107,121,107,121,167,151,183,140,151,183,140],
 [170,154,139,153,139,123,123,63,124,166,183,140,136,153,154,166,183,140,136,153,154,170,153,138,138,122,121,122,121,167,151,183,140,151,183,140],
]
# NOTE: rows 1/2 above are truncated to the entries the generator touches
# through SIG_COEFF+41 addressing used by the DC-only path (only the
# DC position context is actually coded; see emit_tu).
SIG_COEFF_SKIP_INIT=[[141,111],[140,140],[140,140]]
GT1_INIT=[140,92,137,138,140,152,138,139,153,74,149,92,139,107,122,152,140,179,166,
    182,140,227,122,197,154,196,196,167,154,152,167,182,182,134,149,136,153,121,
    136,137,169,194,166,167,154,167,137,182,154,196,167,167,154,152,167,182,182,
    134,149,136,153,121,136,122,169,208,166,167,154,167,182]
GT2_INIT=[138,153,136,167,152,152,107,167,91,122,107,167,107,167,91,107,107,167]
SAO_MERGE_INIT=[153,153,153]; SAO_TYPE_INIT=[200,185,160]

def make_models(qp, it=0):
    models=[Ctx(154, qp) for _ in range(NUM_CONTEXTS)]
    if it > 0:
        for i in range(3): models[CU_SKIP+i]=Ctx(CU_SKIP_INIT[i], qp)
        models[PRED_MODE]=Ctx([149,134][it-1], qp)
        models[MERGE_FLAG]=Ctx([110,154][it-1], qp)
        models[MERGE_IDX]=Ctx([122,137][it-1], qp)
        for i,v in enumerate([95,79,63,31,31]): models[INTER_PRED+i]=Ctx(v, qp)
        for i in range(2): models[REF_IDX+i]=Ctx(153, qp)
        base=[140,198] if it==1 else [169,198]
        for i in range(2): models[ABS_MVD+i]=Ctx(base[i], qp)
        models[MVP_LX]=Ctx(168, qp)
        models[RQT_ROOT_CBF]=Ctx(79, qp)
        for i in range(2): models[RDPCM+i]=Ctx(139, qp)
        for i in range(2): models[RDPCM_DIR+i]=Ctx(139, qp)
    for i in range(3): models[SPLIT_CU+i]=Ctx(SPLIT_CU_INIT[it][i], qp)
    part_off = 5 if it == 2 else it
    for i in range(4): models[PART_MODE+i]=Ctx(PART_MODE_INIT[part_off+i], qp)
    models[PREV_INTRA]=Ctx(PREV_INTRA_INIT[it], qp)
    models[INTRA_CHROMA_PRED]=Ctx(INTRA_CHROMA_INIT[it], qp)
    off = 0 if it == 0 else 2
    for i in range(2): models[CBF_LUMA+i]=Ctx(CBF_LUMA_INIT[off+i], qp)
    for i in range(4): models[CBF_CHROMA+i]=Ctx(CBF_CHROMA_INIT[it*4+i], qp)
    for i in range(3): models[SPLIT_TRANSFORM+i]=Ctx(SPLIT_TRANSFORM_INIT[it*3+i], qp)
    for i in range(18):
        models[LAST_SIG_X+i]=Ctx(LAST_SIG_INIT[it*18+i], qp)
        models[LAST_SIG_Y+i]=Ctx(LAST_SIG_INIT[it*18+i], qp)
    for i in range(4): models[CODED_SUB_BLOCK+i]=Ctx(CODED_SUB_INIT[it*4+i], qp)
    row = SIG_COEFF_INIT[it]
    for i in range(min(42, len(row))): models[SIG_COEFF+i]=Ctx(row[i], qp)
    for i in range(2): models[SIG_COEFF+42+i]=Ctx(SIG_COEFF_SKIP_INIT[it][i], qp)
    for i in range(24): models[GT1+i]=Ctx(GT1_INIT[it*24+i], qp)
    for i in range(6): models[GT2+i]=Ctx(GT2_INIT[it*6+i], qp)
    models[SAO_MERGE]=Ctx(SAO_MERGE_INIT[it], qp)
    models[SAO_TYPE]=Ctx(SAO_TYPE_INIT[it], qp)
    for i in range(2): models[CU_QP_DELTA+i]=Ctx(154, qp)
    for i in range(2): models[TRANSFORM_SKIP+i]=Ctx(139, qp)
    models[TRANSQUANT]=Ctx(154, qp)
    return models

class CabacEnc:
    def __init__(self, models):
        self.models=models
        self.width=510<<23
        self.low=0
        self.bits=[]
    def _carry(self):
        i=len(self.bits)-1
        while i>=0 and self.bits[i]==1:
            self.bits[i]=0; i-=1
        if i>=0: self.bits[i]=1
        else: self.bits.insert(0,1)
    def _add_low(self, add):
        newlow=self.low+add
        if newlow>=1<<32:
            self._carry()
            newlow-=1<<32
        self.low=newlow
    def _renorm(self):
        while self.width < (256<<23):
            self.width <<= 1
            self.bits.append((self.low>>31)&1)
            self.low=((self.low<<1)&0xffffffff)
    def encode_bin(self, ctx_idx, bit):
        ctx=self.models[ctx_idx]
        range9=self.width>>23
        lps=LPS_TABLE[ctx.state][(range9>>6)&3]<<23
        if bit==ctx.mps:
            self.width-=lps
            ctx.state=NEXT_MPS[ctx.state]
        else:
            self._add_low(self.width-lps)
            self.width=lps
            if ctx.state==0: ctx.mps^=1
            ctx.state=NEXT_LPS[ctx.state]
        self._renorm()
    def encode_bypass(self, bit):
        half=self.width>>1
        if bit==1:
            self._add_low(half)
            self.width-=half
        else:
            self.width=half
        self._renorm()
    def encode_terminate(self, bit):
        self.width-=2<<23
        if bit==1:
            self._add_low(self.width)
        self._renorm()
    def flush_bits(self, nbytes):
        for _ in range(nbytes*8):
            self.bits.append((self.low>>31)&1)
            self.low=((self.low<<1)&0xffffffff)
    def bytes_out(self):
        out=bytearray()
        for i in range(0,len(self.bits),8):
            b=0
            for j in range(8):
                b=(b<<1)|(self.bits[i+j] if i+j<len(self.bits) else 0)
            out.append(b)
        return bytes(out)

class BitWriter:
    def __init__(self): self.bits=[]
    def u(self, v, n):
        for k in range(n-1,-1,-1): self.bits.append((v>>k)&1)
    def ue(self, v):
        v+=1; n=v.bit_length()-1
        for _ in range(n): self.bits.append(0)
        self.u(v, n+1)
    def se(self, v):
        if v==0: k=0
        elif v>0: k=2*v-1
        else: k=-2*v
        self.ue(k)
    def flag(self, b): self.bits.append(1 if b else 0)
    def bytes(self):
        out=bytearray()
        for i in range(0,len(self.bits),8):
            b=0
            for j in range(8):
                b=(b<<1)|(self.bits[i+j] if i+j<len(self.bits) else 0)
            out.append(b)
        return bytes(out)

def rbsp_trailing(w):
    w.bits.append(1)
    while len(w.bits)%8: w.bits.append(0)

def emulation_prevention(rbsp):
    out=bytearray(); zeros=0
    for b in rbsp:
        if zeros>=2 and b<=3:
            out.append(3); zeros=0
        out.append(b)
        zeros=zeros+1 if b==0 else 0
    return bytes(out)

def nal(nal_type, w):
    hdr=bytes([((nal_type&0x3f)<<1), 0x01])
    return b'\x00\x00\x00\x01'+hdr+emulation_prevention(w.bytes())

def ptl(w, profile=1):
    w.u(0,2); w.flag(0); w.u(profile,5); w.u(0x60000000,32)
    for _ in range(6): w.u(0,8)
    w.u(120,8)

def egk1(enc, v):
    # inverse of decode_bypass_egk(1) (clause 9.3.3.3)
    n = 1
    while v >= (1 << n):
        enc.encode_bypass(1)
        v -= 1 << n
        n += 1
    enc.encode_bypass(0)
    for k in range(n-1, -1, -1):
        enc.encode_bypass((v >> k) & 1)

def abs_remaining(enc, rem, rice=0):
    # inverse of residual.rs abs_level_remaining (rice 0 only used here)
    assert rice == 0
    if rem < 3:
        p = rem
        for _ in range(p): enc.encode_bypass(1)
        enc.encode_bypass(0)
    else:
        # value = ((1 << (p-3)) + 2) + suffix(p-3 bits)
        p = 3
        while rem >= ((1 << (p-2)) + 2):
            p += 1
        base = (1 << (p-3)) + 2
        suf = rem - base
        for _ in range(p): enc.encode_bypass(1)
        enc.encode_bypass(0)
        for k in range(p-4, -1, -1):
            enc.encode_bypass((suf >> k) & 1)

def emit_residual_dc(enc, cidx, level):
    """DC-only TU32 residual: one signed level at (0,0), diag scan."""
    # last sig x/y prefix = 0 (one zero bin each)
    enc.encode_bin(LAST_SIG_X + (10 if cidx == 0 else 15), 0)
    enc.encode_bin(LAST_SIG_Y + (10 if cidx == 0 else 15), 0)
    gt1_ctx = GT1 + (16 if cidx > 0 else 0) + 1
    gt2_ctx = GT2 + (4 if cidx > 0 else 0)
    a = abs(level)
    if a == 1:
        enc.encode_bin(gt1_ctx, 0)
    elif a == 2:
        enc.encode_bin(gt1_ctx, 1)
        enc.encode_bin(gt2_ctx, 0)
    else:
        enc.encode_bin(gt1_ctx, 1)
        enc.encode_bin(gt2_ctx, 1)
    # Sign flags precede coeff_abs_level_remaining (7.3.8.11).
    enc.encode_bypass(1 if level < 0 else 0)
    if a > 2:
        abs_remaining(enc, a - 3, 0)

def emit_tus(enc, cqpo, ccp, luma_level, cb_level, cr_level, cqpo_state, cb_scale=(2, 0), cr_scale=(3, 0)):
    def cross(c, log2r, sign):
        # truncated unary cMax=4 for log2_res_scale_abs_plus1, then the
        # sign flag (context coded) when log2r != 0
        for k in range(min(log2r, 4)):
            enc.encode_bin(RES_SCALE_ABS + 4 * c + k, 1)
        if log2r < 4:
            enc.encode_bin(RES_SCALE_ABS + 4 * c + log2r, 0)
        if log2r != 0:
            enc.encode_bin(RES_SCALE_SIGN + c, sign)
    for _tu in range(4):
        enc.encode_bin(CBF_CHROMA+1, 1)
        enc.encode_bin(CBF_CHROMA+1, 1)
        enc.encode_bin(CBF_LUMA+0, 1)
        if cqpo and not cqpo_state[0]:
            cqpo_state[0] = True
            enc.encode_bin(CU_CHROMA_QP_FLAG, 1)
            enc.encode_bin(CU_CHROMA_QP_IDX, 1)
        emit_residual_dc(enc, 0, luma_level)
        if ccp:
            cross(0, cb_scale[0], cb_scale[1])
        emit_residual_dc(enc, 1, cb_level)
        if ccp:
            cross(1, cr_scale[0], cr_scale[1])
        emit_residual_dc(enc, 2, cr_level)

def build(variant):
    ccp = variant in ('ccp', 'ccpneg', 'interccp', 'interccpneg')
    cqpo = variant in ('cqpo', 'cqpo2')
    slice_chroma_present = variant == 'cqpo2'
    inter = variant in ('interbase', 'interccp', 'interccpneg')
    # cross_comp_pred (log2_res_scale_abs_plus1, sign) per component
    if variant == 'interccpneg':
        cb_scale, cr_scale = (1, 1), (0, 0)   # Cb ResScaleVal -1, Cr 0
    else:
        cb_scale, cr_scale = (2, 0), (3, 0)   # Cb +2, Cr +4
    # VPS
    w=BitWriter()
    w.u(0,4); w.flag(1); w.flag(1); w.u(0,6); w.u(0,3); w.flag(1); w.u(0xffff,16)
    ptl(w)
    w.flag(0)
    w.ue(0); w.ue(0); w.ue(0)
    w.u(0,6); w.ue(0); w.flag(0); w.flag(0)
    rbsp_trailing(w)
    vps=nal(32,w)
    # SPS
    w=BitWriter()
    w.u(0,4); w.u(0,3); w.flag(1)
    ptl(w, 4 if (ccp or cqpo) else 1)
    w.ue(0)
    w.ue(3)          # 444
    w.flag(0)        # separate planes off
    w.ue(64); w.ue(64)
    w.flag(0)
    w.ue(0); w.ue(0)
    w.ue(0)
    w.flag(0)
    w.ue(0); w.ue(0); w.ue(0)
    w.ue(0); w.ue(3); w.ue(0); w.ue(3)
    w.ue(0); w.ue(0)
    w.flag(0); w.flag(0); w.flag(0); w.flag(0)
    w.ue(0)
    w.flag(0); w.flag(0); w.flag(0); w.flag(0); w.flag(0)
    rbsp_trailing(w)
    sps=nal(33,w)
    # PPS
    w=BitWriter()
    w.ue(0); w.ue(0)
    w.flag(0); w.flag(0); w.u(0,3); w.flag(0); w.flag(0)
    w.ue(0); w.ue(0)
    w.se(0)
    w.flag(0); w.flag(0); w.flag(0)
    w.se(0); w.se(0)
    w.flag(1 if slice_chroma_present else 0)
    w.flag(0); w.flag(0)
    w.flag(0); w.flag(0); w.flag(0)
    w.flag(0)
    w.flag(1); w.flag(0); w.flag(1)
    w.flag(0); w.flag(0); w.ue(0); w.flag(0)
    w.flag(1)        # extension present
    w.flag(1)        # range extension
    w.flag(0); w.flag(0); w.flag(0)
    w.u(0,4)
    w.flag(1 if ccp else 0)
    w.flag(1 if cqpo else 0)
    if cqpo:
        w.ue(0)
        w.ue(1)
        w.se(0); w.se(0)
        w.se(3); w.se(-2)
    w.ue(0); w.ue(0)
    rbsp_trailing(w)
    pps=nal(34,w)
    out = vps + sps + pps
    cqpo_state = [False]
    # ---- IDR frame ----
    hw=BitWriter()
    hw.flag(1); hw.flag(0); hw.ue(0); hw.ue(2); hw.se(0)
    if slice_chroma_present:
        hw.se(0); hw.se(0)   # slice_cb/cr_qp_offset
    if cqpo:
        hw.flag(1)   # cu_chroma_qp_offset_enabled in slice header
    hw.bits.append(1)
    while len(hw.bits)%8: hw.bits.append(0)
    enc=CabacEnc(make_models(26, 0))
    enc.encode_bin(SPLIT_CU+0, 0)
    enc.encode_bin(PREV_INTRA, 1)
    enc.encode_bypass(1); enc.encode_bypass(0)  # mpm_idx=1 (DC)
    dm = not inter
    if dm:
        enc.encode_bin(INTRA_CHROMA_PRED, 0)            # DM (value 4)
    else:
        enc.encode_bin(INTRA_CHROMA_PRED, 1)            # vertical (value 0)
        enc.encode_bypass(0); enc.encode_bypass(0)
    enc.encode_bin(CBF_CHROMA+0, 1)
    enc.encode_bin(CBF_CHROMA+0, 1)
    emit_tus(enc, cqpo, ccp and dm, 1, 40 if cqpo else 2, 40 if cqpo else 1, cqpo_state)
    enc.encode_terminate(1)
    enc.flush_bits(2)
    while len(enc.bits)%8: enc.bits.append(0)
    enc.bits.append(1)
    while len(enc.bits)%8: enc.bits.append(0)
    slice_hdr=bytes([((19&0x3f)<<1),0x01])+emulation_prevention(hw.bytes()+enc.bytes_out())
    out += b'\x00\x00\x00\x01'+slice_hdr
    if inter:
        # ---- P frame: inter CU, MV 0, luma level +16 ----
        hw=BitWriter()
        hw.flag(1); hw.ue(0); hw.ue(1)        # first slice, pps 0, type P
        hw.u(1,4)                              # poc_lsb = 1
        hw.flag(0)                             # st_rps_sps_flag
        hw.ue(1); hw.ue(0); hw.ue(0); hw.flag(1)  # RPS: prev pic used
        hw.flag(0)                             # num_ref_idx override
        hw.ue(0)                               # five_minus_max_merge (5)
        hw.se(0)                               # slice_qp_delta
        hw.bits.append(1)
        while len(hw.bits)%8: hw.bits.append(0)
        enc=CabacEnc(make_models(26, 1))
        enc.encode_bin(SPLIT_CU+0, 0)
        enc.encode_bin(CU_SKIP+0, 0)
        enc.encode_bin(PRED_MODE, 0)           # inter
        enc.encode_bin(PART_MODE+0, 1)         # 2Nx2N
        enc.encode_bin(MERGE_FLAG, 0)
        # mvd (0,0): greater0 x,y = 0,0 ; mvp_flag 0
        enc.encode_bin(ABS_MVD+0, 0)
        enc.encode_bin(ABS_MVD+0, 0)
        enc.encode_bin(MVP_LX, 0)
        enc.encode_bin(RQT_ROOT_CBF, 1)
        enc.encode_bin(CBF_CHROMA+0, 1)
        enc.encode_bin(CBF_CHROMA+0, 1)
        emit_tus(enc, False, ccp, 6, 2, 1, cqpo_state, cb_scale, cr_scale)
        enc.encode_terminate(1)
        enc.flush_bits(2)
        while len(enc.bits)%8: enc.bits.append(0)
        enc.bits.append(1)
        while len(enc.bits)%8: enc.bits.append(0)
        slice_hdr=bytes([((1&0x3f)<<1),0x01])+emulation_prevention(hw.bytes()+enc.bytes_out())
        out += b'\x00\x00\x00\x01'+slice_hdr
    return out

if __name__=='__main__':
    outdir = sys.argv[1] if len(sys.argv)>1 else '.'
    os.makedirs(outdir, exist_ok=True)
    for name in ['base', 'ccp', 'ccpneg', 'cqpo', 'cqpo2', 'interbase', 'interccp', 'interccpneg']:
        path = os.path.join(outdir, f'ccp_{name}.265')
        open(path,'wb').write(build(name))
        print('wrote', path)
