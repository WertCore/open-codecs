"""Minimal HEVC CABAC encoder + PCM test stream builder (black-box test tool).

Writes a 64x64 4:2:0 stream: VPS/SPS/PPS + one IDR slice whose single
64x64 intra CU is a PCM coding unit.  The arithmetic encoder mirrors the
spec interval process (tables copied from the decoder's spec tables in
crates/oc-hevc) so the stream can be checked against FFmpeg and our
decoder.  Flush/alignment convention at the PCM boundary is configurable
so the spec convention can be pinned empirically against FFmpeg.
"""
import struct, sys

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

# Context indices (mirror crates/oc-hevc/src/contexts.rs layout)
SAO_MERGE=0; SAO_TYPE=1; SPLIT_CU=2; CU_SKIP=5; PART_MODE=8; PREV_INTRA=12
INTRA_CHROMA_PRED=13; CBF_LUMA=14; CBF_CHROMA=16; SPLIT_TRANSFORM=20
CU_CHROMA_QP_FLAG=23; CU_CHROMA_QP_IDX=24; LAST_SIG_X=25; LAST_SIG_Y=43
CODED_SUB_BLOCK=61; SIG_COEFF=65; GT1=109; GT2=133; CU_QP_DELTA=139
TRANSFORM_SKIP=141; RDPCM=143; RDPCM_DIR=145; MERGE_FLAG=147; MERGE_IDX=148
PRED_MODE=149; ABS_MVD=150; MVP_LX=152; RQT_ROOT_CBF=153; REF_IDX=154
INTER_PRED=156; TRANSQUANT=161; NUM_CONTEXTS=162

SPLIT_CU_INIT=[[139,141,157],[107,139,126],[107,139,126]]
PART_MODE_INIT=[184,154,139,154,154,154,139,154,154]
PREV_INTRA_INIT=[184,154,183]

def make_models(qp):
    models=[Ctx(154, qp) for _ in range(NUM_CONTEXTS)]
    # split_cu: initType0 -> SPLIT_CU_INIT[0]
    for i in range(3): models[SPLIT_CU+i]=Ctx(SPLIT_CU_INIT[0][i], qp)
    for i in range(4): models[PART_MODE+i]=Ctx(PART_MODE_INIT[i], qp)
    models[PREV_INTRA]=Ctx(PREV_INTRA_INIT[0], qp)
    models[INTRA_CHROMA_PRED]=Ctx(63, qp)
    models[CBF_LUMA+0]=Ctx(111, qp)
    models[CBF_LUMA+1]=Ctx(141, qp)
    models[CBF_CHROMA+0]=Ctx(94, qp)
    return models

class CabacEnc:
    # Interval [low, low+width) with width scaled by 2^23 (the 9-bit range
    # register of the spec model).  Renormalisation emits the top bit of
    # the 32-bit low register; additions that overflow carry into the
    # already-emitted bits, exactly as a decoder shifting its offset
    # register would observe.
    def __init__(self, models):
        self.models=models
        self.width=510<<23
        self.low=0
        self.bits=[]
    def _put_bit(self, b):
        self.bits.append(b)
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
            top=(self.low>>31)&1
            self._put_bit(top)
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
            top=(self.low>>31)&1
            self._put_bit(top)
            self.low=((self.low<<1)&0xffffffff)
    def align_pad_ones(self):
        while len(self.bits)%8!=0:
            self.bits.append(1)
    def restart(self):
        self.width=510<<23
        self.low=0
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
        code = 2*abs(v) - (1 if v>0 else 0) if v!=0 else 0
        # spec mapping: codeNum = 2*|v| - signbit... use standard: k=0->0, 1->1,-1->2,2->3,-2->4
        if v==0: k=0
        elif v>0: k=2*v-1
        else: k=-2*v
        self.ue(k)
    def flag(self, b): self.bits.append(1 if b else 0)
    def trailing(self):
        self.bits.append(1)
        while len(self.bits)%8: self.bits.append(0)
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

def nal(nal_type, rbsp_payload_bits_writer):
    w=nal_type<<1
    hdr=bytes([(w>>8)&0xff if False else (nal_type<<1)&0x7e | 0x01, 0x01])
    # nal header: forbidden(1)=0, type(6), layer(6)=0, tid+1(3)=1 -> bytes: [type<<1, 0x01]
    hdr=bytes([((nal_type&0x3f)<<1), 0x01])
    rbsp=hdr+emulation_prevention(rbsp_payload_bits_writer.bytes())
    return b'\x00\x00\x00\x01'+rbsp

def ptl(w):
    w.u(0,2); w.flag(0); w.u(1,5); w.u(0x60000000,32)
    for _ in range(6): w.u(0,8)
    w.u(120,8)  # level 4.0

def build_stream(pcm_values, flush_bytes=2, pcm_loop_filter_disabled=0, deblock_disabled=1, width=64, bit_depth_minus8=0, pcm_bd_minus1=7, second_cu_intra=False):
    # --- VPS ---
    w=BitWriter()
    w.u(0,4); w.flag(1); w.flag(1); w.u(0,6); w.u(0,3); w.flag(1); w.u(0xffff,16)
    ptl(w)
    w.flag(0)
    w.ue(0); w.ue(0); w.ue(0)
    w.u(0,6); w.ue(0); w.flag(0); w.flag(0)
    rbsp_trailing(w)
    vps=nal(32,w)
    # --- SPS ---
    w=BitWriter()
    w.u(0,4)         # sps_video_parameter_set_id
    w.u(0,3)         # sps_max_sub_layers_minus1
    w.flag(1)        # sps_temporal_id_nesting_flag
    ptl(w)
    w.ue(0)          # sps_id
    w.ue(1)          # chroma_format_idc 420
    w.ue(width); w.ue(64)
    w.flag(0)        # conformance window
    w.ue(bit_depth_minus8); w.ue(bit_depth_minus8) # bit depths -8
    w.ue(0)          # log2_max_poc_lsb_minus4
    w.flag(0)        # sub_layer_ordering_present
    w.ue(0); w.ue(0); w.ue(0)
    w.ue(0)          # log2_min_cb_minus3 -> 3
    w.ue(3)          # diff -> log2_ctb 6
    w.ue(0)          # log2_min_tb_minus2 -> 2
    w.ue(3)          # diff -> max tb 5
    w.ue(0); w.ue(0) # max tu depth inter/intra
    w.flag(0)        # scaling list enabled
    w.flag(0)        # amp
    w.flag(0)        # sao enabled
    w.flag(1)        # pcm enabled
    w.u(pcm_bd_minus1,4); w.u(pcm_bd_minus1,4)   # pcm bit depths -1
    w.ue(2)          # log2_min_pcm_cb_minus3 -> 5 (32)
    w.ue(1)          # diff -> max 64
    w.flag(pcm_loop_filter_disabled)
    w.ue(0)          # num short term ref pic sets
    w.flag(0)        # long term present
    w.flag(0)        # sps_temporal_mvp_enabled
    w.flag(0)        # strong intra smoothing
    w.flag(0)        # vui present
    w.flag(0)        # sps extension present
    rbsp_trailing(w)
    sps=nal(33,w)
    # --- PPS ---
    w=BitWriter()
    w.ue(0); w.ue(0)
    w.flag(0); w.flag(0); w.u(0,3); w.flag(0); w.flag(0)
    w.ue(0); w.ue(0)
    w.se(0)          # init_qp_minus26 -> qp26
    w.flag(0); w.flag(0); w.flag(0)
    w.se(0); w.se(0)
    w.flag(0)        # slice chroma qp offsets present
    w.flag(0); w.flag(0)  # weighted pred/bipred
    w.flag(0)        # transquant bypass
    w.flag(0)        # tiles
    w.flag(0)        # entropy sync
    w.flag(0)        # loop filter across slices
    w.flag(1)        # deblocking control present
    w.flag(0)        # override
    w.flag(deblock_disabled)
    if not deblock_disabled:
        w.se(0); w.se(0)
    w.flag(0)        # scaling list present
    w.flag(0)        # lists modification
    w.ue(0)          # log2 parallel merge -2
    w.flag(0)        # slice segment header extension present
    w.flag(0)        # pps extension present
    rbsp_trailing(w)
    pps=nal(34,w)
    # --- slice header (RBSP bits before CABAC data) ---
    hw=BitWriter()
    hw.flag(1)   # first_slice_segment_in_pic_flag
    hw.flag(0)   # no_output_of_prior_pics_flag (IDR)
    hw.ue(0)     # slice_pic_parameter_set_id
    # dependent_slice_segment_flag / slice_segment_address absent (first slice)
    hw.ue(2)     # slice_type I = 2
    # pic_order_cnt_lsb: present if !first_slice... actually present when short term refs exist? log2_max_poc=4 bits if num_short_term_ref_pic_sets>0? syntax: if (num_short_term_ref_pic_sets != 0) slice_pic_order_cnt_lsb u(log2_max_poc_lsb)
    # num_short_term=0 -> absent
    # short_term_ref_pic_set_sps_flag absent (no sets)
    # if slice_type==B/P: ... (I: skip)
    # slice_qp_minus26 se if slice_type != I? For I, syntax: if (slice_type != I)?? Actually slice_qp_delta present iff slice_type==B||P? spec: if (slice_type != I) slice_qp_minus26. Wait our decoder: check!
    hw.se(0)     # slice_qp_minus26 (placeholder; decoder will confirm)
    # sao_luma/chroma flags absent when sps sao disabled
    # deblocking filter override: present if !deblocking_filter_disabled? PPS disabled=1 -> skip? syntax: if (!pps_deblocking_filter_disabled) slice_deblocking_filter_override_flag + beta/tc if override.
    # loop filter across slices already PPS 0 -> slice_loop_filter_across_slices_enabled_flag present? syntax: if (loop_filter_across_slices_enabled_flag && (sao... or deblocking not disabled)) -> absent here.
    # byte_alignment(): one alignment bit (1), then zero bits to a byte boundary
    hw.bits.append(1)
    while len(hw.bits)%8: hw.bits.append(0)
    header_bytes=hw.bytes()
    # --- CABAC data ---
    models=make_models(26)
    enc=CabacEnc(models)
    # coding_quadtree CTU64: split_cu_flag ctx SPLIT_CU+0 (depth0) = 0 (no split)
    enc.encode_bin(SPLIT_CU+0, 0)
    # coding_unit CU64 intra: part_mode is implicit 2Nx2N (log2_cb > min), no bin coded
    # pcm_flag terminate bin = 1
    enc.encode_terminate(1)
    # flush arithmetic + alignment ones to byte boundary
    enc.flush_bits(flush_bytes)
    enc.align_pad_ones()
    pcm_bits_start=len(enc.bits)
    # PCM samples raw (after alignment point in the bit list, samples are
    # appended as raw bits; byte packing aligns since pcm_bits_start%8==0)
    raw=[]
    for v in pcm_values:
        for k in range(7,-1,-1): raw.append((v>>k)&1)
    enc.bits.extend(raw)
    enc.restart()
    if second_cu_intra:
        # CTU at (64,0): split_cu_flag=0 (ctx SPLIT_CU+0, evolved model)
        enc.encode_bin(SPLIT_CU+0, 0)
        # coding_unit: pcm terminate bin = 0 (not PCM)
        enc.encode_terminate(0)
        # intra_prediction_unit: prev_intra_luma_pred_flag=1, mpm_idx=0 (truncated unary)
        enc.encode_bin(PREV_INTRA, 1)
        enc.encode_bypass(0)
        enc.encode_bin(INTRA_CHROMA_PRED, 0)
        # transform tree depth0 (log2=6): cbf_cb, cbf_cr (CBF_CHROMA+0) = 0,0
        enc.encode_bin(CBF_CHROMA+0, 0)
        enc.encode_bin(CBF_CHROMA+0, 0)
        # four TU32 depth1: cbf_luma (CBF_LUMA+0) = 0 each
        for _ in range(4):
            enc.encode_bin(CBF_LUMA+0, 0)
    # end_of_slice_segment_flag terminate = 1
    enc.encode_terminate(1)
    enc.flush_bits(flush_bytes)
    # rbsp trailing for slice segment: cabac_zero_bits + rbsp_trailing_bit
    while len(enc.bits)%8: enc.bits.append(0)
    enc.bits.append(1)
    # pad to byte with zeros (trailing bits already byte aligned above; ensure)
    while len(enc.bits)%8: enc.bits.append(0)
    cabac_bytes=enc.bytes_out()
    slice_hdr=bytes([((19&0x3f)<<1),0x01])+emulation_prevention(header_bytes+cabac_bytes)
    slice_nal=b'\x00\x00\x00\x01'+slice_hdr
    return vps+sps+pps+slice_nal

def build_separate_stream(deblock_disabled=1):
    # VPS (shared fields with build_stream)
    w=BitWriter()
    w.u(0,4); w.flag(1); w.flag(1); w.u(0,6); w.u(0,3); w.flag(1); w.u(0xffff,16)
    ptl(w)
    w.flag(0)
    w.ue(0); w.ue(0); w.ue(0)
    w.u(0,6); w.ue(0); w.flag(0); w.flag(0)
    rbsp_trailing(w)
    vps=nal(32,w)
    # SPS: 4:4:4 + separate colour planes, PCM off, SAO off
    w=BitWriter()
    w.u(0,4); w.u(0,3); w.flag(1)
    ptl(w)
    w.ue(0)          # sps_id
    w.ue(3)          # chroma_format_idc 444
    w.flag(1)        # separate_colour_plane_flag
    w.ue(64); w.ue(64)
    w.flag(0)
    w.ue(0); w.ue(0)
    w.ue(0)
    w.flag(0)
    w.ue(0); w.ue(0); w.ue(0)
    w.ue(0); w.ue(3); w.ue(0); w.ue(3)
    w.ue(0); w.ue(0)
    w.flag(0); w.flag(0); w.flag(0); w.flag(1)  # scaling, amp, sao, pcm enabled
    w.u(7,4); w.u(7,4); w.ue(2); w.ue(1); w.flag(0)  # pcm fields (bd8, mincb32, diff1, lf on)
    w.ue(0); w.flag(0); w.flag(0); w.flag(0); w.flag(0); w.flag(0)
    rbsp_trailing(w)
    sps=nal(33,w)
    # PPS (same shape as build_stream)
    w=BitWriter()
    w.ue(0); w.ue(0)
    w.flag(0); w.flag(0); w.u(0,3); w.flag(0); w.flag(0)
    w.ue(0); w.ue(0)
    w.se(0)
    w.flag(0); w.flag(0); w.flag(0)
    w.se(0); w.se(0)
    w.flag(0); w.flag(0); w.flag(0); w.flag(0); w.flag(0); w.flag(0)
    w.flag(0)        # loop filter across slices
    w.flag(1)
    w.flag(0); w.flag(deblock_disabled)
    if not deblock_disabled:
        w.se(0); w.se(0)
    w.flag(0); w.flag(0); w.ue(0); w.flag(0); w.flag(0)
    rbsp_trailing(w)
    pps=nal(34,w)
    out=vps+sps+pps
    for plane in range(3):
        hw=BitWriter()
        hw.flag(1 if plane==0 else 0)
        hw.flag(0)   # no_output_of_prior_pics (IRAP, every slice segment)
        hw.ue(0)     # pps id
        # segment_address: ceil_log2(1 CTB)=0 bits -> absent
        hw.ue(2)     # slice_type I
        hw.u(plane,2)  # colour_plane_id
        hw.se(0)     # slice_qp_delta
        hw.bits.append(1)
        while len(hw.bits)%8: hw.bits.append(0)
        header_bytes=hw.bytes()
        models=make_models(26)
        enc=CabacEnc(models)
        if plane==0:
            # PCM coding unit fills the plane with a known pattern, so the
            # expected samples do not depend on unavailable-reference fill.
            enc.encode_bin(SPLIT_CU+0, 0)
            enc.encode_terminate(1)
            enc.flush_bits(2)
            enc.align_pad_ones()
            for y in range(64):
                for x in range(64):
                    v=(x*4+y*2)&0xff
                    for k in range(7,-1,-1): enc.bits.append((v>>k)&1)
            enc.restart()
            enc.encode_terminate(1)
            enc.flush_bits(2)
            while len(enc.bits)%8: enc.bits.append(0)
            enc.bits.append(1)
            while len(enc.bits)%8: enc.bits.append(0)
            cabac_bytes=enc.bytes_out()
            slice_hdr=bytes([((19&0x3f)<<1),0x01])+emulation_prevention(header_bytes+cabac_bytes)
            out+=b'\x00\x00\x00\x01'+slice_hdr
            continue
        enc.encode_bin(SPLIT_CU+0, 0)          # split_cu_flag=0 -> CU64
        enc.encode_bin(PREV_INTRA, 1)          # prev_intra_luma_pred_flag
        enc.encode_bypass(0)                   # mpm_idx=0 (truncated unary)
        for _ in range(4):                      # four TU32: cbf_luma=0
            enc.encode_bin(CBF_LUMA+0, 0)
        enc.encode_terminate(1)
        enc.flush_bits(2)
        while len(enc.bits)%8: enc.bits.append(0)
        enc.bits.append(1)
        while len(enc.bits)%8: enc.bits.append(0)
        cabac_bytes=enc.bytes_out()
        slice_hdr=bytes([((19&0x3f)<<1),0x01])+emulation_prevention(header_bytes+cabac_bytes)
        out+=b'\x00\x00\x00\x01'+slice_hdr
    return out

if __name__=='__main__':
    import os
    outdir = sys.argv[1] if len(sys.argv)>1 else '.'
    os.makedirs(outdir, exist_ok=True)
    # sample pattern: luma gradient, Cb ramp, Cr ramp (64x64 luma, 32x32 chroma)
    vals=[]
    for y in range(64):
        for x in range(64): vals.append((x*4+y*2)&0xff)
    for y in range(32):
        for x in range(32): vals.append((100+x)&0xff)
    for y in range(32):
        for x in range(32): vals.append((200-y)&0xff)
    variants = {
        'base': dict(),
        'lf1': dict(width=128, deblock_disabled=0, pcm_loop_filter_disabled=1, second_cu_intra=True),
        'lf0': dict(width=128, deblock_disabled=0, pcm_loop_filter_disabled=0, second_cu_intra=True),
        'pcm10': dict(bit_depth_minus8=2, pcm_bd_minus1=7),
    }
    for name, kw in variants.items():
        path = os.path.join(outdir, f'pcm_{name}.265')
        open(path,'wb').write(build_stream(vals, **kw))
        print('wrote', path)
    open(os.path.join(outdir,'pcm_base.expected.yuv'),'wb').write(bytes(vals))
    # Separate colour plane streams: plane 0 is a PCM slice with the
    # gradient pattern, planes 1/2 are intra-skip slices whose planar
    # prediction over unavailable references is the DC fill (128).
    for name, kw in [('sep', {}), ('sep_db', {'deblock_disabled':0})]:
        path = os.path.join(outdir, f'{name}.265')
        open(path,'wb').write(build_separate_stream(**kw))
        print('wrote', path)
    exp = bytearray()
    for y in range(64):
        for x in range(64): exp.append((x*4+y*2)&0xff)
    exp += bytes([128])*(2*4096)
    open(os.path.join(outdir,'sep.expected.yuv'),'wb').write(bytes(exp))
