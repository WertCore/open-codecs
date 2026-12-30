# Usage: python tests/avc_pcm_cabac_gen.py [SliceQPY] > out.264
# Hand-built CABAC IDR picture, 48x16 (3 MBs): I_PCM, Intra_16x16 DC
# without residual, I_PCM. Uses a CABAC encoder written from 9.3.4.2 and
# the context tables of crates/oc-avc/src/spec_tables.rs.
import os, re, random, sys
random.seed(9)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'crates', 'oc-avc', 'src', 'spec_tables.rs')).read()
init = [tuple(map(int, re.findall(r'-?\d+', m)[:2])) for m in re.findall(r'\[\((-?\d+, -?\d+)\)', src)]
def arr(name): return list(map(int, re.search(name + r': \[u8; 64\] = \[([^\]]*)\]', src).group(1).split(',')))
lps_rows = re.search(r'RANGE_TAB_LPS: \[\[u8; 4\]; 64\] = \[(.*?)\];', src).group(1)
LPS = [list(map(int, r.split(','))) for r in re.findall(r'\[([^\[\]]*)\]', lps_rows)]
TL, TM = arr('TRANS_IDX_LPS'), arr('TRANS_IDX_MPS')
class Bits:
    def __init__(s): s.b = []
    def u(s, v, n): s.b += [(v >> (n-1-i)) & 1 for i in range(n)]
    def ue(s, v): c = v+1; n = c.bit_length(); s.u(0, n-1); s.u(c, n)
    def se(s, v): s.ue(2*v-1 if v > 0 else -2*v)
class Enc:
    def __init__(s, out, qp):
        s.o = out; s.ctx = []
        for (m, n) in init:
            pre = max(1, min(126, ((m * qp) >> 4) + n))
            s.ctx.append([63 - pre, 0] if pre <= 63 else [pre - 64, 1])
        s.start()
    def start(s): s.low, s.rng, s.first, s.outst = 0, 510, True, 0
    def put(s, b):
        if s.first: s.first = False
        else: s.o.b.append(b)
        while s.outst: s.o.b.append(1-b); s.outst -= 1
    def renorm(s):
        while s.rng < 256:
            if s.low < 256: s.put(0)
            elif s.low >= 512: s.low -= 512; s.put(1)
            else: s.low -= 256; s.outst += 1
            s.rng <<= 1; s.low <<= 1
    def dec(s, ci, b):
        st, mps = s.ctx[ci]; l = LPS[st][(s.rng >> 6) & 3]; s.rng -= l
        if b != mps:
            s.low += s.rng; s.rng = l
            if st == 0: s.ctx[ci][1] = 1 - mps
            s.ctx[ci][0] = TL[st]
        else: s.ctx[ci][0] = TM[st]
        s.renorm()
    def term(s, b):
        s.rng -= 2
        if b:
            s.low += s.rng; s.rng = 2; s.renorm(); s.put((s.low >> 9) & 1); s.o.u(((s.low >> 7) & 3) | 1, 2)
        else: s.renorm()
def rbsp(bits, stop=True):
    b = list(bits.b)
    if stop: b.append(1)
    while len(b) % 8: b.append(0)
    raw = bytes(int(''.join(map(str, b[i:i+8])), 2) for i in range(0, len(b), 8))
    out = bytearray(); z = 0
    for x in raw:
        if z >= 2 and x <= 3: out.append(3); z = 0
        out.append(x); z = z + 1 if x == 0 else 0
    return bytes(out)
nal = lambda h, p: b'\x00\x00\x00\x01' + bytes([h]) + p
qp = int(sys.argv[1]) if len(sys.argv) > 1 else 28
sps = Bits(); sps.u(77, 8); sps.u(0x40, 8); sps.u(30, 8); sps.ue(0)
sps.ue(0); sps.ue(2); sps.ue(1); sps.u(0, 1); sps.ue(2); sps.ue(0); sps.u(1, 1); sps.u(1, 1); sps.u(0, 1); sps.u(0, 1)
pps = Bits(); pps.ue(0); pps.ue(0); pps.u(1, 1); pps.u(0, 1); pps.ue(0); pps.ue(0); pps.ue(0); pps.u(0, 1); pps.u(0, 2)
pps.se(0); pps.se(0); pps.se(0); pps.u(1, 1); pps.u(0, 1); pps.u(0, 1)
sl = Bits(); sl.ue(0); sl.ue(7); sl.ue(0); sl.u(0, 4); sl.ue(0); sl.u(0, 1); sl.u(0, 1); sl.se(qp - 26); sl.ue(0); sl.se(0); sl.se(0)
while len(sl.b) % 8: sl.b.append(1)          # cabac_alignment_one_bit
e = Enc(sl, qp)
def pcm(inc):
    e.dec(3 + inc, 1); e.term(1)                # mb_type prefix 1, I_PCM terminate bin
    while len(sl.b) % 8: sl.b.append(0)         # pcm_alignment_zero_bit
    base = random.randrange(40, 200)
    for i in range(256): sl.u(max(0, min(255, base + random.randrange(-25, 25) + (i % 16) * 2)), 8)
    for i in range(128): sl.u(random.randrange(70, 180), 8)
    e.start()                                   # 9.3.1.2 after the samples
def i16_dc_left_pcm():
    # mb_type I_16x16_2_0_0 (DC, no coded luma/chroma): neighbour A is
    # I_PCM (not I_NxN) -> ctxIdxInc 1; bins 1 | term 0 | 0 | 0 | 1 0.
    e.dec(3 + 1, 1); e.term(0); e.dec(3 + 3, 0); e.dec(3 + 4, 0); e.dec(3 + 6, 1); e.dec(3 + 7, 0)
    e.dec(64 + 0, 0)                            # intra_chroma_pred_mode DC (I_PCM neighbour -> 0)
    e.dec(60 + 0, 0)                            # mb_qp_delta 0 (previous MB I_PCM -> ctxIdxInc 0)
    e.dec(85 + 0 + 1 + 0, 0)                    # luma DC coded_block_flag 0 (A I_PCM -> 1, B unavailable intra -> 1)
pcm(0); e.term(0)
i16_dc_left_pcm(); e.term(0)
pcm(1); e.term(1)
sys.stdout.buffer.write(nal(0x67, rbsp(sps)) + nal(0x68, rbsp(pps)) + nal(0x65, rbsp(sl, stop=False)))
