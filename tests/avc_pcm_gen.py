# Usage: python tests/avc_pcm_gen.py [SliceQPY [chroma_qp_index_offset]] > out.264
# Hand-built CAVLC IDR picture, 48x32 (3x2 MBs): I_PCM macroblocks mixed
# with prediction-only Intra_16x16 macroblocks that predict from them.
import random, sys
random.seed(5)
class W:
    def __init__(s): s.b=[]
    def u(s,v,n): s.b += [(v>>(n-1-i))&1 for i in range(n)]
    def ue(s,v):
        c=v+1; n=c.bit_length(); s.u(0,n-1); s.u(c,n)
    def se(s,v): s.ue(2*v-1 if v>0 else -2*v)
    def align0(s):
        while len(s.b)%8: s.b.append(0)
    def rbsp(s):
        s.b.append(1); s.align0()
        out=bytearray()
        for i in range(0,len(s.b),8): out.append(int(''.join(map(str,s.b[i:i+8])),2))
        ebsp=bytearray(); z=0
        for x in out:
            if z>=2 and x<=3: ebsp.append(3); z=0
            ebsp.append(x); z = z+1 if x==0 else 0
        return bytes(ebsp)
nal=lambda h,p: b'\x00\x00\x00\x01'+bytes([h])+p
sps=W(); sps.u(66,8); sps.u(0xc0,8); sps.u(30,8); sps.ue(0)
sps.ue(0); sps.ue(2); sps.ue(1); sps.u(0,1); sps.ue(2); sps.ue(1)  # log2fn-4=0, poc type 2, 1 ref, 3x2 MBs
sps.u(1,1); sps.u(1,1); sps.u(0,1); sps.u(0,1)  # frame_mbs_only, direct8x8, no crop, no vui
pps=W(); pps.ue(0); pps.ue(0); pps.u(0,1); pps.u(0,1); pps.ue(0); pps.ue(0); pps.ue(0)
pps.u(0,1); pps.u(0,2); pps.se(0); pps.se(0); pps.se(int(sys.argv[2]) if len(sys.argv)>2 else 0)
pps.u(1,1); pps.u(0,1); pps.u(0,1)  # deblocking_filter_control_present, no CIP, no redundant
sl=W(); sl.ue(0); sl.ue(7); sl.ue(0); sl.u(0,4); sl.ue(0)  # first_mb, I, pps, frame_num, idr_pic_id
sl.u(0,1); sl.u(0,1)  # no_output_of_prior_pics, long_term_reference
sl.se(int(sys.argv[1]) - 26 if len(sys.argv)>1 else 4)  # slice_qp_delta
sl.ue(0); sl.se(0); sl.se(0)  # deblocking enabled, offsets 0
def pcm():
    sl.ue(25); sl.align0()
    base=random.randrange(40,200)
    for i in range(256): sl.u(max(0,min(255,base+random.randrange(-30,30)+(i%16)*3)),8)
    for i in range(128): sl.u(random.randrange(60,190),8)
def i16(mode, chroma_mode, nc_ge8):
    sl.ue(1+mode); sl.ue(chroma_mode); sl.se(0)
    if nc_ge8: sl.u(0b000011,6)   # coeff_token TotalCoeff 0, nC >= 8
    else: sl.u(1,1)               # coeff_token TotalCoeff 0, 0 <= nC < 2
pcm(); i16(1,1,True); pcm()          # row 0: PCM, Horizontal from PCM, PCM
i16(0,2,True); i16(2,0,False); pcm() # row 1: Vertical from PCM, DC, PCM
sys.stdout.buffer.write(nal(0x67,sps.rbsp())+nal(0x68,pps.rbsp())+nal(0x65,sl.rbsp()))
