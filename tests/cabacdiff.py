"""Compare the CABAC bin stream of oc-hevc against libde265, CTB by CTB.

Both decoders log every decoded bin, so the number of bins consumed by each
coding tree block is a precise fingerprint: the first CTB whose bin count
differs is the first CTB where the two parsers disagree.  Within that CTB the
bin values are compared to find the exact bin.

Usage:
    cabacdiff.py ref  <ref-trace>   -> prints per-CTB bin counts
    cabacdiff.py ours <our-trace>   -> prints per-CTB bin counts
    cabacdiff.py diff <ref> <ours>  -> first differing CTB and bin
"""
import re
import sys

WIDTH_CTBS = 227
PER_PIC = WIDTH_CTBS * 114

REF_CTB = re.compile(r"decode CTB \d+;\d+ \((\d+);(\d+)\)")
OUR_CTB = re.compile(r"^ctu (\d+) ")
REF_BIT = re.compile(r"-> bit (\d)")
REF_GROUP = re.compile(r"bypass group.*\(nBits=(\d+)\)")
REF_VALUE = re.compile(r"-> value (\d+)")
# libde265 does not log the end_of_slice_segment_flag terminate bin, so the
# "term" lines are excluded to keep the two streams aligned.
OUR_BIT = re.compile(r"\] (?:bin|byp) .*bit=(\d)")
PICSTART = re.compile(r"^PICSTART ")


def ref_stream(path):
    """Yields (global_ctb, bit) for libde265's trace."""
    pic = 0
    cur = None
    pending = 0
    with open(path, "r", errors="replace") as f:
        for line in f:
            m = REF_CTB.search(line)
            if m:
                col, row = int(m.group(1)), int(m.group(2))
                if col == 0 and row == 0:
                    pic += 1
                cur = (pic - 1) * PER_PIC + row * WIDTH_CTBS + col
                continue
            if cur is None:
                continue
            m = REF_GROUP.search(line)
            if m:
                pending = int(m.group(1))
                continue
            if pending:
                m = REF_VALUE.search(line)
                if m:
                    value = int(m.group(1))
                    for k in range(pending - 1, -1, -1):
                        yield cur, (value >> k) & 1
                    pending = 0
                continue
            m = REF_BIT.search(line)
            if m:
                yield cur, int(m.group(1))


def our_stream(path):
    """Yields (global_ctb, bit) for oc-hevc's trace."""
    pic = 0
    cur = None
    with open(path, "r", errors="replace") as f:
        for line in f:
            if PICSTART.match(line):
                pic += 1
                cur = None
                continue
            m = OUR_CTB.match(line)
            if m:
                cur = (pic - 1) * PER_PIC + int(m.group(1))
                continue
            if cur is None:
                continue
            m = OUR_BIT.search(line)
            if m:
                yield cur, int(m.group(1))


def counts(stream):
    out = []
    ctb = None
    n = 0
    for c, _bit in stream:
        if c != ctb:
            if ctb is not None:
                out.append((ctb, n))
            ctb, n = c, 0
        n += 1
    if ctb is not None:
        out.append((ctb, n))
    return out


def main():
    mode = sys.argv[1]
    if mode in ("ref", "ours"):
        stream = ref_stream(sys.argv[2]) if mode == "ref" else our_stream(sys.argv[2])
        for ctb, n in counts(stream):
            print(ctb, n)
        return

    ref_bits = list(ref_stream(sys.argv[2]))
    our_bits = list(our_stream(sys.argv[3]))
    print(f"ref bins {len(ref_bits)}  our bins {len(our_bits)}")
    n = min(len(ref_bits), len(our_bits))
    for i in range(n):
        if ref_bits[i][1] != our_bits[i][1]:
            ctb = ref_bits[i][0]
            print(
                f"first bin mismatch at index {i}: ctb {ctb} "
                f"(col {ctb % WIDTH_CTBS}, row {ctb // WIDTH_CTBS}) "
                f"ref={ref_bits[i][1]} ours={our_bits[i][1]}"
            )
            same = 0
            for k in range(i - 1, -1, -1):
                if ref_bits[k][0] == ctb:
                    same += 1
                else:
                    break
            print(f"bin {same} within that CTB")
            return
    print("no mismatch in the common prefix")


if __name__ == "__main__":
    main()
