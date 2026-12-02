"""Extract (global_ctb_index, range, value) at each CTB boundary from a trace.

Two input dialects are understood:

  ref  - libde265 ``-v -v -v`` CABAC log:
         ``----- decode CTB c;r (x;y) ...``  and  ``[ n] -> bit B  r:.. v:..``
  ours - oc-hevc ``OC_CABAC`` + ``OC_CTU`` + ``OC_PICMARK`` log:
         ``ctu A (x,y) bit ..``, ``[n] term r:.. v:.. bit=B -> r:.. v:..``
         and ``PICSTART ...`` to delimit pictures.
"""
import re
import sys

REF_CTB = re.compile(r"decode CTB \d+;\d+ \((\d+);(\d+)\)")
OUR_CTB = re.compile(r"^ctu (\d+) ")
# libde265 logs "-> bit B  r:.. v:.."; oc-hevc logs "... -> r:.. v:..".
STATE_REF = re.compile(r"r:([0-9a-fA-F]+) v:([0-9a-fA-F]+)")
STATE_OUR = re.compile(r"-> r:([0-9a-fA-F]+) v:([0-9a-fA-F]+)")
PICSTART = re.compile(r"^PICSTART ")

WIDTH_CTBS = 227
HEIGHT_CTBS = 114
PER_PIC = WIDTH_CTBS * HEIGHT_CTBS


def parse(path, dialect):
    """Yields (global_ctb, range, value) using the last bin logged per CTB."""
    pic = 0
    cur = None
    last = None
    out = []
    with open(path, "r", errors="replace") as f:
        for line in f:
            if dialect == "ref":
                m = REF_CTB.search(line)
                if m:
                    if cur is not None and last is not None:
                        out.append((cur, last[0], last[1]))
                    col, row = int(m.group(1)), int(m.group(2))
                    if col == 0 and row == 0:
                        pic += 1
                    cur = (pic - 1) * PER_PIC + row * WIDTH_CTBS + col
                    last = None
                    continue
            else:
                if PICSTART.match(line):
                    pic += 1
                    cur = None
                    last = None
                    continue
                m = OUR_CTB.match(line)
                if m:
                    if cur is not None and last is not None:
                        out.append((cur, last[0], last[1]))
                    cur = (pic - 1) * PER_PIC + int(m.group(1))
                    last = None
                    continue
            m = (STATE_REF if dialect == "ref" else STATE_OUR).search(line)
            if m:
                last = (int(m.group(1), 16), int(m.group(2), 16))
    if cur is not None and last is not None:
        out.append((cur, last[0], last[1]))
    return out


def main():
    dialect, path = sys.argv[1], sys.argv[2]
    rows = parse(path, dialect)
    for ctb, r, v in rows:
        print(ctb, r, v)


if __name__ == "__main__":
    main()
