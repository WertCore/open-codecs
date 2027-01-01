# How predictable is each channel of a WAVE file? A test of lossless decoding
# that needs no other decoder.
#
#   python tests/dts_smooth.py a.wav [b.wav ...]
#
# The public DTS-HD test streams hold clean sweeps. Each sample of a sweep
# follows from its neighbours up to the rounding of the source, so an error in
# the decoded core stays visible as noise after the residual is added: right
# output leaves a median of about a quarter of a step, the printed LFE filter
# leaves 27. Needs numpy.
import struct
import sys

import numpy as np

WINDOW, SIDE = 160, 6


def read_wave(path):
    data = open(path, "rb").read()
    at, fmt = 12, None
    while at + 8 <= len(data):
        name, size = data[at : at + 4], struct.unpack("<I", data[at + 4 : at + 8])[0]
        body = data[at + 8 : at + 8 + size]
        if name == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif name == b"data":
            break
        at += 8 + size + size % 2
    channels, width = fmt[1], fmt[5] // 8
    body = body[: len(body) // (channels * width) * channels * width]
    raw = np.frombuffer(body, np.uint8).reshape(-1, width)
    full = np.zeros((len(raw), 4), np.uint8)
    full[:, 4 - width :] = raw
    return (full.view("<i4") >> (32 - 8 * width)).reshape(-1, channels).astype(float)


def errors(x):
    """What is left of each sample after a linear fit on its neighbours."""
    out = np.full(len(x), np.nan)
    offsets = [i for i in range(-SIDE, SIDE + 1) if i]
    for start in range(SIDE, len(x) - WINDOW - SIDE, WINDOW // 2):
        index = np.arange(start, start + WINDOW)
        y = x[index]
        scale = abs(y).max()
        if scale < 1000:
            continue
        a = np.stack([x[index + i] for i in offsets], 1) / scale
        fit = np.linalg.lstsq(a, y / scale, rcond=1e-12)[0]
        out[index] = abs(y / scale - a @ fit) * scale
    return out[~np.isnan(out)]


for path in sys.argv[1:]:
    for channel, x in enumerate(read_wave(path).T):
        e = errors(x)
        if len(e):
            print(f"{path} channel {channel}: median {np.median(e):.2f}, "
                  f"99 % {np.percentile(e, 99):.1f}, largest {e.max():.0f}")
        else:
            print(f"{path} channel {channel}: too quiet to tell")
