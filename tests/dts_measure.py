# Measures the constants that TS 102 114 requires but does not print, from the
# output of other DTS decoders, and compares them with
# crates/oc-dts/src/measured.bin. docs/dts.md describes the method.
#
#   python tests/dts_measure.py books [--decoder PROGRAM]
#   python tests/dts_measure.py lfe
#
# The streams are written here, from clause 5 of the standard. FFmpeg decodes
# them; PROGRAM is a second decoder that reads a DTS stream from its input and
# writes 32-bit floats. Needs numpy. Skips when ffmpeg is not there.
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parent.parent / "crates/oc-dts/src"


def table(name):
    """A printed table, from the source of the decoder."""
    text = (SOURCE / "tables.rs").read_text()
    body = re.search(name + r": \[\w+; \d+\] = \[(.*?)\];", text, re.S).group(1)
    return np.array([float(v) for v in body.replace("\n", " ").split(",") if v.strip()])


SCALE = [int(v) for v in table("SCALE_7BIT")]  # D.1.2
WINDOW = table("FIR32_NON_PERFECT")  # D.8


class Bits:
    def __init__(self):
        self.bits = []

    def put(self, value, count):
        self.bits += [int(value) >> i & 1 for i in range(count - 1, -1, -1)]

    def bytes(self):
        return np.packbits(np.array(self.bits, dtype=np.uint8)).tobytes()


def silent(parts):
    """A subframe of one channel: allocation, scale factors and codes by band."""
    return {
        "bits": np.zeros(32, int),
        "scale": np.zeros(32, int),
        "codes": np.zeros((32, 8 * parts), int),
        "predict": {},
        "vectors": {},
    }


def core_frame(subframes, parts, vq_start=32, lfe=None):
    """A mono core frame at 48 kHz (5.3 to 5.5) with the non-perfect filters.
    `parts` is the number of subsubframes, `lfe` its samples and scale."""

    def write(size):
        w = Bits()
        for value, count in [
            (0x7FFE8001, 32), (1, 1), (31, 5), (0, 1),
            (len(subframes) * parts * 8 - 1, 7), (size - 1, 14),
            (0, 6), (13, 4), (0x1F if lfe else 24, 5), (0, 10),
            (2 if lfe else 0, 2), (1, 1), (0, 1), (7, 4), (0, 2), (6, 3), (0, 6),
            (len(subframes) - 1, 4), (0, 3),
            (30, 5), (vq_start - 1, 5), (0, 3), (0, 2), (6, 3), (6, 3),
            # Codes of fixed length throughout.
            (1, 1), (3, 2), (3, 2), (3, 2), (3, 2),
            (7, 3), (7, 3), (7, 3), (7, 3), (7, 3),
        ]:  # fmt: skip
            w.put(value, count)
        for s in subframes:
            w.put(parts - 1, 2)
            w.put(0, 3)
            for band in range(32):
                w.put(band in s["predict"], 1)
            for band in range(32):
                if band in s["predict"]:
                    w.put(s["predict"][band], 12)
            for band in range(vq_start):
                w.put(s["bits"][band], 5)
            if parts > 1:
                w.put(0, int(np.count_nonzero(s["bits"][:vq_start])))
            for band in range(32):
                if band >= vq_start or s["bits"][band]:
                    w.put(s["scale"][band], 7)
            for band in range(vq_start, 32):
                w.put(s["vectors"][band], 10)
            if lfe:
                for v in lfe[0]:
                    w.put(v & 255, 8)
                w.put(lfe[1], 8)
            for part in range(parts):
                for band in range(vq_start):
                    codes = s["codes"][band][8 * part : 8 * part + 8]
                    if s["bits"][band] == 1:  # Three levels, four in a code.
                        for four in codes.reshape(2, 4):
                            w.put(sum((int(v) + 1) * 3**i for i, v in enumerate(four)), 7)
                    elif s["bits"][band] >= 8:
                        size = int(s["bits"][band]) - 3
                        for v in codes:
                            w.put(int(v) & (1 << size) - 1, size)
            w.put(0xFFFF, 16)
        return w

    size = max(96, -(-len(write(100).bits) // 32) * 4)
    data = write(size).bytes()
    return data + bytes(size - len(data))


def ffmpeg(data, *options, form="f32le"):
    command = ["ffmpeg", "-v", "error", *options, "-f", "dts", "-i", "-", "-f", form, "-"]
    out = subprocess.run(command, input=data, capture_output=True, check=True).stdout
    return np.frombuffer(out, "<f4" if form == "f32le" else "<i4").astype(float)


def filter_response():
    """Output for one unit sample in each band: C.3.6 in closed form."""
    pi, out = np.pi, np.zeros((32, 512))
    for band in range(32):
        x = np.zeros(32)
        x[band] = 1
        i, k = np.arange(16), np.arange(16)[:, None]
        a = (np.cos((2 * i + 1) * (2 * k + 1) * pi / 64) * (x[0::2] + x[1::2])).sum(1)
        before = np.concatenate([[0], x[1:-1:2]])
        b = (np.cos(i * (2 * k + 1) * pi / 32) * (x[0::2] + before)).sum(1)
        k = k[:, 0]
        first = 0.25 / (2 * np.cos((2 * k + 1) * pi / 128)) * (a + b)
        last = -0.25 / (2 * np.sin((2 * k + 1) * pi / 128)) * (a - b)
        x = np.concatenate([first, last[::-1]])
        both = np.concatenate([x - x[::-1], -x - x[::-1]])
        out[band] = WINDOW * np.tile(both, 8) * 128 * 2**0.5
    return out


def equations(blocks):
    """Maps subband samples of `blocks` time slots to PCM, and its inverse."""
    response = filter_response()
    m = np.zeros((blocks * 32 + 512, 32 * blocks))
    for t in range(blocks):
        m[32 * t : 32 * t + 512, 32 * t : 32 * t + 32] = response.T
    return m.shape[0], np.linalg.pinv(m)


def measure_vectors(decode):
    """D.10.2: 31 vectors a frame at a large scale, then a silent frame."""
    length, inverse = equations(32)
    scale, frames, rows = 80, [], []
    indices = np.resize(np.arange(1024), 34 * 31)
    for row in indices.reshape(-1, 31):
        s = silent(4)
        s["scale"][:] = scale
        s["vectors"] = {band + 1: v for band, v in enumerate(row)}
        frames += [core_frame([s], 4, vq_start=1), core_frame([silent(4)], 4)]
        rows.append(row)
    pcm = decode(b"".join(frames)).reshape(len(rows), 2048)
    out = np.zeros((1024, 32))
    for row, pcm in zip(rows, pcm):
        samples = (inverse @ pcm[:length]).reshape(32, 32)
        out[row] = samples[:, 1:].T * 16 / SCALE[scale]
    return out


def measure_predictors(decode):
    """D.10.1: one loud sample at the end of a subframe, then a subframe of
    zeros with prediction. The first four predicted samples give the four
    coefficients; the other four have to follow from them."""
    length, inverse = equations(16)
    frames = []
    for first in range(0, 4096, 32):
        loud, predicted = silent(1), silent(1)
        loud["bits"][:], loud["scale"][:], loud["codes"][:, 7] = 8, 100, -16
        predicted["bits"][:] = 1
        predicted["predict"] = {band: first + band for band in range(32)}
        frames += [core_frame([loud, predicted], 1), core_frame([silent(1)] * 2, 1)]
    pcm = decode(b"".join(frames)).reshape(128, 1024)
    out, held_out = np.zeros((4096, 4)), 0
    for row, pcm in enumerate(pcm):
        samples = (inverse @ pcm[:length]).reshape(16, 32)
        for band in range(32):
            start, y = samples[7, band], samples[8:, band]
            c = np.zeros(4)
            for i in range(4):
                c[i] = (y[i] - sum(c[j] * y[i - 1 - j] for j in range(i))) / start
            past = [0, 0, 0, start]
            for _ in range(8):
                past.append(sum(c[j] * past[-1 - j] for j in range(4)))
            held_out = max(held_out, abs(np.array(past[8:]) - y[4:]).max())
            out[32 * row + band] = c * 8192
    print(f"  largest error of the samples held out: {held_out:.2g} of 2^23")
    return out


def rounded(name, values):
    whole = np.rint(values).astype(int)
    print(f"  {name}: farthest value from an integer {abs(values - whole).max():.2g}")
    return whole


def books(stored, second):
    decoders = {"ffmpeg": lambda data: ffmpeg(data) * 2**23}
    if second:
        run = lambda data: subprocess.run([second], input=data, capture_output=True).stdout
        decoders["second decoder"] = lambda d: np.frombuffer(run(d), "<f4").astype(float) * 2**23
    want = (
        np.frombuffer(stored[:32768], "<i2").reshape(4096, 4),
        np.frombuffer(stored[32768:65536], "i1").reshape(1024, 32),
    )
    good = True
    for name, decode in decoders.items():
        print(name)
        found = (
            rounded("D.10.1", measure_predictors(decode)),
            rounded("D.10.2", measure_vectors(decode)),
        )
        for title, a, b in zip(("D.10.1", "D.10.2"), found, want):
            print(f"  {title}: {(a != b).sum()} of {b.size} values differ from measured.bin")
            good &= (a == b).all()
    return good


def lfe_input(value, scale):
    """The decimated sample: 0.035 in Q27 times the scale factor, floored."""
    return (value * ((4697620 * SCALE[scale] + (1 << 22)) >> 23)) >> 4


def lfe_pcm(values, scales):
    """What FFmpeg's integer decoder makes of an LFE channel. Bit exact mode
    selects the arithmetic that lossless streams are built on."""
    frames = [core_frame([silent(2)], 2, lfe=v) for v in zip(values, scales)]
    pcm = ffmpeg(b"".join(frames), "-flags", "bitexact", form="s32le").reshape(-1, 2)
    return (pcm[:, 1] / 256).astype(np.int64)


def lfe(stored):
    half = np.frombuffer(stored[65536:], "<i4").astype(np.int64)
    want = np.concatenate([half, half[::-1]])
    rng = np.random.default_rng(5)
    values, scales = [], []
    while len(values) < 900:
        v = int(rng.integers(40, 128)) * (1 if len(values) % 2 else -1)
        s = int(rng.integers(100, 117))
        if abs(lfe_input(v, s)) < 2**23 - 1:
            values.append([v] + [0] * 7)
            scales.append(s)
    pcm = lfe_pcm(values, scales).reshape(-1, 512)
    # Every output puts its tap into an interval; all have to meet.
    low, high = np.full(512, -np.inf), np.full(512, np.inf)
    for v, s, row in zip(values, scales, pcm):
        x = lfe_input(v[0], s)
        ends = np.sort([(row - 0.5) / x, (row + 0.5) / x], axis=0)
        low, high = np.maximum(low, ends[0]), np.minimum(high, ends[1])
    low, high = low * 2**23, high * 2**23
    taps = np.ceil(low - 1e-6).astype(np.int64)
    single = (taps == np.floor(high + 1e-6)).all()
    print("taps with exactly one integer:", "all" if single else "not all")
    print(f"widest interval: {(high - low).max():.3f}")
    print(f"{(taps != want).sum()} of 512 taps differ from measured.bin")

    rng = np.random.default_rng(77)
    differing = total = 0
    for top in (90, 105, 112, 124):
        values = rng.integers(-128, 128, (400, 8)).tolist()
        scales = rng.integers(60, top + 1, 400).tolist()
        x = [lfe_input(v, s) for row, s in zip(values, scales) for v in row]
        x = np.concatenate([np.zeros(7), np.clip(x, -(2**23), 2**23 - 1)]).astype(np.int64)
        y = sum(x[7 - k : len(x) - k, None] * want[None, 64 * k : 64 * k + 64] for k in range(8))
        y = np.clip((y + (1 << 22)) >> 23, -(2**23), 2**23 - 1).ravel()
        pcm = lfe_pcm(values, scales)
        total += len(pcm)
        differing += (y[: len(pcm)] != pcm).sum()
    print(f"{differing} of {total} samples of random streams differ")
    return single and (taps == want).all() and differing == 0


def main():
    if not shutil.which("ffmpeg"):
        print("SKIP: ffmpeg not found")
        return 0
    stored = (SOURCE / "measured.bin").read_bytes()
    if sys.argv[1:2] == ["books"]:
        second = sys.argv[3] if sys.argv[2:3] == ["--decoder"] else None
        good = books(stored, second)
    elif sys.argv[1:] == ["lfe"]:
        good = lfe(stored)
    else:
        print("usage: dts_measure.py books [--decoder PROGRAM] | lfe")
        return 2
    print("PASS" if good else "FAIL")
    return 0 if good else 1


sys.exit(main())
