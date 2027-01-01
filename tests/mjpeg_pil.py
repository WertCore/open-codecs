"""tests/mjpeg_pil.py - a second oracle and a second encoder for tests/mjpeg.ps1.

libjpeg-turbo, through Pillow, is the other independent JPEG
implementation within reach, and tests/mjpeg.ps1 uses it as a black box,
like FFmpeg (see "Hard rules" in docs/details.md: never a source to copy
from).  Two subcommands:

  decode <frame.jpg> <ours.yuv> <width> <height> <420|422|440|444|gray>
        Decodes the frame with libjpeg-turbo and compares it with the
        planar YUV ocmjpegdecode wrote.  libjpeg-turbo hands out the luma
        plane at its coded size, but chroma only once it has upsampled it
        to full resolution, so chroma is compared for 4:4:4 frames only,
        and a greyscale frame has no chroma.  Prints the counts; exits
        with 1 when a sample differs by more than one, or the sizes differ.

  encode <out.jpg> <width> <height> <420|422|444|gray> <seed> [--progressive]
        Writes one frame of a deterministic pattern, coded by libjpeg-turbo
        at the layout asked for.  libjpeg-turbo codes what FFmpeg's encoder
        cannot: odd sizes at 4:2:0, greyscale, progressive.

T.81 A.3.3 fixes the inverse DCT as a real-valued sum and no finite
realisation of it, so libjpeg-turbo's integer transform lands one off the
rounded sum on about one sample in a hundred, as FFmpeg's does on others.
The gate is "never more than one": a layout or entropy decoding error
would show up as a larger difference.
"""

import sys

from PIL import Image

SAMPLING = {"444": 0, "422": 1, "420": 2}


def sampling_factors(jpeg):
    """The (H, V) of every component, from the first frame header (T.81 B.2.2)."""
    data = open(jpeg, "rb").read()
    at = 0
    while True:
        at = data.find(b"\xff", at)
        if at < 0 or at + 3 > len(data):
            return None
        marker = data[at + 1]
        if marker == 0xFF:
            at += 1
            continue
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            at += 2
            continue
        length = int.from_bytes(data[at + 2:at + 4], "big")
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            components = data[at + 9]
            return [(data[at + 10 + 3 * n] >> 4, data[at + 10 + 3 * n] & 15) for n in range(components)]
        at += 2 + length


def decode(jpeg, ours_path, width, height, chroma):
    image = Image.open(jpeg)
    if image.size != (width, height):
        print(f"libjpeg-turbo: {jpeg} is {image.size[0]}x{image.size[1]}, not {width}x{height}")
        return 1
    factors = sampling_factors(jpeg)
    greyscale = image.mode == "L"
    if greyscale:
        planes = [("Y", image.tobytes())]
    else:
        # Ask the decoder for YCbCr instead of RGB: Pillow would otherwise
        # convert, and the round trip through RGB is not the decoder's output.
        # Chroma is the decoder's own only when it is coded at the luma's
        # resolution.
        full_chroma = all(factor == factors[0] for factor in factors[1:])
        image._mode = "YCbCr"
        image.tile = [("jpeg", (0, 0) + image.size, 0, ("YCbCr", ""))]
        image.load()
        raw = image.tobytes()
        planes = [("Y", raw[0::3])]
        if full_chroma:
            planes += [("Cb", raw[1::3]), ("Cr", raw[2::3])]
    (cw, ch) = {"420": ((width + 1) // 2, (height + 1) // 2), "422": ((width + 1) // 2, height),
                "440": (width, (height + 1) // 2), "444": (width, height), "gray": (0, 0)}[chroma]
    expected = width * height + 2 * cw * ch
    ours = open(ours_path, "rb").read()
    if len(ours) != expected:
        print(f"libjpeg-turbo: ours is {len(ours)} bytes, expected {expected} for {chroma} {width}x{height}")
        return 1
    failed = 0
    parts = []
    offset = 0
    for name, plane in planes:
        size = len(plane)
        differing = max_diff = 0
        for a, b in zip(ours[offset:offset + size], plane):
            d = a - b
            if d:
                differing += 1
                d = abs(d)
                if d > max_diff:
                    max_diff = d
        if max_diff > 1:
            failed = 1
        parts.append(f"{name} differing {differing} of {size}, max {max_diff}")
        offset += size
    print("libjpeg-turbo: " + "; ".join(parts))
    return failed


def encode(out, width, height, chroma, seed, progressive):
    # A smooth gradient with a fine pattern over it, so that most blocks
    # carry AC coefficients; the same seed always writes the same frame.
    x0, y0 = seed * 7 % 64, seed * 11 % 64
    rows = []
    for y in range(height):
        row = bytearray(width if chroma == "gray" else 3 * width)
        for x in range(width):
            row[0 if chroma == "gray" else 3 * x] = (x0 + x + 2 * y + ((x * y + seed) & 7)) & 0xFF
            if chroma != "gray":
                row[3 * x + 1] = (y0 + 3 * x + y) & 0xFF
                row[3 * x + 2] = (y0 + x + 3 * y) & 0xFF
        rows.append(bytes(row))
    image = Image.frombytes("L" if chroma == "gray" else "RGB", (width, height), b"".join(rows))
    options = {"quality": 90, "progressive": progressive}
    if chroma != "gray":
        options["subsampling"] = SAMPLING[chroma]
    image.save(out, "JPEG", **options)
    return 0


def main(argv):
    if len(argv) >= 7 and argv[1] == "decode":
        return decode(argv[2], argv[3], int(argv[4]), int(argv[5]), argv[6])
    if len(argv) >= 7 and argv[1] == "encode":
        return encode(argv[2], int(argv[3]), int(argv[4]), argv[5], int(argv[6]), "--progressive" in argv[7:])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
