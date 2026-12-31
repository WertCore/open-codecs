"""Build a minimal single-track `vp08` MP4 from a VP8 IVF file.

Used by tests/vp8.ps1 to exercise the MP4 `vp08` path in ocvp8decode
without relying on an MP4 muxer that supports VP8 (FFmpeg's MP4 muxer
does not map the codec to the `vp08` tag).  The box layout mirrors
crates/oc-mp4/src/mux.rs: ftyp, one mdat holding every sample in one
chunk, then moov with mvhd/trak/mdia/minf/stbl.  Each IVF frame becomes
one MP4 sample (a whole VP8 packet, no length prefix); the `vp08` sample
entry carries the visual sample entry fields with no child boxes.

usage: vp8_mp4_gen.py <input.ivf> <output.mp4>
"""
import struct
import sys


def box(fourcc, payload):
    return struct.pack(">I", len(payload) + 8) + fourcc + payload


def read_ivf(path):
    data = open(path, "rb").read()
    if data[:4] != b"DKIF":
        raise SystemExit("not an IVF file: %s" % path)
    width, height = struct.unpack_from("<HH", data, 12)
    frames = []
    pos = 32
    while pos + 12 <= len(data):
        size = struct.unpack_from("<I", data, pos)[0]
        pos += 12
        if pos + size > len(data):
            raise SystemExit("truncated IVF frame")
        frames.append(data[pos:pos + size])
        pos += size
    if not frames:
        raise SystemExit("IVF file has no frames")
    return width, height, frames


def build_mp4(width, height, frames):
    timescale = 90000
    duration = 3000  # 30 fps in 90 kHz units
    total_duration = duration * len(frames)

    ftyp = box(
        b"ftyp",
        b"isom" + struct.pack(">I", 512) + b"isomiso2mp41",
    )

    mdat_payload = b"".join(frames)
    chunk_offset = len(ftyp) + 8

    mvhd = struct.pack(
        ">IIIIII",
        0,  # version + flags
        0,  # creation
        0,  # modification
        timescale,
        total_duration,
        0x00010000,  # rate 1.0
    )
    mvhd += struct.pack(">HH", 0x0100, 0)  # volume, reserved
    mvhd += b"\0" * 8
    mvhd += struct.pack(
        ">9I",
        0x00010000, 0, 0,
        0, 0x00010000, 0,
        0, 0, 0x40000000,
    )
    mvhd += b"\0" * 24  # pre_defined
    mvhd += struct.pack(">I", 2)  # next_track_id
    mvhd = box(b"mvhd", mvhd)

    tkhd = struct.pack(
        ">IIIII",
        0x00000007,  # version 0, flags enabled|in_movie|in_preview
        0,
        0,
        1,  # track id
        0,  # reserved
    )
    tkhd += struct.pack(">I", total_duration)
    tkhd += b"\0" * 8  # reserved
    tkhd += struct.pack(">HHHH", 0, 0, 0, 0)  # layer, alt group, volume, reserved
    tkhd += struct.pack(
        ">9I",
        0x00010000, 0, 0,
        0, 0x00010000, 0,
        0, 0, 0x40000000,
    )
    tkhd += struct.pack(">II", width << 16, height << 16)
    tkhd = box(b"tkhd", tkhd)

    mdhd = struct.pack(
        ">IIIIIHH",
        0,
        0,
        0,
        timescale,
        total_duration,
        0x55C4,  # language 'und'
        0,
    )
    mdhd = box(b"mdhd", mdhd)

    hdlr = struct.pack(">II", 0, 0) + b"vide" + b"\0" * 12 + b"VideoHandler\0"
    hdlr = box(b"hdlr", hdlr)

    vmhd = struct.pack(">IHHHH", 1, 0, 0, 0, 0)
    vmhd = box(b"vmhd", vmhd)

    url_box = box(b"url ", struct.pack(">I", 1))
    dref = box(b"dref", struct.pack(">II", 0, 1) + url_box)
    dinf = box(b"dinf", dref)

    entry = b"\0" * 6
    entry += struct.pack(">H", 1)  # data_reference_index
    entry += struct.pack(">HH", 0, 0)  # pre_defined, reserved
    entry += b"\0" * 12  # pre_defined[3]
    entry += struct.pack(">HH", width, height)
    entry += struct.pack(">II", 0x00480000, 0x00480000)  # 72 dpi
    entry += struct.pack(">I", 0)  # reserved
    entry += struct.pack(">H", 1)  # frame_count
    entry += b"\0" * 32  # compressorname
    entry += struct.pack(">HHh", 0x0018, 0, -1)  # depth, pre_defined
    stsd = box(b"stsd", struct.pack(">II", 0, 1) + box(b"vp08", entry))

    stts = box(b"stts", struct.pack(">III", 0, 1, len(frames)) + struct.pack(">II", len(frames), duration))
    stsc = box(b"stsc", struct.pack(">IIIII", 0, 1, 1, len(frames), 1))
    stsz = box(b"stsz", struct.pack(">III", 0, 0, len(frames)) + b"".join(struct.pack(">I", len(f)) for f in frames))
    stco = box(b"stco", struct.pack(">III", 0, 1, chunk_offset))

    stbl = box(b"stbl", stsd + stts + stsc + stsz + stco)
    minf = box(b"minf", vmhd + dinf + stbl)
    mdia = box(b"mdia", mdhd + hdlr + minf)
    trak = box(b"trak", tkhd + mdia)
    moov = box(b"moov", mvhd + trak)

    return ftyp + box(b"mdat", mdat_payload) + moov


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: vp8_mp4_gen.py <input.ivf> <output.mp4>")
    width, height, frames = read_ivf(sys.argv[1])
    open(sys.argv[2], "wb").write(build_mp4(width, height, frames))


if __name__ == "__main__":
    main()
