# Project memory: open-codecs

Codecs written from scratch in Rust. The rules live in `NEXT-STEPS.md`; this
file only keeps the cross-session conclusions that are expensive to re-derive.

## Oracle discipline

FFmpeg and libde265 are blackbox oracles in `.tools/` and `tests/` only. When
they disagree with us, decide from the spec, not from whichever is convenient.
When they disagree with *each other*, neither is an oracle — minimp3 differs
from FFmpeg on 3,120 of 16,835 frames of `Ed_Rush_-_Sabotage`, so "ours vs
minimp3" proves nothing on that file.

Unit tests cannot catch a parser that silently returns "nothing found". Every
new container/bitstream parser gets probed against a **real file** before it is
called done. Two traps in `esds` cost a full debugging cycle each:

* `DecoderConfigDescriptor` (tag 0x04) has a **13-byte** fixed header: object
  type (1), stream type (1), buffer size (3), max bitrate (4), avg bitrate (4).
* Follow descriptor *lengths*; never scan for the 0x05 tag byte. An
  `AudioSpecificConfig` is arbitrary bit-packed data and contains 0x05 by
  chance, so a scan returns garbage that still "looks like" a config.

## MP4 audio

AAC priming is declared as a positive `ctts` composition offset on the first
sample, **not** as an `elst` box — MP4 files from faac have no `elst` at all.
A player starts presenting at that offset, so decoded output must be
`[first_pts, declared_duration)` of the track. Skipping the subtraction gives a
silent lead-in and output one frame too long. FFmpeg surfaces this as
`start_time = first_pts/timescale` (e.g. 0.023220 = 1024/44100).

The MP4-audio corpus check deliberately uses **no lag search**. A demuxer that
needs a lag search to line up with a player is a demuxer bug, so that path is
held to exact sample-boundary agreement.

## MP3

`part2_3_length` is an exact budget: a granule's Huffman data is padded forward
to the limit, never stopped early and never rewound. Stopping early desynchronises
every following granule (this was the `Silent_Light` bug); mirroring FFmpeg's
`overread` rewind regressed the whole corpus (Ed_Rush to corr 0.548).
