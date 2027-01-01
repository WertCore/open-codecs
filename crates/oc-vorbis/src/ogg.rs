//! Ogg framing (RFC 3533): pages carrying segments of a logical packet
//! stream.  Packet reassembly handles packets spanning pages (a segment
//! length of 255 continues the packet), chained streams (a new BOS page
//! after EOS), and rejects multiplexed streams by name.

use crate::Error;

#[derive(Clone, Debug)]
pub struct Page<'a> {
    pub continued: bool,
    pub bos: bool,
    pub eos: bool,
    /// Granule position as stored (i64); -1 means no packet completed.
    pub granulepos: i64,
    pub serial: u32,
    pub sequence: u32,
    pub segments: &'a [u8],
    pub data: &'a [u8],
}

pub fn is_ogg(data: &[u8]) -> bool {
    data.len() >= 4 && &data[0..4] == b"OggS"
}

/// The Ogg page CRC-32 (RFC 3533 section 6): polynomial `0x04C11DB7`
/// reflected as the standard table-less bitwise MSB-first computation,
/// initial value 0, unreflected, computed with the checksum field itself
/// zeroed.  Stored little-endian at offset 22.
pub fn page_crc(page: &[u8]) -> u32 {
    let mut crc: u32 = 0;
    for (index, &byte) in page.iter().enumerate() {
        let byte = if (22..26).contains(&index) { 0 } else { byte };
        crc ^= (byte as u32) << 24;
        for _ in 0..8 {
            if crc & 0x8000_0000 != 0 {
                crc = (crc << 1) ^ 0x04C1_1DB7;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

/// Parse all complete pages in `data`.  Trailing bytes that cannot form a
/// page are an error: silently dropping them would hide a truncated file.
/// Every page's CRC-32 is verified (RFC 3533), and the `continued` flag
/// must agree with the previous page's segmentation so a page lost from
/// the middle of a stream cannot silently splice two packets together.
pub fn parse_pages(data: &[u8]) -> Result<Vec<Page<'_>>, Error> {
    let mut pages: Vec<Page<'_>> = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        if pos + 27 > data.len() {
            return Err(Error::Malformed("truncated Ogg page header"));
        }
        let page = &data[pos..];
        if &page[0..4] != b"OggS" {
            return Err(Error::Malformed("Ogg capture pattern not found"));
        }
        if page[4] != 0 {
            return Err(Error::Malformed("unsupported Ogg page version"));
        }
        let flags = page[5];
        let granulepos = i64::from_le_bytes(page[6..14].try_into().unwrap());
        let serial = u32::from_le_bytes(page[14..18].try_into().unwrap());
        let sequence = u32::from_le_bytes(page[18..22].try_into().unwrap());
        let stored_crc = u32::from_le_bytes(page[22..26].try_into().unwrap());
        let nseg = page[26] as usize;
        if pos + 27 + nseg > data.len() {
            return Err(Error::Malformed("truncated Ogg segment table"));
        }
        let segments = &data[pos + 27..pos + 27 + nseg];
        let data_len: usize = segments.iter().map(|&s| s as usize).sum();
        let start = pos + 27 + nseg;
        let end = start + data_len;
        if end > data.len() {
            return Err(Error::Malformed("Ogg page runs past the end of the file"));
        }
        if page_crc(&page[..end - pos]) != stored_crc {
            return Err(Error::Malformed("Ogg page CRC mismatch"));
        }
        let continued = flags & 0x01 != 0;
        let bos = flags & 0x02 != 0;
        let eos = flags & 0x04 != 0;
        // RFC 3533 section 6: a page is marked continued exactly when the
        // previous page of the same logical stream ended in a segment of
        // length 255 (an incomplete packet).  A new stream (BOS), or the
        // first page of a serial, cannot be a continuation.
        if let Some(prev) = pages.last() {
            if prev.serial == serial {
                let open = prev.segments.last() == Some(&255);
                if continued != open || (continued && bos) {
                    return Err(Error::Malformed(
                        "Ogg continued flag disagrees with the previous page",
                    ));
                }
            } else if continued {
                return Err(Error::Malformed(
                    "Ogg continued page does not follow an incomplete packet",
                ));
            }
        } else if continued {
            return Err(Error::Malformed(
                "Ogg continued page does not follow an incomplete packet",
            ));
        }
        pages.push(Page {
            continued,
            bos,
            eos,
            granulepos,
            serial,
            sequence,
            segments,
            data: &data[start..end],
        });
        pos = end;
    }
    Ok(pages)
}

/// Reassemble the packets of one logical stream from its pages
/// (a slice assumed to contain a single serial's pages in order, ending
/// at an EOS page or the end of the data).  A packet left unfinished by a
/// segment of length 255 at the end of the stream is not emitted: RFC 3533
/// says an incomplete packet has no defined content.
pub fn packets_of_pages(pages: &[Page<'_>]) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = Vec::new();
    let mut current: Vec<u8> = Vec::new();
    for page in pages {
        let mut offset = 0usize;
        for &seg in page.segments {
            let seg = seg as usize;
            current.extend_from_slice(&page.data[offset..offset + seg]);
            offset += seg;
            if seg < 255 {
                out.push(std::mem::take(&mut current));
            }
        }
    }
    out
}

/// One logical stream: its serial and its complete packets in order.
#[derive(Clone, Debug)]
pub struct LogicalStream {
    pub serial: u32,
    pub packets: Vec<Vec<u8>>,
}

/// Split an Ogg file into its logical streams (chained streams supported,
/// multiplexed streams rejected by name), keeping each stream's serial.
pub fn logical_streams(data: &[u8]) -> Result<Vec<LogicalStream>, Error> {
    let pages = parse_pages(data)?;
    let mut out = Vec::new();
    let mut serial: Option<u32> = None;
    let mut stream_pages: Vec<Page<'_>> = Vec::new();
    let flush = |stream_pages: &mut Vec<Page<'_>>, out: &mut Vec<LogicalStream>| {
        if let Some(first) = stream_pages.first() {
            out.push(LogicalStream {
                serial: first.serial,
                packets: packets_of_pages(stream_pages),
            });
            stream_pages.clear();
        }
    };
    for page in pages {
        match serial {
            None => {
                serial = Some(page.serial);
                stream_pages.push(page);
            }
            Some(s) if s == page.serial => stream_pages.push(page),
            Some(_) => {
                if stream_pages.last().is_some_and(|p| p.eos) {
                    flush(&mut stream_pages, &mut out);
                    serial = Some(page.serial);
                    stream_pages.push(page);
                } else {
                    return Err(Error::Unsupported(
                        "multiplexed Ogg streams (interleaved serials)",
                    ));
                }
            }
        }
    }
    flush(&mut stream_pages, &mut out);
    Ok(out)
}

/// Every packet in the file, for probing: packets of every logical
/// stream in order.  Multiplexed streams are rejected by name.
pub fn packets(data: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
    Ok(logical_streams(data)?
        .into_iter()
        .flat_map(|stream| stream.packets)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(serial: u32, seq: u32, flags: u8, granule: i64, segments: &[u8], data: &[u8]) -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(b"OggS");
        p.push(0);
        p.push(flags);
        p.extend_from_slice(&granule.to_le_bytes());
        p.extend_from_slice(&serial.to_le_bytes());
        p.extend_from_slice(&seq.to_le_bytes());
        p.extend_from_slice(&[0, 0, 0, 0]);
        p.push(segments.len() as u8);
        p.extend_from_slice(segments);
        p.extend_from_slice(data);
        let crc = page_crc(&p);
        p[22..26].copy_from_slice(&crc.to_le_bytes());
        p
    }

    #[test]
    fn crc_matches_known_vector() {
        // RFC 3533 CRC-32 vector computed independently (Python, bitwise
        // MSB-first, poly 0x04C11DB7) for a page with serial 7, seq 0, BOS,
        // granule 0, one 3-byte segment "abc".
        let p = page(7, 0, 0x02, 0, &[3], b"abc");
        assert_eq!(
            u32::from_le_bytes(p[22..26].try_into().unwrap()),
            0x651c_7a5c
        );
        assert_eq!(page_crc(&p), 0x651c_7a5c);
    }

    #[test]
    fn corrupt_page_payload_is_rejected() {
        let mut file = page(7, 0, 0x02, 0, &[3], b"abc");
        let last = file.len() - 1;
        file[last] ^= 0x40;
        assert!(matches!(
            parse_pages(&file),
            Err(Error::Malformed("Ogg page CRC mismatch"))
        ));
    }

    #[test]
    fn corrupt_page_header_is_rejected() {
        let mut file = page(7, 0, 0x02, 0, &[3], b"abc");
        file[18] ^= 1; // sequence number changes without updating CRC
        assert!(parse_pages(&file).is_err());
    }

    #[test]
    fn continued_flag_must_match_previous_page() {
        // A page claiming continued without a preceding 255-length segment.
        let mut file = page(7, 0, 0x02, 0, &[3], b"abc");
        file.extend(page(7, 1, 0x01, 0, &[1], b"x"));
        assert!(matches!(
            parse_pages(&file),
            Err(Error::Malformed(_))
        ));
        // An incomplete packet followed by a page that is not marked continued.
        let mut file = page(7, 0, 0x02, 0, &[255], &[0u8; 255]);
        file.extend(page(7, 1, 0x00, 0, &[1], b"x"));
        assert!(matches!(
            parse_pages(&file),
            Err(Error::Malformed(_))
        ));
    }

    #[test]
    fn reassembles_packets_across_pages() {
        // Page 0 completes "abc" and starts a packet with a 255-length
        // segment; page 1 (continued) contributes 255 + 2 more bytes to that
        // packet (512 bytes total) and carries two complete packets "defgh"
        // and "x".
        let mut p0_data = b"abc".to_vec();
        p0_data.extend_from_slice(&[7u8; 255]);
        let mut file = page(7, 0, 0x02, 0, &[3, 255], &p0_data);
        let mut p1_data = vec![8u8; 255];
        p1_data.extend_from_slice(&[9u8, 9u8]);
        p1_data.extend_from_slice(b"defghx");
        file.extend(page(7, 1, 0x01, -1, &[255, 2, 5, 1], &p1_data));
        let pages = parse_pages(&file).unwrap();
        assert_eq!(pages.len(), 2);
        assert!(pages[0].bos);
        assert!(pages[1].continued);
        let pkts = packets_of_pages(&pages);
        assert_eq!(pkts.len(), 4);
        assert_eq!(pkts[0], b"abc");
        assert_eq!(pkts[1].len(), 512);
        assert_eq!(&pkts[1][..255], &[7u8; 255][..]);
        assert_eq!(&pkts[1][255..510], &[8u8; 255][..]);
        assert_eq!(&pkts[1][510..], &[9u8, 9u8]);
        assert_eq!(pkts[2], b"defgh");
        assert_eq!(pkts[3], b"x");
    }

    #[test]
    fn unfinished_trailing_packet_is_not_emitted() {
        // A stream that ends in the middle of a 255-continued packet has no
        // well-defined final packet (RFC 3533 mentions this case explicitly).
        let mut data = b"abc".to_vec();
        data.extend_from_slice(&[0u8; 255]);
        let file = page(7, 0, 0x02, 0, &[3, 255], &data);
        let pages = parse_pages(&file).unwrap();
        let pkts = packets_of_pages(&pages);
        assert_eq!(pkts.len(), 1);
        assert_eq!(pkts[0], b"abc");
    }

    #[test]
    fn truncated_page_is_an_error() {
        let file = page(7, 0, 0x02, 0, &[3], b"abc");
        assert!(parse_pages(&file[..file.len() - 1]).is_err());
    }

    #[test]
    fn multiplexed_serials_rejected_by_name() {
        let mut file = page(1, 0, 0x02, 0, &[1], b"a");
        file.extend(page(2, 0, 0x02, 0, &[1], b"b"));
        assert!(matches!(packets(&file), Err(Error::Unsupported(_))));
    }

    #[test]
    fn logical_streams_keep_serial_per_stream() {
        let mut file = page(11, 0, 0x02, 0, &[1], b"a");
        file.extend(page(11, 1, 0x04, 1, &[1], b"b"));
        file.extend(page(22, 0, 0x02, 0, &[1], b"c"));
        file.extend(page(22, 1, 0x04, 1, &[1], b"d"));
        let streams = logical_streams(&file).unwrap();
        assert_eq!(streams.len(), 2);
        assert_eq!(streams[0].serial, 11);
        assert_eq!(streams[1].serial, 22);
        assert_eq!(streams[0].packets, vec![b"a".to_vec(), b"b".to_vec()]);
        assert_eq!(streams[1].packets, vec![b"c".to_vec(), b"d".to_vec()]);
    }
}
