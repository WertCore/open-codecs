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

/// Parse all complete pages in `data`.  Trailing bytes that cannot form a
/// page are an error: silently dropping them would hide a truncated file.
pub fn parse_pages(data: &[u8]) -> Result<Vec<Page<'_>>, Error> {
    let mut pages = Vec::new();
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
        let nseg = page[26] as usize;
        if pos + 27 + nseg > data.len() {
            return Err(Error::Malformed("truncated Ogg segment table"));
        }
        let segments = &data[pos + 27..pos + 27 + nseg];
        let data_len: usize = segments.iter().map(|&s| s as usize).sum();
        let start = pos + 27 + nseg;
        if start + data_len > data.len() {
            return Err(Error::Malformed("Ogg page runs past the end of the file"));
        }
        pages.push(Page {
            continued: flags & 0x01 != 0,
            bos: flags & 0x02 != 0,
            eos: flags & 0x04 != 0,
            granulepos,
            serial,
            sequence,
            segments,
            data: &data[start..start + data_len],
        });
        pos = start + data_len;
    }
    Ok(pages)
}

/// Reassemble the packets of one logical stream from its pages
/// (a slice assumed to contain a single serial's pages in order).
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
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// Every Vorbis packet in the file, for probing: packets of every logical
/// stream in order.  Multiplexed streams are rejected by name.
pub fn packets(data: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
    let pages = parse_pages(data)?;
    let mut out = Vec::new();
    let mut serial: Option<u32> = None;
    let mut stream_pages: Vec<Page<'_>> = Vec::new();
    for page in pages {
        match serial {
            None => {
                serial = Some(page.serial);
                stream_pages.push(page);
            }
            Some(s) if s == page.serial => stream_pages.push(page),
            Some(_) => {
                if stream_pages.last().map_or(false, |p| p.eos) {
                    out.extend(packets_of_pages(&stream_pages));
                    stream_pages.clear();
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
    if !stream_pages.is_empty() {
        out.extend(packets_of_pages(&stream_pages));
    }
    Ok(out)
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
        p.extend_from_slice(&[0, 0, 0, 0]); // CRC: not verified by the parser
        p.push(segments.len() as u8);
        p.extend_from_slice(segments);
        p.extend_from_slice(data);
        p
    }

    #[test]
    fn reassembles_packets_across_pages() {
        let mut file = page(7, 0, 0x02, 0, &[3], b"abc");
        file.extend(page(7, 1, 0x01, -1, &[255, 2], &[7u8; 257]));
        file.extend(page(7, 2, 0, 10, &[5, 1], b"defghx"));
        let pages = parse_pages(&file).unwrap();
        assert_eq!(pages.len(), 3);
        assert!(pages[0].bos);
        assert!(pages[1].continued);
        let pkts = packets_of_pages(&pages);
        assert_eq!(pkts.len(), 4);
        assert_eq!(pkts[0], b"abc");
        assert_eq!(pkts[1].len(), 257);
        assert_eq!(pkts[2], b"defgh");
        assert_eq!(pkts[3], b"x");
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
}
