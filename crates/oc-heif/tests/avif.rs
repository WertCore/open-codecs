//! AVIF files with and without the `av1` feature.

/// One 64x64 picture, 4:2:0, from SVT-AV1.
const PICTURE: &[u8] = include_bytes!("data/tiny_420.obu");

fn sized(kind: &[u8; 4], payload: &[&[u8]]) -> Vec<u8> {
    let payload = payload.concat();
    let mut out = (payload.len() as u32 + 8).to_be_bytes().to_vec();
    out.extend_from_slice(kind);
    out.extend(payload);
    out
}

/// The smallest file with one `av01` item, whose data is in `idat`.
fn avif() -> Vec<u8> {
    let item = sized(b"infe", &[&[2, 0, 0, 0], &[0, 1], &[0, 0], b"av01", &[0]]);
    let size = (PICTURE.len() as u32).to_be_bytes();
    let iloc = [
        // Version 1 with offsets and lengths of four bytes, and one item.
        &[1, 0, 0, 0, 0x44, 0, 0, 1][..],
        // Item 1 in `idat`, in this file, in one extent from its start.
        &[0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
        &size,
    ];
    let spatial_extents = sized(b"ispe", &[&[0; 4], &[0, 0, 0, 64], &[0, 0, 0, 64]]);
    let properties = sized(
        b"iprp",
        &[
            &sized(b"ipco", &[&spatial_extents]),
            &sized(b"ipma", &[&[0; 4], &[0, 0, 0, 1], &[0, 1, 1, 1]]),
        ],
    );
    let meta = sized(
        b"meta",
        &[
            &[0; 4],
            &sized(b"hdlr", &[&[0; 8], b"pict", &[0; 13]]),
            &sized(b"pitm", &[&[0; 4], &[0, 1]]),
            &sized(b"iloc", &iloc),
            &sized(b"iinf", &[&[0; 4], &[0, 1], &item]),
            &properties,
            &sized(b"idat", &[PICTURE]),
        ],
    );
    [sized(b"ftyp", &[b"avif", &[0; 4], b"avifmif1"]), meta].concat()
}

#[cfg(feature = "av1")]
#[test]
fn an_avif_file_decodes() {
    let image = oc_heif::decode(&avif()).unwrap();
    assert_eq!((image.width, image.height), (64, 64));
    assert_eq!(image.rgb.len(), 64 * 64 * 3);
}

#[cfg(not(feature = "av1"))]
#[test]
fn an_avif_file_is_refused_by_name() {
    let error = oc_heif::decode(&avif()).err().expect("there is no AV1 decoder");
    assert!(error.0.contains("no AV1 decoder"), "{error}");
}
