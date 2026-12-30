use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).expect("path");
    let data = std::fs::read(&path).expect("read");
    let units: Vec<&[u8]> = {
        // Annex B split
        let mut out = Vec::new();
        let mut i = 0;
        while i + 3 < data.len() {
            if data[i] == 0 && data[i + 1] == 0 && (data[i + 2] == 1 || (data[i + 2] == 0 && data[i + 3] == 1)) {
                let start = if data[i + 2] == 1 { i + 3 } else { i + 4 };
                let mut j = start;
                while j + 2 < data.len() {
                    if data[j] == 0 && data[j + 1] == 0 && (data[j + 2] == 1 || (data[j + 2] == 0 && data[j + 3] == 1)) {
                        break;
                    }
                    j += 1;
                }
                if j + 2 >= data.len() {
                    j = data.len();
                }
                out.push(&data[start..j]);
                i = j;
            } else {
                i += 1;
            }
        }
        out
    };
    let mut dec = oc_avc::Decoder::new();
    let t = Instant::now();
    let mut n = 0;
    for u in units {
        if let Some(_p) = dec.decode_nal(u).expect("decode") {
            n += 1;
        }
    }
    for _ in dec.flush() {
        n += 1;
    }
    let el = t.elapsed().as_secs_f64() * 1e3;
    println!("{path}: {n} frames in {el:.1} ms ({:.2} ms/frame)", el / n.max(1) as f64);
}
