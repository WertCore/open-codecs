//! Floors (specification sections 6 and 7).
//!
//! Floor 1 is fully implemented: setup decode (7.2.2), packet decode
//! (7.2.3) and curve computation (7.2.4, with `render_point`/`render_line`
//! from section 9.2).
//!
//! Floor 0's setup and packet header are parsed, but its LSP curve
//! synthesis is rejected by name (`Error::Unsupported`) when a packet uses
//! a non-zero amplitude: no encoder past Xiph's beta 4 emits floor 0
//! (section 1.2.4), and decoding it wrongly would be worse than rejecting
//! it.  A zero-amplitude floor 0 channel decodes as unused, as specified.

use crate::bitreader::{ilog, BitReader};
use crate::codebook::{Codebook, ReadFail};
use crate::floor_table::FLOOR1_INVERSE_DB;
use crate::Error;

fn need(reader: &mut BitReader, n: u32) -> Result<u32, Error> {
    reader
        .read(n)
        .ok_or(Error::Malformed("unexpected end of setup header"))
}

#[derive(Clone, Debug)]
pub enum Floor {
    Type0(Floor0),
    Type1(Floor1),
}

impl Floor {
    pub fn ty(&self) -> u16 {
        match self {
            Floor::Type0(_) => 0,
            Floor::Type1(_) => 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Floor0 {
    pub order: usize,
    pub rate: u32,
    pub bark_map_size: u32,
    pub amplitude_bits: u32,
    pub amplitude_offset: u32,
    pub book_list: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct Floor1 {
    pub partitions: usize,
    pub partition_class_list: Vec<usize>,
    pub class_dimensions: Vec<usize>,
    pub class_subclasses: Vec<usize>,
    /// Per class, only present when the class has subclasses.
    pub class_masterbooks: Vec<Option<usize>>,
    /// `[class][slot]`; -1 in the stream becomes `None` (unused book).
    pub subclass_books: Vec<Vec<Option<usize>>>,
    pub multiplier: usize,
    pub rangebits: u32,
    pub x_list: Vec<u32>,
    pub values: usize,
}

impl Floor1 {
    pub fn range(&self) -> i32 {
        [256, 128, 86, 64][self.multiplier - 1]
    }
}

pub fn parse_floor0(reader: &mut BitReader, n_codebooks: usize) -> Result<Floor0, Error> {
    let order = need(reader, 8)? as usize;
    let rate = need(reader, 16)?;
    let bark_map_size = need(reader, 16)?;
    let amplitude_bits = need(reader, 6)?;
    let amplitude_offset = need(reader, 8)?;
    let n_books = need(reader, 4)? as usize + 1;
    let mut book_list = Vec::with_capacity(n_books);
    for _ in 0..n_books {
        let book = need(reader, 8)? as usize;
        if book >= n_codebooks {
            return Err(Error::Malformed("floor 0 book number out of range"));
        }
        book_list.push(book);
    }
    Ok(Floor0 {
        order,
        rate,
        bark_map_size,
        amplitude_bits,
        amplitude_offset,
        book_list,
    })
}

pub fn parse_floor1(reader: &mut BitReader, n_codebooks: usize) -> Result<Floor1, Error> {
    let partitions = need(reader, 5)? as usize;
    let mut partition_class_list = Vec::with_capacity(partitions);
    for _ in 0..partitions {
        partition_class_list.push(need(reader, 4)? as usize);
    }
    let maximum_class = partition_class_list.iter().max().copied();
    let mut class_dimensions = Vec::new();
    let mut class_subclasses = Vec::new();
    let mut class_masterbooks: Vec<Option<usize>> = Vec::new();
    let mut subclass_books: Vec<Vec<Option<usize>>> = Vec::new();
    if let Some(max_class) = maximum_class {
        for _ in 0..=max_class {
            let dimensions = need(reader, 3)? as usize + 1;
            let subclasses = need(reader, 2)? as usize;
            let masterbook = if subclasses != 0 {
                let book = need(reader, 8)? as usize;
                if book >= n_codebooks {
                    return Err(Error::Malformed("floor 1 masterbook out of range"));
                }
                Some(book)
            } else {
                None
            };
            let mut books = Vec::with_capacity(1usize << subclasses);
            for _ in 0..(1usize << subclasses) {
                let raw = need(reader, 8)? as i32 - 1;
                if raw >= n_codebooks as i32 {
                    return Err(Error::Malformed("floor 1 subclass book out of range"));
                }
                books.push(if raw < 0 { None } else { Some(raw as usize) });
            }
            class_dimensions.push(dimensions);
            class_subclasses.push(subclasses);
            class_masterbooks.push(masterbook);
            subclass_books.push(books);
        }
    }
    let multiplier = need(reader, 2)? as usize + 1;
    let rangebits = need(reader, 4)?;
    let mut x_list = vec![0u32, 1u32 << rangebits];
    let mut values = 2usize;
    for &class in &partition_class_list {
        for _ in 0..class_dimensions[class] {
            let x = need(reader, rangebits)?;
            if x_list.contains(&x) {
                return Err(Error::Malformed("floor 1 X list has a duplicate value"));
            }
            x_list.push(x);
            values += 1;
            if values > 65 {
                return Err(Error::Malformed("floor 1 X list longer than 65 values"));
            }
        }
    }
    Ok(Floor1 {
        partitions,
        partition_class_list,
        class_dimensions,
        class_subclasses,
        class_masterbooks,
        subclass_books,
        multiplier,
        rangebits,
        x_list,
        values,
    })
}

/// `low_neighbor(v, x)` (section 9.2.4): index below `x` of the greatest
/// value still less than `v[x]`.
pub fn low_neighbor(v: &[u32], x: usize) -> usize {
    let mut best: Option<usize> = None;
    for n in 0..x {
        if v[n] < v[x] && best.map_or(true, |b| v[n] > v[b]) {
            best = Some(n);
        }
    }
    best.unwrap_or(0)
}

/// `high_neighbor(v, x)` (section 9.2.5): index below `x` of the lowest
/// value still greater than `v[x]`.
pub fn high_neighbor(v: &[u32], x: usize) -> usize {
    let mut best: Option<usize> = None;
    for n in 0..x {
        if v[n] > v[x] && best.map_or(true, |b| v[n] < v[b]) {
            best = Some(n);
        }
    }
    best.unwrap_or(0)
}

/// `render_point(x0, y0, x1, y1, X)` (section 9.2.6), integer arithmetic.
pub fn render_point(x0: i32, y0: i32, x1: i32, y1: i32, x: i32) -> i32 {
    let dy = y1 - y0;
    let adx = x1 - x0;
    let ady = dy.abs();
    let err = ady * (x - x0);
    let off = err / adx;
    if dy < 0 {
        y0 - off
    } else {
        y0 + off
    }
}

/// `render_line(x0, y0, x1, y1, v)` (section 9.2.7): writes `v[x]` for
/// `x0 <= x < x1`, Bresenham-style, with truncation-toward-zero division.
pub fn render_line(x0: i32, y0: i32, x1: i32, y1: i32, v: &mut [i32]) {
    let dy = y1 - y0;
    let adx = x1 - x0;
    if adx <= 0 {
        return;
    }
    let ady = dy.abs();
    let base = dy / adx;
    let sy = if dy < 0 { base - 1 } else { base + 1 };
    let ady = ady - base.abs() * adx;
    let mut y = y0;
    let mut err = 0i32;
    if x0 >= 0 && (x0 as usize) < v.len() {
        v[x0 as usize] = y;
    }
    let mut x = x0 + 1;
    while x < x1 {
        err += ady;
        if err >= adx {
            err -= adx;
            y += sy;
        } else {
            y += base;
        }
        if x >= 0 && (x as usize) < v.len() {
            v[x as usize] = y;
        }
        x += 1;
    }
}

/// Decode a floor-1 packet (section 7.2.3).  `None` means the channel is
/// unused this frame (nonzero flag unset, or end-of-packet).
pub fn decode_floor1(
    reader: &mut BitReader,
    floor: &Floor1,
    codebooks: &[Codebook],
) -> Result<Option<Vec<i32>>, Error> {
    let nonzero = match reader.read1() {
        Some(v) => v == 1,
        None => return Ok(None),
    };
    if !nonzero {
        return Ok(None);
    }
    let range = floor.range();
    let bits = ilog((range - 1) as i64);
    let mut y = vec![0i32; floor.values];
    y[0] = match reader.read(bits) {
        Some(v) => v as i32,
        None => return Ok(None),
    };
    y[1] = match reader.read(bits) {
        Some(v) => v as i32,
        None => return Ok(None),
    };
    let mut offset = 2usize;
    for i in 0..floor.partitions {
        let class = floor.partition_class_list[i];
        let cdim = floor.class_dimensions[class];
        let cbits = floor.class_subclasses[class];
        let csub = (1usize << cbits) - 1;
        let mut cval: u32 = 0;
        if cbits > 0 {
            let master = floor.class_masterbooks[class].unwrap();
            match codebooks[master].decode_scalar(reader) {
                Ok(v) => cval = v,
                Err(ReadFail::EndOfPacket) => return Ok(None),
                Err(ReadFail::InvalidCode) => {
                    return Err(Error::Malformed("invalid floor 1 masterbook codeword"))
                }
            }
        }
        for j in 0..cdim {
            let book = floor.subclass_books[class][(cval as usize) & csub];
            cval >>= cbits;
            y[j + offset] = match book {
                None => 0,
                Some(book) => match codebooks[book].decode_scalar(reader) {
                    Ok(v) => v as i32,
                    Err(ReadFail::EndOfPacket) => return Ok(None),
                    Err(ReadFail::InvalidCode) => {
                        return Err(Error::Malformed("invalid floor 1 subclass codeword"))
                    }
                },
            };
        }
        offset += cdim;
    }
    Ok(Some(y))
}

/// Synthesize a floor-1 curve of length `n` (section 7.2.4).  Step 1
/// unwraps the differences against line prediction; step 2 plots the
/// surviving points and maps through the inverse-dB table.
pub fn synthesize_floor1(floor: &Floor1, y: &[i32], n: usize) -> Vec<f32> {
    let range = floor.range();
    let values = floor.values;
    let mut step2 = vec![false; values];
    let mut final_y = vec![0i32; values];
    step2[0] = true;
    step2[1] = true;
    final_y[0] = y[0];
    final_y[1] = y[1];
    for i in 2..values {
        let lo = low_neighbor(&floor.x_list, i);
        let hi = high_neighbor(&floor.x_list, i);
        let predicted = render_point(
            floor.x_list[lo] as i32,
            final_y[lo],
            floor.x_list[hi] as i32,
            final_y[hi],
            floor.x_list[i] as i32,
        );
        let val = y[i];
        let highroom = range - predicted;
        let lowroom = predicted;
        let room = if highroom < lowroom {
            highroom * 2
        } else {
            lowroom * 2
        };
        if val != 0 {
            step2[lo] = true;
            step2[hi] = true;
            step2[i] = true;
            final_y[i] = if val >= room {
                if highroom > lowroom {
                    val - lowroom + predicted
                } else {
                    predicted - val + highroom - 1
                }
            } else if val % 2 != 0 {
                predicted - (val + 1) / 2
            } else {
                predicted + val / 2
            };
        } else {
            step2[i] = false;
            final_y[i] = predicted;
        }
    }
    // The specification suggests clamping after step 1: legitimate
    // setups cannot leave [0, range), abusive ones might.
    for v in final_y.iter_mut() {
        *v = (*v).clamp(0, range - 1);
    }
    // Step 2: sort by X (permuting Y and flags identically), then plot.
    let mut order: Vec<usize> = (0..values).collect();
    order.sort_by_key(|&i| floor.x_list[i]);
    let xs: Vec<i32> = order.iter().map(|&i| floor.x_list[i] as i32).collect();
    let ys: Vec<i32> = order.iter().map(|&i| final_y[i]).collect();
    let flags: Vec<bool> = order.iter().map(|&i| step2[i]).collect();
    let mult = floor.multiplier as i32;
    let mut curve = vec![0i32; n];
    let mut hx = 0i32;
    let mut hy = 0i32;
    let mut lx = 0i32;
    let mut ly = ys[0] * mult;
    for i in 1..values {
        if flags[i] {
            hy = ys[i] * mult;
            hx = xs[i];
            render_line(lx, ly, hx, hy, &mut curve);
            lx = hx;
            ly = hy;
        }
    }
    if hx < n as i32 {
        render_line(hx, hy, n as i32, hy, &mut curve);
    }
    curve
        .into_iter()
        .map(|v| FLOOR1_INVERSE_DB[v.clamp(0, 255) as usize])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_and_high_neighbor_find_binding_points() {
        let v = [0u32, 128, 64, 32, 96, 16, 48, 80, 112];
        // For value 64 (index 2): greatest below is 0 (index 0),
        // lowest above is 128 (index 1).
        assert_eq!(low_neighbor(&v, 2), 0);
        assert_eq!(high_neighbor(&v, 2), 1);
        // For value 96 (index 4): greatest below it is 64 (index 2),
        // lowest above is 128 (index 1).
        assert_eq!(low_neighbor(&v, 4), 2);
        assert_eq!(high_neighbor(&v, 4), 1);
    }

    #[test]
    fn render_point_interpolates_with_truncation() {
        assert_eq!(render_point(0, 10, 10, 20, 5), 15);
        assert_eq!(render_point(0, 20, 10, 10, 5), 15);
        assert_eq!(render_point(0, 0, 3, 1, 1), 0);
        assert_eq!(render_point(0, 0, 3, 2, 3), 2);
    }

    #[test]
    fn render_line_plots_bresenham_segment() {
        let mut v = [0i32; 8];
        render_line(0, 0, 8, 4, &mut v);
        assert_eq!(v[0], 0);
        assert_eq!(v[7], 3); // slope 1/2 line, last sample before x1
        // Flat line stays flat.
        let mut v = [9i32; 8];
        render_line(0, 5, 8, 5, &mut v);
        assert!(v.iter().all(|&x| x == 5));
        // Falling line.
        let mut v = [0i32; 8];
        render_line(0, 8, 8, 0, &mut v);
        assert_eq!(v[0], 8);
        assert!(v.windows(2).all(|w| w[0] >= w[1]));
    }

    #[test]
    fn floor1_synthesis_is_monotone_for_a_flat_floor() {
        // Two X points (0 and 128) with equal Y: constant curve at the
        // table value for Y*multiplier.
        let floor = Floor1 {
            partitions: 0,
            partition_class_list: vec![],
            class_dimensions: vec![],
            class_subclasses: vec![],
            class_masterbooks: vec![],
            subclass_books: vec![],
            multiplier: 1,
            rangebits: 7,
            x_list: vec![0, 128],
            values: 2,
        };
        let curve = synthesize_floor1(&floor, &[100, 100], 128);
        assert_eq!(curve.len(), 128);
        assert!(curve.iter().all(|&v| v == curve[0]));
        assert_eq!(curve[0], FLOOR1_INVERSE_DB[100]);
    }

    #[test]
    fn floor1_synthesis_rises_toward_higher_endpoint() {
        let floor = Floor1 {
            partitions: 0,
            partition_class_list: vec![],
            class_dimensions: vec![],
            class_subclasses: vec![],
            class_masterbooks: vec![],
            subclass_books: vec![],
            multiplier: 1,
            rangebits: 7,
            x_list: vec![0, 128],
            values: 2,
        };
        let curve = synthesize_floor1(&floor, &[0, 255], 128);
        assert!(curve[0] < curve[64]);
        assert!(curve[64] < curve[127]);
        assert_eq!(curve[127], FLOOR1_INVERSE_DB[253]);
    }
}
