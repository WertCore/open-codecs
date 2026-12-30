//! ocplay: play an HEVC MP4 directly with the open-codecs decoder.
//!
//! This is a native player, not a transcode step: MP4 samples go straight
//! into `oc_hevc::Decoder`, and decoded pictures are painted into a Win32
//! window. No FFmpeg, Media Foundation decoder or intermediate file is used.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::fs::File;
use std::io;
use std::mem::size_of;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[cfg(not(windows))]
fn main() {
    eprintln!("ocplay requires Windows");
}

#[cfg(windows)]
mod win {
    #![allow(non_snake_case)]

    use super::*;

    type WndProc = unsafe extern "system" fn(isize, u32, usize, isize) -> isize;

    #[repr(C)]
    struct WndClassW {
        style: u32,
        lpfnWndProc: Option<WndProc>,
        cbClsExtra: i32,
        cbWndExtra: i32,
        hInstance: isize,
        hIcon: isize,
        hCursor: isize,
        hbrBackground: isize,
        lpszMenuName: *const u16,
        lpszClassName: *const u16,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    struct Msg {
        hwnd: isize,
        message: u32,
        w_param: usize,
        l_param: isize,
        time: u32,
        pt: Point,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    struct PaintStruct {
        hdc: isize,
        f_erase: i32,
        rc_paint: Rect,
        f_restore: i32,
        f_inc_update: i32,
        rgb_reserved: [u8; 32],
    }

    #[repr(C)]
    struct BitmapInfoHeader {
        size: u32,
        width: i32,
        height: i32,
        planes: u16,
        bit_count: u16,
        compression: u32,
        size_image: u32,
        x_pels_per_meter: i32,
        y_pels_per_meter: i32,
        colors_used: u32,
        colors_important: u32,
    }

    const WM_DESTROY: u32 = 0x0002;
    const WM_PAINT: u32 = 0x000f;
    const WM_QUIT: u32 = 0x0012;
    const PM_REMOVE: u32 = 0x0001;
    const IDI_ARROW: isize = 32512;
    const CS_HREDRAW: u32 = 0x0002;
    const CS_VREDRAW: u32 = 0x0001;
    const WS_OVERLAPPEDWINDOW: u32 = 0x00cf0000;
    const SW_SHOW: i32 = 5;
    const DIB_RGB_COLORS: u32 = 0;
    const SRCCOPY: u32 = 0x00cc0020;

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassW(class: *const WndClassW) -> u16;
        fn CreateWindowExW(
            ex_style: u32,
            class_name: *const u16,
            window_name: *const u16,
            style: u32,
            x: i32,
            y: i32,
            width: i32,
            height: i32,
            parent: isize,
            menu: isize,
            instance: isize,
            param: *mut c_void,
        ) -> isize;
        fn ShowWindow(hwnd: isize, command: i32) -> i32;
        fn UpdateWindow(hwnd: isize) -> i32;
        fn PeekMessageW(
            msg: *mut Msg,
            hwnd: isize,
            min: u32,
            max: u32,
            remove: u32,
        ) -> i32;
        fn TranslateMessage(msg: *const Msg) -> i32;
        fn DispatchMessageW(msg: *const Msg) -> isize;
        fn DefWindowProcW(hwnd: isize, message: u32, w_param: usize, l_param: isize) -> isize;
        fn PostQuitMessage(code: i32);
        fn InvalidateRect(hwnd: isize, rect: *const Rect, erase: i32) -> i32;
        fn GetClientRect(hwnd: isize, rect: *mut Rect) -> i32;
        fn LoadCursorW(instance: isize, name: isize) -> isize;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn BeginPaint(hwnd: isize, paint: *mut PaintStruct) -> isize;
        fn EndPaint(hwnd: isize, paint: *const PaintStruct) -> i32;
        fn StretchDIBits(
            hdc: isize,
            x_dest: i32,
            y_dest: i32,
            w_dest: i32,
            h_dest: i32,
            x_src: i32,
            y_src: i32,
            w_src: i32,
            h_src: i32,
            bits: *const c_void,
            info: *const BitmapInfoHeader,
            usage: u32,
            rop: u32,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> isize;
        fn Sleep(milliseconds: u32);
    }

    /// The picture currently on screen, shared with the window procedure.
    static FRAME: OnceLock<Mutex<Option<Frame>>> = OnceLock::new();

    struct Frame {
        width: usize,
        height: usize,
        rgb: Vec<u8>,
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: isize,
        message: u32,
        _w_param: usize,
        _l_param: isize,
    ) -> isize {
        match message {
            WM_PAINT => {
                let mut paint = PaintStruct {
                    hdc: 0,
                    f_erase: 0,
                    rc_paint: Rect { left: 0, top: 0, right: 0, bottom: 0 },
                    f_restore: 0,
                    f_inc_update: 0,
                    rgb_reserved: [0; 32],
                };
                let hdc = BeginPaint(hwnd, &mut paint);
                let mut client = Rect { left: 0, top: 0, right: 0, bottom: 0 };
                GetClientRect(hwnd, &mut client);
                let guard = FRAME.get().and_then(|m| m.lock().ok());
                if let Some(frame) = guard.as_ref().and_then(|g| g.as_ref()) {
                    let mut info = BitmapInfoHeader {
                        size: size_of::<BitmapInfoHeader>() as u32,
                        width: frame.width as i32,
                        // Negative height gives a top-down DIB, matching our
                        // row order; no vertical flip is needed.
                        height: -(frame.height as i32),
                        planes: 1,
                        bit_count: 24,
                        compression: 0,
                        size_image: 0,
                        x_pels_per_meter: 0,
                        y_pels_per_meter: 0,
                        colors_used: 0,
                        colors_important: 0,
                    };
                    StretchDIBits(
                        hdc,
                        client.left,
                        client.top,
                        client.right - client.left,
                        client.bottom - client.top,
                        0,
                        0,
                        frame.width as i32,
                        frame.height as i32,
                        frame.rgb.as_ptr() as *const c_void,
                        &mut info,
                        DIB_RGB_COLORS,
                        SRCCOPY,
                    );
                }
                EndPaint(hwnd, &paint);
                0
            }
            WM_DESTROY => {
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, message, _w_param, _l_param),
        }
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    /// Decoder and sample cursor. Each `advance` returns exactly one picture.
    struct Player {
        decoder: oc_hevc::Decoder,
        file: File,
        table: Vec<(u64, u32)>,
        entry: oc_mp4::hvcc::SampleEntry,
        next: usize,
        /// Pictures the decoder returned and nobody has shown yet.
        ready: VecDeque<oc_hevc::picture::Picture>,
        done: bool,
    }

    impl Player {
        fn open(path: &str) -> io::Result<Player> {
            let movie = oc_mp4::open(path)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
            let track = movie.video_track().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "no video track")
            })?;
            let entry = track.sample_entry.clone().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "no sample entry")
            })?;
            let table = track.sample_table();
            let file = File::open(path)?;
            let mut decoder = oc_hevc::Decoder::with_threads(oc_media::default_threads());
            if let Some(hvcc) = &entry.hvc_c {
                for (_, _, nalus) in &hvcc.arrays {
                    for nal in nalus {
                        if let Err(e) = decoder.decode_nal(nal) {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("parameter set: {e}"),
                            ));
                        }
                    }
                }
            } else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "not an HEVC track (no hvcC configuration)",
                ));
            }
            Ok(Player { decoder, file, table, entry, next: 0, ready: VecDeque::new(), done: false })
        }

        fn advance(&mut self) -> io::Result<Option<oc_hevc::picture::Picture>> {
            while self.ready.is_empty() && self.next < self.table.len() {
                let (offset, size) = self.table[self.next];
                self.next += 1;
                let data = oc_mp4::read_at(&mut self.file, offset, size as usize)?;
                // Always the whole sample: a picture may come out before the
                // last slice of the next one is in.
                for nal in oc_mp4::sample_nals(&data, &self.entry) {
                    match self.decoder.decode_nal(&nal) {
                        Ok(pic) => self.ready.extend(pic),
                        Err(e) => {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("sample {}: {e}", self.next - 1),
                            ));
                        }
                    }
                }
            }
            if self.ready.is_empty() && !self.done {
                self.done = true;
                // A damaged picture at the end is left out.
                self.ready.extend(self.decoder.flush().flatten());
            }
            Ok(self.ready.pop_front())
        }
    }

    /// Converts one decoded picture to a top-down 24-bit RGB buffer.
    fn to_rgb(pic: &oc_hevc::picture::Picture) -> Frame {
        let w = pic.visible_width;
        let h = pic.visible_height;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let shift = pic.bit_depth.saturating_sub(8);
        let shift_c = pic.bit_depth_chroma.saturating_sub(8);
        let mut y = vec![0u8; w * h];
        let mut u = vec![0u8; cw * ch];
        let mut v = vec![0u8; cw * ch];
        for row in 0..h {
            for col in 0..w {
                y[row * w + col] = (pic.y.get(col, row) >> shift).min(255) as u8;
            }
        }
        for row in 0..ch {
            for col in 0..cw {
                u[row * cw + col] = (pic.u.get(col, row) >> shift_c).min(255) as u8;
                v[row * cw + col] = (pic.v.get(col, row) >> shift_c).min(255) as u8;
            }
        }
        let mut rgb = vec![0u8; w * h * 3];
        for row in 0..h {
            for col in 0..w {
                let l = y[row * w + col] as f32;
                let cb = u[(row / 2) * cw + col / 2] as f32 - 128.0;
                let cr = v[(row / 2) * cw + col / 2] as f32 - 128.0;
                let r = (l + 1.402 * cr).clamp(0.0, 255.0) as u8;
                let g = (l - 0.344136 * cb - 0.714136 * cr).clamp(0.0, 255.0) as u8;
                let b = (l + 1.772 * cb).clamp(0.0, 255.0) as u8;
                let i = (row * w + col) * 3;
                rgb[i] = b;
                rgb[i + 1] = g;
                rgb[i + 2] = r;
            }
        }
        Frame { width: w, height: h, rgb }
    }

    pub fn run() {
        let args: Vec<String> = std::env::args().collect();
        if args.len() < 2 {
            eprintln!("usage: ocplay <video.mp4> [--frames N]");
            std::process::exit(2);
        }
        let mut limit = usize::MAX;
        if args.len() > 2 {
            if args.len() != 4 || args[2] != "--frames" {
                eprintln!("usage: ocplay <video.mp4> [--frames N]");
                std::process::exit(2);
            }
            limit = args[3].parse().unwrap_or_else(|_| {
                eprintln!("bad frame count");
                std::process::exit(2);
            });
        }
        let mut player = match Player::open(&args[1]) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("cannot open {}: {}", args[1], e);
                std::process::exit(1);
            }
        };
        let fps = oc_mp4::open(&args[1])
            .ok()
            .and_then(|m| m.video_track().map(|t| t.fps()))
            .unwrap_or(30.0);
        let first = match player.advance() {
            Ok(Some(p)) => p,
            Ok(None) => {
                eprintln!("no decodable pictures");
                std::process::exit(1);
            }
            Err(e) => {
                eprintln!("decode failed: {e}");
                std::process::exit(1);
            }
        };
        let frame = to_rgb(&first);
        let (fw, fh) = (frame.width, frame.height);
        let _ = FRAME.set(Mutex::new(Some(frame)));

        unsafe {
            let instance = GetModuleHandleW(std::ptr::null());
            let class_name = wide("open-codecs-player");
            let class = WndClassW {
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(wnd_proc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: instance,
                hIcon: 0,
                hCursor: LoadCursorW(0, IDI_ARROW),
                hbrBackground: 0,
                lpszMenuName: std::ptr::null(),
                lpszClassName: class_name.as_ptr(),
            };
            if RegisterClassW(&class) == 0 {
                eprintln!("cannot register window class");
                std::process::exit(1);
            }
            let scale = (1920.0 / fw as f32).min(1080.0 / fh as f32).min(1.0);
            let ww = (fw as f32 * scale).max(160.0) as i32;
            let wh = (fh as f32 * scale).max(120.0) as i32;
            let title = wide(&format!("open-codecs - {}", args[1]));
            let hwnd = CreateWindowExW(
                0,
                class_name.as_ptr(),
                title.as_ptr(),
                WS_OVERLAPPEDWINDOW,
                40,
                40,
                ww,
                wh,
                0,
                0,
                instance,
                std::ptr::null_mut(),
            );
            if hwnd == 0 {
                eprintln!("cannot create window");
                std::process::exit(1);
            }
            ShowWindow(hwnd, SW_SHOW);
            UpdateWindow(hwnd);

            let interval = Duration::from_secs_f64((1.0 / fps.max(1.0)).min(5.0));
            let mut last = Instant::now();
            let mut shown = 1usize;
            let mut msg = Msg {
                hwnd: 0,
                message: 0,
                w_param: 0,
                l_param: 0,
                time: 0,
                pt: Point { x: 0, y: 0 },
            };
            loop {
                while PeekMessageW(&mut msg, 0, 0, 0, PM_REMOVE) != 0 {
                    if msg.message == WM_QUIT {
                        return;
                    }
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
                if last.elapsed() >= interval {
                    last = Instant::now();
                    match player.advance() {
                        Ok(Some(pic)) => {
                            if let Some(m) = FRAME.get() {
                                if let Ok(mut guard) = m.lock() {
                                    *guard = Some(to_rgb(&pic));
                                }
                            }
                            InvalidateRect(hwnd, std::ptr::null(), 1);
                            shown += 1;
                            if shown >= limit {
                                PostQuitMessage(0);
                            }
                        }
                        Ok(None) => {
                            // End of stream: keep showing the final picture.
                            std::thread::sleep(Duration::from_millis(100));
                        }
                        Err(e) => {
                            eprintln!("decode failed: {e}");
                            std::thread::sleep(Duration::from_millis(100));
                        }
                    }
                } else {
                    Sleep(1);
                }
            }
        }
    }
}

#[cfg(windows)]
fn main() {
    win::run();
}
