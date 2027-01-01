use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).expect("path");
    let mut player = oc_player::Player::open(&path).expect("open");
    let t0 = Instant::now();
    let mut n = 0usize;
    let mut dec = 0f64;
    let mut rgba = 0f64;
    let mut last = Instant::now();
    while let Some(frame) = player.next_video_frame().expect("frame") {
        let now = Instant::now();
        dec += (now - last).as_secs_f64() * 1e3;
        let r = Instant::now();
        let _ = frame.to_rgba();
        rgba += r.elapsed().as_secs_f64() * 1e3;
        last = Instant::now();
        n += 1;
    }
    let total = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "{path}: {n} frames, total {total:.1} ms ({:.2} ms/f), decode {:.2} ms/f, rgba {:.2} ms/f",
        total / n as f64,
        dec / n as f64,
        rgba / n as f64
    );
}
