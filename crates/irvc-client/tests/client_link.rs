//! Link contract: framed send with wall-clock pacing, receive loop, and an
//! explicit error when the server closes mid-stream.

use std::net::TcpListener;
use std::thread;
use std::time::{Duration, Instant};

use irvc_client::link::{Link, recv_loop};
use irvc_pipeline::realtime::frame;

#[test]
fn send_block_paces_and_frames_arrive_in_order() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr").to_string();
    let srv = thread::spawn(move || {
        let (mut s, _) = listener.accept().expect("accept");
        let mut got = Vec::new();
        while let Ok(Some(f)) = frame::read_frame(&mut s) {
            if f.samples.is_empty() {
                break;
            }
            got.push(f);
        }
        got
    });
    let mut link = Link::connect(&addr, 1, 40000, 50).expect("connect");
    let block = vec![0.25f32; 2000];
    let t0 = Instant::now();
    for _ in 0..4 {
        link.send_block(&block).expect("send");
    }
    link.finish().expect("finish");
    let elapsed = t0.elapsed();
    let frames = srv.join().expect("join");
    assert_eq!(frames.len(), 4, "four full frames before the terminator");
    for (k, f) in frames.iter().enumerate() {
        assert_eq!(f.stream_id, 1);
        assert_eq!(f.seq as usize, k);
        assert_eq!(f.sample_rate, 40000);
        assert_eq!(f.samples.len(), 2000);
        assert!((f.samples[0] - 0.25).abs() < 1e-3);
    }
    // 4 blocks paced at 50 ms: the 4th send waits ~150 ms.
    assert!(
        elapsed >= Duration::from_millis(120),
        "pacing missing: elapsed {elapsed:?}"
    );
}

#[test]
fn recv_loop_returns_frames_and_stops_on_eof() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let srv = thread::spawn(move || {
        let (mut s, _) = listener.accept().expect("accept");
        frame::write_frame(&mut s, 3, 0, 40000, &[0.1, 0.2]).expect("f0");
        frame::write_frame(&mut s, 3, 1, 40000, &[0.3]).expect("f1");
    });
    let mut stream = std::net::TcpStream::connect(addr).expect("connect");
    let mut frames = Vec::new();
    recv_loop(&mut stream, |f| {
        frames.push(f);
        Ok(())
    })
    .expect("recv");
    srv.join().expect("join");
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[1].seq, 1);
    assert_eq!(frames[1].samples.len(), 1);
    assert!((frames[1].samples[0] - 0.3).abs() < 1e-3);
}

#[test]
fn connect_retries_until_server_accepts() {
    // Reserve an ephemeral port, then bind it only after the client has
    // started retrying (simulates a client started before `serve` listens).
    let probe = TcpListener::bind("127.0.0.1:0").expect("probe bind");
    let addr = probe.local_addr().expect("addr").to_string();
    drop(probe);
    let addr2 = addr.clone();
    let srv = thread::spawn(move || {
        thread::sleep(Duration::from_millis(250));
        let listener = TcpListener::bind(&addr2).expect("rebind");
        let (_s, _) = listener.accept().expect("accept");
    });
    let link = Link::connect(&addr, 1, 40000, 50).expect("connect retries until listener up");
    assert_eq!(link.sent(), 0);
    srv.join().expect("join");
}

#[test]
fn server_close_is_error() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr").to_string();
    let srv = thread::spawn(move || {
        let (s, _) = listener.accept().expect("accept");
        drop(s);
    });
    let mut link = Link::connect(&addr, 1, 40000, 50).expect("connect");
    thread::sleep(Duration::from_millis(50));
    srv.join().expect("join");
    // Finishing after the peer closed must surface an error, not succeed.
    let res = link.send_block(&[0.0; 2000]).and_then(|_| link.finish());
    assert!(res.is_err(), "send to a closed server must fail");
}
