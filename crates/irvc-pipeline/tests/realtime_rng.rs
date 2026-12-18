//! Session RNG continuity tests (no models needed).

use irvc_pipeline::config::Params;
use irvc_pipeline::realtime::state::Session;

#[test]
fn session_rng_continues_across_hops() {
    let params = Params::default();
    let mut s = Session::new(&params).expect("session");
    let a = s.draw_rnd(4).expect("draw 1");
    let b = s.draw_rnd(4).expect("draw 2");
    assert_eq!(a.len(), 192 * 4);
    assert_eq!(b.len(), 192 * 4);
    assert_ne!(a, b, "second hop must not repeat the first hop's noise");

    let mut fresh = Session::new(&params).expect("session");
    let first = fresh.draw_rnd(4).expect("first draw");
    assert_eq!(a, first, "first hop equals a fresh seeded stream");

    let mut whole = Session::new(&params).expect("session");
    let both = whole.draw_rnd(8).expect("draw both");
    assert_eq!(&both[..a.len()], &a[..]);
    assert_eq!(&both[a.len()..], &b[..]);
}

#[test]
fn session_seed_changes_draw() {
    let p42 = Params::default();
    let p7 = Params {
        rnd_seed: 7,
        ..Params::default()
    };
    let a = Session::new(&p42).expect("s42").draw_rnd(2).expect("draw");
    let b = Session::new(&p7).expect("s7").draw_rnd(2).expect("draw");
    assert_ne!(a, b);
}
