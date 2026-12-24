//! A refinement level that follows a moving object (`LEVEL FOLLOW`): the box moves by whole lattice cells when the
//! object has moved at least one cell from its position at `START` (less the shifts made), the fine solution moves
//! with it in place, the newly covered strip is filled from the lattice with the ghost-layer operator (equilibrium
//! plus rescaled non-equilibrium part, Dupuis & Chopard, Phys. Rev. E 67 (2003) 066707; Lagrava et al., J. Comput.
//! Phys. 231 (2012) 4808), and the level's mass bookkeeping carries over.
//!
//! References: Galilean invariance of the momentum exchange (Wen, Zhang, Tu, Wang and Fang, J. Comput. Phys. 266
//! (2014) 161): a body moving with a uniform stream feels no force, a towed body the drag of the same body held in a
//! stream. A shift must not change either: the towed drag on a following level equals that on a level spanning the
//! whole path, block by block.
//!
//! Cases and measured values (protocol client, D2Q9, BGK, FP32, curved-wall links):
//! * Towed: Re = 40, D = 8 cells (16 on the level), 60 D x 16 D box with far-field faces, the cylinder starts at
//!   50 D and travels 30 D at 0.05 (240 shifts). Following box from 3 D ahead to 9 D behind the cylinder, 4 D high;
//!   spanning box [17 D, 59 D). C_D following / spanning: 1.63866 / 1.63778 (re-voxelized every step), 1.63552 /
//!   1.63405 (every 4); fixed cylinder on a level 1.64002. Largest relative difference of the 160-step block means
//!   following / spanning: 8.8e-4 and 1.3e-3. Composite mass change over the run: -1.651 / -1.657 (every step),
//!   -1.607 / -1.615 (every 4), of 6.0e4 (mass leaves through the far-field faces).
//! * Co-moving: cylinder of radius 8 moving at u0 = 0.05 with the fluid in a periodic 512 x 64 box, tau = 0.56, a
//!   following level of 32 x 40 cells, 8 blocks of 600 steps (30 shifts each). Mean force over the last 4 blocks:
//!   3.6e-4 rho u0^2 R (every step), 8.8e-3 (every 4; stale wall distances, as on a fixed level). Mass change per step
//!   9.4e-11 and -9.9e-10 of the total; mass change of the window per shift 2.4e-5 (every step).
//! * Stop: a second, resting cylinder in the path of the following box: the box stops 3 cells from it, the level
//!   stays, and the refinement goes off when the towed cylinder comes within 3 cells of the box face.
//!
//! Tolerances: towed following against spanning and fixed within 1 %; block means within 2 % of the spanning
//! level's; mass change of the following run within 1e-6 of the total of the spanning run's; co-moving force below
//! 1e-3 (every step) and 1e-2 (every 4 steps) rho u0^2 R; mass change below 2e-9 of the total per step and below
//! 1e-3 per shift (every step).
//!
//! Skipped visibly (`OMP-SKIP` line) when no compute device is present; `OMP_REQUIRE_LBM=1` turns the skip into a
//! failure. Run: about 1 min in release mode.

mod common;

use common::*;

/// `LEVEL STATS` reply: (active levels, composite mass, box lower x of level 0, LEVELFOLLOW fields
/// `[active, shifts, dm, dm_last]` of level 0).
struct Stats {
    levels: usize,
    mass: f64,
    x0: i64,
    follow: Option<[f64; 4]>,
}

fn stats(cli: &mut Lbm) -> Stats {
    let reply = cli.send("LEVEL STATS");
    let head = reply.iter().find(|l| l.starts_with("LEVELS ")).expect("LEVELS line");
    let head: Vec<&str> = head.split_whitespace().collect();
    let x0 = reply
        .iter()
        .find(|l| l.starts_with("LEVEL 0 "))
        .map_or(-1, |l| l.split_whitespace().nth(2).expect("x0").parse().expect("x0"));
    let follow = reply.iter().find(|l| l.starts_with("LEVELFOLLOW 0 ")).map(|l| {
        let v: Vec<f64> = l.split_whitespace().skip(3).take(4).map(|t| t.parse().expect("LEVELFOLLOW field")).collect();
        [v[0], v[1], v[2], v[3]]
    });
    Stats { levels: head[1].parse().expect("level count"), mass: head[2].parse().expect("mass"), x0, follow }
}

/// Re = 40 cylinder of 8 cells: (mean C_D over the last 40 %, block series of C_D, composite mass change, end stats).
/// `towed` with `follow`: following box `rel` diameters about the start position; `towed` without: box `rel` as
/// well (the spanning box); fixed: cylinder at 26 D in a stream.
fn drag(towed: bool, follow: bool, revox: u32, rel: [i64; 2]) -> (f64, Vec<f64>, f64, Stats) {
    let (d, re, u) = (8_i64, 40.0_f64, 0.05_f64);
    let (h, l) = (16 * d, 60 * d);
    let nu_f = u * (2 * d) as f64 / re;
    let tau = 0.5 * (3.0 * nu_f + 0.5 + 0.5);
    let nu = (tau - 0.5) / 3.0;
    let t_end = (30 * d) as u64 * 20;
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT {l} {h} 1 {nu:.9e} 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb=1"));
    let uin = if towed { 0.0 } else { u };
    for f in ["x0", "x1", "y0", "y1"] {
        cli.send(&format!("BOUNDARY {f} farfield {uin:e} 0 0 1 1"));
    }
    let x0 = if towed { (l - 10 * d) as f64 } else { 26.0 * d as f64 };
    let y0 = h as f64 / 2.0 + 0.3;
    let vx = if towed { -u } else { 0.0 };
    cli.send_header_payload("OBJECT 0 poly 0", "POLY 256", &circle_poly(d as f64 / 2.0, 256));
    cli.send(&format!("POSE 0 {x0} {y0} 0.5 1 0 0 0 {vx:e} 0 0 0 0 0"));
    let xc = x0.round() as i64;
    cli.send(&format!("LEVEL {} {} 0 {} {} 1", xc + rel[0] * d, h / 2 - 2 * d, xc + rel[1] * d, h / 2 + 2 * d));
    if follow {
        cli.send("LEVEL FOLLOW 0");
    }
    if !towed {
        cli.send(&format!("INITFLOW {u:e} 0 0 1"));
    }
    cli.send("START");
    let m0 = stats(&mut cli).mass;
    let block = 160;
    let (mut done, mut s, mut ns, mut cds) = (0_u64, 0.0, 0_u64, Vec::new());
    while done < t_end {
        let k = block.min(t_end - done);
        if towed {
            cli.send(&format!("POSE 0 {} {y0} 0.5 1 0 0 0 {vx:e} 0 0 0 0 0", x0 + vx * done as f64));
        }
        let fx = force(&cli.send(&format!("STEP {k} {revox} 0")), 0)[0];
        done += k;
        cds.push(2.0 * fx.abs() / (u * u * d as f64));
        if done as f64 > 0.6 * t_end as f64 {
            s += fx * k as f64;
            ns += k;
        }
    }
    let st = stats(&mut cli);
    cli.quit();
    (2.0 * (s / ns as f64).abs() / (u * u * d as f64), cds, st.mass - m0, st)
}

#[test]
fn refine_following_level_towed_matches_spanning_level() {
    if !require_device("refine_following_level_towed_matches_spanning_level") {
        return;
    }
    let (fixed, _, _, st) = drag(false, false, 4, [-3, 9]);
    assert_eq!(st.levels, 1, "the level went off with the fixed cylinder");
    for revox in [1, 4] {
        let (cf, bf, mf, sf) = drag(true, true, revox, [-3, 9]);
        let (cs, bs, ms, ss) = drag(true, false, revox, [-33, 9]);
        let dev = bf.iter().zip(&bs).map(|(a, b)| (a / b - 1.0).abs()).fold(0.0, f64::max);
        let f = sf.follow.expect("LEVELFOLLOW line of the following level");
        eprintln!(
            "towed Re 40 (re-voxelized every {revox}): C_D following {cf:.5}, spanning {cs:.5}, fixed {fixed:.5}; \
             largest block difference {dev:.2e}; mass change {mf:.4} / {ms:.4}; {} shifts, window dm {:.2e}",
            f[1], f[2]
        );
        assert_eq!((sf.levels, ss.levels), (1, 1), "a level went off (re-voxelized every {revox})");
        assert_eq!(f[0], 1.0, "the level stopped following (re-voxelized every {revox})");
        assert!(f[1] >= 230.0, "only {} shifts over 30 D of travel", f[1]);
        assert!((cf / cs - 1.0).abs() < 0.01, "following C_D {cf:.5} against spanning {cs:.5}");
        assert!((cf / fixed - 1.0).abs() < 0.01, "following C_D {cf:.5} against fixed {fixed:.5}");
        assert!(dev < 0.02, "a block mean of the following run differs by {dev:.2e} from the spanning run's");
        assert!((mf - ms).abs() < 1e-6 * 6.0e4, "mass change {mf:.4} following against {ms:.4} spanning");
    }
}

/// Cylinder moving with the fluid on a following level: (mean force over the last half in rho u0^2 R, mass change
/// per step relative to the total over the last half, end stats).
fn co_moving(revox: u32) -> (f64, f64, Stats) {
    let (r, n, u0, tau) = (8.0_f64, 512_usize, 0.05_f64, 0.56_f64);
    let nu = (tau - 0.5) / 3.0;
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT {n} 64 1 {nu:.6e} 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb=1"));
    for f in ["x0", "x1", "y0", "y1"] {
        cli.send(&format!("BOUNDARY {f} periodic 0 0 0 1 1"));
    }
    let x = 40.17_f64;
    cli.send_header_payload("OBJECT 0 poly 0", "POLY 256", &circle_poly(r, 256));
    cli.send(&format!("POSE 0 {x} 32.41 0.5 1 0 0 0 {u0:e} 0 0 0 0 0"));
    cli.send(&format!("INITFLOW {u0:e} 0 0 1"));
    cli.send(&format!("LEVEL {} 12 0 {} 52 1", x as i64 - 16, x as i64 + 16));
    cli.send("LEVEL FOLLOW 0");
    cli.send("START");
    // 600 steps move the cylinder by 30 cells: the blocks end at the same sub-cell phase
    let (blocks, block) = (8, 600);
    let mut fx = Vec::new();
    let mut m_half = 0.0;
    for b in 0..blocks {
        fx.push(force(&cli.send(&format!("STEP {block} {revox} 0")), 0)[0]);
        if b + 1 == blocks / 2 {
            m_half = stats(&mut cli).mass;
        }
    }
    let st = stats(&mut cli);
    cli.quit();
    let h = blocks / 2;
    let f = fx[h..].iter().sum::<f64>() / h as f64 / (u0 * u0 * r);
    (f, (st.mass - m_half) / (h * block) as f64 / st.mass, st)
}

#[test]
fn refine_following_level_co_moving_cylinder_feels_no_force() {
    if !require_device("refine_following_level_co_moving_cylinder_feels_no_force") {
        return;
    }
    for (revox, tol) in [(1, 1e-3), (4, 1e-2)] {
        let (f, dm, st) = co_moving(revox);
        let fl = st.follow.expect("LEVELFOLLOW line of the following level");
        eprintln!(
            "co-moving on a following level (re-voxelized every {revox}): F = {f:.3e} rho u0^2 R, mass {dm:.2e} per \
             step, {} shifts, window dm {:.2e} ({:.2e} per shift)",
            fl[1],
            fl[2],
            fl[2] / fl[1]
        );
        assert_eq!(st.levels, 1, "the level went off (re-voxelized every {revox})");
        assert_eq!(fl[0], 1.0, "the level stopped following (re-voxelized every {revox})");
        assert!(fl[1] >= 230.0, "only {} shifts over 240 cells of travel", fl[1]);
        assert!(f.abs() < tol, "co-moving force {f:.3e} rho u0^2 R (re-voxelized every {revox}), limit {tol:e}");
        assert!(dm.abs() < 2e-9, "mass change {dm:.2e} of the total per step (re-voxelized every {revox})");
        if revox == 1 {
            assert!((fl[2] / fl[1]).abs() < 1e-3, "window mass change {:.2e} per shift", fl[2] / fl[1]);
        }
    }
}

#[test]
fn refine_following_level_refusals_and_stop() {
    if !require_device("refine_following_level_refusals_and_stop") {
        return;
    }
    let d = 8.0_f64;
    let nu = (0.5 * (3.0 * 0.05 * 16.0 / 40.0 + 1.0) - 0.5) / 3.0;
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT 480 128 1 {nu:.9e} 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0 ibb=1"));
    for f in ["x0", "x1", "y0", "y1"] {
        cli.send(&format!("BOUNDARY {f} farfield 0 0 0 1 1"));
    }
    assert!(cli.send_err("LEVEL FOLLOW 0").contains("no LEVEL box requested"));
    cli.send("LEVEL 376 48 0 472 80 1");
    assert!(cli.send_err("LEVEL FOLLOW 0").contains("object 0 is not defined"));
    assert!(cli.send_err("LEVEL FOLLOW x").contains("is not an object id"));
    assert!(cli.send_err("LEVEL FOLLOW").contains("expects 1 argument"));
    cli.send_header_payload("OBJECT 0 poly 0", "POLY 256", &circle_poly(d / 2.0, 256));
    cli.send_header_payload("OBJECT 1 poly 0", "POLY 64", &circle_poly(3.0, 64));
    cli.send("POSE 0 400 64.3 0.5 1 0 0 0 -0.05 0 0 0 0 0");
    cli.send("POSE 1 420 64.3 0.5 1 0 0 0 0 0 0 0 0 0");
    assert_eq!(
        cli.send_err("LEVEL FOLLOW 0"),
        "ERR LEVEL FOLLOW: object 1 lies in the level box (a following level holds only the object it follows)"
    );
    // the second cylinder now rests in the path of the box: x in [197, 203]
    cli.send("POSE 1 200 64.3 0.5 1 0 0 0 0 0 0 0 0 0");
    cli.send("LEVEL FOLLOW 0");
    cli.send("START");
    let (mut stopped, mut off) = (None, None);
    for k in 1..=30_u64 {
        cli.send("STEP 200 4 0");
        let st = stats(&mut cli);
        if stopped.is_none() && st.follow.is_some_and(|f| f[0] == 0.0) {
            stopped = Some((k * 200, st.x0));
        }
        if st.levels == 0 {
            off = Some(k * 200);
            break;
        }
    }
    cli.quit();
    let (t_stop, x_stop) = stopped.expect("the level never stopped following");
    let t_off = off.expect("the refinement never went off after the level stopped following");
    eprintln!("following stopped by step {t_stop} with the box at x0 = {x_stop}; refinement off by step {t_off}");
    assert!(x_stop >= 206, "the box came to x0 = {x_stop}, within 3 cells of the resting cylinder (x <= 203)");
    assert!(x_stop <= 208, "the box stopped at x0 = {x_stop}, more than one cell before the 3-cell margin");
    assert!(t_off > t_stop, "the refinement went off (step {t_off}) before the level stopped following");
}
