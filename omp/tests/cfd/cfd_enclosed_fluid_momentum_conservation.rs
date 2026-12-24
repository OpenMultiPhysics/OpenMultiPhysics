//! Momentum of a free immersed-boundary body and the fluid outside it in a closed box (2D lattice, `omp-lbm` helper
//! driven directly over its protocol; enclosed-fluid momentum as Kempe & Fröhlich 2012, JCP 231:3663): a neutrally buoyant cylinder
//! (R = 6 cells, closed marker set, mode 4) starts at 0.05 cells per LBM step in fluid at rest (ν = 0.02) in a 96 × 96
//! box that is periodic on all faces, coupled with the loads of the CFD domain: the structure gets the marker force
//! of the call as an impulse (IBMT × n, spread over the study step) plus the change of the enclosed fluid's momentum
//! from `omp::cfd::coupling::enclosed_impulse` (J = P₁ − P₁' of the previous call). With a study step of 3.3 LBM steps
//! (calls alternate between 3 and 4 steps), staggered and with three strong-coupling sub-iterations (SAVE / RESTORE,
//! the previous enclosed state returned with the lattice), Π = m_s·v + M_pool − P_enc must stay constant: no external
//! force acts on body + fluid, and the enclosed fluid is part of neither (the markers force it to move with the body).
//! The last case starts the cylinder at x = 92 moving along +x: it straddles the periodic x faces for the whole run and
//! its center crosses them (≈ 9 cells travelled), so the forcing and the enclosed-fluid sums wrap across the faces as
//! the lattice streams; its enclosed volume Σφ must stay that of the interior runs.
//!
//! Measured over 300 calls (interior cases): |ΔΠ|/Π ≤ 1.3e-5 (staggered and strong), the single-precision sum of the
//! marker forces on the device (the lattice's momentum change differs from −IBMT·n by 2.6e-7 per call on impulses of
//! 0.3); enclosed volume 112.52 … 112.85 cells (πR² = 113.1). Before the fix (mean force IBMT + (P₁ − P₀)/n held over
//! the study step): 2e-4 with whole LBM steps per study step (the dropped P₀ − P₁'), 1.5e-2 staggered and 2.8e-2 strong
//! at 3.3 steps per study step (a held mean over calls of 3 and 4 steps). Without returning the enclosed state at
//! RESTORE: 0.35. Before the periodic wrap of the helper's marker stencils and enclosed-fluid box, a straddling body
//! lost the markers and the enclosed cells beyond the face (enclosed volume → 0 as it crossed). The crossing case is
//! the interior one translated by a whole box length on part of its stencil, so the same values are expected.
//! Tolerances: 1e-4 on Π (ten times the round-off, half the smallest error before); the enclosed volume varies by less
//! than 1 cell over the run and stays within 111 … 114 cells (the diffuse inside fraction changes it by 0.3 as the
//! markers move across the cells). Skipped without `omp-lbm` or a compute device.

use crate::common::*;
use omp::cfd::coupling::enclosed_impulse;
use omp::cfd::helper::Helper;
use std::f64::consts::PI;
use std::time::Duration;

const T: Duration = Duration::from_secs(60);

/// Marker payload of a circle of radius r at c moving with velocity u (x, y, z, u, v, w, area, normal).
fn markers(r: f64, c: [f64; 2], u: [f64; 2]) -> (usize, Vec<f32>) {
    let n = (2.0 * PI * r / 0.7) as usize + 1;
    let a = 2.0 * PI * r / n as f64;
    let mut pay = Vec::with_capacity(10 * n);
    for k in 0..n {
        let th = 2.0 * PI * (k as f64 + 0.5) / n as f64;
        let (co, si) = (th.cos(), th.sin());
        pay.extend_from_slice(&[
            (c[0] + r * co) as f32,
            (c[1] + r * si) as f32,
            0.5,
            u[0] as f32,
            u[1] as f32,
            0.0,
            a as f32,
            co as f32,
            si as f32,
            0.0,
        ]);
    }
    (n, pay)
}

fn nums(f: &[&str]) -> Vec<f64> {
    f[1..].iter().map(|x| x.parse::<f64>().unwrap()).collect()
}

/// Relative change of Π and the range of the enclosed volume over `calls` study steps of `dts` LBM steps, `kmax`
/// coupling iterations; the body starts at `c0` and moves along axis `ax` (0: x, 1: y).
fn drift(dts: f64, kmax: usize, calls: usize, c0: [f64; 2], ax: usize) -> (f64, f64, f64) {
    let (nl, r, nu, v0) = (96u32, 6.0f64, 0.02f64, 0.05f64);
    let (mut h, _) = Helper::spawn_lbm().unwrap();
    h.call(&format!("INIT {nl} {nl} 1 {nu:e} 0 0 0 0 0 -1"), None, T).unwrap();
    h.call("IBMCFG 2 2", None, T).unwrap();
    h.call("START", None, T).unwrap();
    let m = PI * r * r; // neutrally buoyant, lattice density 1
    let (mut c, mut v) = (c0, v0);
    let dir = |s: f64| if ax == 0 { [s, 0.0] } else { [0.0, s] };
    // the marker set exists before the first SAVE (as the domain places its objects before the first strongly coupled
    // step): RESTORE refuses sets added after the SAVE
    let (nm, pay) = markers(r, c, dir(v));
    h.call(&format!("IBM 0 {nm} {:e} {:e} 0.5 {:e} {:e} 0 0 0 0 4", c[0], c[1], dir(v)[0], dir(v)[1]), Some(&pay), T)
        .unwrap();
    let (mut steps, mut t) = (0u64, 0.0f64);
    let mut prev = None;
    let (mut pi0, mut pi) = (None, 0.0);
    let (mut v_lo, mut v_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for _ in 0..calls {
        let target = (t + dts).round() as u64;
        let n = target - steps;
        if kmax > 1 {
            h.call("SAVE", None, T).unwrap();
        }
        let saved = prev;
        let (mut x, mut vt, mut p1) = (v, v, 0.0);
        for it in 0..kmax {
            if it > 0 {
                h.call("RESTORE", None, T).unwrap();
                prev = saved;
            }
            let (nm, pay) = markers(r, c, dir(x));
            let u = dir(x);
            h.call(&format!("IBM 0 {nm} {:e} {:e} 0.5 {:e} {:e} 0 0 0 0 4", c[0], c[1], u[0], u[1]), Some(&pay), T)
                .unwrap();
            let rep = h.call(&format!("STEP {n} 1 0"), None, T).unwrap();
            let f = nums(&rep.first("IBMT").expect("IBMT reply"));
            let e: [f64; 13] = nums(&rep.first("IBMP").expect("IBMP reply (helper without the enclosed fluid)"))[..13]
                .try_into()
                .unwrap();
            // the loads of the domain: impulse form (k_mom = n·Δt_LBM/Δt) and the enclosed-fluid impulse over Δt
            let (jp, _) = enclosed_impulse(&mut prev, &e, [c[0], c[1], 0.5], [u[0], u[1], 0.0], n as f64);
            let fa = f[ax] * n as f64 / dts + jp[ax] / dts;
            vt = v + fa * dts / m;
            p1 = e[7 + ax];
            if it + 1 == kmax {
                v_lo = v_lo.min(e[0]);
                v_hi = v_hi.max(e[0]);
            }
            x = if it + 1 < kmax { 0.5 * (x + vt) } else { vt };
        }
        v = vt;
        steps = target;
        t += dts;
        c[ax] += v * dts;
        let b = cfd_budget(&mut h);
        pi = m * v + b[5 + ax] - p1;
        pi0.get_or_insert(pi);
    }
    let pi0 = pi0.unwrap();
    ((pi - pi0) / pi0, v_lo, v_hi)
}

#[test]
fn enclosed_fluid_body_and_outer_fluid_keep_their_momentum() {
    if !crate::common::require_lbm() {
        return;
    }
    let mid = [48.0, 48.0];
    let cases = [
        ("whole LBM steps, staggered", 3.0, 1, mid, 1),
        ("3.3 LBM steps, staggered", 3.3, 1, mid, 1),
        ("3.3 LBM steps, strong (3 iterations)", 3.3, 3, mid, 1),
        ("3.3 LBM steps, staggered, across the periodic x faces", 3.3, 1, [92.0, 48.0], 0),
    ];
    for (label, dts, kmax, c0, ax) in cases {
        let (d, v_lo, v_hi) = drift(dts, kmax, 300, c0, ax);
        eprintln!(
            "{label}: momentum of body + outer fluid changed by {d:+.2e} of the initial, enclosed volume {v_lo:.3} … {v_hi:.3} cells"
        );
        assert_abs_below(
            d,
            0.0,
            1e-4,
            &format!("{label}: momentum of body + outer fluid vs initial (round-off ≈ 1e-5)"),
        );
        assert!(
            v_hi - v_lo < 1.0 && v_lo > 111.0 && v_hi < 114.0,
            "{label}: enclosed volume {v_lo} … {v_hi} cells, expected ≈ 112.5 … 112.9 (πR² = 113.1)"
        );
    }
}
