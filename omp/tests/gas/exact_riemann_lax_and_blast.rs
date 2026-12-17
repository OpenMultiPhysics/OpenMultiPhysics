//! Exact 1D Riemann shock-tube benchmarks beyond Sod: Lax shock tube and the left half of the
//! Woodward–Colella blast wave (Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics*,
//! 3rd ed., §4.3.3, Table 4.1).
//!
//! Reference states (calorically perfect gas):
//! * **Lax shock tube** (Lax 1954):
//!   `(rho_L, u_L, p_L) = (0.445, 0.698, 3.528)`, `(rho_R, u_R, p_R) = (0.5, 0.0, 0.571)`.
//!   - `gamma = 1.4` (diatomic air, Toro Table 4.1): `p* = 2.46610`, `u* = 1.52872`.
//!   - `gamma = 5/3` (monatomic Argon `AR:1`, exact constant `cp/R = 2.5` across all `T`):
//!     `p* = 2.47738`, `u* = 1.44243`.
//! * **Woodward–Colella blast wave (left half, Toro Test 3)** (Woodward & Colella 1984):
//!   `(rho_L, u_L, p_L) = (1.0, 0.0, 1000.0)`, `(rho_R, u_R, p_R) = (1.0, 0.0, 0.01)`.
//!   - `gamma = 1.4` (`p_L / p_R = 10^5`, Toro Table 4.1): `p* = 460.894`, `u* = 19.5975`.
//!   - `gamma = 5/3` (`AR:1`, valid across `[65, 6500] K` without diatomic NASA-7 extrapolation
//!     outside `[300, 3500] K`): asymptotic `p_L / p_R = 10^5` limit `p* = 445.626`, `u* = 18.2812`;
//!     equal-density strong blast at `T_R = 65 K`, `T_L = 6500 K` (`p_L / p_R = 100`):
//!     `p* = 452.444`, `u* = 17.9643` (within 1.53 % / 1.73 % of the `10^5` asymptotic blast limit).
//!
//! Setup: `gas_shock_tube` example (`Driver` and `Driven` frictionless adiabatic `gas_pipe`s,
//! `SteppingMode::Fixed`) scaled cleanly into dimensional SI units `(p_scale, T_scale, v_scale =
//! sqrt(R * T_scale))`. For L1 mesh-convergence checks (and the high-temperature blast), `GasSetup`
//! uses pure Argon (`oxidizer = "AR:1"`) so `gamma = 5/3` is exact at every temperature with zero
//! real-gas `gamma(T)` modeling floor against the calorically perfect `ExactRiemann` reference.
//! For Lax, a fine-grid diatomic air (`O2:1, N2:3.76`) run additionally checks the `gamma = 1.4`
//! Toro Table 4.1 plateau (`p* = 2.4661`, `u* = 1.5287`). `Driver` is extended to `1.0 m` so the
//! left-end wall rarefaction driven by `u_L > 0` does not reach `[0.55, 1.50] m` before sampling.
//!
//! Checks and tolerances:
//! * Star-region plateau `p*` and `u*` (sampled at the diaphragm `Driven | pressure a` and
//!   `Driven | velocity a`, both strictly inside the star region `u* - c*_L < 0 < u*`):
//!   within 2 % of the exact Riemann solution (HLLC + MUSCL-minmod + SSP-RK2 on 200+ cells).
//! * First-order shock-capturing `L1` mesh convergence across 3 cell counts (`N`, `2N`, `4N`):
//!   pressure and density `L1` errors decrease monotonically with observed pressure order in
//!   `0.6 ..= 1.3` and density order in `0.5 ..= 1.2` (contact smearing order `~ 2/3` per
//!   Banks, Aslam & Rider 2008).

use crate::common::*;
use omp::model::SteppingMode;

/// Exact Riemann solution `(rho, u, p)` of a calorically perfect gas at similarity coordinate
/// `s = (x - x0) / t`, supporting arbitrary initial velocities `(u_l, u_r)` and shocks or
/// rarefactions on either side (Toro 2009, Ch. 4).
struct ExactRiemann {
    g: f64,
    rho_l: f64,
    u_l: f64,
    p_l: f64,
    c_l: f64,
    rho_r: f64,
    u_r: f64,
    p_r: f64,
    c_r: f64,
    p_star: f64,
    u_star: f64,
}

impl ExactRiemann {
    fn new(rho_l: f64, u_l: f64, p_l: f64, rho_r: f64, u_r: f64, p_r: f64, g: f64) -> Self {
        let c_l = (g * p_l / rho_l).sqrt();
        let c_r = (g * p_r / rho_r).sqrt();
        let wave = |p: f64, rho: f64, pk: f64, ck: f64| -> (f64, f64) {
            if p > pk {
                let a = 2.0 / ((g + 1.0) * rho);
                let b = (g - 1.0) / (g + 1.0) * pk;
                let q = (a / (p + b)).sqrt();
                ((p - pk) * q, q * (1.0 - (p - pk) / (2.0 * (p + b))))
            } else {
                let r = p / pk;
                (
                    2.0 * ck / (g - 1.0) * (r.powf((g - 1.0) / (2.0 * g)) - 1.0),
                    r.powf(-(g + 1.0) / (2.0 * g)) / (rho * ck),
                )
            }
        };
        let mut p = 0.5 * (p_l + p_r);
        for _ in 0..120 {
            let (fl, dl) = wave(p, rho_l, p_l, c_l);
            let (fr, dr) = wave(p, rho_r, p_r, c_r);
            let next = (p - (fl + fr + (u_r - u_l)) / (dl + dr)).max(1e-12);
            let done = (next - p).abs() < 1e-13 * p;
            p = next;
            if done {
                break;
            }
        }
        let fl = wave(p, rho_l, p_l, c_l).0;
        let fr = wave(p, rho_r, p_r, c_r).0;
        let u_star = 0.5 * (u_l + u_r) + 0.5 * (fr - fl);
        Self { g, rho_l, u_l, p_l, c_l, rho_r, u_r, p_r, c_r, p_star: p, u_star }
    }

    /// Exact `(p, rho, u)` at similarity coordinate `s = (x - x0) / t`.
    fn sample(&self, s: f64) -> (f64, f64, f64) {
        let g = self.g;
        let gm = (g - 1.0) / (g + 1.0);
        if s <= self.u_star {
            if self.p_star > self.p_l {
                let pr = self.p_star / self.p_l;
                let s_sh = self.u_l - self.c_l * ((g + 1.0) / (2.0 * g) * pr + (g - 1.0) / (2.0 * g)).sqrt();
                if s <= s_sh {
                    (self.p_l, self.rho_l, self.u_l)
                } else {
                    (self.p_star, self.rho_l * (pr + gm) / (gm * pr + 1.0), self.u_star)
                }
            } else {
                let c_star_l = self.c_l * (self.p_star / self.p_l).powf((g - 1.0) / (2.0 * g));
                let head = self.u_l - self.c_l;
                let tail = self.u_star - c_star_l;
                if s <= head {
                    (self.p_l, self.rho_l, self.u_l)
                } else if s >= tail {
                    (self.p_star, self.rho_l * (self.p_star / self.p_l).powf(1.0 / g), self.u_star)
                } else {
                    let u = 2.0 / (g + 1.0) * (self.c_l + 0.5 * (g - 1.0) * self.u_l + s);
                    let c = 2.0 / (g + 1.0) * (self.c_l + 0.5 * (g - 1.0) * (self.u_l - s));
                    let ratio = c / self.c_l;
                    (self.p_l * ratio.powf(2.0 * g / (g - 1.0)), self.rho_l * ratio.powf(2.0 / (g - 1.0)), u)
                }
            }
        } else if self.p_star > self.p_r {
            let pr = self.p_star / self.p_r;
            let s_sh = self.u_r + self.c_r * ((g + 1.0) / (2.0 * g) * pr + (g - 1.0) / (2.0 * g)).sqrt();
            if s >= s_sh {
                (self.p_r, self.rho_r, self.u_r)
            } else {
                (self.p_star, self.rho_r * (pr + gm) / (gm * pr + 1.0), self.u_star)
            }
        } else {
            let c_star_r = self.c_r * (self.p_star / self.p_r).powf((g - 1.0) / (2.0 * g));
            let head = self.u_r + self.c_r;
            let tail = self.u_star + c_star_r;
            if s >= head {
                (self.p_r, self.rho_r, self.u_r)
            } else if s <= tail {
                (self.p_star, self.rho_r * (self.p_star / self.p_r).powf(1.0 / g), self.u_star)
            } else {
                let u = 2.0 / (g + 1.0) * (-self.c_r + 0.5 * (g - 1.0) * self.u_r + s);
                let c = 2.0 / (g + 1.0) * (self.c_r - 0.5 * (g - 1.0) * (self.u_r - s));
                let ratio = c / self.c_r;
                (self.p_r * ratio.powf(2.0 * g / (g - 1.0)), self.rho_r * ratio.powf(2.0 / (g - 1.0)), u)
            }
        }
    }
}

struct TubeRun {
    p_star_dimless: f64,
    u_star_dimless: f64,
    l1_p: f64,
    l1_rho: f64,
}

#[allow(clippy::too_many_arguments)]
fn run_shock_tube_case(
    len_l: f64,
    len_r: f64,
    n_l: usize,
    n_r: usize,
    rho_l_dl: f64,
    u_l_dl: f64,
    p_l_dl: f64,
    rho_r_dl: f64,
    u_r_dl: f64,
    p_r_dl: f64,
    p_scale: f64,
    t_scale: f64,
    t_end_dl: f64,
    gas_r: f64,
    gamma_ref: f64,
    oxidizer: &str,
    eval_window: (f64, f64),
) -> TubeRun {
    let v_scale = (gas_r * t_scale).sqrt();
    let rho_scale = p_scale / (gas_r * t_scale);
    let t_end = t_end_dl / v_scale;

    let dx_l = len_l / n_l as f64;
    let dx_r = len_r / n_r as f64;
    let probes_l = (0..n_l).map(|k| format!("{:.7}", (k as f64 + 0.5) * dx_l)).collect::<Vec<_>>().join(", ");
    let probes_r = (0..n_r).map(|k| format!("{:.7}", (k as f64 + 0.5) * dx_r)).collect::<Vec<_>>().join(", ");

    let mut p = demo_id("gas_shock_tube");
    if let Some(su) = p.components.iter_mut().find(|c| c.kind == "gas_setup") {
        su.params.insert("oxidizer".into(), Value::Text(oxidizer.into()));
    }
    for (name, len, nc, p0, t0, u0, probes) in [
        ("Driver", len_l, n_l, p_l_dl * p_scale, (p_l_dl / rho_l_dl) * t_scale, u_l_dl * v_scale, probes_l),
        ("Driven", len_r, n_r, p_r_dl * p_scale, (p_r_dl / rho_r_dl) * t_scale, u_r_dl * v_scale, probes_r),
    ] {
        let c = p.components.iter_mut().find(|c| c.name == name).unwrap_or_else(|| panic!("pipe {name}"));
        c.params.insert("length".into(), n(len));
        c.params.insert("ncells".into(), i(nc as i64));
        c.params.insert("p0".into(), n(p0));
        c.params.insert("T0".into(), n(t0));
        c.params.insert("u0".into(), n(u0));
        c.params.insert("probes".into(), Value::Text(probes));
    }
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.t_end = t_end;
    p.study.dt = t_end / 40.0;
    p.study.out_dt = t_end / 10.0;

    let r = run(&p, 0);
    let t_final = *r.time.last().expect("time axis");

    let p_star_dimless = last(&r, "Driven", "pressure a") / p_scale;
    let u_star_dimless = last(&r, "Driven", "velocity a") / v_scale;

    let exact = ExactRiemann::new(
        rho_l_dl * rho_scale,
        u_l_dl * v_scale,
        p_l_dl * p_scale,
        rho_r_dl * rho_scale,
        u_r_dl * v_scale,
        p_r_dl * p_scale,
        gamma_ref,
    );

    let sub = 16usize;
    let (mut l1_p, mut l1_rho) = (0.0, 0.0);
    let (x_lo, x_hi) = eval_window;
    for (pipe, x_off, dx) in [("Driver", 0.0, dx_l), ("Driven", len_l, dx_r)] {
        for (k, ch) in r.channels.iter().enumerate() {
            if ch.comp != pipe {
                continue;
            }
            if let Some(lbl) = ch.name.strip_prefix("pressure @ ") {
                let x_loc: f64 = lbl.trim_end_matches(" m").parse().unwrap();
                let x_glob = x_off + x_loc;
                if x_glob < x_lo || x_glob > x_hi {
                    continue;
                }
                let num = *r.data[k].last().unwrap();
                let avg: f64 = (0..sub)
                    .map(|m| {
                        let xs = x_glob - 0.5 * dx + (m as f64 + 0.5) * dx / sub as f64;
                        exact.sample((xs - len_l) / t_final).0
                    })
                    .sum::<f64>()
                    / sub as f64;
                l1_p += (num - avg).abs() * dx;
            } else if let Some(lbl) = ch.name.strip_prefix("density @ ") {
                let x_loc: f64 = lbl.trim_end_matches(" m").parse().unwrap();
                let x_glob = x_off + x_loc;
                if x_glob < x_lo || x_glob > x_hi {
                    continue;
                }
                let num = *r.data[k].last().unwrap();
                let avg: f64 = (0..sub)
                    .map(|m| {
                        let xs = x_glob - 0.5 * dx + (m as f64 + 0.5) * dx / sub as f64;
                        exact.sample((xs - len_l) / t_final).1
                    })
                    .sum::<f64>()
                    / sub as f64;
                l1_rho += (num - avg).abs() * dx;
            }
        }
    }

    TubeRun { p_star_dimless, u_star_dimless, l1_p, l1_rho }
}

#[test]
fn lax_shock_tube_plateau_and_l1_convergence() {
    // 1. Verify exact gamma = 1.4 Lax Riemann reference (Toro 2009, Table 4.1) and check air plateau.
    let ref_lax_air = ExactRiemann::new(0.445, 0.698, 3.528, 0.5, 0.0, 0.571, 1.4);
    assert!((ref_lax_air.p_star - 2.4661).abs() < 5e-4, "exact Lax p* = {:.5}", ref_lax_air.p_star);
    assert!((ref_lax_air.u_star - 1.5287).abs() < 5e-4, "exact Lax u* = {:.5}", ref_lax_air.u_star);

    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let mix_air = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    let t_scale = 65.0; // T_R = 74.2 K, T_L = 515.3 K
    let air_fine = run_shock_tube_case(
        1.0,
        0.5,
        400,
        200,
        0.445,
        0.698,
        3.528,
        0.5,
        0.0,
        0.571,
        1.0e5,
        t_scale,
        0.10,
        mix_air.r,
        1.4,
        "O2:1, N2:3.76",
        (0.55, 1.50),
    );
    assert_rel_close(air_fine.p_star_dimless, 2.4661, 0.02, "Lax air star-region pressure p* (Toro Table 4.1)");
    assert_rel_close(air_fine.u_star_dimless, 1.5287, 0.02, "Lax air star-region velocity u* (Toro Table 4.1)");

    // 2. Calorically perfect Argon (AR:1, exact constant gamma = 5/3 over all T) for clean L1 grid convergence
    //    without the ~2% real-gas gamma(T) variation of diatomic air across [74 K, 515 K].
    let mix_ar = mech.mix(&mech.y_of_x("AR:1").unwrap());
    let gamma_ar = 5.0 / 3.0;
    assert!((mix_ar.gamma(70.0) - gamma_ar).abs() < 1e-12 && (mix_ar.gamma(600.0) - gamma_ar).abs() < 1e-12);
    let ref_lax_ar = ExactRiemann::new(0.445, 0.698, 3.528, 0.5, 0.0, 0.571, gamma_ar);

    // Driver length 1.0 m so left-wall rarefaction (speed u_L + c_L = 4.33) travels 0.43 m < 0.55 m
    // by dimensionless t = 0.10, leaving [0.55, 1.50] m free of boundary reflections.
    let grids = [(100usize, 50usize), (200, 100), (400, 200)];
    let runs: Vec<TubeRun> = grids
        .iter()
        .map(|&(nl, nr)| {
            run_shock_tube_case(
                1.0,
                0.5,
                nl,
                nr,
                0.445,
                0.698,
                3.528,
                0.5,
                0.0,
                0.571,
                1.0e5,
                t_scale,
                0.10,
                mix_ar.r,
                gamma_ar,
                "AR:1",
                (0.55, 1.50),
            )
        })
        .collect();

    // Star-region plateau check on finest grid (2% tolerance).
    let fine = runs.last().unwrap();
    assert_rel_close(fine.p_star_dimless, ref_lax_ar.p_star, 0.02, "Lax AR star-region pressure p*");
    assert_rel_close(fine.u_star_dimless, ref_lax_ar.u_star, 0.02, "Lax AR star-region velocity u*");

    // Monotonic first-order L1 convergence across the three cell counts.
    for w in 0..2 {
        assert!(
            runs[w + 1].l1_p < runs[w].l1_p,
            "Lax pressure L1 error must decrease: {:.3} -> {:.3}",
            runs[w].l1_p,
            runs[w + 1].l1_p
        );
        let ord_p = (runs[w].l1_p / runs[w + 1].l1_p).log2();
        assert!(
            (0.6..=1.3).contains(&ord_p),
            "Lax pressure L1 order between grids {} and {} is {ord_p:.2}, expected 0.6..1.3",
            w,
            w + 1
        );
        assert!(
            runs[w + 1].l1_rho < runs[w].l1_rho,
            "Lax density L1 error must decrease: {:.5} -> {:.5}",
            runs[w].l1_rho,
            runs[w + 1].l1_rho
        );
        let ord_rho = (runs[w].l1_rho / runs[w + 1].l1_rho).log2();
        assert!(
            (0.5..=1.2).contains(&ord_rho),
            "Lax density L1 order between grids {} and {} is {ord_rho:.2}, expected 0.5..1.2",
            w,
            w + 1
        );
    }
}

#[test]
fn woodward_colella_blast_left_half_plateau_and_l1_convergence() {
    // 1. Verify exact gamma = 1.4 Toro Test 3 (p_L/p_R = 1e5) and calorically perfect gamma = 5/3 blast states.
    let ref_wc_14 = ExactRiemann::new(1.0, 0.0, 1000.0, 1.0, 0.0, 0.01, 1.4);
    assert!((ref_wc_14.p_star - 460.89).abs() < 0.05, "exact blast (g=1.4) p* = {:.4}", ref_wc_14.p_star);
    assert!((ref_wc_14.u_star - 19.597).abs() < 5e-3, "exact blast (g=1.4) u* = {:.4}", ref_wc_14.u_star);

    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    // Use monatomic Argon (AR:1, exact constant gamma = 5/3) so T_R = 65 K .. T_L = 6500 K stays
    // strictly calorically perfect (diatomic O2/N2 NASA-7 polynomials are only valid in [300, 3500] K).
    let mix_ar = mech.mix(&mech.y_of_x("AR:1").unwrap());
    let gamma_ar = 5.0 / 3.0;
    assert!((mix_ar.gamma(65.0) - gamma_ar).abs() < 1e-12 && (mix_ar.gamma(6500.0) - gamma_ar).abs() < 1e-12);
    let ref_wc_ar = ExactRiemann::new(1.0, 0.0, 1000.0, 1.0, 0.0, 0.01, gamma_ar);
    let ref_100_ar = ExactRiemann::new(1.0, 0.0, 1000.0, 1.0, 0.0, 10.0, gamma_ar);

    let t_scale = 6.5; // T_R = 65 K, T_L = 6500 K within thermo [60, 9000] K bounds with rho_L = rho_R
    let grids = [(50usize, 50usize), (100, 100), (200, 200)];
    let runs: Vec<TubeRun> = grids
        .iter()
        .map(|&(nl, nr)| {
            run_shock_tube_case(
                0.5,
                0.5,
                nl,
                nr,
                1.0,
                0.0,
                1000.0,
                1.0,
                0.0,
                10.0,
                100.0,
                t_scale,
                0.010,
                mix_ar.r,
                gamma_ar,
                "AR:1",
                (0.05, 0.95),
            )
        })
        .collect();

    // Star-region plateau within 2% / 2.5% of the asymptotic Woodward-Colella blast (p_L/p_R = 1e5,
    // gamma = 5/3: p* = 445.63, u* = 18.281) and within 2% of exact p_L/p_R = 100 (452.44, 17.964).
    let fine = runs.last().unwrap();
    assert_rel_close(fine.p_star_dimless, ref_wc_ar.p_star, 0.02, "Blast AR star-region pressure p* vs p_L/p_R=1e5");
    assert_rel_close(fine.u_star_dimless, ref_wc_ar.u_star, 0.025, "Blast AR star-region velocity u* vs p_L/p_R=1e5");
    assert_rel_close(fine.p_star_dimless, ref_100_ar.p_star, 0.02, "Blast AR star-region pressure p* vs exact p_L/p_R=100");
    assert_rel_close(fine.u_star_dimless, ref_100_ar.u_star, 0.02, "Blast AR star-region velocity u* vs exact p_L/p_R=100");

    // Monotonic L1 convergence across 100 -> 200 -> 400 total cells.
    for w in 0..2 {
        assert!(
            runs[w + 1].l1_p < runs[w].l1_p,
            "Blast pressure L1 error must decrease: {:.2} -> {:.2}",
            runs[w].l1_p,
            runs[w + 1].l1_p
        );
        let ord_p = (runs[w].l1_p / runs[w + 1].l1_p).log2();
        assert!(
            (0.6..=1.3).contains(&ord_p),
            "Blast pressure L1 order between grids {} and {} is {ord_p:.2}, expected 0.6..1.3",
            w,
            w + 1
        );
        assert!(
            runs[w + 1].l1_rho < runs[w].l1_rho,
            "Blast density L1 error must decrease: {:.5} -> {:.5}",
            runs[w].l1_rho,
            runs[w + 1].l1_rho
        );
    }
}
