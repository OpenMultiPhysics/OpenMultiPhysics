//! Lattice Boltzmann vortex shedding past a circular cylinder at Re = 100 (`omp-lbm`): Strouhal number and mean drag
//! coefficient of the 2D lattice (D2Q9, example `cfd_cylinder_2d`: D = 10 mm, U = 0.15 m/s, 40 D × 16 D tunnel with
//! fixed free-stream faces, 1/16 blockage) and of the 3D lattice (D3Q27, periodic span of half a diameter).
//!
//! Reference. The cylinder is confined by the tunnel (fixed free-stream faces at D/H = 1/16), so the unconfined values of
//! the literature do not apply to it directly; the tests therefore have four legs.
//! 1. Grid convergence at this blockage (`grid_convergence_with_precise_walls`): 16, 24 and 32 cells per diameter with
//!    interpolated walls, each over 10 s; St from the upward zero crossings of the lift after t = 4 s, C_d averaged over
//!    the whole shedding cycles between the first and the last of them (14 cycles). A 48-cell run, made once and too slow
//!    for a test (29 s), agrees with the 32-cell one. The values are
//!      cells/D          16       24       32       48
//!      St             0.1689   0.1699   0.1700   0.1699   (0.1700 is taken as the grid-converged value)
//!      mean C_d       1.4176   1.4122   1.4084   1.4033   (second-order Richardson from 24 and 32: 1.404)
//!    so the grid-converged reference is St = 0.1700 and C_d = 1.405 (the 32-cell value; the spread among the 32/48-cell
//!    values and the choice of the averaging window is 0.4 %). This is a self-convergence reference, not a literature
//!    value: no published value exists for these boundaries at this blockage (see 2.).
//! 2. Literature, unconfined (`unconfined_cylinder_matches_the_literature`): Behr, Hastreiter, Mittal and Tezduyar,
//!    Comput. Methods Appl. Mech. Eng. 123 (1995) 309-316, Tables 3 and 4, computed Re = 100 shedding with two finite
//!    element formulations for lateral boundaries (symmetry planes) a distance A apart, A = 9, 12.5, 16, 24 and 32 D:
//!      A/D       9               16              24              32
//!      St      0.1711 / 0.1739  0.1641 / 0.1672  0.1624 / 0.1661  0.1624 / 0.1661
//!      C_d     1.4552 / 1.4732  1.3836 / 1.4030  1.3721 / 1.3917  1.3698 / 1.3894   (formulation 1 / formulation 2)
//!    A = 24 D and A = 32 D agree to better than 0.2 %, so the last pair is the unconfined result of those formulations:
//!    St in [0.1624, 0.1661], C_d in [1.3698, 1.3894]. The test runs the same cylinder in a tunnel 64 D high (24 cells/D)
//!    and compares with that band widened by 1.5 % (the residual confinement of the fixed free-stream faces at 64 D,
//!    0.2-0.3 % in St and C_d between 32 D and 64 D at 16 cells/D; the discretization error of 24 cells/D, 0.1 % in St
//!    and 0.3 % in C_d against 32 cells; and the 0.3 % that the averaging window moves C_d). Observed with the default refinement box
//!    (48 cells/D at the cylinder): St 0.1667 (+0.4 % above the upper end of the band), C_d 1.3745 (inside it); without
//!    the box 0.1677 and 1.3904. The paper's A = 16 D row is the same blockage as the
//!    example, but with symmetry planes instead of fixed free-stream faces (a stronger constraint on the flow), and it
//!    sits 1.6-3.5 % (St) and 0.1-1.5 % (C_d) below the converged values of leg 1 (the two formulations); it is printed
//!    (`measure`), not asserted.
//! 3. Staircase walls (`staircase_walls_converge_to_the_same_values_at_first_order`): with `precise_walls` off the
//!    half-way bounce-back wall is first order: the error against the leg-1 reference falls with the resolution
//!    (St -1.6 / -1.0 / -0.6 %, C_d +3.5 / +2.7 / +1.5 % at 16 / 24 / 32 cells/D, observed) and is about four times that of
//!    the interpolated wall at 16 cells/D in C_d (+0.9 %).
//! 4. Grid refinement (`refinement_box_matches_the_lattice_twice_as_fine`): the example as it is, with its default
//!    box of half the cell size around the cylinder (32 x 33 base cells), gives the values of 32 cells/D everywhere
//!    (St 0.1698 against 0.1700, C_d 1.4078 against 1.4084) with 1.03 times the cells of the 16-cell lattice. Legs 1 and
//!    3 study the base lattice and run with grid refinement off.
//! The D3Q27 test (`d3q27_lattice_with_periodic_span_matches_the_2d_lattice`) runs the same box (24 D x 16 D, cylinder
//! 6 D from the inlet, 16 cells/D) on the 3D lattice with a periodic span of half a diameter and on the 2D lattice. The
//! flow is two dimensional at Re = 100, so the two lattices must agree. Observed: St 0.17356 against 0.17359 and C_d
//! 1.47000 against 1.46987 (1e-4 apart); the limits are 0.3 % in both. Three things have to hold for that, and each one
//! alone moves a value by 0.4 to 4 %: the same box (6 D instead of the example's 10 D upstream raises St by 2.8 % and
//! C_d by 3.7 % at this resolution on both lattices; the last assertion checks the sign against the references), no
//! subgrid viscosity (the cell Reynolds number is about 6, where the automatic setting leaves the model off
//! on the 3D lattice as well; with it St falls by 0.4 % and C_d rises by 0.5 %), and a cylinder surface tessellated
//! finer than the lattice (a 48-sided prism moves C_d by up to 0.7 % with its orientation).
//! Skipped when `omp-lbm` is not installed or finds no compute device.

use crate::common::*;

const D2: f64 = 0.01;
const U2: f64 = 0.15;
/// Grid-converged Strouhal number and mean drag coefficient of the 2D lattice at D/H = 1/16 (leg 1).
const ST_REF: f64 = 0.1700;
const CD_REF: f64 = 1.405;

/// Strouhal number and cycle-averaged drag coefficient of a shedding run.
struct Shedding {
    st: f64,
    cd: f64,
    cycles: usize,
}

/// St = D / (T U) from the mean spacing of the upward crossings of the mean lift after `t_start`, and C_d averaged
/// (trapezoid rule on the output samples) from the first to the last of those crossings, i.e. over whole cycles only.
fn shedding(r: &CaseResult, lift_ch: &str, d: f64, u_inf: f64, t_start: f64) -> Shedding {
    assert!(r.error.is_none(), "{:?}", r.error);
    let lift = channel(r, "Cylinder", lift_ch);
    let cd = channel(r, "Cylinder", "drag coefficient C_d");
    let k0 = r.time.iter().position(|t| *t > t_start).unwrap();
    let (t, y, c) = (&r.time[k0..], &lift[k0..], &cd[k0..]);
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let mut up = Vec::new();
    for k in 1..y.len() {
        if y[k - 1] - mean < 0.0 && y[k] - mean >= 0.0 {
            up.push(t[k - 1] + (t[k] - t[k - 1]) * (mean - y[k - 1]) / (y[k] - y[k - 1]));
        }
    }
    assert!(up.len() >= 4, "too few oscillations ({} upward crossings)", up.len());
    let cycles = up.len() - 1;
    let period = (up[cycles] - up[0]) / cycles as f64;
    let (ta, tb) = (up[0], up[cycles]);
    let idx: Vec<usize> = (0..t.len()).filter(|&k| t[k] >= ta && t[k] <= tb).collect();
    let integral: f64 = idx.windows(2).map(|w| 0.5 * (c[w[0]] + c[w[1]]) * (t[w[1]] - t[w[0]])).sum();
    let cd_mean = integral / (t[*idx.last().unwrap()] - t[idx[0]]);
    Shedding { st: d / (period * u_inf), cd: cd_mean, cycles }
}

/// The example `cfd_cylinder_2d` (D2Q9, 40 D × 16 D, 16 cells/D) at `cells_per_d` cells per diameter, run for 10 s.
/// `refine` is the domain's grid refinement (the example's default is on: a box of half the cell size around the
/// cylinder); the legs that study the base lattice switch it off.
fn example_2d(cells_per_d: i64, precise: bool, refine: bool) -> CaseResult {
    let mut p = demo_id("cfd_cylinder_2d");
    set_attr(&mut p, "cfd_domain", "cells", i(40 * cells_per_d)); // 0.4 m / dx
    set_attr(&mut p, "cfd_domain", "frame_px", i(32));
    set_attr(&mut p, "cfd_domain", "precise_walls", b(precise));
    set_attr(&mut p, "cfd_domain", "refine", b(refine));
    p.study.t_end = 10.0;
    run(&p, 0)
}

fn links(r: &CaseResult) -> Option<f64> {
    r.channels.iter().position(|c| c.comp == "Wind tunnel" && c.name == "precise wall links").map(|k| *r.data[k].last().unwrap())
}

fn report(label: &str, s: &Shedding) {
    measure(&format!("{label}_strouhal"), s.st, ST_REF);
    measure(&format!("{label}_mean_cd"), s.cd, CD_REF);
}

#[test]
fn grid_convergence_with_precise_walls() {
    if !crate::common::require_lbm() {
        return;
    }
    let runs: Vec<(i64, CaseResult)> = [16, 24, 32].iter().map(|&n| (n, example_2d(n, true, false))).collect();
    let res: Vec<Shedding> = runs.iter().map(|(_, r)| shedding(r, "lift", D2, U2, 4.0)).collect();
    for ((n, r), s) in runs.iter().zip(&res) {
        report(&format!("precise_{n}_cells_per_d"), s);
        // the default of the example: interpolated walls everywhere on the cylinder, no fallback to half-way walls
        let l = links(r).expect("precise wall links channel");
        assert!(l > 100.0, "{n} cells/D: {l} precise wall links");
        assert!(s.cycles >= 10, "{n} cells/D: only {} shedding cycles in the window", s.cycles);
    }
    let (s16, s24, s32) = (&res[0], &res[1], &res[2]);

    // Leg 1: the grid-converged reference (St 0.1700, C_d 1.405), tolerances from the observed errors:
    //   16 cells/D: St -0.65 %, C_d +0.9 %;  24: -0.05 %, +0.5 %;  32: -0.02 %, +0.2 %  (window dependence of C_d 0.3 %).
    // Behr et al. (1995), A = 16 D with symmetry planes (two formulations), for the record: St 0.1641 / 0.1672, C_d 1.3836 / 1.4030
    measure("behr_a16_formulation1_strouhal", s32.st, 0.1641);
    measure("behr_a16_formulation2_strouhal", s32.st, 0.1672);
    measure("behr_a16_formulation1_mean_cd", s32.cd, 1.3836);
    measure("behr_a16_formulation2_mean_cd", s32.cd, 1.4030);
    assert_rel_below(s16.st, ST_REF, 0.015, "St at 16 cells/D vs grid-converged");
    assert_rel_below(s24.st, ST_REF, 0.010, "St at 24 cells/D vs grid-converged");
    assert_rel_below(s32.st, ST_REF, 0.010, "St at 32 cells/D vs grid-converged");
    assert_rel_below(s16.cd, CD_REF, 0.02, "mean C_d at 16 cells/D vs grid-converged");
    assert_rel_below(s24.cd, CD_REF, 0.015, "mean C_d at 24 cells/D vs grid-converged");
    assert_rel_below(s32.cd, CD_REF, 0.015, "mean C_d at 32 cells/D vs grid-converged");
    // the error falls with the resolution (observed |16-32| St 0.0011, C_d 0.0092; |24-32| St 0.0001, C_d 0.0038)
    assert!((s24.st - s32.st).abs() < (s16.st - s32.st).abs(), "St: {} {} {}", s16.st, s24.st, s32.st);
    assert!((s24.cd - s32.cd).abs() < (s16.cd - s32.cd).abs(), "C_d: {} {} {}", s16.cd, s24.cd, s32.cd);
}

#[test]
fn refinement_box_matches_the_lattice_twice_as_fine() {
    if !crate::common::require_lbm() {
        return;
    }
    // the example as it is (16 cells/D and the default box around the cylinder), against 16 and 32 cells/D everywhere
    let refined = example_2d(16, true, true);
    let (levels, fine_cells) = (last(&refined, "Wind tunnel", "refinement levels"), last(&refined, "Wind tunnel", "refined cells"));
    assert_eq!(levels, 1.0, "refinement levels of the example");
    // the box: the 16-cell cylinder and half a diameter around it, 32 x 33 base cells, four fine cells each
    assert_eq!(fine_cells, 4224.0, "fine cells of the example's box");
    let s = shedding(&refined, "lift", D2, U2, 4.0);
    let s16 = shedding(&example_2d(16, true, false), "lift", D2, U2, 4.0);
    let s32 = shedding(&example_2d(32, true, false), "lift", D2, U2, 4.0);
    measure("refined_16_vs_uniform_32_strouhal", s.st, s32.st);
    measure("refined_16_vs_uniform_32_mean_cd", s.cd, s32.cd);
    report("refined_16_cells_per_d", &s);
    // Observed: refined St 0.1698 and C_d 1.4078, uniform 32 cells/D 0.1700 and 1.4084 (-0.14 % and -0.04 %), uniform
    // 16 cells/D 0.1689 and 1.4176. The limits are 0.5 % and 0.3 %, and the box must take at least two thirds of the
    // distance between the two uniform lattices.
    assert_rel_below(s.st, s32.st, 0.005, "St with the box vs 32 cells/D everywhere");
    assert_rel_below(s.cd, s32.cd, 0.003, "mean C_d with the box vs 32 cells/D everywhere");
    assert!(
        (s.cd - s32.cd).abs() < (s16.cd - s32.cd).abs() / 3.0 && (s.st - s32.st).abs() < (s16.st - s32.st).abs() / 3.0,
        "the box does not close the gap: St {} {} {}, C_d {} {} {} (16, refined, 32)",
        s16.st, s.st, s32.st, s16.cd, s.cd, s32.cd
    );
}

#[test]
fn unconfined_cylinder_matches_the_literature() {
    if !crate::common::require_lbm() {
        return;
    }
    // the example's cylinder in a tunnel 64 D high (0.4 × 0.64 m), 24 cells/D: 1536 cells along the long side
    let mut bld = B::new("Cylinder in a wide tunnel", "");
    let dom = bld.add(
        "cfd_domain",
        "Wind tunnel",
        320.0,
        260.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(1536)),
            ("u_inf", f(FnSpec::Const { v: U2 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("frame_px", i(32)),
        ],
    );
    bld.set_geom(dom, rect_asset("Wind tunnel", [0.0, 0.0], [0.4, 0.64], 0.0));
    let cyl = bld.add("cfd_body", "Cylinder", 120.0, 100.0, &[("source", ch("Geometry asset"))]);
    bld.set_geom(cyl, circle_asset("Cylinder", [-0.1, 0.0005], 0.5 * D2));
    bld.con(cyl, "domain", dom, "objects");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 10.0;
    p.study.dt = 5e-3;
    p.study.out_dt = 0.02;
    let s = shedding(&run(&p, 0), "lift", D2, U2, 4.0);
    // Behr et al. (1995), A = 24 D and 32 D (identical to 0.2 %), the two formulations
    let (st_lo, st_hi, cd_lo, cd_hi) = (0.1624, 0.1661, 1.3698, 1.3894);
    measure("unconfined_strouhal_vs_band_mid", s.st, 0.5 * (st_lo + st_hi));
    measure("unconfined_mean_cd_vs_band_mid", s.cd, 0.5 * (cd_lo + cd_hi));
    let m = 0.015;
    assert!(
        s.st > st_lo * (1.0 - m) && s.st < st_hi * (1.0 + m),
        "unconfined St {} outside the literature band [{st_lo}, {st_hi}] widened by {m}",
        s.st
    );
    assert!(
        s.cd > cd_lo * (1.0 - m) && s.cd < cd_hi * (1.0 + m),
        "unconfined mean C_d {} outside the literature band [{cd_lo}, {cd_hi}] widened by {m}",
        s.cd
    );
    // the confinement at 1/16 blockage raises both (Behr et al.: St +1.0 %, C_d +1.0 % from A = 32 D to 16 D with symmetry
    // planes; here the fixed free-stream faces confine more): the confined grid-converged reference is above this run
    assert!(ST_REF > s.st && CD_REF > s.cd, "no confinement effect: St {} vs {ST_REF}, C_d {} vs {CD_REF}", s.st, s.cd);
}

#[test]
fn staircase_walls_converge_to_the_same_values_at_first_order() {
    if !crate::common::require_lbm() {
        return;
    }
    let precise16 = shedding(&example_2d(16, true, false), "lift", D2, U2, 4.0);
    let r16 = example_2d(16, false, false);
    let r24 = example_2d(24, false, false);
    // the model check warns, the channel of interpolated links is hidden: the staircase path is the one that runs
    assert!(links(&r16).unwrap_or(0.0) == 0.0 && links(&r24).unwrap_or(0.0) == 0.0, "precise wall links with the switch off");
    let (s16, s24) = (shedding(&r16, "lift", D2, U2, 4.0), shedding(&r24, "lift", D2, U2, 4.0));
    report("staircase_16_cells_per_d", &s16);
    report("staircase_24_cells_per_d", &s24);
    // first-order errors against the leg-1 reference: St -1.6 % and -1.0 %, C_d +3.5 % and +2.7 %; the tolerances (3 % and
    // 6 %) are about twice the errors at 16 cells/D
    assert_rel_below(s16.st, ST_REF, 0.03, "staircase St at 16 cells/D vs grid-converged");
    assert_rel_below(s24.st, ST_REF, 0.03, "staircase St at 24 cells/D vs grid-converged");
    assert_rel_below(s16.cd, CD_REF, 0.06, "staircase mean C_d at 16 cells/D vs grid-converged");
    assert_rel_below(s24.cd, CD_REF, 0.06, "staircase mean C_d at 24 cells/D vs grid-converged");
    assert!((s24.st - ST_REF).abs() < (s16.st - ST_REF).abs(), "staircase St error not falling: {} {}", s16.st, s24.st);
    assert!((s24.cd - CD_REF).abs() < (s16.cd - CD_REF).abs(), "staircase C_d error not falling: {} {}", s16.cd, s24.cd);
    // interpolated walls are the better wall at the same resolution (C_d error +0.9 % against +3.5 %)
    assert!(
        (precise16.cd - CD_REF).abs() < 0.5 * (s16.cd - CD_REF).abs(),
        "16 cells/D C_d error: precise {} vs staircase {} (reference {CD_REF})",
        precise16.cd,
        s16.cd
    );
}

/// The Re = 100 cylinder (D = 16 mm, 16 cells/D) in a 24 D × 16 D box with the cylinder 6 D behind the inflow face, on
/// the 3D lattice with a periodic span of half a diameter (384 × 256 × 8 cells) or on the 2D lattice (384 × 256).
fn short_box(three_d: bool) -> Shedding {
    let d = 0.016;
    let nu = 1.516e-5;
    let u_inf = 100.0 * nu / d; // Re = 100 -> 0.09475 m/s
    let mut bld = B::new("Cylinder shedding in the short box", "");
    let mut attrs = vec![
        ("dim", ch(if three_d { "3D (D3Q27)" } else { "2D (D2Q9, x–y plane)" })),
        ("cells", i(384)), // dx = 0.001 m -> 16 cells/D, 1/16 blockage
        ("u_inf", f(FnSpec::Const { v: u_inf })),
        ("dir", v3(1.0, 0.0, 0.0)),
        ("u_lat", n(0.10)),
        ("bc_x", ch("Far field (free stream)")),
        ("bc_y", ch("Far field (free stream)")),
        ("frame_px", i(128)),
        // the two lattices are compared cell for cell
        ("refine", b(false)),
    ];
    if three_d {
        attrs.push(("bc_z", ch("Periodic")));
        attrs.push(("vol_cells", i(0)));
    }
    let dom = bld.add("cfd_domain", "Tunnel", 0.0, 0.0, &attrs);
    let cyl = bld.add("cfd_body", "Cylinder", 100.0, 0.0, &[("source", ch("Geometry asset"))]);
    if three_d {
        bld.set_geom(dom, box_asset("Tunnel", [0.0; 3], [0.384, 0.256, 0.008], [0.0; 3]));
        bld.set_geom(cyl, cyl_asset("Cylinder", [-0.096, 0.0016, -0.004], [-0.096, 0.0016, 0.004], 0.5 * d));
    } else {
        bld.set_geom(dom, rect_asset("Tunnel", [0.0, 0.0], [0.384, 0.256], 0.0));
        bld.set_geom(cyl, circle_asset("Cylinder", [-0.096, 0.0016], 0.5 * d));
    }
    bld.con(cyl, "domain", dom, "objects");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    // the lift grows from a small seed: its amplitude is saturated from about t = 12 s (checked to t = 30 s)
    p.study.t_end = 20.0;
    p.study.dt = 0.02;
    p.study.out_dt = 0.02;
    shedding(&run(&p, 0), "force y", d, u_inf, 12.0)
}

#[test]
fn d3q27_lattice_with_periodic_span_matches_the_2d_lattice() {
    if !crate::common::require_lbm() {
        return;
    }
    let s3 = short_box(true);
    let s2 = short_box(false);
    measure("d3q27_vs_d2q9_strouhal", s3.st, s2.st);
    measure("d3q27_vs_d2q9_mean_cd", s3.cd, s2.cd);
    report("d2q9_short_box", &s2);
    assert!(s3.cycles >= 6 && s2.cycles >= 6, "{} and {} shedding cycles in the window", s3.cycles, s2.cycles);
    assert_rel_below(s3.st, s2.st, 0.003, "D3Q27 St vs D2Q9 in the same box");
    assert_rel_below(s3.cd, s2.cd, 0.003, "D3Q27 mean C_d vs D2Q9 in the same box");
    // the short box itself: 6 D instead of 10 D upstream raises both values against the example's tunnel
    assert!(s2.st > ST_REF && s2.cd > CD_REF, "short-box St {} and C_d {} against {ST_REF} and {CD_REF}", s2.st, s2.cd);
}
