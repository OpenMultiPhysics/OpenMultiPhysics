//! Probe sampling of the lattice Boltzmann domain (`omp-lbm`) in plane Poiseuille flow: the domain's `probe_sampling`
//! reads the velocity at a point either linearly interpolated between the cell centres around it ("Interpolated", the
//! default: second order in the cell size) or from the cell that contains it ("Nearest cell": first order).
//!
//! Flow. Body-force driven, periodic plane Poiseuille flow between no-slip walls, `H = 0.024 m` of fluid between the
//! half-way bounce-back walls (`n` fluid rows of `dx = H/n`, two more rows are the walls), `ρ = 1000 kg/m³`,
//! `ν = 3.2e-4 m²/s`, mean velocity `U_mean = 0.05 m/s`: the exact profile is `u(y') = 4 U_cl s (1 - s)`, `s = y'/H`
//! (`y'` from the wall), `U_cl = 1.5 U_mean = 0.075 m/s` (Poiseuille 1840; e.g. White, Viscous Fluid Flow, 3rd ed., sec.
//! 3-3.1). The drive is the body force of a porous / fan zone over the whole box, `Δp/L = 12 μ U_mean / H²`
//! (the setup of the passive-tracer channel test). The lattice relaxation time is set to `τ = 0.933`
//! (`Λ = (τ - 1/2)² = 3/16`, the "magic" value for which half-way bounce-back reproduces the parabola of a force-driven
//! channel to rounding, Ginzburg and d'Humières 2003, Phys. Rev. E 68:066614): the lattice profile is then the exact
//! parabola at the cell centres and the whole difference between a probe and the parabola is the sampling error.
//! Observed at the cell centres after 3 s (16 diffusion times): error 1.4e-5, 1.0e-5 and 4.5e-5 U_cl at 16, 32 and 64
//! rows. The lattice velocity is scaled with the resolution (0.0507, 0.0254, 0.0127 for 16, 32, 64 rows, `u_ref` = `U_cl`)
//! so that `τ` stays the same.
//!
//! Sampling errors, closed form. A probe at `y' = (j + 0.3) dx` lies 0.2 dx from the centre of the cell above it and
//! 0.8 dx from the one below. "Nearest cell" returns the parabola at that upper centre. "Interpolated" returns the
//! chord between the two centres, which lies below a parabola by `4 t (1 - t) U_cl / n²` with `t = 0.8`
//! (`0.64 U_cl / n²`: 2.5e-3 U_cl at 16 rows, 6.3e-4 at 32; the helper's own test measured a maximum of 2.9e-3 / 7.4e-4 /
//! 1.9e-4 U over all positions at 16 / 32 / 64 rows). The probes sit at 0.206, 0.331 and 0.456 of the height (3.3, 5.3
//! and 7.3 cells from the wall at 16 rows, the same fractions up to 1.5 % at 32 and 64), at least 3.3 cells from the
//! walls, so that no stencil touches a solid cell.
//!
//! Observed (error / U_cl, max over the three probes): Interpolated 2.52e-3, 6.40e-4, 2.5e-4 at 16, 32, 64 rows
//! (order 1.98, then 1.3 where the 64-row value is dominated by the lattice error of 4.5e-5 and the 1.5 % shift of the
//! probe positions); Nearest cell 2.87e-2, 1.50e-2, 7.6e-3 (order 0.94, 0.98). Only 16 and 32 rows run in the test.
//!
//! Near the wall (`y' < dx/2`) the stencil would reach into the wall row; the solid cells are left out and the weights
//! renormalized, so a probe 0.25 dx from the wall returns the value at the first fluid centre, 0.5 dx from the wall, in
//! both modes: first-order error `U_cl / n` (5.96e-2 U_cl at 16 rows, 3.05e-2 at 32); the first fluid centre itself is
//! exact in both.
//! Skipped when `omp-lbm` is not installed or finds no compute device.

use crate::common::*;

fn num(v: f64) -> Value {
    n(v)
}

const H: f64 = 0.024;
const RHO: f64 = 1000.0;
const NU: f64 = 3.2e-4;
const U_MEAN: f64 = 0.05;
const U_CL: f64 = 1.5 * U_MEAN;
const LX: f64 = 0.048;

/// Exact velocity at `y'` = `yc` cells from the wall of a channel of `n` rows.
fn parabola(yc: f64, n: usize) -> f64 {
    let s = yc / n as f64;
    4.0 * U_CL * s * (1.0 - s)
}

/// Probe positions in cells from the wall: three off-centre points 0.3 cell above a cell face, one cell centre, the
/// first fluid centre (0.5 cell) and a point 0.25 cell from the wall.
fn probe_cells(n: usize) -> [f64; 6] {
    let k = n as f64 / 16.0;
    [3.0 * k + 0.3, 5.0 * k + 0.3, 7.0 * k + 0.3, 0.25 * n as f64 + 0.5, 0.5, 0.25]
}

/// The channel with `n` fluid rows and six probes; sampling at the domain default ("Interpolated").
fn channel_model(n: usize) -> Project {
    let dx = H / n as f64;
    let ly = (n + 2) as f64 * dx;
    let nx = (LX / dx).round() as i64;
    let mut bld = B::new("Poiseuille probe sampling", "");
    let dom = bld.add(
        "cfd_domain",
        "Channel",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(nx)),
            ("fluid", ch("Custom")),
            ("rho", num(RHO)),
            ("nu", num(NU)),
            ("gravity", b(false)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", b(false)),
            ("bc_x", ch("Periodic")),
            ("bc_y", ch("No-slip walls")),
            ("u_ref", num(U_CL)),
            // tau = 0.933 (Lambda = 3/16) at every resolution: lattice velocity proportional to the cell size
            ("u_lat", num(0.0507 * 16.0 / n as f64)),
            ("t_ramp", num(0.0)),
            ("frame_px", i(64)),
        ],
    );
    bld.set_geom(dom, rect_asset("Channel", [0.0, 0.0], [LX, ly], 0.0));
    let dp_drive = 12.0 * RHO * NU * U_MEAN * LX / (H * H);
    let drive = bld.add(
        "cfd_body",
        "BodyForce",
        -120.0,
        120.0,
        &[
            ("source", ch("Porous / fan blockage")),
            ("porous_center", v3(0.0, 0.0, 0.0)),
            ("porous_size", v3(LX, ly, 1.0)),
            ("porous_k", num(0.0)),
            ("forchheimer_c2", num(0.0)),
            ("fan_dp0", num(dp_drive)),
            ("fan_dir", v3(1.0, 0.0, 0.0)),
            ("fan_slope", num(0.0)),
        ],
    );
    bld.con(drive, "domain", dom, "objects");
    for (k, yc) in probe_cells(n).iter().enumerate() {
        let pos = v3(0.0, -0.5 * H + yc * dx, 0.0);
        let pr = bld.add("cfd_probe", &format!("P{k}"), 200.0, 60.0 * k as f32, &[("pos", pos)]);
        bld.con(pr, "domain", dom, "objects");
    }
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    // viscous diffusion time H² / (π² ν) = 0.18 s: 3 s is 16 of them (the start-up transient is below 1e-7)
    p.study.t_end = 3.0;
    p.study.dt = 0.05;
    p.study.out_dt = 0.05;
    p
}

/// Final velocities of the six probes with the given sampling.
fn velocities(n: usize, nearest: bool) -> Vec<f64> {
    let mut p = channel_model(n);
    if nearest {
        set_attr(&mut p, "cfd_domain", "probe_sampling", ch("Nearest cell"));
    } else {
        set_attr(&mut p, "cfd_domain", "probe_sampling", ch("Interpolated"));
    }
    let r = run(&p, 0);
    (0..6).map(|k| last(&r, &format!("P{k}"), "velocity x")).collect()
}

/// Sampling errors / U_cl of the three off-centre probes.
fn errors(u: &[f64], n: usize) -> [f64; 3] {
    let yc = probe_cells(n);
    [0, 1, 2].map(|k| (u[k] - parabola(yc[k], n)) / U_CL)
}

#[test]
fn probe_sampling_orders_in_plane_poiseuille_flow() {
    if !crate::common::require_lbm() {
        return;
    }
    let mut max_int = [0.0; 2];
    let mut max_near = [0.0; 2];
    for (m, n) in [16usize, 32].into_iter().enumerate() {
        let yc = probe_cells(n);
        let (ui, un) = (velocities(n, false), velocities(n, true));
        let (ei, en) = (errors(&ui, n), errors(&un, n));
        max_int[m] = ei.iter().fold(0.0f64, |a, e| a.max(e.abs()));
        max_near[m] = en.iter().fold(0.0f64, |a, e| a.max(e.abs()));
        measure(&format!("interpolated_max_error_{n}_rows"), max_int[m], 0.64 / (n * n) as f64);

        // the lattice is the exact parabola at its cell centres (probe 3 is one): the sampling error is all that is left
        for (mode, u) in [("Interpolated", &ui), ("Nearest cell", &un)] {
            assert!(
                (u[3] - parabola(yc[3], n)).abs() < 2e-4 * U_CL,
                "{n} rows, {mode}: centre value {} vs parabola {} (observed within 5e-5 U_cl)",
                u[3],
                parabola(yc[3], n)
            );
        }
        // a cell centre gives the same value in both modes (rounding of the interpolation weights only)
        assert!((ui[3] - un[3]).abs() < 1e-6 * U_CL, "{n} rows: cell centre {} (interpolated) vs {} (nearest)", ui[3], un[3]);
        assert!((ui[4] - un[4]).abs() < 1e-6 * U_CL, "{n} rows: first fluid centre {} vs {}", ui[4], un[4]);

        for k in 0..3 {
            // "Interpolated" is the chord between the two cell centres 0.8 and 0.2 cell away, "Nearest cell" the upper
            // centre: both predicted from the exact parabola; the lattice parabola is exact to 5e-5 U_cl, and the
            // observed deviations from the prediction are 1.5e-5 U_cl
            let below = parabola(yc[k] - 0.8, n);
            let above = parabola(yc[k] + 0.2, n);
            let chord = 0.2 * below + 0.8 * above;
            assert!(
                (ui[k] - chord).abs() < 1e-4 * U_CL,
                "{n} rows, probe {k}: interpolated {} vs chord of the parabola {chord}",
                ui[k]
            );
            assert!((un[k] - above).abs() < 1e-4 * U_CL, "{n} rows, probe {k}: nearest {} vs cell centre {above}", un[k]);
            // and the interpolated value is the closer one at every probe
            assert!(ei[k].abs() < en[k].abs(), "{n} rows, probe {k}: errors {} (interpolated) vs {} (nearest)", ei[k], en[k]);
        }
        // the chord of a parabola lies below it by 4 t (1 - t) U_cl / n²: 0.64 / n² (2.5e-3 at 16 rows, 6.3e-4 at 32),
        // observed 2.51e-3 and 6.40e-4; the tolerance is 5 % of it plus the 5e-5 U_cl of the lattice
        assert!(
            (max_int[m] - 0.64 / (n * n) as f64).abs() < 0.05 * 0.64 / (n * n) as f64 + 5e-5,
            "{n} rows: interpolated error {} U_cl vs {}",
            max_int[m],
            0.64 / (n * n) as f64
        );
    }
    // observed orders from the pair: 1.97 (interpolated) and 0.94 (nearest cell)
    let p_int = (max_int[0] / max_int[1]).log2();
    let p_near = (max_near[0] / max_near[1]).log2();
    measure("interpolated_order", p_int, 2.0);
    measure("nearest_order", p_near, 1.0);
    assert!((1.8..2.2).contains(&p_int), "interpolated order {p_int} (errors {} -> {})", max_int[0], max_int[1]);
    assert!((0.8..1.2).contains(&p_near), "nearest-cell order {p_near} (errors {} -> {})", max_near[0], max_near[1]);
}

#[test]
fn probe_near_the_wall_returns_the_first_fluid_value() {
    if !crate::common::require_lbm() {
        return;
    }
    // probe 5 is 0.25 cell from the wall, inside the half-cell between the wall and the first fluid centre: the stencil
    // would reach the wall row; the solid cell is left out, the weights renormalized, so the probe returns the first fluid
    // value (the value at 0.5 cell from the wall, probe 4) in both modes. The error against the parabola is first order,
    // u(0.5 dx) - u(0.25 dx) = U_cl (1 - 0.75 / n) / n: 5.96e-2 U_cl at 16 rows and 3.05e-2 at 32 (observed the same).
    for n in [16usize, 32] {
        let expected = (1.0 - 0.75 / n as f64) / n as f64;
        for (mode, nearest) in [("Interpolated", false), ("Nearest cell", true)] {
            let u = velocities(n, nearest);
            assert!((u[5] - u[4]).abs() < 1e-6 * U_CL, "{n} rows, {mode}: 0.25 cell {} vs first fluid centre {}", u[5], u[4]);
            let e = (u[5] - parabola(0.25, n)) / U_CL;
            measure(&format!("near_wall_error_{n}_rows"), e, expected);
            assert!((e - expected).abs() < 2e-4, "{n} rows, {mode}: near-wall error {e} U_cl vs predicted {expected}");
            // the first fluid centre itself is exact (observed 8e-6 U_cl)
            assert!((u[4] - parabola(0.5, n)).abs() < 2e-4 * U_CL, "{n} rows, {mode}: first fluid centre {} vs parabola", u[4]);
        }
    }
}
