//! Particle and continuum solver option coverage (SPH, MPM, VBD, hydroelastic contact) through
//! component models:
//!
//! 1. **SPH (`sph_domain`, `sph_liquid`, `sph_inlet`, `sph_body`, `sph_probe`)**:
//!    - **3D hydrostatic column** (`dim = "3D"`): water cube `0.08 × 0.08 × 0.08 m` (`dx = 0.01 m`),
//!      exact liquid mass `rho V` and hydrostatic pressure `p(z) = rho g (H - z)` (White, *Fluid
//!      Mechanics*, ch. 2).
//!    - **δ-WCSPH (`solver = "δ-WCSPH (weakly compressible)"`) & Cubic spline (`kernel = "Cubic spline"`)**:
//!      2D hydrostatic water tank (`0.10 × 0.10 m`), mass conservation and hydrostatic pressure
//!      gradient `dp/dy = -rho g`.
//!    - **Carreau–Yasuda shear-thinning rheology (`rheology = "Carreau-Yasuda"`)** in a vertical
//!      gravity-driven parallel-plate channel: shear-thinning liquid (`nu0 = 2e-2`, `nu_inf = 2e-3`,
//!      `lambda = 0.5 s`, `n = 0.4`, `a = 2.0`) develops a strictly faster centerline flow than
//!      Newtonian at `nu0` and strictly slower than Newtonian at `nu_inf` (Bird, Armstrong &
//!      Hassager, *Dynamics of Polymeric Liquids*, vol. 1, §4.1).
//!    - **2D plane rotational invariance (`x–y`, `x–z`, `y–z`)**: hydrostatic tank rotated into
//!      `x–z (y normal)` and `y–z (x normal)` matches `x–y (z normal)` in mass and probe pressures.
//!    - **Inlet openings & particle packings (`Cartesian`, `Staggered`, `Jittered`, plus 3D `Circle`)**:
//!      mass inflow slope `dm/dt = rho * A * v`.
//! 2. **MPM (`mpm_domain`)**:
//!    - **Implicit solver (`solver_mode = "Implicit"`)**: 1D confined elastic column (oedometer)
//!      centre-of-mass drop `rho g h^2 / (3 M)` with constrained modulus `M = E(1-nu)/((1+nu)(1-2nu))`.
//!    - **Viscous Continuum & Snow (Compaction)**: higher dynamic viscosity slows gravitational column
//!      slump while conserving mass; impacting snow block conserves mass, starts with exact
//!      `KE_0 = 0.5 m v_0^2`, and develops plastic compaction (`max_plastic_strain > 0`).
//!    - **GPU vs CPU parity**: compares `backend = "GPU"` against `backend = "CPU"` on the oedometer
//!      column (skips cleanly when the GPU helper or compute device is unavailable).
//! 3. **VBD (`vbd_body`)**:
//!    - **GPU vs CPU parity**: compares `backend = "GPU"` against `backend = "CPU"` on the soft
//!      column self-weight benchmark (skips cleanly when GPU helper/device is unavailable).
//!    - **Remaining pin modes (`Two Corners`, `Top Edge`, `Start End`, `Both Ends`)**:
//!      square cloth 90° rotational symmetry (`Top Edge` == `Start End`) and stiffness ordering
//!      (`Two Corners` sags more than `Top Edge`, `Both Ends` sags less than `Start End`), plus
//!      `Cable Rod` with `Start End` matching exact uniaxial hanging-bar elongation
//!      `u_tip = rho g L^2 / (2 E)` and `u_com = rho g L^2 / (3 E)`.
//! 4. **Hydroelastic contact (`hydroelastic_contact`)**:
//!    - **Box-on-plane & Box-on-box**: rigid box of weight `W = m g` and base area `A = 0.04 m^2`
//!      resting flat on a plane or on a larger fixed box. Equilibrium normal force `F_z = W`,
//!      uniform contact pressure `p = W / A`, penetration `delta = p d_ref / E_h`, and patch area `A`.

use crate::common::*;
use omp::model::SteppingMode;
use omp::sph::defs::{
    DETAIL_LEVELS, DIMS, FLUIDS, INLET_OPENINGS, KERNELS, LIQUID_SOURCES, OUTPUT_DETAILS, PACKING_MODES, PLANES,
    RHEOLOGIES, SOLVERS, WALL_MODES,
};

fn mean_after(t: &[f64], y: &[f64], t0: f64) -> f64 {
    let v: Vec<f64> = t.iter().zip(y).filter(|(t, _)| **t >= t0).map(|(_, y)| *y).collect();
    assert!(!v.is_empty(), "no samples at t >= {t0}");
    v.iter().sum::<f64>() / v.len() as f64
}

fn slope_after(t: &[f64], y: &[f64], t0: f64) -> f64 {
    let pts: Vec<(f64, f64)> = t.iter().zip(y).filter(|(t, _)| **t >= t0).map(|(t, y)| (*t, *y)).collect();
    let n = pts.len() as f64;
    let (tb, yb) = (pts.iter().map(|p| p.0).sum::<f64>() / n, pts.iter().map(|p| p.1).sum::<f64>() / n);
    pts.iter().map(|p| (p.0 - tb) * (p.1 - yb)).sum::<f64>()
        / pts.iter().map(|p| (p.0 - tb) * (p.0 - tb)).sum::<f64>()
}

fn gpu_device_required() -> bool {
    matches!(
        std::env::var("OMP_REQUIRE_DEVICE").ok().as_deref(),
        Some("1") | Some("true") | Some("TRUE") | Some("gpu") | Some("GPU")
    )
}

/// True when the error text of a `backend = "GPU"` run says that the optional GPU helper executable or a hardware
/// compute device is missing. These are the exact texts of the helper lookup (`mpm/link.rs`, `vbd/link.rs`) and of the
/// device selection in the helpers (`mpm/src/gpu_rt.rs`, `vbd/src/gpu.rs`). Any other error is a defect.
fn gpu_backend_missing(err: &str) -> bool {
    const MISSING: &[&str] = &[
        "helper executable was not found",
        "omp-vbd / omp-gpu executable not found",
        "no CubeCL compute device available",
        "no hardware GPU device available",
        "no GPU or compute device found",
        "no GPU compute device found",
        "CUDA driver unavailable",
    ];
    MISSING.iter().any(|m| err.contains(m))
}

/// Gate after a GPU-backend run: `true` when the run succeeded. A missing helper or device skips visibly (or fails under
/// `OMP_REQUIRE_DEVICE`); every other run error fails the test.
fn gpu_run_usable(r: &CaseResult, what: &str) -> bool {
    let Some(err) = &r.error else { return true };
    if !gpu_backend_missing(err) {
        panic!("{what} GPU run failed with an error that is not a missing helper or device: {err}");
    }
    if gpu_device_required() {
        panic!("{what} GPU run failed with OMP_REQUIRE_DEVICE set: {err}");
    }
    skip_note(&format!("{what} GPU vs CPU check: GPU unavailable ({err})"));
    false
}

/// Initial centre-of-mass height (first sample) minus the height at the end, and minus the mean height over the samples
/// at `t >= t0`.
fn com_drop(r: &CaseResult, comp: &str, t0: f64) -> (f64, f64) {
    let z = channel(r, comp, "com_z");
    let z0 = z[0];
    (z0 - z[z.len() - 1], z0 - mean_after(&r.time, &z, t0))
}

#[test]
fn sph_3d_delta_wcsph_and_cubic_kernel_hydrostatics() {
    const RHO: f64 = 998.2;
    const G: f64 = 9.81;

    // 1. 3D hydrostatic water cube: 0.08 x 0.08 x 0.08 m in open-top tank, dx = 0.01 m (512 particles).
    {
        let mut bld = B::new("sph_3d_hydrostatic", "");
        let col = bld.add(
            "sph_liquid",
            "Water",
            100.0,
            200.0,
            &[
                ("source", ch(LIQUID_SOURCES[0])),
                ("center", v3(0.04, 0.04, 0.04)),
                ("size", v3(0.08, 0.08, 0.08)),
            ],
        );
        let dom = bld.add(
            "sph_domain",
            "Tank3D",
            360.0,
            200.0,
            &[
                ("dim", ch(DIMS[1])), // 3D
                ("solver", ch(SOLVERS[0])),
                ("kernel", ch(KERNELS[0])),
                ("fluid", ch(FLUIDS[0])),
                ("wall_mode", ch(WALL_MODES[1])),
                ("center", v3(0.04, 0.04, 0.06)),
                ("size", v3(0.08, 0.08, 0.12)),
                ("detail", ch(DETAIL_LEVELS[5])),
                ("dx", n(0.01)),
                ("cfl", n(0.25)),
                ("surface_tension", n(0.0)),
                ("output_detail", ch(OUTPUT_DETAILS[1])),
                ("frame_px", i(48)),
                ("vol_cells", i(16)),
                ("gravity", b(true)),
            ],
        );
        let p_low = bld.add("sph_probe", "Low", 600.0, 140.0, &[("pos", v3(0.04, 0.04, 0.02))]);
        let p_hi = bld.add("sph_probe", "High", 600.0, 260.0, &[("pos", v3(0.04, 0.04, 0.05))]);
        bld.con(col, "domain", dom, "objects");
        bld.con(p_low, "domain", dom, "objects");
        bld.con(p_hi, "domain", dom, "objects");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0, 0.0, -G];
        p.study.t_end = 0.35;
        p.study.dt = 0.005;
        p.study.out_dt = 0.005;

        let r = run(&p, 0);
        let mass_ref = RHO * 0.08 * 0.08 * 0.08;
        assert_rel_close(last(&r, "Tank3D", "liquid mass"), mass_ref, 1e-3, "3D SPH liquid mass");

        let p_lo_mean = mean_after(&r.time, &channel(&r, "Low", "pressure"), 0.15);
        let p_hi_mean = mean_after(&r.time, &channel(&r, "High", "pressure"), 0.15);
        let ref_lo = RHO * G * (0.08 - 0.02);
        let ref_hi = RHO * G * (0.08 - 0.05);
        // The free-surface offset of the particle column (about dx/2 = 5 mm) cancels in the pressure difference of the
        // two probes, which is the hydrostatic gradient rho g (z_hi - z_lo) = 293.8 Pa. Measured +1.4 %, so 2.5 % (1.8
        // times) is the sampling noise of the mean over 0.2 s of a 8-particle column.
        let dp_ref = RHO * G * 0.03;
        crate::common::measure("p_diff", p_lo_mean - p_hi_mean, dp_ref);
        crate::common::measure("p_lo_abs", p_lo_mean, ref_lo);
        crate::common::measure("p_hi_abs", p_hi_mean, ref_hi);
        assert!(
            rel(p_lo_mean - p_hi_mean, dp_ref) < 0.025,
            "3D SPH hydrostatic gradient {:.1} Pa vs rho*g*0.03 = {dp_ref:.1} Pa",
            p_lo_mean - p_hi_mean
        );
        // The absolute pressure follows the depth below the nominal surface H = 0.08 m (not H - dx/2: +0.3 % and
        // -0.8 % measured against rho g (H - z), +9 % and +19 % against the shifted surface). 0.5 % and 1.5 % are 1.7
        // and 1.9 times the measured deviations.
        assert!(rel(p_lo_mean, ref_lo) < 0.005, "3D SPH low probe {p_lo_mean:.1} Pa vs rho*g*0.06 = {ref_lo:.1} Pa");
        assert!(rel(p_hi_mean, ref_hi) < 0.015, "3D SPH high probe {p_hi_mean:.1} Pa vs rho*g*0.03 = {ref_hi:.1} Pa");
        assert!(p_lo_mean > p_hi_mean + 150.0, "3D hydrostatic pressure must increase with depth: {p_lo_mean:.1} vs {p_hi_mean:.1} Pa");
    }

    // 2. δ-WCSPH solver and Cubic spline kernel on 2D hydrostatic tank (dx = 5 mm for fast run).
    for (tag, solver, kernel) in [
        ("delta_wcsph", SOLVERS[1], KERNELS[0]),
        ("cubic_spline", SOLVERS[0], KERNELS[1]),
    ] {
        let mut p = demo_id("sph_hydrostatic_tank");
        set_attr(&mut p, "sph_domain", "solver", ch(solver));
        set_attr(&mut p, "sph_domain", "kernel", ch(kernel));
        set_attr(&mut p, "sph_domain", "dx", n(0.005));
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.t_end = 0.45;
        let r = run(&p, 0);

        let mass_ref = RHO * 0.10 * 0.10 * 0.05;
        assert_rel_close(last(&r, "Tank", "liquid mass"), mass_ref, 1e-3, &format!("{tag} liquid mass"));

        // Deep probe (y = 0.01 m) and mid probe (y = 0.05 m).
        let p1 = mean_after(&r.time, &channel(&r, "Probe 1", "pressure"), 0.20);
        let p3 = mean_after(&r.time, &channel(&r, "Probe 3", "pressure"), 0.20);
        let ref1 = RHO * G * (0.10 - 0.01);
        let ref3 = RHO * G * (0.10 - 0.05);
        // 8% band accounts for coarser dx = 5 mm (20 particles tall) and WCSPH Tait weak compressibility.
        assert!(rel(p1, ref1) < 0.08, "{tag} Probe 1 pressure {p1:.1} Pa vs {ref1:.1} Pa");
        assert!(rel(p3, ref3) < 0.08, "{tag} Probe 3 pressure {p3:.1} Pa vs {ref3:.1} Pa");
        assert!(p1 > p3 + 300.0, "{tag}: hydrostatic gradient wrong ({p1:.1} vs {p3:.1} Pa)");
    }
}

#[test]
fn sph_2d_planes_xz_and_yz_match_xy_after_rotation() {
    // Rotate the same 2D hydrostatic tank (0.10 x 0.10 m liquid, depth 0.05 m, dx = 5 mm) across
    // x–y (z normal), x–z (y normal), and y–z (x normal) with gravity along the vertical axis of each plane.
    const RHO: f64 = 998.2;
    const G: f64 = 9.81;

    let run_plane = |plane_idx: usize| -> (f64, f64, f64) {
        let (dom_c, dom_sz, liq_c, liq_sz, p1_pos, p2_pos, grav) = match plane_idx {
            0 => (
                [0.05, 0.07, 0.0],
                [0.10, 0.14, 0.05],
                [0.05, 0.05, 0.0],
                [0.10, 0.10, 0.05],
                [0.05, 0.02, 0.0],
                [0.05, 0.06, 0.0],
                [0.0, -G, 0.0],
            ),
            1 => (
                [0.05, 0.0, 0.07],
                [0.10, 0.05, 0.14],
                [0.05, 0.0, 0.05],
                [0.10, 0.05, 0.10],
                [0.05, 0.0, 0.02],
                [0.05, 0.0, 0.06],
                [0.0, 0.0, -G],
            ),
            _ => (
                [0.0, 0.05, 0.07],
                [0.05, 0.10, 0.14],
                [0.0, 0.05, 0.05],
                [0.05, 0.10, 0.10],
                [0.0, 0.05, 0.02],
                [0.0, 0.05, 0.06],
                [0.0, 0.0, -G],
            ),
        };
        let mut bld = B::new(&format!("sph_plane_{plane_idx}"), "");
        let col = bld.add(
            "sph_liquid",
            "Water",
            100.0,
            200.0,
            &[
                ("source", ch(LIQUID_SOURCES[0])),
                ("center", v3(liq_c[0], liq_c[1], liq_c[2])),
                ("size", v3(liq_sz[0], liq_sz[1], liq_sz[2])),
            ],
        );
        let dom = bld.add(
            "sph_domain",
            "Tank",
            360.0,
            200.0,
            &[
                ("dim", ch(DIMS[0])),
                ("plane", ch(PLANES[plane_idx])),
                ("solver", ch(SOLVERS[0])),
                ("fluid", ch(FLUIDS[0])),
                ("wall_mode", ch(WALL_MODES[1])),
                ("center", v3(dom_c[0], dom_c[1], dom_c[2])),
                ("size", v3(dom_sz[0], dom_sz[1], dom_sz[2])),
                ("detail", ch(DETAIL_LEVELS[5])),
                ("dx", n(0.005)),
                ("cfl", n(0.2)),
                ("surface_tension", n(0.0)),
                ("output_detail", ch(OUTPUT_DETAILS[1])),
                ("frame_px", i(48)),
                ("gravity", b(true)),
            ],
        );
        let pr1 = bld.add("sph_probe", "P1", 600.0, 140.0, &[("pos", v3(p1_pos[0], p1_pos[1], p1_pos[2]))]);
        let pr2 = bld.add("sph_probe", "P2", 600.0, 260.0, &[("pos", v3(p2_pos[0], p2_pos[1], p2_pos[2]))]);
        bld.con(col, "domain", dom, "objects");
        bld.con(pr1, "domain", dom, "objects");
        bld.con(pr2, "domain", dom, "objects");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = grav;
        p.study.t_end = 0.25;
        p.study.dt = 0.005;
        p.study.out_dt = 0.005;
        let r = run(&p, 0);
        (
            last(&r, "Tank", "liquid mass"),
            mean_after(&r.time, &channel(&r, "P1", "pressure"), 0.10),
            mean_after(&r.time, &channel(&r, "P2", "pressure"), 0.10),
        )
    };

    let xy = run_plane(0);
    let xz = run_plane(1);
    let yz = run_plane(2);

    let mass_ref = RHO * 0.10 * 0.10 * 0.05;
    for (tag, vals) in [("x-y", xy), ("x-z", xz), ("y-z", yz)] {
        assert_rel_close(vals.0, mass_ref, 1e-3, &format!("{tag} mass"));
        assert!(rel(vals.1, RHO * G * 0.08) < 0.06, "{tag} P1 = {:.1} Pa", vals.1);
        assert!(rel(vals.2, RHO * G * 0.04) < 0.06, "{tag} P2 = {:.1} Pa", vals.2);
    }
    // Rotated 2D planes project onto identical solver coordinates, so outputs match tightly.
    assert_rel_close(xz.0, xy.0, 1e-6, "x-z vs x-y mass");
    assert_rel_close(yz.0, xy.0, 1e-6, "y-z vs x-y mass");
    assert_rel_close(xz.1, xy.1, 1e-3, "x-z vs x-y P1 pressure");
    assert_rel_close(yz.1, xy.1, 1e-3, "y-z vs x-y P1 pressure");
    assert_rel_close(xz.2, xy.2, 1e-3, "x-z vs x-y P2 pressure");
    assert_rel_close(yz.2, xy.2, 1e-3, "y-z vs x-y P2 pressure");
}

/// Independent 1-D reference for a liquid released from rest between two plates (half gap `h`) under gravity `g` with a
/// shear-rate dependent kinematic viscosity: `du/dt = g + d/dy (nu(|du/dy|) du/dy)`, symmetric about the centre line,
/// no slip at `y = h`, free ends (no pressure gradient). Finite volumes (100 cells), explicit Euler at a quarter of the
/// diffusive limit. Returns the time mean of the centre-line speed over `[t0, t1]`. For constant `nu` this is the
/// start-up Poiseuille flow `u = g (h^2 - y^2) / (2 nu) - ...` of Schlichting, *Boundary-Layer Theory*, ch. 5.
fn plate_channel_centre_speed(nu: &dyn Fn(f64) -> f64, g: f64, h: f64, t0: f64, t1: f64) -> f64 {
    const N: usize = 100;
    let dy = h / N as f64;
    let nu_max = nu(0.0).max(nu(1.0e6)).max(nu(1.0e3)).max(nu(10.0));
    let dt = 0.25 * dy * dy / nu_max;
    let mut u = vec![0.0_f64; N];
    let (mut acc, mut cnt, mut t) = (0.0_f64, 0usize, 0.0_f64);
    while t < t1 {
        let mut flux = vec![0.0_f64; N + 1]; // flux[j] at the lower face of cell j (y = j dy), flux[0] = 0 (symmetry)
        for j in 1..=N {
            let (ua, ub, d) = if j < N { (u[j - 1], u[j], dy) } else { (u[N - 1], 0.0, 0.5 * dy) };
            let sr = (ub - ua) / d;
            flux[j] = nu(sr.abs()) * sr;
        }
        for j in 0..N {
            u[j] += dt * (g + (flux[j + 1] - flux[j]) / dy);
        }
        t += dt;
        if t >= t0 {
            acc += u[0];
            cnt += 1;
        }
    }
    acc / cnt.max(1) as f64
}

#[test]
fn sph_carreau_yasuda_channel_and_inlet_packings() {
    // 1. Carreau–Yasuda shear-thinning liquid in a vertical gravity-driven channel between two
    //    parallel plates (H = 0.06 m): shear-thinning speed must lie strictly between Newtonian
    //    at zero-shear viscosity nu_0 and Newtonian at infinite-shear viscosity nu_inf.
    let run_channel = |rheo: &str, nu_const: f64| -> f64 {
        let mut bld = B::new("sph_cy_channel", "");
        let liq = bld.add(
            "sph_liquid",
            "Fluid",
            100.0,
            200.0,
            &[
                ("source", ch(LIQUID_SOURCES[0])),
                ("center", v3(0.05, 0.14, 0.0)),
                ("size", v3(0.06, 0.16, 0.02)),
            ],
        );
        let wall_l = bld.add(
            "sph_body",
            "LeftWall",
            100.0,
            80.0,
            &[
                ("shape", ch("Box")),
                ("pos", v3(0.01, 0.12, 0.0)),
                ("size", v3(0.02, 0.24, 0.02)),
                ("loads", b(false)),
            ],
        );
        let wall_r = bld.add(
            "sph_body",
            "RightWall",
            100.0,
            320.0,
            &[
                ("shape", ch("Box")),
                ("pos", v3(0.09, 0.12, 0.0)),
                ("size", v3(0.02, 0.24, 0.02)),
                ("loads", b(false)),
            ],
        );
        let fluid = ("sph_domain", "fluid", "Custom");
        let dom = bld.add(
            fluid.0,
            "Channel",
            360.0,
            200.0,
            &[
                ("dim", ch(DIMS[0])),
                ("solver", ch(SOLVERS[0])),
                (fluid.1, ch(fluid.2)),
                ("rho", n(1000.0)),
                ("nu", n(nu_const)),
                ("rheology", ch(rheo)),
                ("cy_nu0", n(2.0e-2)),
                ("cy_nu_inf", n(2.0e-3)),
                ("cy_lambda", n(0.5)),
                ("cy_n", n(0.4)),
                ("cy_a", n(2.0)),
                ("wall_mode", ch(WALL_MODES[2])), // Open all (free)
                ("center", v3(0.05, 0.12, 0.0)),
                ("size", v3(0.10, 0.24, 0.02)),
                ("detail", ch(DETAIL_LEVELS[5])),
                ("dx", n(0.005)),
                ("alpha_visc", n(0.0)),
                ("xsph", n(0.0)),
                ("surface_tension", n(0.0)),
                ("output_detail", ch(OUTPUT_DETAILS[1])),
                ("frame_px", i(48)),
                ("gravity", b(true)),
            ],
        );
        let pr = bld.add("sph_probe", "Center", 600.0, 200.0, &[("pos", v3(0.05, 0.10, 0.0))]);
        for c in [liq, wall_l, wall_r, pr] {
            bld.con(c, "domain", dom, "objects");
        }
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0, -9.81, 0.0];
        p.study.t_end = 0.12;
        p.study.dt = 0.005;
        p.study.out_dt = 0.005;
        let r = run(&p, 0);
        -mean_after(&r.time, &channel(&r, "Center", "velocity y"), 0.06)
    };

    let v_high_visc = run_channel(RHEOLOGIES[0], 2.0e-2);
    let v_cy = run_channel(RHEOLOGIES[1], 2.0e-2);
    let v_low_visc = run_channel(RHEOLOGIES[0], 2.0e-3);
    // Independent 1-D reference of the same transient (plates 0.06 m apart, mean over t in [0.06, 0.12] s), with the
    // Carreau-Yasuda law nu(gamma) = nu_inf + (nu_0 - nu_inf) (1 + (lambda gamma)^a)^((n - 1) / a).
    let (nu0, nu_inf, lam, n_cy, a_cy) = (2.0e-2_f64, 2.0e-3_f64, 0.5_f64, 0.4_f64, 2.0_f64);
    let cy = move |gd: f64| nu_inf + (nu0 - nu_inf) * (1.0 + (lam * gd).powf(a_cy)).powf((n_cy - 1.0) / a_cy);
    let ref_high = plate_channel_centre_speed(&|_| nu0, 9.81, 0.03, 0.06, 0.12);
    let ref_low = plate_channel_centre_speed(&|_| nu_inf, 9.81, 0.03, 0.06, 0.12);
    let ref_cy = plate_channel_centre_speed(&cy, 9.81, 0.03, 0.06, 0.12);
    crate::common::measure("cy_v_nu0", v_high_visc, ref_high);
    crate::common::measure("cy_v_nu_inf", v_low_visc, ref_low);
    crate::common::measure("cy_v_cy", v_cy, ref_cy);
    // Measured +5.8 % (nu0), +3.4 % (nu_inf) and +4.6 % (Carreau-Yasuda): the wall location of a particle boundary is
    // known to about dx/2 = 2.5 mm of the 30 mm half gap, and the open-ended column is only approximately a fully
    // periodic channel. The tolerances are 1.7 to 1.9 times the deviations: 10 %, 6 % and 8 %.
    assert_rel_close(v_high_visc, ref_high, 0.10, "Newtonian nu0 centre-line speed vs 1-D plate channel");
    assert_rel_close(v_low_visc, ref_low, 0.06, "Newtonian nu_inf centre-line speed vs 1-D plate channel");
    assert_rel_close(v_cy, ref_cy, 0.08, "Carreau-Yasuda centre-line speed vs 1-D plate channel");
    assert!(
        v_high_visc > 0.05 && v_cy > v_high_visc * 1.15 && v_cy < v_low_visc * 0.95,
        "Carreau-Yasuda shear-thinning centerline speed must lie strictly between Newtonian nu0 and nu_inf: \
         v(nu0)={v_high_visc:.4}, v(CY)={v_cy:.4}, v(nu_inf)={v_low_visc:.4} m/s"
    );

    // 2. Inlet packings (Cartesian, Staggered, Jittered) in 2D: mass flow slope = rho * A * v.
    const RHO: f64 = 998.2;
    for packing in PACKING_MODES {
        let mut p = demo_id("sph_inlet_mass_flow");
        set_attr(&mut p, "sph_inlet", "packing", ch(packing));
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.t_end = 0.25;
        let r = run(&p, 0);
        let mass = channel(&r, "Open box", "liquid mass");
        let m_dot_ref = RHO * 1.0 * 0.040 * 0.020;
        let slope = slope_after(&r.time, &mass, 0.05);
        assert!(
            rel(slope, m_dot_ref) < 0.04,
            "2D inlet packing '{packing}': mass flow {slope:.4} kg/s vs rho*A*v = {m_dot_ref:.4} kg/s"
        );
    }

    // 3. 3D circular nozzle opening (`opening = "Circle"`): mass flow = rho * pi * r^2 * v.
    {
        let (r_noz, u_jet, dx) = (0.04, 1.5, 0.01);
        let mut bld = B::new("sph_inlet_3d_circle", "");
        let noz = bld.add(
            "sph_inlet",
            "CircleNozzle",
            100.0,
            200.0,
            &[
                ("opening", ch(INLET_OPENINGS[1])), // Circle
                ("pos", v3(0.04, 0.10, 0.10)),
                ("dir", v3(1.0, 0.0, 0.0)),
                ("radius", n(r_noz)),
                ("packing", ch(PACKING_MODES[1])),
                ("speed", f(FnSpec::Const { v: u_jet })),
                ("max_particles", i(8000)),
            ],
        );
        let dom = bld.add(
            "sph_domain",
            "Box3D",
            360.0,
            200.0,
            &[
                ("dim", ch(DIMS[1])),
                ("solver", ch(SOLVERS[0])),
                ("fluid", ch(FLUIDS[0])),
                ("wall_mode", ch(WALL_MODES[2])),
                ("center", v3(0.16, 0.10, 0.10)),
                ("size", v3(0.32, 0.20, 0.20)),
                ("detail", ch(DETAIL_LEVELS[5])),
                ("dx", n(dx)),
                ("surface_tension", n(0.0)),
                ("output_detail", ch(OUTPUT_DETAILS[1])),
                ("frame_px", i(40)),
                ("vol_cells", i(16)),
                ("gravity", b(false)),
            ],
        );
        bld.con(noz, "domain", dom, "objects");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0; 3];
        p.study.t_end = 0.15;
        p.study.dt = 0.005;
        p.study.out_dt = 0.005;
        let r = run(&p, 0);
        let mass = channel(&r, "Box3D", "liquid mass");
        let m_dot_ref = RHO * std::f64::consts::PI * r_noz * r_noz * u_jet;
        let slope = slope_after(&r.time, &mass, 0.03);
        // Discrete circular stencil at r/dx = 4 has ~8% staircase area discretization.
        assert!(
            rel(slope, m_dot_ref) < 0.12,
            "3D circular nozzle mass flow {slope:.4} kg/s vs rho*pi*r^2*v = {m_dot_ref:.4} kg/s"
        );
    }
}

#[test]
fn mpm_implicit_viscous_snow_and_gpu_vs_cpu() {
    // 1. Implicit solver mode on 1D confined elastic oedometer column:
    //    drop_ref = rho g h^2 / (3 M), M = E (1 - nu) / ((1 + nu)(1 - 2 nu)).
    {
        const RHO: f64 = 1000.0;
        const G: f64 = 9.81;
        const H: f64 = 0.20;
        const E: f64 = 2.0e5;
        const NU: f64 = 0.3;
        let m_oed = E * (1.0 - NU) / ((1.0 + NU) * (1.0 - 2.0 * NU));
        let drop_ref = RHO * G * H * H / (3.0 * m_oed);

        let mut p = demo_id("mpm_elastic_column_oedometer");
        set_attr(&mut p, "mpm_domain", "solver_mode", ch("Implicit"));
        set_attr(&mut p, "mpm_domain", "backend", ch("CPU"));
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.t_end = 0.45;
        let r = run(&p, 0);

        assert_rel_close(last(&r, "Sand", "total_mass"), RHO * 0.1 * 0.1 * H, 1e-6, "implicit MPM total mass");
        let z = channel(&r, "Sand", "com_z");
        let drop = 0.10 - mean_after(&r.time, &z, 0.20);
        // Implicit backward Euler slightly damps ringing; 10% band covers grid transfer + implicit step damping.
        assert!(
            rel(drop, drop_ref) < 0.10,
            "implicit MPM oedometer drop {drop:.6e} m vs rho*g*h^2/(3M) = {drop_ref:.6e} m"
        );
    }

    // 2. Viscous Continuum material: higher dynamic viscosity slows gravitational slump and dissipates power.
    {
        let material = ("mpm_domain", "material", "Viscous Continuum");
        let run_visc = |mu: f64| -> (f64, f64, f64) {
            let mut bld = B::new(&format!("mpm_visc_{mu}"), "");
            bld.add(
                material.0,
                "Visc",
                100.0,
                100.0,
                &[
                    (material.1, ch(material.2)),
                    ("box_min", v3(0.0, 0.0, 0.0)),
                    ("box_max", v3(0.32, 0.16, 0.24)),
                    ("dx", n(0.04)),
                    ("rho", n(1200.0)),
                    ("young", n(2.0e5)),
                    ("nu", n(0.35)),
                    ("viscosity", n(mu)),
                    ("seed_min", v3(0.04, 0.04, 0.0)),
                    ("seed_max", v3(0.12, 0.12, 0.16)),
                    ("ppc", i(8)),
                    ("backend", ch("CPU")),
                ],
            );
            let mut p = bld.p;
            p.study.kind = StudyKind::Transient;
            p.study.substeps.mode = SteppingMode::Fixed;
            p.study.gravity = [0.0, 0.0, -9.81];
            p.study.t_end = 0.20;
            p.study.dt = 0.005;
            p.study.out_dt = 0.01;
            let r = run(&p, 0);
            let m_exact = 1200.0 * 0.08 * 0.08 * 0.16;
            assert_rel_close(last(&r, "Visc", "total_mass"), m_exact, 1e-6, "viscous MPM mass");
            let spread = last(&r, "Visc", "max_x") - last(&r, "Visc", "min_x");
            let max_diss = channel(&r, "Visc", "dissipation_power").into_iter().fold(0.0_f64, f64::max);
            (last(&r, "Visc", "com_z"), spread, max_diss)
        };

        let (cz_lo, sp_lo, diss_lo) = run_visc(5.0);
        let (cz_hi, sp_hi, diss_hi) = run_visc(80.0);
        assert!(cz_hi > cz_lo + 1e-3, "higher viscosity must slump less: com_z {cz_hi:.5} vs {cz_lo:.5} m");
        assert!(sp_hi < sp_lo - 1e-3, "higher viscosity must spread less: spread {sp_hi:.5} vs {sp_lo:.5} m");
        assert!(diss_lo > 0.0 && diss_hi > 0.0, "viscous MPM must report positive dissipation power");
    }

    // 3. Snow (Compaction) material impacting a rigid domain wall: exact initial KE, mass conservation, plastic compaction.
    {
        let material = ("mpm_domain", "material", "Snow (Compaction)");
        let mut bld = B::new("mpm_snow_impact", "");
        bld.add(
            material.0,
            "Snow",
            100.0,
            100.0,
            &[
                (material.1, ch(material.2)),
                ("box_min", v3(0.0, 0.0, 0.0)),
                ("box_max", v3(0.32, 0.20, 0.20)),
                ("dx", n(0.04)),
                ("rho", n(400.0)),
                ("young", n(6.0e4)),
                ("nu", n(0.2)),
                ("hardening", n(10.0)),
                ("seed_min", v3(0.08, 0.04, 0.04)),
                ("seed_max", v3(0.20, 0.16, 0.16)),
                ("init_vel", v3(4.0, 0.0, 0.0)),
                ("ppc", i(8)),
                ("backend", ch("CPU")),
            ],
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0, 0.0, 0.0];
        p.study.t_end = 0.08;
        p.study.dt = 0.002;
        p.study.out_dt = 0.004;
        let r = run(&p, 0);

        let m_ref = 400.0 * 0.12 * 0.12 * 0.12;
        assert_rel_close(last(&r, "Snow", "total_mass"), m_ref, 1e-6, "snow mass");
        let ke = channel(&r, "Snow", "kinetic_energy");
        assert_rel_close(ke[0], 0.5 * m_ref * 16.0, 1e-3, "snow initial kinetic energy");
        assert!(*ke.last().unwrap() < 0.5 * ke[0], "snow impact must dissipate kinetic energy");
        assert!(last(&r, "Snow", "max_plastic_strain") > 0.01, "snow impact must develop compaction plastic strain");
    }

    // 4. GPU vs CPU parity (skip visibly if the omp-mpm / omp-gpu helper or a GPU device is unavailable).
    //    The column rings about its static state, so the compared quantity is the sink of the centre of mass (initial
    //    height minus height), averaged over t >= 0.05 s: the instantaneous value at t_end depends on the phase of the
    //    ringing, and a few percent of period difference between f32 (GPU) and f64 (CPU) arithmetic moves it by tens of
    //    percent of the sink. The sink (0.49 mm) is 0.5 % of com_z = 0.10 m, so a tolerance on com_z itself would not
    //    resolve it. The 2 % tolerance on the sink is not derived from a bound on the f32 rounding.
    {
        if omp::mpm::link::locate_mpm().is_none() {
            if gpu_device_required() {
                panic!("OMP_REQUIRE_DEVICE is set, but omp-mpm / omp-gpu helper was not found");
            }
            skip_note("MPM GPU vs CPU check: omp-mpm / omp-gpu helper not found");
            return;
        }
        let mut p_cpu = demo_id("mpm_elastic_column_oedometer");
        set_attr(&mut p_cpu, "mpm_domain", "backend", ch("CPU"));
        p_cpu.study.substeps.mode = SteppingMode::Fixed;
        p_cpu.study.t_end = 0.15;

        let mut p_gpu = p_cpu.clone();
        set_attr(&mut p_gpu, "mpm_domain", "backend", ch("GPU"));

        let r_gpu = run_case(&p_gpu, 0, &AtomicBool::new(false), &mut |_| {});
        if !gpu_run_usable(&r_gpu, "MPM") {
            return;
        }
        let r_cpu = run(&p_cpu, 0);
        assert_rel_close(last(&r_gpu, "Sand", "total_mass"), last(&r_cpu, "Sand", "total_mass"), 1e-5, "MPM GPU/CPU mass");
        let (_, sink_gpu) = com_drop(&r_gpu, "Sand", 0.05);
        let (_, sink_cpu) = com_drop(&r_cpu, "Sand", 0.05);
        assert_rel_close(sink_gpu, sink_cpu, 0.02, "MPM GPU/CPU centre-of-mass sink");
        // Each backend against the oedometer closed form rho g h^2 / (3 M), M = E (1 - nu) / ((1 + nu)(1 - 2 nu)):
        // 0.486 mm (rho = 1000 kg/m^3, h = 0.20 m, E = 200 kPa, nu = 0.3). Released from rest the column rings as
        // sink * (1 - cos(w t)) with the fundamental period 4 h / sqrt(M / rho) = 0.049 s, so the mean over the window
        // [0.05, 0.15] s (2 periods) is within 2 / (w * 0.1 s) = 16 % of the static sink at worst. The 25 % adds the 5 %
        // of the benchmark in mpm_elastic_column_oedometer (grid transfer, nonlinear response).
        let m_oed = 2.0e5 * (1.0 - 0.3) / ((1.0 + 0.3) * (1.0 - 2.0 * 0.3));
        let sink_ref = 1000.0 * 9.81 * 0.20 * 0.20 / (3.0 * m_oed);
        assert_rel_close(sink_cpu, sink_ref, 0.25, "MPM CPU centre-of-mass sink vs rho g h^2 / (3 M)");
        assert_rel_close(sink_gpu, sink_ref, 0.25, "MPM GPU centre-of-mass sink vs rho g h^2 / (3 M)");
    }
}

#[test]
fn vbd_pin_modes_and_gpu_vs_cpu() {
    // 1. Cloth Sheet pin modes: square cloth (0.4 x 0.4 m) under gravity.
    //    `Top Edge` (y = +L/2) and `Start End` (x = -L/2) are 90-degree rotations -> equal com_z & max_disp.
    //    `Two Corners` pins fewer nodes than `Top Edge` -> sags more; `Both Ends` pins two edges -> sags less.
    let run_cloth = |pin: (&str, &str, &str)| -> (f64, f64) {
        let mut bld = B::new(&format!("vbd_cloth_{}", pin.2), "");
        bld.add(
            pin.0,
            "Cloth",
            100.0,
            100.0,
            &[
                ("kind", ch("Cloth Sheet")),
                ("dims", v3(0.4, 0.4, 0.002)),
                ("pos", v3(0.0, 0.0, 1.0)),
                ("nx", i(6)),
                ("ny", i(6)),
                ("rho", n(400.0)),
                ("young", n(5.0e4)),
                ("nu", n(0.3)),
                ("bending", n(1.0e-3)),
                ("damping", n(0.02)),
                ("substeps", i(4)),
                ("iterations", i(12)),
                (pin.1, ch(pin.2)),
                ("floor_z", n(-2.0)),
                ("backend", ch("CPU")),
            ],
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0, 0.0, -9.81];
        p.study.t_end = 0.6;
        p.study.dt = 0.005;
        p.study.out_dt = 0.02;
        let r = run(&p, 0);
        (last(&r, "Cloth", "com_z"), last(&r, "Cloth", "max_disp"))
    };

    let (cz_corners, d_corners) = run_cloth(("vbd_body", "pin_mode", "Two Corners"));
    let (cz_top, d_top) = run_cloth(("vbd_body", "pin_mode", "Top Edge"));
    let (cz_start, d_start) = run_cloth(("vbd_body", "pin_mode", "Start End"));
    let (cz_both, d_both) = run_cloth(("vbd_body", "pin_mode", "Both Ends"));

    // 90-degree symmetry between Top Edge and Start End (within 2% for diagonal triangulation orientation).
    assert_rel_close(1.0 - cz_top, 1.0 - cz_start, 0.02, "cloth Top Edge vs Start End drop");
    assert_rel_close(d_top, d_start, 0.02, "cloth Top Edge vs Start End max_disp");
    // Stiffness ordering across boundary constraints.
    assert!(cz_corners < cz_top - 1e-3 && d_corners > d_top, "Two Corners must sag more than Top Edge: {cz_corners:.4} vs {cz_top:.4}");
    assert!(cz_both > cz_start + 0.05 && d_both < d_start, "Both Ends must sag less than Start End: {cz_both:.4} vs {cz_start:.4}");

    // 2. Cable Rod with `Start End` pin mode hanging vertically under axial gravity:
    //    Exact uniaxial stretch u(s) = rho g (L s - s^2 / 2) / E -> tip = rho g L^2 / (2 E), com = rho g L^2 / (3 E).
    {
        const L: f64 = 0.50;
        const RHO: f64 = 1200.0;
        const E: f64 = 2.0e5;
        const G: f64 = 9.81;
        let pin = ("vbd_body", "pin_mode", "Start End");
        let mut bld = B::new("vbd_rod_start_end", "");
        bld.add(
            pin.0,
            "Rod",
            100.0,
            100.0,
            &[
                ("kind", ch("Cable Rod")),
                ("dims", v3(L, 0.01, 2.0)), // axis = 2 (+Z)
                ("pos", v3(0.0, 0.0, 0.0)),
                ("nx", i(20)),
                ("rho", n(RHO)),
                ("young", n(E)),
                ("bending", n(1.0e-5)),
                ("damping", n(0.03)),
                ("substeps", i(6)),
                ("iterations", i(15)),
                (pin.1, ch(pin.2)),
                ("floor_z", n(-5.0)),
                ("backend", ch("CPU")),
            ],
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0, 0.0, G]; // pulls free end along +Z away from pinned Start End at z = 0
        p.study.t_end = 1.0;
        p.study.dt = 0.005;
        p.study.out_dt = 0.02;
        let r = run(&p, 0);

        let u_com = last(&r, "Rod", "com_z") - 0.5 * L;
        let u_tip = last(&r, "Rod", "max_disp");
        let u_com_ref = RHO * G * L * L / (3.0 * E);
        let u_tip_ref = RHO * G * L * L / (2.0 * E);
        assert!(rel(u_com, u_com_ref) < 0.04, "Start End hanging rod com stretch {u_com:.6} m vs {u_com_ref:.6} m");
        assert!(rel(u_tip, u_tip_ref) < 0.04, "Start End hanging rod tip stretch {u_tip:.6} m vs {u_tip_ref:.6} m");
    }

    // 3. VBD GPU vs CPU parity (skip visibly if the omp-vbd / omp-gpu helper or a GPU device is unavailable).
    //    The compared quantity is the sink of the centre of mass (initial height minus height), 1.31 mm = 1.3 % of
    //    com_z = 0.10 m, so a 2 % tolerance on com_z itself (2 mm) would not resolve it. The 2 % tolerance on the sink
    //    is not derived from a bound on the f32 rounding.
    {
        if omp::vbd::link::locate_vbd().is_none() {
            if gpu_device_required() {
                panic!("OMP_REQUIRE_DEVICE is set, but omp-vbd / omp-gpu helper was not found");
            }
            skip_note("VBD GPU vs CPU check: omp-vbd / omp-gpu helper not found");
            return;
        }
        let mut p_cpu = demo_id("vbd_soft_column_self_weight");
        set_attr(&mut p_cpu, "vbd_body", "backend", ch("CPU"));
        p_cpu.study.substeps.mode = SteppingMode::Fixed;
        p_cpu.study.t_end = 0.30;

        let mut p_gpu = p_cpu.clone();
        set_attr(&mut p_gpu, "vbd_body", "backend", ch("GPU"));

        let r_gpu = run_case(&p_gpu, 0, &AtomicBool::new(false), &mut |_| {});
        if !gpu_run_usable(&r_gpu, "VBD") {
            return;
        }
        let r_cpu = run(&p_cpu, 0);
        let (sink_gpu, _) = com_drop(&r_gpu, "Column", 0.0);
        let (sink_cpu, _) = com_drop(&r_cpu, "Column", 0.0);
        assert_rel_close(sink_gpu, sink_cpu, 0.02, "VBD GPU/CPU centre-of-mass sink");
        assert_rel_close(last(&r_gpu, "Column", "max_disp"), last(&r_cpu, "Column", "max_disp"), 0.02, "VBD GPU/CPU max_disp");
    }
}

#[test]
fn hydroelastic_box_on_plane_and_box_on_box_pressure_equals_load_over_area() {
    // Rigid cube of mass m = 4.0 kg, side a = 0.20 m (half-extents 0.10 m, face area A = 0.04 m^2).
    // At static equilibrium under weight W = m g = 39.24 N:
    //   F_z = W,   p = W / A = 981.0 Pa,   delta = p * d_ref / E_h,   patch_area = A.
    const MASS: f64 = 4.0;
    const G: f64 = 9.81;
    const W: f64 = MASS * G;
    const HALF: f64 = 0.10;
    const AREA: f64 = (2.0 * HALF) * (2.0 * HALF);
    const P_EXACT: f64 = W / AREA;
    const EH: f64 = 1.0e6;
    const D_REF: f64 = 0.05;
    const DELTA_EXACT: f64 = P_EXACT * D_REF / EH;

    // 1. Box on Plane (`shape_a = "Box"`, `shape_b = "Plane"`).
    {
        let mut bld = B::new("hydro_box_on_plane", "");
        let bx = bld.add(
            "body",
            "TopBox",
            140.0,
            200.0,
            &[
                ("mass_mode", ch("Given mass and inertia")),
                ("mass", n(MASS)),
                ("inertia", v3(0.0267, 0.0267, 0.0267)),
                ("pos", v3(0.0, 0.0, HALF)),
                ("collide", b(false)),
            ],
        );
        bld.set_geom(bx, box_asset("TopBox", [0.0; 3], [2.0 * HALF; 3], [0.0; 3]));
        let (shape_a, shape_b) =
            (("hydroelastic_contact", "shape_a", "Box"), ("hydroelastic_contact", "shape_b", "Plane"));
        bld.add(
            shape_a.0,
            "Contact",
            420.0,
            200.0,
            &[
                ("body_a", Value::Text("TopBox".into())),
                ("body_b", Value::Text("ground".into())),
                (shape_a.1, ch(shape_a.2)),
                ("dims_a", v3(HALF, HALF, HALF)),
                (shape_b.1, ch(shape_b.2)),
                ("dims_b", v3(0.0, 0.0, 1.0)),
                ("hydro_modulus", n(EH)),
                ("d_ref", n(D_REF)),
                ("dissipation", n(2.0)),
                ("friction", n(0.0)),
                ("samples", i(8)),
            ],
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0, 0.0, -G];
        p.study.t_end = 1.0;
        p.study.dt = 0.001;
        p.study.out_dt = 0.01;
        let r = run(&p, 0);

        assert_rel_close(last(&r, "Contact", "fz"), W, 0.01, "box-on-plane fz");
        assert_rel_close(last(&r, "Contact", "patch_area"), AREA, 0.01, "box-on-plane patch_area");
        assert_rel_close(last(&r, "Contact", "peak_pressure"), P_EXACT, 0.015, "box-on-plane pressure = load/area");
        assert_rel_close(last(&r, "Contact", "max_penetration"), DELTA_EXACT, 0.015, "box-on-plane penetration");
    }

    // 2. Box on Box (`shape_a = "Box"`, `shape_b = "Box"`): top 0.2 m cube resting flat on fixed 0.3 x 0.3 x 0.1 m base.
    {
        let mut bld = B::new("hydro_box_on_box", "");
        let base = bld.add(
            "body",
            "BaseBox",
            140.0,
            320.0,
            &[
                ("fixed", b(true)),
                ("pos", v3(0.0, 0.0, 0.05)),
                ("collide", b(false)),
            ],
        );
        bld.set_geom(base, box_asset("BaseBox", [0.0; 3], [0.30, 0.30, 0.10], [0.0; 3]));
        let top = bld.add(
            "body",
            "TopBox",
            140.0,
            120.0,
            &[
                ("mass_mode", ch("Given mass and inertia")),
                ("mass", n(MASS)),
                ("inertia", v3(0.0267, 0.0267, 0.0267)),
                ("pos", v3(0.0, 0.0, 0.10 + HALF)),
                ("collide", b(false)),
            ],
        );
        bld.set_geom(top, box_asset("TopBox", [0.0; 3], [2.0 * HALF; 3], [0.0; 3]));
        let (shape_a, shape_b) =
            (("hydroelastic_contact", "shape_a", "Box"), ("hydroelastic_contact", "shape_b", "Box"));
        bld.add(
            shape_a.0,
            "BoxContact",
            420.0,
            200.0,
            &[
                ("body_a", Value::Text("TopBox".into())),
                ("body_b", Value::Text("BaseBox".into())),
                (shape_a.1, ch(shape_a.2)),
                ("dims_a", v3(HALF, HALF, HALF)),
                (shape_b.1, ch(shape_b.2)),
                ("dims_b", v3(0.15, 0.15, 0.05)),
                ("hydro_modulus", n(EH)),
                ("d_ref", n(D_REF)),
                ("dissipation", n(2.0)),
                ("friction", n(0.0)),
                ("samples", i(8)),
            ],
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0, 0.0, -G];
        p.study.t_end = 1.0;
        p.study.dt = 0.001;
        p.study.out_dt = 0.01;
        let r = run(&p, 0);

        assert_rel_close(last(&r, "BoxContact", "fz"), W, 0.01, "box-on-box fz");
        assert_rel_close(last(&r, "BoxContact", "patch_area"), AREA, 0.02, "box-on-box patch_area");
        assert_rel_close(last(&r, "BoxContact", "peak_pressure"), P_EXACT, 0.02, "box-on-box pressure = load/area");
        assert_rel_close(last(&r, "BoxContact", "max_penetration"), DELTA_EXACT, 0.02, "box-on-box penetration");
    }
}


// Merged from continuum/options_sph.rs
mod merged_options_sph {
    // SPH dropdown options (`sph_domain`, `sph_liquid`, `sph_inlet`, `sph_body`): every non-default option of the
    // attributes below is run on a small model and checked against a closed form that distinguishes it from the default.
    //
    // References (all closed forms of the lattice construction or textbook physics, no stored outputs):
    // - Hydrostatics, White, *Fluid Mechanics*, ch. 2: `p(y) = rho g (H - y)`, so the probe pressure difference of a liquid
    //   at rest is `rho g dy` and the liquid mass is `rho V`.
    // - Fluid presets: the open-literature densities of the preset table (engine oil at 80 C 835 kg/m^3, ethylene glycol
    //   50 % at 20 C 1072 kg/m^3, liquid oxygen at 90 K 1141 kg/m^3, honey 1420 kg/m^3).
    // - Particle spacing presets (2D, longest side `L`): `dx = L / {50, 120, 160}` for Draft / Fine / Ultra. The seeded
    //   liquid box is a lattice of `round(a / dx) * round(b / dx)` particles, so the count of fluid particles follows from
    //   `dx` in closed form. Region and emitter presets (longest span `S`): `dx = S / {20, 40, 64, 96}` for
    //   Draft / Standard / Fine / Ultra.
    // - Staggered packing shifts alternate rows by `-/+ dx / 4`, which moves the centre of mass of a box with an odd number
    //   of rows by `-dx / (4 n_rows)`.
    // - Emitter: a layer of `round(a / dx)` particles leaves the nozzle every `dx` of travel, each layer carrying the mass
    //   `rho a dx d`, so the mass at time `T` is `floor(u T / dx) rho a d dx`, within one layer of `rho a d u T`.
    // - Discs and cylinders: area `pi r^2`, volume `pi r^2 h`; lattice point counts agree to about `r / dx` points of the
    //   boundary length.
    // - Archimedes: the force on a submerged body is the weight of the displaced liquid `rho g V`.
    // - Carreau-Yasuda shear thinning, Bird, Armstrong & Hassager, *Dynamics of Polymeric Liquids*, vol. 1, section 4.1,
    //   against an independent 1-D finite-volume channel.

    use crate::common::*;
    use omp::model::SteppingMode;

    const RHO: f64 = 998.2;
    const G: f64 = 9.81;

    /// Measure-name token: alphanumerics of `s`, other characters as `_`.
    fn tok(s: &str) -> String {
        s.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect()
    }

    fn mean_after(t: &[f64], y: &[f64], t0: f64) -> f64 {
        let v: Vec<f64> = t.iter().zip(y).filter(|(t, _)| **t >= t0).map(|(_, y)| *y).collect();
        assert!(!v.is_empty(), "no samples at t >= {t0}");
        v.iter().sum::<f64>() / v.len() as f64
    }

    /// Hydrostatic 2D tank example (water column 0.10 m high, probes at y = 0.01 .. 0.07 m).
    fn tank(dx: f64, t_end: f64) -> Project {
        let mut p = demo_id("sph_hydrostatic_tank");
        set_attr(&mut p, "sph_domain", "dx", n(dx));
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.t_end = t_end;
        p
    }

    /// Liquid mass, mean pressures of probes 1 (y = 0.01 m) and 3 (y = 0.05 m) after 0.2 s.
    fn tank_readout(r: &CaseResult) -> (f64, f64, f64) {
        (
            last(r, "Tank", "liquid mass"),
            mean_after(&r.time, &channel(r, "Probe 1", "pressure"), 0.20),
            mean_after(&r.time, &channel(r, "Probe 3", "pressure"), 0.20),
        )
    }

    #[test]
    fn sph_fluid_presets_hydrostatic_density() {
        // liquid column 0.10 x 0.10 m, out-of-plane depth 0.05 m: m = rho V, p(y) = rho g (0.10 - y)
        for (kind, key, opt, rho) in [
            ("sph_domain", "fluid", "SAE 5W-30 Oil (80 °C)", 835.0),
            ("sph_domain", "fluid", "Ethylene Glycol 50% (20 °C)", 1072.0),
            ("sph_domain", "fluid", "Liquid Oxygen (90 K)", 1141.0),
            ("sph_domain", "fluid", "Honey / Viscous", 1420.0),
        ] {
            let mut p = tank(0.005, 0.45);
            set_attr(&mut p, kind, key, ch(opt));
            let r = run(&p, 0);
            let (m, p1, p3) = tank_readout(&r);
            let m_ref = rho * 0.10 * 0.10 * 0.05;
            assert_rel_close(m, m_ref, 1e-3, &format!("{opt} liquid mass"));
            // difference of the probes 0.04 m apart: the free-surface offset of the particle column cancels
            let dp_ref = rho * G * 0.04;
            crate::common::measure(&format!("dp_{}", tok(opt)), p1 - p3, dp_ref);
            // sampling noise of a weakly compressible column: +2.6 % (ethylene glycol), +2.8 % (liquid oxygen) and -0.08 %
            // (honey) of the 0.04 m difference observed; bound 4.5 %
            assert!(rel(p1 - p3, dp_ref) < 0.045, "{opt}: p(0.01) - p(0.05) = {:.1} Pa vs rho g dy = {dp_ref:.1} Pa", p1 - p3);
            assert!(rel(p1, rho * G * 0.09) < 0.10, "{opt}: p(0.01) = {p1:.1} Pa vs rho g 0.09 = {:.1} Pa", rho * G * 0.09);
        }
    }

    #[test]
    fn sph_solver_and_kernel_options_differ_from_default_and_stay_hydrostatic() {
        let base = run(&tank(0.005, 0.45), 0);
        let base_series = channel(&base, "Probe 1", "pressure");
        for (kind, key, opt) in [
            ("sph_domain", "solver", "δ-WCSPH (weakly compressible)"),
            ("sph_domain", "kernel", "Cubic spline"),
        ] {
            let mut p = tank(0.005, 0.45);
            set_attr(&mut p, kind, key, ch(opt));
            let r = run(&p, 0);
            let (m, p1, p3) = tank_readout(&r);
            assert_rel_close(m, RHO * 0.10 * 0.10 * 0.05, 1e-3, &format!("{opt} liquid mass"));
            let dp_ref = RHO * G * 0.04;
            crate::common::measure(&format!("dp_{key}"), p1 - p3, dp_ref);
            // sampling noise of the weakly compressible column: +3.6 % observed for the delta-WCSPH solver (bound 6 %), -0.78 %
            // for the cubic-spline kernel (bound 1.3 %)
            let tol = if key == "solver" { 0.06 } else { 0.013 };
            assert!(rel(p1 - p3, dp_ref) < tol, "{opt}: p(0.01) - p(0.05) = {:.1} Pa vs {dp_ref:.1} Pa", p1 - p3);
            // not silently ignored: the probe pressure history differs from the default option run
            let series = channel(&r, "Probe 1", "pressure");
            assert_eq!(series.len(), base_series.len(), "{opt}: sample count");
            let max_diff = series.iter().zip(&base_series).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
            crate::common::measure(&format!("series_diff_{key}"), max_diff, f64::NAN);
            assert!(max_diff > 1e-3, "{opt}: pressure history identical to the default option (max diff {max_diff:.3e} Pa)");
        }
    }

    /// Hydrostatic tank rotated into the plane `plane_idx` (0 x-y, 1 x-z, 2 y-z) with gravity along its vertical axis.
    /// Returns (liquid mass, probe pressure at 0.02 m, probe pressure at 0.06 m).
    fn plane_tank(plane_idx: usize, plane_opt: Option<&str>) -> (f64, f64, f64) {
        let (dom_c, dom_sz, liq_c, liq_sz, p1_pos, p2_pos, grav) = match plane_idx {
            0 => (
                [0.05, 0.07, 0.0],
                [0.10, 0.14, 0.05],
                [0.05, 0.05, 0.0],
                [0.10, 0.10, 0.05],
                [0.05, 0.02, 0.0],
                [0.05, 0.06, 0.0],
                [0.0, -G, 0.0],
            ),
            1 => (
                [0.05, 0.0, 0.07],
                [0.10, 0.05, 0.14],
                [0.05, 0.0, 0.05],
                [0.10, 0.05, 0.10],
                [0.05, 0.0, 0.02],
                [0.05, 0.0, 0.06],
                [0.0, 0.0, -G],
            ),
            _ => (
                [0.0, 0.05, 0.07],
                [0.05, 0.10, 0.14],
                [0.0, 0.05, 0.05],
                [0.05, 0.10, 0.10],
                [0.0, 0.05, 0.02],
                [0.0, 0.05, 0.06],
                [0.0, 0.0, -G],
            ),
        };
        let mut bld = B::new(&format!("sph_plane_{plane_idx}"), "");
        let col = bld.add(
            "sph_liquid",
            "Water",
            100.0,
            200.0,
            &[("center", v3(liq_c[0], liq_c[1], liq_c[2])), ("size", v3(liq_sz[0], liq_sz[1], liq_sz[2]))],
        );
        let mut dom_params: Vec<(&str, Value)> = vec![
            ("wall_mode", ch("Open top (tank)")),
            ("center", v3(dom_c[0], dom_c[1], dom_c[2])),
            ("size", v3(dom_sz[0], dom_sz[1], dom_sz[2])),
            ("detail", ch("Custom (spacing Δx)")),
            ("dx", n(0.005)),
            ("cfl", n(0.2)),
            ("surface_tension", n(0.0)),
            ("output_detail", ch("Custom")),
            ("frame_px", i(48)),
            ("gravity", b(true)),
        ];
        if let Some(pl) = plane_opt {
            dom_params.push(("plane", ch(pl)));
        }
        let dom = bld.add("sph_domain", "Tank", 360.0, 200.0, &dom_params);
        let pr1 = bld.add("sph_probe", "P1", 600.0, 140.0, &[("pos", v3(p1_pos[0], p1_pos[1], p1_pos[2]))]);
        let pr2 = bld.add("sph_probe", "P2", 600.0, 260.0, &[("pos", v3(p2_pos[0], p2_pos[1], p2_pos[2]))]);
        bld.con(col, "domain", dom, "objects");
        bld.con(pr1, "domain", dom, "objects");
        bld.con(pr2, "domain", dom, "objects");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = grav;
        p.study.t_end = 0.25;
        p.study.dt = 0.005;
        p.study.out_dt = 0.005;
        let r = run(&p, 0);
        (
            last(&r, "Tank", "liquid mass"),
            mean_after(&r.time, &channel(&r, "P1", "pressure"), 0.10),
            mean_after(&r.time, &channel(&r, "P2", "pressure"), 0.10),
        )
    }

    #[test]
    fn sph_plane_options_match_hydrostatics_and_default_plane() {
        let xy = plane_tank(0, None);
        for (kind, key, opt, idx) in [
            ("sph_domain", "plane", "x–z (y normal)", 1usize),
            ("sph_domain", "plane", "y–z (x normal)", 2usize),
        ] {
            let _ = (kind, key);
            let v = plane_tank(idx, Some(opt));
            assert_rel_close(v.0, RHO * 0.10 * 0.10 * 0.05, 1e-3, &format!("{opt} liquid mass"));
            // probes 0.08 m and 0.04 m below the free surface (0.10 m column)
            // +0.16 % and -0.5 % observed; bound 1 %
            assert!(rel(v.1, RHO * G * 0.08) < 0.01, "{opt}: P1 = {:.1} Pa vs {:.1} Pa", v.1, RHO * G * 0.08);
            assert!(rel(v.2, RHO * G * 0.04) < 0.01, "{opt}: P2 = {:.1} Pa vs {:.1} Pa", v.2, RHO * G * 0.04);
            // the same 2D problem in a rotated plane projects onto identical solver coordinates
            crate::common::measure(&format!("p1_vs_xy_{idx}"), v.1, xy.1);
            crate::common::measure(&format!("p2_vs_xy_{idx}"), v.2, xy.2);
            assert_rel_close(v.0, xy.0, 1e-6, &format!("{opt} mass vs x-y"));
            // the rotated plane runs the identical solver problem: 0 observed
            assert_rel_close(v.1, xy.1, 1e-9, &format!("{opt} P1 vs x-y"));
            assert_rel_close(v.2, xy.2, 1e-9, &format!("{opt} P2 vs x-y"));
        }
    }

    #[test]
    fn sph_dim_3d_hydrostatic_cube() {
        // water cube 0.08^3 m in an open-top 3D tank, dx = 0.01 m (512 particles)
        for (kind, key, opt) in [("sph_domain", "dim", "3D")] {
            let mut bld = B::new("sph_3d_hydrostatic", "");
            let col = bld.add(
                "sph_liquid",
                "Water",
                100.0,
                200.0,
                &[("center", v3(0.04, 0.04, 0.04)), ("size", v3(0.08, 0.08, 0.08))],
            );
            let dom = bld.add(
                kind,
                "Tank3D",
                360.0,
                200.0,
                &[
                    (key, ch(opt)),
                    ("wall_mode", ch("Open top (tank)")),
                    ("center", v3(0.04, 0.04, 0.06)),
                    ("size", v3(0.08, 0.08, 0.12)),
                    ("detail", ch("Custom (spacing Δx)")),
                    ("dx", n(0.01)),
                    ("cfl", n(0.25)),
                    ("surface_tension", n(0.0)),
                    ("output_detail", ch("Custom")),
                    ("frame_px", i(48)),
                    ("vol_cells", i(16)),
                    ("gravity", b(true)),
                ],
            );
            let p_low = bld.add("sph_probe", "Low", 600.0, 140.0, &[("pos", v3(0.04, 0.04, 0.02))]);
            let p_hi = bld.add("sph_probe", "High", 600.0, 260.0, &[("pos", v3(0.04, 0.04, 0.05))]);
            bld.con(col, "domain", dom, "objects");
            bld.con(p_low, "domain", dom, "objects");
            bld.con(p_hi, "domain", dom, "objects");
            let mut p = bld.p;
            p.study.kind = StudyKind::Transient;
            p.study.substeps.mode = SteppingMode::Fixed;
            p.study.gravity = [0.0, 0.0, -G];
            p.study.t_end = 0.35;
            p.study.dt = 0.005;
            p.study.out_dt = 0.005;
            let r = run(&p, 0);
            assert_rel_close(last(&r, "Tank3D", "liquid mass"), RHO * 0.08 * 0.08 * 0.08, 1e-3, "3D liquid mass");
            assert!(
                last(&r, "Tank3D", "active particles") >= 8.0 * 8.0 * 8.0,
                "3D run must carry the 8 x 8 x 8 particle lattice"
            );
            let lo = mean_after(&r.time, &channel(&r, "Low", "pressure"), 0.15);
            let hi = mean_after(&r.time, &channel(&r, "High", "pressure"), 0.15);
            // probes 0.03 m apart: gradient rho g dz = 293.8 Pa; 5 % = sampling noise of the 8-particle column
            let dp_ref = RHO * G * 0.03;
            crate::common::measure("dp_3d", lo - hi, dp_ref);
            // +1.4 % observed; bound 2.2 %
            assert!(rel(lo - hi, dp_ref) < 0.022, "3D hydrostatic gradient {:.1} Pa vs rho g dz = {dp_ref:.1} Pa", lo - hi);
        }
    }

    /// Independent 1-D reference for a liquid released from rest between two plates (half gap `h`) under gravity `g` with a
    /// shear-rate dependent kinematic viscosity: `du/dt = g + d/dy (nu(|du/dy|) du/dy)`, symmetric about the centre line, no
    /// slip at `y = h`. Finite volumes (100 cells), explicit Euler at a quarter of the diffusive limit. Returns the time mean
    /// of the centre-line speed over `[t0, t1]`.
    fn plate_channel_centre_speed(nu: &dyn Fn(f64) -> f64, g: f64, h: f64, t0: f64, t1: f64) -> f64 {
        const N: usize = 100;
        let dy = h / N as f64;
        let nu_max = nu(0.0).max(nu(1.0e6)).max(nu(1.0e3)).max(nu(10.0));
        let dt = 0.25 * dy * dy / nu_max;
        let mut u = vec![0.0_f64; N];
        let (mut acc, mut cnt, mut t) = (0.0_f64, 0usize, 0.0_f64);
        while t < t1 {
            let mut flux = vec![0.0_f64; N + 1];
            for j in 1..=N {
                let (ua, ub, d) = if j < N { (u[j - 1], u[j], dy) } else { (u[N - 1], 0.0, 0.5 * dy) };
                let sr = (ub - ua) / d;
                flux[j] = nu(sr.abs()) * sr;
            }
            for j in 0..N {
                u[j] += dt * (g + (flux[j + 1] - flux[j]) / dy);
            }
            t += dt;
            if t >= t0 {
                acc += u[0];
                cnt += 1;
            }
        }
        acc / cnt.max(1) as f64
    }

    /// Centre-line fall speed in a vertical 0.06 m channel between two particle walls, for a rheology option.
    fn channel_speed(rheo: &str, nu_const: f64) -> f64 {
        let mut bld = B::new("sph_cy_channel", "");
        let liq = bld.add("sph_liquid", "Fluid", 100.0, 200.0, &[("center", v3(0.05, 0.14, 0.0)), ("size", v3(0.06, 0.16, 0.02))]);
        let wall_l = bld.add(
            "sph_body",
            "LeftWall",
            100.0,
            80.0,
            &[("shape", ch("Box")), ("pos", v3(0.01, 0.12, 0.0)), ("size", v3(0.02, 0.24, 0.02)), ("loads", b(false))],
        );
        let wall_r = bld.add(
            "sph_body",
            "RightWall",
            100.0,
            320.0,
            &[("shape", ch("Box")), ("pos", v3(0.09, 0.12, 0.0)), ("size", v3(0.02, 0.24, 0.02)), ("loads", b(false))],
        );
        let dom = bld.add(
            "sph_domain",
            "Channel",
            360.0,
            200.0,
            &[
                ("fluid", ch("Custom")),
                ("rho", n(1000.0)),
                ("nu", n(nu_const)),
                ("rheology", ch(rheo)),
                ("cy_nu0", n(2.0e-2)),
                ("cy_nu_inf", n(2.0e-3)),
                ("cy_lambda", n(0.5)),
                ("cy_n", n(0.4)),
                ("cy_a", n(2.0)),
                ("wall_mode", ch("Open all (free)")),
                ("center", v3(0.05, 0.12, 0.0)),
                ("size", v3(0.10, 0.24, 0.02)),
                ("detail", ch("Custom (spacing Δx)")),
                ("dx", n(0.005)),
                ("alpha_visc", n(0.0)),
                ("xsph", n(0.0)),
                ("surface_tension", n(0.0)),
                ("output_detail", ch("Custom")),
                ("frame_px", i(48)),
                ("gravity", b(true)),
            ],
        );
        let pr = bld.add("sph_probe", "Center", 600.0, 200.0, &[("pos", v3(0.05, 0.10, 0.0))]);
        for c in [liq, wall_l, wall_r, pr] {
            bld.con(c, "domain", dom, "objects");
        }
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0, -9.81, 0.0];
        p.study.t_end = 0.12;
        p.study.dt = 0.005;
        p.study.out_dt = 0.005;
        let r = run(&p, 0);
        -mean_after(&r.time, &channel(&r, "Center", "velocity y"), 0.06)
    }

    #[test]
    fn sph_carreau_yasuda_rheology_shear_thins() {
        let (nu0, nu_inf, lam, n_cy, a_cy) = (2.0e-2_f64, 2.0e-3_f64, 0.5_f64, 0.4_f64, 2.0_f64);
        let cy = move |gd: f64| nu_inf + (nu0 - nu_inf) * (1.0 + (lam * gd).powf(a_cy)).powf((n_cy - 1.0) / a_cy);
        let ref_cy = plate_channel_centre_speed(&cy, 9.81, 0.03, 0.06, 0.12);
        let ref_hi = plate_channel_centre_speed(&|_| nu0, 9.81, 0.03, 0.06, 0.12);
        let v_newton_hi = channel_speed("Newtonian", nu0);
        for (kind, key, opt) in [("sph_domain", "rheology", "Carreau-Yasuda")] {
            let _ = (kind, key);
            let v_cy = channel_speed(opt, nu0);
            crate::common::measure("cy_v", v_cy, ref_cy);
            crate::common::measure("newton_nu0_v", v_newton_hi, ref_hi);
            // 20 %: the wall position of a particle boundary is known to about dx / 2 = 2.5 mm of the 30 mm half gap
            // +4.6 % observed (the 1-D channel closed form against 3-D particles); bound 7 %
            assert_rel_close(v_cy, ref_cy, 0.07, "Carreau-Yasuda centre-line speed vs 1-D plate channel");
            // shear thinning: faster than the Newtonian liquid at the zero-shear viscosity
            assert!(v_cy > v_newton_hi * 1.15, "Carreau-Yasuda {v_cy:.4} m/s must exceed Newtonian nu0 {v_newton_hi:.4} m/s");
        }
    }

    /// [`tank`] with a small `0.05 x 0.03 m` liquid block (cheap at fine spacing), one output step.
    fn small_block_tank(dx: f64) -> Project {
        let mut p = tank(dx, 0.005);
        set_attr(&mut p, "sph_liquid", "center", v3(0.025, 0.015, 0.0));
        set_attr(&mut p, "sph_liquid", "size", v3(0.05, 0.03, 0.05));
        p
    }

    /// Number of fluid particles of the seeded liquid block after one step.
    fn fluid_count(p: &Project) -> f64 {
        let r = run(p, 0);
        last(&r, "Tank", "active particles")
    }

    /// Lattice particles of the `0.05 x 0.03 m` block at spacing `dx`.
    fn block_lattice(dx: f64) -> f64 {
        (0.05_f64 / dx).round() * (0.03_f64 / dx).round()
    }

    #[test]
    fn sph_domain_detail_presets_set_particle_spacing() {
        // 2D domain 0.10 x 0.14 m: longest side 0.14 m; liquid block 0.05 x 0.03 m -> round(0.05 / dx) round(0.03 / dx) particles
        for (kind, key, opt, div) in [
            ("sph_domain", "detail", "Draft (coarse, fast)", 50.0_f64),
            ("sph_domain", "detail", "Fine (high detail)", 120.0_f64),
            ("sph_domain", "detail", "Ultra (very fine)", 160.0_f64),
            ("sph_domain", "detail", "Custom (particles across)", 28.0_f64),
        ] {
            let dx = 0.14_f64 / div;
            let mut p = small_block_tank(0.005);
            set_attr(&mut p, kind, key, ch(opt));
            if opt.starts_with("Custom (particles") {
                set_attr(&mut p, kind, "particles_across", i(div as i64));
            }
            let n_opt = fluid_count(&p);
            let lattice = block_lattice(dx);
            crate::common::measure(&format!("fluid_count_{}", tok(opt)), n_opt, lattice);
            assert_eq!(n_opt, lattice, "{opt}: fluid particles {n_opt} vs lattice {lattice} at dx = {dx:.6e} m");
            // identical to the explicit spacing of the same value
            let mut q = small_block_tank(dx);
            set_attr(&mut q, kind, "detail", ch("Custom (spacing Δx)"));
            assert_eq!(n_opt, fluid_count(&q), "{opt}: differs from the explicit spacing {dx:.6e} m");
        }
    }

    #[test]
    fn sph_custom_spacing_sets_particle_count() {
        // the explicit spacing of the seeded 0.05 x 0.03 m block: round(0.05 / dx) round(0.03 / dx) particles
        for (kind, key, opt) in [("sph_domain", "detail", "Custom (spacing Δx)")] {
            for dx in [0.01_f64, 0.005, 0.0025] {
                let mut p = small_block_tank(dx);
                set_attr(&mut p, kind, key, ch(opt));
                let n_p = fluid_count(&p);
                let lattice = block_lattice(dx);
                assert_eq!(n_p, lattice, "dx = {dx}: fluid particles {n_p} vs {lattice}");
            }
        }
    }

    #[test]
    fn sph_wall_mode_geometry_asset_hydrostatic() {
        // closed container built from a 0.10 x 0.14 m rectangle asset around the 0.10 m water column
        for (kind, key, opt) in [("sph_domain", "wall_mode", "Geometry asset")] {
            let mut p = tank(0.005, 0.45);
            set_attr(&mut p, kind, key, ch(opt));
            let dom = p.components.iter().find(|c| c.kind == kind).expect("sph_domain").id;
            let aid = p.add_geometry(rect_asset("Container", [0.05, 0.07], [0.10, 0.14], 0.0));
            p.bind_geometry(dom, aid, None, None);
            let r = run(&p, 0);
            let (m, p1, p3) = tank_readout(&r);
            assert_rel_close(m, RHO * 0.10 * 0.10 * 0.05, 1e-3, "liquid mass in the asset container");
            let dp_ref = RHO * G * 0.04;
            crate::common::measure("dp_asset_walls", p1 - p3, dp_ref);
            // +2.8 % observed (sampling noise of the weakly compressible column); bound 4.5 %
            assert!(rel(p1 - p3, dp_ref) < 0.045, "asset container: p(0.01) - p(0.05) = {:.1} Pa vs {dp_ref:.1} Pa", p1 - p3);
            assert!(rel(p1, RHO * G * 0.09) < 0.10, "asset container: p(0.01) = {p1:.1} Pa vs {:.1} Pa", RHO * G * 0.09);
        }
    }

    /// Initial liquid mass of a single `sph_liquid` region in an open (no walls, no gravity) domain; `dim3` selects a 3D domain.
    fn source_mass(dim3: bool, liq: &[(&str, Value)], geom: Option<GeometryAsset>) -> f64 {
        let mut bld = B::new("sph_source", "");
        let l = bld.add("sph_liquid", "Liq", 100.0, 200.0, liq);
        if let Some(g) = geom {
            bld.set_geom(l, g);
        }
        let (center, size, dx) = if dim3 {
            (v3(0.07, 0.07, 0.07), v3(0.14, 0.14, 0.14), 0.005)
        } else {
            (v3(0.10, 0.10, 0.0), v3(0.20, 0.20, 0.05), 0.0025)
        };
        let mut dp: Vec<(&str, Value)> = vec![
            ("wall_mode", ch("Open all (free)")),
            ("center", center),
            ("size", size),
            ("detail", ch("Custom (spacing Δx)")),
            ("dx", n(dx)),
            ("surface_tension", n(0.0)),
            ("output_detail", ch("Custom")),
            ("frame_px", i(40)),
            ("vol_cells", i(16)),
            ("gravity", b(false)),
        ];
        if dim3 {
            dp.push(("dim", ch("3D")));
        }
        let dom = bld.add("sph_domain", "Dom", 360.0, 200.0, &dp);
        bld.con(l, "domain", dom, "objects");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0; 3];
        p.study.t_end = 0.005;
        p.study.dt = 0.005;
        p.study.out_dt = 0.005;
        let r = run(&p, 0);
        channel(&r, "Dom", "liquid mass")[0]
    }

    #[test]
    fn sph_liquid_region_shapes_seed_the_geometric_volume() {
        // disc of radius 0.04 m and depth 0.05 m, lattice 2.5 mm: mass = rho pi r^2 d, lattice error about 1 %
        let m_disc = RHO * std::f64::consts::PI * 0.04 * 0.04 * 0.05;
        for (kind, key, opt) in [("sph_liquid", "source", "Sphere / circle")] {
            let m = source_mass(false, &[(key, ch(opt)), ("center", v3(0.10, 0.10, 0.0)), ("radius", n(0.04))], None);
            crate::common::measure("disc_mass", m, m_disc);
            // -0.90 % observed (lattice sampling of the 2.5 mm lattice); bound 1.5 %
            assert!(rel(m, m_disc) < 0.015, "{kind} {opt}: mass {m:.5} kg vs rho pi r^2 d = {m_disc:.5} kg");
        }
        // the same disc as a bound geometry asset (32-gon, area 0.64 % below the circle)
        for (kind, key, opt) in [("sph_liquid", "source", "Geometry asset")] {
            let m = source_mass(
                false,
                &[(key, ch(opt)), ("center", v3(0.10, 0.10, 0.0))],
                Some(circle_asset("Disc", [0.10, 0.10], 0.04)),
            );
            crate::common::measure("asset_disc_mass", m, m_disc);
            // +0.96 % observed (lattice sampling of the 2.5 mm lattice inside the 32-gon)
            assert!(rel(m, m_disc) < 0.015, "{kind} {opt}: mass {m:.5} kg vs rho pi r^2 d = {m_disc:.5} kg");
        }
        // 3D cylinder radius 0.03 m, height 0.04 m, lattice 5 mm (r / dx = 6): mass = rho pi r^2 h
        let m_cyl = RHO * std::f64::consts::PI * 0.03 * 0.03 * 0.04;
        for (kind, key, opt) in [("sph_liquid", "source", "Cylinder")] {
            let m = source_mass(
                true,
                &[(key, ch(opt)), ("center", v3(0.07, 0.07, 0.07)), ("radius", n(0.03)), ("height", n(0.04))],
                None,
            );
            crate::common::measure("cylinder_mass", m, m_cyl);
            // -0.09 % observed
            assert!(rel(m, m_cyl) < 0.002, "{kind} {opt}: mass {m:.5} kg vs rho pi r^2 h = {m_cyl:.5} kg");
        }
    }

    /// Fluid particles and first-sample centre of mass x of a `0.30 x 0.055 m` liquid strip (domain without walls or gravity).
    fn strip(extra: &[(&str, Value)]) -> (f64, f64, f64) {
        let mut bld = B::new("sph_strip", "");
        let mut lp: Vec<(&str, Value)> = vec![("center", v3(0.15, 0.0275, 0.0)), ("size", v3(0.30, 0.055, 0.02))];
        lp.extend(extra.iter().cloned());
        let l = bld.add("sph_liquid", "Liq", 100.0, 200.0, &lp);
        let dom = bld.add(
            "sph_domain",
            "Dom",
            360.0,
            200.0,
            &[
                ("wall_mode", ch("Open all (free)")),
                ("center", v3(0.20, 0.10, 0.0)),
                ("size", v3(0.40, 0.20, 0.02)),
                ("detail", ch("Custom (spacing Δx)")),
                ("dx", n(0.01)),
                ("surface_tension", n(0.0)),
                ("output_detail", ch("Custom")),
                ("frame_px", i(40)),
                ("gravity", b(false)),
            ],
        );
        bld.con(l, "domain", dom, "objects");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0; 3];
        p.study.t_end = 0.005;
        p.study.dt = 0.005;
        p.study.out_dt = 0.005;
        let r = run(&p, 0);
        (
            last(&r, "Dom", "active particles"),
            channel(&r, "Dom", "center of mass x")[0],
            channel(&r, "Dom", "liquid mass")[0],
        )
    }

    #[test]
    fn sph_liquid_detail_presets_set_particle_spacing() {
        // longest span 0.30 m, domain spacing 0.01 m (region spacing bounded to [0.0025, 0.02] m): the lattice of the
        // 0.30 x 0.055 m strip has round(0.30 / dx) * round(0.055 / dx) particles
        for (kind, key, opt, div) in [
            ("sph_liquid", "detail", "Draft (coarse)", 20.0_f64),
            ("sph_liquid", "detail", "Standard", 40.0_f64),
            ("sph_liquid", "detail", "Fine", 64.0_f64),
            ("sph_liquid", "detail", "Ultra", 96.0_f64),
            ("sph_liquid", "detail", "Custom (particles across)", 40.0_f64),
            ("sph_liquid", "detail", "Custom (spacing Δx)", 0.0_f64),
        ] {
            let dx = if div > 0.0 { 0.30_f64 / div } else { 0.005 };
            let mut extra = vec![(key, ch(opt)), ("dx", n(0.005))];
            if opt.starts_with("Custom (particles") {
                extra.push(("particles_across", i(div as i64)));
            }
            let (count, _, mass) = strip(&extra);
            let lattice = (0.30_f64 / dx).round() * (0.055_f64 / dx).round();
            crate::common::measure("strip_count", count, lattice);
            assert_eq!(count, lattice, "{kind} {opt}: particles {count} vs round(0.30/dx) round(0.055/dx) = {lattice}, dx = {dx:.6e}");
            // the 2D solver takes the out-of-plane depth as max(domain depth, 2 dx): rows with 2 dx <= 0.02 m keep the
            // domain depth here, the Draft row is the subject of the test below
            if 2.0 * dx <= 0.02 {
                assert_rel_close(mass, RHO * 0.30 * 0.055 * 0.02, 1e-3, &format!("{opt} liquid mass"));
            }
        }
    }

    #[test]
    fn sph_coarse_liquid_spacing_keeps_the_domain_depth_in_the_liquid_mass() {
        // Draft (coarse) seeds the 0.30 x 0.055 m strip with dx = 0.015 m in a domain of depth 0.02 m: the liquid mass is
        // rho A depth = 0.329 kg whatever the particle spacing (the lattice particle masses are normalised to the
        // region area, 1e-3 as in the other rows).
        let (_, _, mass) = strip(&[("detail", ch("Draft (coarse)")), ("dx", n(0.005))]);
        crate::common::measure("draft_coarse_liquid_mass", mass, RHO * 0.30 * 0.055 * 0.02);
        assert_rel_close(mass, RHO * 0.30 * 0.055 * 0.02, 1e-3, "Draft (coarse) liquid mass at domain depth 0.02 m");
    }

    #[test]
    fn sph_liquid_packing_options_shift_the_lattice() {
        let (n_cart, x_cart, m_cart) = strip(&[("detail", ch("Custom (spacing Δx)")), ("dx", n(0.005))]);
        assert!((x_cart - 0.15).abs() < 1e-9, "Cartesian centre of mass x {x_cart} vs 0.15");
        for (kind, key, opt) in [
            ("sph_liquid", "packing", "Staggered (HCP / triangular)"),
            ("sph_liquid", "packing", "Jittered lattice (anti-aliasing)"),
        ] {
            let (count, x_com, mass) = strip(&[("detail", ch("Custom (spacing Δx)")), ("dx", n(0.005)), (key, ch(opt))]);
            // same lattice cells (same count, same mass, volume preserving) ...
            assert_eq!(count, n_cart, "{kind} {opt}: particle count");
            assert_rel_close(mass, m_cart, 1e-9, &format!("{opt} liquid mass"));
            // ... with moved particles
            if opt.starts_with("Staggered") {
                // 11 rows alternately shifted by -dx/4 (6 rows) and +dx/4 (5 rows): centre of mass x moves by -dx / (4 * 11)
                let expect = 0.15 - 0.005 / (4.0 * 11.0);
                crate::common::measure("staggered_com_x", x_com, expect);
                assert!((x_com - expect).abs() < 1e-7, "{opt}: centre of mass x {x_com:.9} vs {expect:.9}");
            } else {
                let shift = x_com - 0.15;
                crate::common::measure("jitter_com_x_shift", shift, f64::NAN);
                // jitter within +/- 0.15 dx per particle, so the mean shift stays below 0.15 dx
                assert!(shift.abs() > 1e-9 && shift.abs() < 0.15 * 0.005, "{opt}: centre of mass x shift {shift:.3e} m");
            }
        }
    }

    /// Emitter jet along +x in a domain without walls and gravity (nozzle width 0.30 m, speed 1 m/s, depth 0.02 m, domain
    /// spacing 0.01 m). Returns (active particles, liquid mass, density error history, end time).
    fn jet(extra: &[(&str, Value)]) -> (f64, f64, Vec<f64>, f64) {
        let mut bld = B::new("sph_jet", "");
        let mut np: Vec<(&str, Value)> = vec![
            ("pos", v3(0.04, 0.20, 0.0)),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("size_a", n(0.30)),
            ("speed", f(FnSpec::Const { v: 1.0 })),
            ("max_particles", i(20000)),
        ];
        np.extend(extra.iter().cloned());
        let noz = bld.add("sph_inlet", "Nozzle", 100.0, 200.0, &np);
        let dom = bld.add(
            "sph_domain",
            "Dom",
            360.0,
            200.0,
            &[
                ("wall_mode", ch("Open all (free)")),
                ("center", v3(0.30, 0.20, 0.0)),
                ("size", v3(0.60, 0.40, 0.02)),
                ("detail", ch("Custom (spacing Δx)")),
                ("dx", n(0.01)),
                ("surface_tension", n(0.0)),
                ("output_detail", ch("Custom")),
                ("frame_px", i(40)),
                ("gravity", b(false)),
            ],
        );
        bld.con(noz, "domain", dom, "objects");
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0; 3];
        p.study.t_end = 0.1;
        p.study.dt = 0.005;
        p.study.out_dt = 0.005;
        let r = run(&p, 0);
        (
            last(&r, "Dom", "active particles"),
            last(&r, "Dom", "liquid mass"),
            channel(&r, "Dom", "density error"),
            *r.time.last().unwrap(),
        )
    }

    /// Checks the emitted layer count and mass of a rectangular nozzle against the layer construction.
    fn check_jet(label: &str, dx_e: f64, count: f64, mass: f64, t_end: f64) {
        let na = (0.30_f64 / dx_e).round();
        let layers = 1.0 * t_end / dx_e;
        crate::common::measure(&format!("jet_count_{label}"), count, na * layers.floor());
        assert!(
            count >= na * (layers.floor() - 1.0) && count <= na * (layers.floor() + 1.0),
            "{label}: {count} particles vs {na} per layer x {} layers (dx_e = {dx_e:.6e})",
            layers.floor()
        );
        // mass emitted = whole layers of rho a d dx, the number of layers being floor(u T / dx) or one more (a layer
        // leaves at the start of the run): the ratio to rho a d u T lies within one layer, dx / (u T), of 1
        let ratio = mass / (RHO * 0.30 * 0.02 * 1.0 * t_end);
        crate::common::measure(&format!("jet_mass_ratio_{label}"), ratio, 1.0);
        let layer = dx_e / t_end;
        assert!(
            ratio > 1.0 - layer - 1e-9 && ratio < 1.0 + layer + 1e-9,
            "{label}: mass ratio {ratio:.4} vs ({:.4}, {:.4}]",
            1.0 - layer,
            1.0 + layer
        );
    }

    #[test]
    fn sph_inlet_detail_presets_set_emission_spacing() {
        // nozzle width 0.30 m, domain spacing 0.01 m: emitter spacing 0.30 / {20, 40, 64, 96} (bounded to [0.0025, 0.02] m)
        for (kind, key, opt, div) in [
            ("sph_inlet", "detail", "Draft (coarse)", 20.0_f64),
            ("sph_inlet", "detail", "Standard", 40.0_f64),
            ("sph_inlet", "detail", "Fine", 64.0_f64),
            ("sph_inlet", "detail", "Ultra", 96.0_f64),
            ("sph_inlet", "detail", "Custom (particles across)", 30.0_f64),
            ("sph_inlet", "detail", "Custom (spacing Δx)", 0.0_f64),
        ] {
            let dx_e = if div > 0.0 { 0.30_f64 / div } else { 0.005 };
            let mut extra = vec![(key, ch(opt)), ("dx", n(0.005))];
            if opt.starts_with("Custom (particles") {
                extra.push(("particles_across", i(div as i64)));
            }
            let (count, mass, _, t_end) = jet(&extra);
            // the 2D solver takes the out-of-plane depth as max(domain depth, 2 dx): the Draft row (dx 0.015 m, domain
            // depth 0.02 m) is the subject of the test below
            if 2.0 * dx_e <= 0.02 {
                check_jet(&tok(&format!("{kind}_{opt}")), dx_e, count, mass, t_end);
            }
        }
    }

    #[test]
    fn sph_coarse_emitter_spacing_keeps_the_domain_depth_in_the_emitted_mass() {
        // Draft (coarse): 0.30 / 20 = 0.015 m layers in a domain of depth 0.02 m; the mass flow is rho a d u whatever
        // the emitter spacing, so the emitted mass is within one layer of rho a d u T
        let (count, mass, _, t_end) = jet(&[("detail", ch("Draft (coarse)")), ("dx", n(0.005))]);
        check_jet("sph_inlet_Draft_coarse_depth", 0.015, count, mass, t_end);
        // whole layers of 20 particles and mass rho a d dx: a layer leaves at the start of the run, so floor(u T / dx) + 1
        // layers have left at the end (7 layers of 140 particles at T = 0.1 s, the ratio 7 x 0.015 / 0.1 = 1.05 observed);
        // a mass computed with the spacing as the depth would be 0.75 of this
        let layers = (t_end / 0.015).floor() + 1.0;
        assert_eq!(count, 20.0 * layers, "emitted particles: 20 per layer x {layers} layers");
        assert_rel_close(mass, RHO * 0.30 * 0.02 * 0.015 * layers, 1e-9, "emitted mass of the whole layers at domain depth 0.02 m");
    }

    #[test]
    fn sph_inlet_packing_options_keep_mass_flow_and_change_particles() {
        let dx_e = 0.005;
        let (n_cart, m_cart, de_cart, _) = jet(&[("detail", ch("Custom (spacing Δx)")), ("dx", n(dx_e))]);
        for (kind, key, opt) in [
            ("sph_inlet", "packing", "Staggered (HCP / triangular)"),
            ("sph_inlet", "packing", "Jittered lattice (anti-aliasing)"),
        ] {
            let (count, mass, de, t_end) =
                jet(&[("detail", ch("Custom (spacing Δx)")), ("dx", n(dx_e)), (key, ch(opt))]);
            check_jet(&tok(&format!("{kind}_{opt}")), dx_e, count, mass, t_end);
            assert_eq!(count, n_cart, "{opt}: same layers and particles per layer as the Cartesian pattern");
            assert_rel_close(mass, m_cart, 1e-9, &format!("{opt} emitted mass"));
            // moved particles: the density error history of the jet differs from the Cartesian pattern
            let max_diff = de.iter().zip(&de_cart).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
            crate::common::measure(&format!("density_error_diff_{}", tok(opt)), max_diff, f64::NAN);
            assert!(max_diff > 0.0, "{opt}: density error history identical to the Cartesian pattern");
        }
    }

    #[test]
    fn sph_inlet_circle_opening_mass_flow() {
        // 3D circular nozzle radius 0.04 m, 1.5 m/s: mass flow rho pi r^2 u (about 8 % staircase of the discrete disc at r / dx = 4)
        for (kind, key, opt) in [("sph_inlet", "opening", "Circle")] {
            let (r_noz, u_jet, dx) = (0.04, 1.5, 0.01);
            let mut bld = B::new("sph_inlet_3d_circle", "");
            let noz = bld.add(
                kind,
                "CircleNozzle",
                100.0,
                200.0,
                &[
                    (key, ch(opt)),
                    ("pos", v3(0.04, 0.10, 0.10)),
                    ("dir", v3(1.0, 0.0, 0.0)),
                    ("radius", n(r_noz)),
                    ("packing", ch("Staggered (HCP / triangular)")),
                    ("speed", f(FnSpec::Const { v: u_jet })),
                    ("max_particles", i(8000)),
                ],
            );
            let dom = bld.add(
                "sph_domain",
                "Box3D",
                360.0,
                200.0,
                &[
                    ("dim", ch("3D")),
                    ("wall_mode", ch("Open all (free)")),
                    ("center", v3(0.16, 0.10, 0.10)),
                    ("size", v3(0.32, 0.20, 0.20)),
                    ("detail", ch("Custom (spacing Δx)")),
                    ("dx", n(dx)),
                    ("surface_tension", n(0.0)),
                    ("output_detail", ch("Custom")),
                    ("frame_px", i(40)),
                    ("vol_cells", i(16)),
                    ("gravity", b(false)),
                ],
            );
            bld.con(noz, "domain", dom, "objects");
            let mut p = bld.p;
            p.study.kind = StudyKind::Transient;
            p.study.substeps.mode = SteppingMode::Fixed;
            p.study.gravity = [0.0; 3];
            p.study.t_end = 0.15;
            p.study.dt = 0.005;
            p.study.out_dt = 0.005;
            let r = run(&p, 0);
            let mass = channel(&r, "Box3D", "liquid mass");
            let m_dot_ref = RHO * std::f64::consts::PI * r_noz * r_noz * u_jet;
            // least-squares slope of the mass history after 0.03 s
            let pts: Vec<(f64, f64)> =
                r.time.iter().zip(&mass).filter(|(t, _)| **t >= 0.03).map(|(t, m)| (*t, *m)).collect();
            let nn = pts.len() as f64;
            let (tb, mb) = (pts.iter().map(|q| q.0).sum::<f64>() / nn, pts.iter().map(|q| q.1).sum::<f64>() / nn);
            let slope = pts.iter().map(|q| (q.0 - tb) * (q.1 - mb)).sum::<f64>()
                / pts.iter().map(|q| (q.0 - tb) * (q.0 - tb)).sum::<f64>();
            crate::common::measure("circle_mass_flow", slope, m_dot_ref);
            // -0.31 % observed; bound 0.5 %
            assert!(rel(slope, m_dot_ref) < 0.005, "circular nozzle mass flow {slope:.4} kg/s vs rho pi r^2 u = {m_dot_ref:.4} kg/s");
        }
    }

    #[test]
    fn sph_body_detail_presets_keep_buoyancy_and_refine_sampling() {
        // fixed 0.08 x 0.08 m block (depth 0.05 m) in a 10 mm water tank: Archimedes force rho g V = 3.135 N for any boundary
        // sampling; a finer boundary spacing dx_b = dx / factor wets more boundary particles than the coarser one
        let f_arch = RHO * G * 0.08 * 0.08 * 0.05;
        let readout = |p: &Project| -> (f64, f64) {
            let r = run(p, 0);
            (
                mean_after(&r.time, &channel(&r, "Block FSI", "fluid force y"), 0.3),
                mean_after(&r.time, &channel(&r, "Block FSI", "wetted particles"), 0.3),
            )
        };
        let mut base = demo_id("sph_submerged_block_buoyancy");
        base.study.t_end = 0.6;
        let (_, w_match) = readout(&base);
        assert!(w_match > 0.0, "match-domain sampling wets no boundary particles");
        let mut wetted_factor = f64::NAN;
        let mut wetted_explicit = f64::NAN;
        let mut w_fine = f64::NAN;
        for (kind, key, opt, finer) in [
            ("sph_body", "detail", "Coarse (0.7×)", false),
            ("sph_body", "detail", "Fine (1.5×)", true),
            ("sph_body", "detail", "Ultra (2.0×)", true),
            ("sph_body", "detail", "Custom (sampling factor)", true),
            ("sph_body", "detail", "Custom (spacing Δx)", true),
        ] {
            let _ = finer;
            let mut p = base.clone();
            set_attr(&mut p, kind, key, ch(opt));
            // factor 1.25 gives dx_b = 0.01 / 1.25 = 0.008 m, the same as the explicit spacing
            set_attr(&mut p, kind, "surface_detail", n(1.25));
            set_attr(&mut p, kind, "dx", n(0.008));
            let (fy, w) = readout(&p);
            crate::common::measure(&format!("force_{}", tok(opt)), fy, f_arch);
            crate::common::measure(&format!("wetted_{}", tok(opt)), w, w_match);
            // observed -1.7 % ... -2.1 % (pressure of a 10 mm particle fluid against the boundary sampling of the block faces)
            assert!(rel(fy, f_arch) < 0.04, "{opt}: buoyancy {fy:.3} N vs rho g V = {f_arch:.3} N");
            match opt {
                "Coarse (0.7×)" => assert!(w < w_match, "{opt}: wetted particles {w:.1} must stay below the match-domain {w_match:.1}"),
                // factor 1.25 and the explicit 8 mm spacing sit between the match-domain sampling and Fine (1.5x); the
                // count is a time mean of a weakly sampling-dependent quantity (observed 76.98 at factor 1, 76.89 at
                // 1.25, 78.85 at 1.5), so they are checked against that bracket with one particle of margin
                "Custom (sampling factor)" | "Custom (spacing Δx)" => assert!(
                    w > w_match - 1.0 && w < w_fine + 1.0,
                    "{opt}: wetted particles {w:.1} outside [{:.1}, {:.1}]",
                    w_match - 1.0,
                    w_fine + 1.0
                ),
                _ => assert!(w > w_match, "{opt}: wetted particles {w:.1} must exceed the match-domain {w_match:.1}"),
            }
            if opt.starts_with("Fine") {
                w_fine = w;
            }
            if opt.starts_with("Custom (sampling") {
                wetted_factor = w;
            }
            if opt.starts_with("Custom (spacing") {
                wetted_explicit = w;
            }
        }
        // factor 1.25 and explicit 8 mm describe the same sampling
        assert!(rel(wetted_factor, wetted_explicit) < 0.02, "sampling factor {wetted_factor:.1} vs explicit {wetted_explicit:.1}");
    }

    #[test]
    fn sph_body_geometry_asset_source_and_cylinder_shape_buoyancy() {
        // Geometry asset source: the same block as a bound box asset (world coordinates) instead of the wired frame
        let f_block = RHO * G * 0.08 * 0.08 * 0.05;
        for (kind, key, opt) in [("sph_body", "source", "Geometry asset")] {
            let mut p = demo_id("sph_submerged_block_buoyancy");
            p.study.t_end = 0.6;
            set_attr(&mut p, kind, key, ch(opt));
            let id = p.components.iter().find(|c| c.kind == kind).expect("sph_body").id;
            let aid = p.add_geometry(box_asset("Block", [0.10, 0.10, 0.0], [0.08, 0.08, 0.05], [0.0; 3]));
            p.bind_geometry(id, aid, None, None);
            let r = run(&p, 0);
            let fy = mean_after(&r.time, &channel(&r, "Block FSI", "fluid force y"), 0.3);
            crate::common::measure("asset_body_force", fy, f_block);
            // -0.64 % observed; bound 1 %
            assert!(rel(fy, f_block) < 0.01, "{opt}: buoyancy {fy:.3} N vs rho g V = {f_block:.3} N");
        }
        // Cylinder fallback shape (axis z, so a disc in the x-y plane): radius 0.04 m, depth 0.05 m -> rho g pi r^2 d
        let f_cyl = RHO * G * std::f64::consts::PI * 0.04 * 0.04 * 0.05;
        for (kind, key, opt) in [("sph_body", "shape", "Cylinder")] {
            let mut bld = B::new("sph_cyl_body", "");
            let water = bld.add("sph_liquid", "Water", 100.0, 100.0, &[("center", v3(0.10, 0.10, 0.0)), ("size", v3(0.20, 0.20, 0.05))]);
            let body = bld.add(
                kind,
                "Cyl",
                100.0,
                300.0,
                &[(key, ch(opt)), ("pos", v3(0.10, 0.10, 0.0)), ("radius", n(0.04)), ("height", n(0.05)), ("loads", b(false))],
            );
            let dom = bld.add(
                "sph_domain",
                "Tank",
                380.0,
                200.0,
                &[
                    ("wall_mode", ch("Closed box")),
                    ("center", v3(0.10, 0.15, 0.0)),
                    ("size", v3(0.20, 0.30, 0.05)),
                    ("detail", ch("Custom (spacing Δx)")),
                    ("dx", n(0.005)),
                    ("cfl", n(0.2)),
                    ("surface_tension", n(0.0)),
                    ("output_detail", ch("Custom")),
                    ("frame_px", i(80)),
                    ("gravity", b(true)),
                ],
            );
            bld.con(water, "domain", dom, "objects");
            bld.con(body, "domain", dom, "objects");
            let mut p = bld.p;
            p.study.kind = StudyKind::Transient;
            p.study.substeps.mode = SteppingMode::Fixed;
            p.study.gravity = [0.0, -G, 0.0];
            p.study.t_end = 0.6;
            p.study.dt = 0.005;
            p.study.out_dt = 0.005;
            let r = run(&p, 0);
            let fy = mean_after(&r.time, &channel(&r, "Cyl", "fluid force y"), 0.3);
            crate::common::measure("cylinder_body_force", fy, f_cyl);
            // r / dx = 8: the sampled disc area is within a few percent; 8 % covers the polygonal cross-section (24 facets)
            assert!(rel(fy, f_cyl) < 0.08, "{opt}: buoyancy {fy:.3} N vs rho g pi r^2 d = {f_cyl:.3} N");
        }
    }
}


// Merged from continuum/options_hydroelastic.rs
mod merged_options_hydroelastic {
    // `hydroelastic_contact` shape choices on either side of the pair, each against the closed-form pressure-field
    // equilibrium of a 2 kg body at rest on the ground plane, and the threaded pair with the roles of nut and bolt swapped.
    //
    // Reference (Elandt et al. 2019, pressure-field contact; the contact pressure is `p = E_h (-phi) / d_ref` with `phi` the
    // signed distance of the body surface into the plane, integrated over the surface projected on the plane):
    // - a curved lower end of radius `r` (Sphere, or the hemispherical end of a vertical Capsule of half-height 0.02 m) pressed in by `delta` carries
    //   `F = pi E_h delta^2 (r - delta / 3) / d_ref`, peak pressure `E_h delta / d_ref`, patch area `pi (2 r delta - delta^2)`;
    // - a flat lower end of area `A` (a vertical Cylinder, a box face from the bound geometry) carries
    //   `F = E_h delta A / d_ref`, peak pressure `F / A`, patch area `A`.
    // At rest `F = m g = 19.62 N` (m = 2 kg), `E_h = 100 kPa`, `d_ref = 0.05 m` give `delta` = 5.6 mm (r = 0.1 m), 1.25 mm
    // (Cylinder r = 0.05 m, A = 7.854e-3 m^2) and 0.245 mm (box face 0.2 m x 0.2 m, A = 0.04 m^2).
    // The force on the body listed as A is `+m g` (it is the wrench acting on body A) and `-m g` when A is the ground.
    //
    // Tolerances: flat ends 0.3 % on penetration and peak pressure (+0.18 % observed) and 0.13 % on the patch area (a
    // cylinder end cap is a 48-sided polygon, area 0.071 % low, observed); curved ends 1.7 % on penetration and peak pressure
    // (the capsule cap reads -1.1 %, the sphere -0.16 %: the surface mesh is faceted, a capsule cap has 12 latitude rings)
    // and 0.25 % on the patch area (-0.05 % capsule, +0.14 % sphere). The normal force equals the weight to 1 % (settled,
    // Hunt-Crossley damped, d = 2 s/m, t = 1.5 s).
    //
    // Threaded pair: example `hydroelastic_nut_bolt_thread` (M20 x 3 nut driven at 2 rev/s under 50 N) with the pair listed
    // the other way round (bolt as body A with `ThreadedBolt`, nut as body B with `ThreadedNut`). Action and reaction are
    // equal and opposite, so the force on the bolt is `-50 N` along the axis and the torque about the axis is the power-screw
    // value `F r_m tan(lambda + phi')` (`r_m` = 9.188 mm, lead angle `lambda = atan(P / (2 pi r_m))`, `phi' = atan(mu / cos 30 deg)`
    // with mu = 0.15, Budynas and Nisbett, Shigley's Mechanical Engineering Design, power screws), 0.1044 N m, with the opposite
    // sign of the nut's. Tolerances: force 2 %, torque 1.2 % (+0.74 % observed).

    use crate::common::*;
    use omp::model::SteppingMode;
    use std::f64::consts::PI;

    const MASS: f64 = 2.0;
    const G: f64 = 9.81;
    const W: f64 = MASS * G;
    const EH: f64 = 1.0e5;
    const D_REF: f64 = 0.05;

    /// Penetration `delta` for which `pi E delta^2 (r - delta / 3) / d_ref = force` (Newton iteration).
    fn curved_penetration(force: f64, r: f64) -> f64 {
        let mut d = (force * D_REF / (PI * EH * r)).sqrt();
        for _ in 0..60 {
            let f = PI * EH * d * d * (r - d / 3.0) / D_REF - force;
            let df = PI * EH * (2.0 * d * r - d * d) / D_REF;
            d -= f / df;
        }
        d
    }

    /// Closed-form rest state of the lower end: penetration, peak pressure, patch area.
    #[derive(Clone, Copy)]
    enum End {
        Curved(f64),
        Flat(f64),
    }

    impl End {
        fn rest(self) -> (f64, f64, f64) {
            match self {
                End::Curved(r) => {
                    let d = curved_penetration(W, r);
                    (d, EH * d / D_REF, PI * (2.0 * r * d - d * d))
                }
                End::Flat(a) => (W * D_REF / (EH * a), W / a, a),
            }
        }
    }

    fn rest_project(body_is_a: bool, plane: (&str, &str, &str), shape: &str, dims: [f64; 3], from_geom: bool, h_center: f64, end: End) -> Project {
        let (delta, _, _) = end.rest();
        let mut bld = B::new("hydro rest", "");
        let body = bld.add(
            "body",
            "Body",
            140.0,
            200.0,
            &[
                ("mass_mode", ch("Given mass and inertia")),
                ("mass", n(MASS)),
                ("inertia", v3(0.01, 0.01, 0.01)),
                ("pos", v3(0.0, 0.0, h_center - delta)),
                ("collide", b(false)),
            ],
        );
        if from_geom {
            bld.set_geom(body, box_asset("Body", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
        }
        let (kind, shape_key, dims_key) =
            if body_is_a { ("hydroelastic_contact", "shape_a", "dims_a") } else { ("hydroelastic_contact", "shape_b", "dims_b") };
        let mut attrs: Vec<(&str, Value)> = vec![
            ("body_a", Value::Text(if body_is_a { "Body" } else { "ground" }.into())),
            ("body_b", Value::Text(if body_is_a { "ground" } else { "Body" }.into())),
            (plane.1, ch(plane.2)),
            (if body_is_a { "dims_b" } else { "dims_a" }, v3(0.0, 0.0, 1.0)),
            (shape_key, ch(shape)),
            ("hydro_modulus", n(EH)),
            ("d_ref", n(D_REF)),
            ("dissipation", n(2.0)),
            ("friction", n(0.0)),
            ("samples", i(48)),
        ];
        if !from_geom {
            attrs.push((dims_key, v3(dims[0], dims[1], dims[2])));
        }
        bld.add(kind, "Contact", 420.0, 200.0, &attrs);
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0, 0.0, -G];
        p.study.t_end = 1.5;
        p.study.dt = 0.001;
        p.study.out_dt = 0.01;
        p
    }

    #[test]
    fn every_shape_of_either_side_rests_on_the_plane_with_the_closed_form_pressure_patch() {
        let cyl_area = PI * 0.05 * 0.05;
        // (kind, key, option, dims, bound geometry, centre height when touching, lower end)
        let rows: [(&str, &str, &str, [f64; 3], bool, f64, End); 6] = [
            ("hydroelastic_contact", "shape_a", "Capsule", [0.10, 0.02, 0.0], false, 0.12, End::Curved(0.10)),
            ("hydroelastic_contact", "shape_a", "Cylinder", [0.05, 0.05, 0.0], false, 0.05, End::Flat(cyl_area)),
            ("hydroelastic_contact", "shape_b", "Capsule", [0.10, 0.02, 0.0], false, 0.12, End::Curved(0.10)),
            ("hydroelastic_contact", "shape_b", "Cylinder", [0.05, 0.05, 0.0], false, 0.05, End::Flat(cyl_area)),
            ("hydroelastic_contact", "shape_b", "Sphere", [0.10, 0.0, 0.0], false, 0.10, End::Curved(0.10)),
            ("hydroelastic_contact", "shape_b", "FromGeom", [0.0; 3], true, 0.10, End::Flat(0.04)),
        ];
        for (kind, key, option, dims, from_geom, h_center, end) in rows {
            assert_eq!(kind, "hydroelastic_contact");
            let body_is_a = key == "shape_a";
            // the other side of the pair is the ground plane
            let plane = if body_is_a {
                ("hydroelastic_contact", "shape_b", "Plane")
            } else {
                ("hydroelastic_contact", "shape_a", "Plane")
            };
            let p = rest_project(body_is_a, plane, option, dims, from_geom, h_center, end);
            let r = run(&p, 0);
            let (delta, peak, area) = end.rest();
            let (tol_pen, tol_area) = match end {
                End::Curved(_) => (0.017, 2.5e-3),
                End::Flat(_) => (3e-3, 1.3e-3),
            };
            let label = format!("{key} = {option}");
            measure(&format!("hydro_{key}_{option}_penetration"), last(&r, "Contact", "max_penetration"), delta);
            measure(&format!("hydro_{key}_{option}_peak_pressure"), last(&r, "Contact", "peak_pressure"), peak);
            measure(&format!("hydro_{key}_{option}_patch_area"), last(&r, "Contact", "patch_area"), area);
            assert_rel_close(last(&r, "Contact", "fn"), W, 0.01, &format!("{label}: normal force = weight"));
            let fz_expected = if body_is_a { W } else { -W };
            assert_rel_close(last(&r, "Contact", "fz"), fz_expected, 0.01, &format!("{label}: force on body A along z"));
            assert_rel_close(last(&r, "Contact", "max_penetration"), delta, tol_pen, &format!("{label}: penetration"));
            assert_rel_close(last(&r, "Contact", "peak_pressure"), peak, tol_pen, &format!("{label}: peak pressure"));
            assert_rel_close(last(&r, "Contact", "patch_area"), area, tol_area, &format!("{label}: patch area"));
            // no lateral force on a body that only presses down
            assert!(last(&r, "Contact", "fx").abs() < 2e-3 * W && last(&r, "Contact", "fy").abs() < 2e-3 * W, "{label}: lateral");
        }
    }

    #[test]
    fn threaded_pair_listed_bolt_first_carries_the_reaction_of_the_nut_on_bolt_example() {
        let fz_ref = 50.0_f64;
        let r_m = 0.5 * (0.010 + 0.008376);
        let tan_lam = 0.003 / (2.0 * PI * r_m);
        let mu_eff = 0.15 / 30.0_f64.to_radians().cos();
        let t_theory = fz_ref * r_m * (tan_lam + mu_eff) / (1.0 - mu_eff * tan_lam);

        let mut p = demo_id("hydroelastic_nut_bolt_thread");
        p.study.t_end = 0.18;
        // bolt first: the pair is listed the other way round, the nut becomes body B
        set_attr(&mut p, "hydroelastic_contact", "body_a", Value::Text("Bolt".into()));
        set_attr(&mut p, "hydroelastic_contact", "shape_a", ch("ThreadedBolt"));
        set_attr(&mut p, "hydroelastic_contact", "dims_a", v3(0.010, 0.008376, 0.024));
        set_attr(&mut p, "hydroelastic_contact", "body_b", Value::Text("Nut".into()));
        set_attr(&mut p, "hydroelastic_contact", "shape_b", ch("ThreadedNut"));
        set_attr(&mut p, "hydroelastic_contact", "dims_b", v3(0.010, 0.008376, 0.009));
        let swapped = run(&p, 0);

        let fz = last(&swapped, "ThreadContact", "fz");
        let tz = last(&swapped, "ThreadContact", "tz");
        measure("hydro_threaded_swapped_fz", fz, -fz_ref);
        measure("hydro_threaded_swapped_tz", tz, t_theory);
        assert!(rel(fz, -fz_ref) < 0.02, "force on the bolt {fz} N against -{fz_ref} N (the reaction of the nut)");
        assert!(
            rel(tz.abs(), t_theory) < 0.012,
            "torque on the bolt {tz} N m against the power-screw value {t_theory} N m in magnitude"
        );
        assert!(tz > 0.0, "the torque on the bolt is opposite to the driving torque on the nut: {tz} N m");
    }
}
