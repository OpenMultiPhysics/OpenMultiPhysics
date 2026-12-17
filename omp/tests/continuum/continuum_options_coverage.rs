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
        // Coarse 8-particle 3D column (dx/2 = 5 mm is 8% of 0.06 m depth and 16% of 0.03 m depth).
        assert!(rel(p_lo_mean, ref_lo) < 0.15, "3D SPH low probe {p_lo_mean:.1} Pa vs rho*g*0.06 = {ref_lo:.1} Pa");
        assert!(rel(p_hi_mean, ref_hi) < 0.25, "3D SPH high probe {p_hi_mean:.1} Pa vs rho*g*0.03 = {ref_hi:.1} Pa");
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
        let dom = bld.add(
            "sph_domain",
            "Channel",
            360.0,
            200.0,
            &[
                ("dim", ch(DIMS[0])),
                ("solver", ch(SOLVERS[0])),
                ("fluid", ch("Custom")),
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
        let run_visc = |mu: f64| -> (f64, f64, f64) {
            let mut bld = B::new(&format!("mpm_visc_{mu}"), "");
            bld.add(
                "mpm_domain",
                "Visc",
                100.0,
                100.0,
                &[
                    ("material", ch("Viscous Continuum")),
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
        let mut bld = B::new("mpm_snow_impact", "");
        bld.add(
            "mpm_domain",
            "Snow",
            100.0,
            100.0,
            &[
                ("material", ch("Snow (Compaction)")),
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

    // 4. GPU vs CPU parity (skip cleanly if omp-mpm / omp-gpu helper or GPU device is unavailable).
    {
        if omp::mpm::link::locate_mpm().is_none() {
            if gpu_device_required() {
                panic!("OMP_REQUIRE_DEVICE is set, but omp-mpm / omp-gpu helper was not found");
            }
            eprintln!("skipped MPM GPU vs CPU check: omp-mpm / omp-gpu helper not found");
            return;
        }
        let mut p_cpu = demo_id("mpm_elastic_column_oedometer");
        set_attr(&mut p_cpu, "mpm_domain", "backend", ch("CPU"));
        p_cpu.study.substeps.mode = SteppingMode::Fixed;
        p_cpu.study.t_end = 0.15;

        let mut p_gpu = p_cpu.clone();
        set_attr(&mut p_gpu, "mpm_domain", "backend", ch("GPU"));

        let r_gpu = run_case(&p_gpu, 0, &AtomicBool::new(false), &mut |_| {});
        if let Some(err) = &r_gpu.error {
            if gpu_device_required() {
                panic!("MPM GPU run failed with OMP_REQUIRE_DEVICE set: {err}");
            }
            eprintln!("skipped MPM GPU vs CPU check: GPU unavailable ({err})");
            return;
        }
        let r_cpu = run(&p_cpu, 0);
        assert_rel_close(last(&r_gpu, "Sand", "total_mass"), last(&r_cpu, "Sand", "total_mass"), 1e-5, "MPM GPU/CPU mass");
        assert_rel_close(last(&r_gpu, "Sand", "com_z"), last(&r_cpu, "Sand", "com_z"), 0.02, "MPM GPU/CPU com_z");
    }
}

#[test]
fn vbd_pin_modes_and_gpu_vs_cpu() {
    // 1. Cloth Sheet pin modes: square cloth (0.4 x 0.4 m) under gravity.
    //    `Top Edge` (y = +L/2) and `Start End` (x = -L/2) are 90-degree rotations -> equal com_z & max_disp.
    //    `Two Corners` pins fewer nodes than `Top Edge` -> sags more; `Both Ends` pins two edges -> sags less.
    let run_cloth = |pin_mode: &str| -> (f64, f64) {
        let mut bld = B::new(&format!("vbd_cloth_{pin_mode}"), "");
        bld.add(
            "vbd_body",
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
                ("pin_mode", ch(pin_mode)),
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

    let (cz_corners, d_corners) = run_cloth("Two Corners");
    let (cz_top, d_top) = run_cloth("Top Edge");
    let (cz_start, d_start) = run_cloth("Start End");
    let (cz_both, d_both) = run_cloth("Both Ends");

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
        let mut bld = B::new("vbd_rod_start_end", "");
        bld.add(
            "vbd_body",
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
                ("pin_mode", ch("Start End")),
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

    // 3. VBD GPU vs CPU parity (skip cleanly if omp-vbd / omp-gpu helper or GPU device is unavailable).
    {
        if omp::vbd::link::locate_vbd().is_none() {
            if gpu_device_required() {
                panic!("OMP_REQUIRE_DEVICE is set, but omp-vbd / omp-gpu helper was not found");
            }
            eprintln!("skipped VBD GPU vs CPU check: omp-vbd / omp-gpu helper not found");
            return;
        }
        let mut p_cpu = demo_id("vbd_soft_column_self_weight");
        set_attr(&mut p_cpu, "vbd_body", "backend", ch("CPU"));
        p_cpu.study.substeps.mode = SteppingMode::Fixed;
        p_cpu.study.t_end = 0.30;

        let mut p_gpu = p_cpu.clone();
        set_attr(&mut p_gpu, "vbd_body", "backend", ch("GPU"));

        let r_gpu = run_case(&p_gpu, 0, &AtomicBool::new(false), &mut |_| {});
        if let Some(err) = &r_gpu.error {
            if gpu_device_required() {
                panic!("VBD GPU run failed with OMP_REQUIRE_DEVICE set: {err}");
            }
            eprintln!("skipped VBD GPU vs CPU check: GPU unavailable ({err})");
            return;
        }
        let r_cpu = run(&p_cpu, 0);
        assert_rel_close(last(&r_gpu, "Column", "com_z"), last(&r_cpu, "Column", "com_z"), 0.02, "VBD GPU/CPU com_z");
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
        bld.add(
            "hydroelastic_contact",
            "Contact",
            420.0,
            200.0,
            &[
                ("body_a", Value::Text("TopBox".into())),
                ("body_b", Value::Text("ground".into())),
                ("shape_a", ch("Box")),
                ("dims_a", v3(HALF, HALF, HALF)),
                ("shape_b", ch("Plane")),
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
        bld.add(
            "hydroelastic_contact",
            "BoxContact",
            420.0,
            200.0,
            &[
                ("body_a", Value::Text("TopBox".into())),
                ("body_b", Value::Text("BaseBox".into())),
                ("shape_a", ch("Box")),
                ("dims_a", v3(HALF, HALF, HALF)),
                ("shape_b", ch("Box")),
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
