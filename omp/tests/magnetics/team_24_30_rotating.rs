//! COMPUMAG TEAM Workshop Problems 24 and 30a: rotating-machine transient nonlinear eddy-current
//! torque (TEAM 24) and single-phase induction motor torque-speed / rotor-loss benchmark on a
//! circular sliding-band interface (TEAM 30a).
//!
//! References:
//! * **TEAM Problem 24**: N. Allen & D. Rodger, "Description of TEAM Workshop Problem 24: Nonlinear
//!   Time-Transient Rotational Test Rig," University of Bath / International COMPUMAG Society
//!   (`https://www.compumag.org/wp/wp-content/uploads/2018/06/problem24.pdf`); D. Rodger, N. Allen,
//!   H. C. Lai & P. J. Leonard, *IEEE Trans. Magn.* 30(5), 2988–2991 (1994).
//!   - Solid EN9 steel stator (`OD 209.0 mm`, bore `107.5 mm`, pole width `27.8 mm`, yoke `21.4 mm`)
//!     and rotor (`OD 102.1 mm`, pole width `25.4 mm`, shaft bore `50.8 mm`), locked at `22 deg`,
//!     axial length `25.4 mm`, `sigma = 4.54e6 S/m`, measured 21-point B-H curve (Table I).
//!   - Two 350-turn series coils (`R = 3.09 Ohm`) driven by a `23.1 V` DC step: measured current
//!     reaches `7.36 A` at `0.14 s` and `7.41 A` steady (`t = 0.24 s`), with measured torque rising
//!     monotonically to `3.22 N·m` (note: 25.4 mm short stack exhibits ~10–15 % 3D end-effect
//!     flux fringing compared with a 2D planar slice).
//! * **TEAM Problem 30a**: K. Davey, "Induction Motor Analyses — International TEAM Workshop
//!   Problem 30," International COMPUMAG Society
//!   (`https://www.compumag.org/wp/wp-content/uploads/2018/06/problem30a.pdf`).
//!   - Single-phase 2-pole induction motor per unit axial depth (`1 m`):
//!     rotor steel `r <= 2.0 cm` (`mu_r = 30, sigma = 1.6e6 S/m`),
//!     rotor aluminum `2.0..3.0 cm` (`mu_r = 1, sigma = 3.72e7 S/m`),
//!     air gap `3.0..3.2 cm` (circular sliding band at `r_s = 3.1 cm`),
//!     stator Phase A windings `3.2..5.2 cm` (two opposite `45 deg` sectors at `+-22.5 deg` and
//!     `180 +- 22.5 deg`, `J_rms = 310 A/cm^2 = 3.10e6 A/m^2` at `60 Hz`, `I_rms = 2045.175 A`),
//!     laminated stator steel `5.2..5.7 cm` (`mu_r = 30, sigma = 0`), open exterior (`KelvinRobin`).
//!   - Exact analytic Table III values (torque [N·m/m], total rotor loss [W/m]):
//!     - `omega_r = 0 rad/s`:        `T = 0.0000`, `P_rot = 341.77 W/m` (`P_steel = 3.944 W/m`)
//!     - `omega_r = 159.174 rad/s`:  `T = 0.1996`, `P_rot = 340.23 W/m`
//!     - `omega_r = 278.5546 rad/s`: `T = 0.4421`, `P_rot = 317.99 W/m`
//!     - `omega_r = 358.1416 rad/s`: `T = -0.0707`, `P_rot = 256.64 W/m`
//!
//! Tolerances:
//! * TEAM 24: the published sampled current and torque curves (specification Tables III and IV) are compared
//!   at every sample time that is a multiple of the 4 ms step (0.02 .. 0.24 s, ten points). The 2D slice runs ahead
//!   of the measured 3D rig (no end windings or end-flux paths, so too little inductance): current deviations
//!   observed +24 % at 0.02 s decaying to +0.6 % at 0.24 s, torque -8 % to +3 %; tolerances are about 1.5x the
//!   observed values (current 35 / 15 / 8 / 4 % up to 0.08 s, 2 % later; torque 12 % up to 0.12 s, 5 % later; steady
//!   `7.36 A` / `7.41 A` within 1.5 %, steady torque `3.22 N m` within 5 %). The early points (4.49 A at 0.02 s against
//!   the DC limit `V/R = 23.1/3.09 = 7.476 A`) still test the inductive rise. The current rise is monotonic at
//!   every step.
//! * TEAM 30a: rotor Joule loss within 4 % of each Table III value (observed +0.9 .. +2.9 %); torque within 5 % of
//!   each non-zero Table III value (observed +0.16 / -0.08 / -3.2 %), the floor of `0.05 * 0.4421 = 0.0221 N m/m`
//!   applying only at `omega_r = 0`, where the reference torque is zero (observed 3e-16).
//!   Model: `SlidingModel2D` (`Tri3` polar mesh, `n_theta = 96`, 48 BDF2 steps per 60 Hz cycle,
//!   6 cycles, mean over the last cycle). The deviations are recorded with `OMP-MEASURE` (`t30a_*`, `t24_*`).

use omp::circuit::engine::Coef;
use omp::fe::geom::Region;
use omp::fe::mesh2d::mesh_multiregion_2d;
use omp::fe::{BoolOp, ElemShape, Feature, Mesh, MeshParams, Shape};
use omp::mag::fem2d::{Bc2D, Fem2dModel, RegionProp2D, TransientExcitation, Winding2D};
use omp::mag::force::arkkio_torque_2d;
use omp::mag::materials::{BhCurve, MagMaterial};
use omp::mag::sliding::{SlidingGeometry, SlidingInterface, SlidingModel2D};
use std::f64::consts::PI;

fn feat(op: BoolOp, shape: Shape) -> Feature {
    Feature { op, shape }
}

/// Official COMPUMAG TEAM Problem 24 EN9 medium-carbon steel (Table I, `sigma = 4.54e6 S/m`).
/// Truncated at `H = 240.2 kA/m` (`B = 2.281 T`, `J_sat = B - mu_0 H = 1.979 T`, `dB/dH = 1.019 mu_0`),
/// where technical saturation is reached; the remaining 3-digit-rounded tail entries in Table I have
/// slightly sub-vacuum finite differences (`dB/dH < mu_0`), whereas `BhCurve` extrapolates above
/// `H_max` with exact asymptotic slope `mu_0` (`B(H) = B_max + mu_0 (H - H_max)`).
fn team24_en9_steel() -> MagMaterial {
    let hb: Vec<[f64; 2]> = vec![
        [0.0, 0.0],
        [4_000.0, 1.413],
        [8_010.0, 1.594],
        [16_010.0, 1.751],
        [24_020.0, 1.839],
        [32_030.0, 1.896],
        [40_030.0, 1.936],
        [48_040.0, 1.967],
        [64_050.0, 2.008],
        [80_070.0, 2.042],
        [96_080.0, 2.073],
        [112_100.0, 2.101],
        [128_110.0, 2.127],
        [144_120.0, 2.151],
        [176_150.0, 2.197],
        [208_180.0, 2.240],
        [240_200.0, 2.281],
    ];
    MagMaterial {
        name: "EN9 Steel".into(),
        bh: BhCurve::from_table(hb).expect("valid TEAM 24 EN9 B-H curve"),
        sigma: 4.54e6,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: None,
        mu_r_imag: 0.0,
    }
}

#[test]
fn team_24_locked_rotor_transient_current_and_torque() {
    // Geometry from COMPUMAG TEAM 24 Fig. 1 (all radii in meters, axial length 25.4 mm).
    let r_st_out = 0.1045; // OD 209.0 mm
    let r_st_yoke = r_st_out - 0.0214; // 83.1 mm
    let r_st_bore = 0.05375; // ID 107.5 mm
    let r_rot_out: f64 = 0.05105; // OD 102.1 mm
    let r_rot_hub: f64 = 0.0381; // shaft 50.8 mm + 2 * 12.7 mm web
    let r_shaft: f64 = 0.0254; // OD 50.8 mm
    let r_air_out: f64 = 0.140;
    let rot_ang_deg: f64 = 22.0;

    // Stator: outer ring + 2 vertical poles (width 27.8 mm along x) extending down to r_st_bore
    let st_pole = Shape::Rect { center: [0.0, 0.0], size: [0.0278, 2.0 * r_st_yoke + 0.010], angle: 0.0 };
    let st_feats = vec![
        feat(BoolOp::Union, Shape::Circle { center: [0.0, 0.0], r: r_st_out }),
        feat(BoolOp::Subtract, Shape::Circle { center: [0.0, 0.0], r: r_st_yoke }),
        feat(BoolOp::Union, st_pole.clone()),
        feat(BoolOp::Subtract, Shape::Circle { center: [0.0, 0.0], r: r_st_bore }),
    ];

    // Rotor: hub ring + 2 salient poles (width 25.4 mm, circular-arc pole faces at r_rot_out = 51.05 mm)
    // rotated 22 deg CCW from the stator axis so the 2.70 mm radial air gap [51.05, 53.75] mm is unbroken.
    let half_w = 0.5 * 0.0254;
    let alpha_pole = (half_w / r_rot_out).asin();
    let rot_rad = rot_ang_deg.to_radians();
    let n_arc = 10usize;
    let mut rot_pole_pts = Vec::with_capacity(2 * (n_arc + 1));
    for k in 0..=n_arc {
        // Top circular pole face centered around +y (pi/2), CCW from +x edge to -x edge
        let a = 0.5 * PI - alpha_pole + 2.0 * alpha_pole * (k as f64) / (n_arc as f64) + rot_rad;
        rot_pole_pts.push([r_rot_out * a.cos(), r_rot_out * a.sin()]);
    }
    for k in 0..=n_arc {
        // Bottom circular pole face centered around -y (3*pi/2), CCW from -x edge to +x edge
        let a = 1.5 * PI - alpha_pole + 2.0 * alpha_pole * (k as f64) / (n_arc as f64) + rot_rad;
        rot_pole_pts.push([r_rot_out * a.cos(), r_rot_out * a.sin()]);
    }
    let rot_pole = Shape::Polygon { pts: rot_pole_pts };
    let rot_feats = vec![
        feat(BoolOp::Union, Shape::Circle { center: [0.0, 0.0], r: r_rot_hub }),
        feat(BoolOp::Union, rot_pole.clone()),
        feat(BoolOp::Subtract, Shape::Circle { center: [0.0, 0.0], r: r_shaft }),
    ];

    // Two 350-turn stator coils sitting on the upper and lower poles (midplane at y = +-63.0 mm,
    // height 17 mm along y, radial width 24 mm on each side of the 27.8 mm pole).
    let coil_w = 0.020;
    let coil_h = 0.017;
    let cx = 0.0139 + 0.002 + 0.5 * coil_w;
    let cy = 0.066;
    let c_top_l = Shape::Rect { center: [-cx, cy], size: [coil_w, coil_h], angle: 0.0 };
    let c_top_r = Shape::Rect { center: [cx, cy], size: [coil_w, coil_h], angle: 0.0 };
    let c_bot_l = Shape::Rect { center: [-cx, -cy], size: [coil_w, coil_h], angle: 0.0 };
    let c_bot_r = Shape::Rect { center: [cx, -cy], size: [coil_w, coil_h], angle: 0.0 };

    let air_feats = vec![
        feat(BoolOp::Union, Shape::Circle { center: [0.0, 0.0], r: r_air_out }),
        feat(BoolOp::Subtract, Shape::Circle { center: [0.0, 0.0], r: r_st_out }),
        feat(BoolOp::Union, Shape::Circle { center: [0.0, 0.0], r: r_st_yoke }),
        feat(BoolOp::Subtract, st_pole),
        feat(BoolOp::Union, Shape::Circle { center: [0.0, 0.0], r: r_st_bore }),
        feat(BoolOp::Subtract, Shape::Circle { center: [0.0, 0.0], r: r_rot_hub }),
        feat(BoolOp::Subtract, rot_pole),
        feat(BoolOp::Union, Shape::Circle { center: [0.0, 0.0], r: r_shaft }),
        feat(BoolOp::Subtract, c_top_l.clone()),
        feat(BoolOp::Subtract, c_top_r.clone()),
        feat(BoolOp::Subtract, c_bot_l.clone()),
        feat(BoolOp::Subtract, c_bot_r.clone()),
    ];

    let regions_2d: Vec<(u32, Region)> = vec![
        (0, Region::new(&air_feats).expect("air")),
        (1, Region::new(&st_feats).expect("stator")),
        (2, Region::new(&rot_feats).expect("rotor")),
        (3, Region::new(&[feat(BoolOp::Union, c_top_l), feat(BoolOp::Union, c_bot_l)]).expect("coil_go")),
        (4, Region::new(&[feat(BoolOp::Union, c_top_r), feat(BoolOp::Union, c_bot_r)]).expect("coil_ret")),
    ];

    let mp = MeshParams { shape: ElemShape::Tri3, size: 0.005, min_size: 0.0012, growth: 1.3 };
    let mesh = mesh_multiregion_2d(&regions_2d, &mp, None).expect("TEAM 24 2D mesh");

    let mut model = Fem2dModel::new(mesh.clone(), 0.0254).expect("Fem2dModel");
    let en9 = team24_en9_steel();
    model.set_region(0, RegionProp2D { mat: MagMaterial::air(), sigma_override: Some(0.0), ..Default::default() });
    model.set_region(1, RegionProp2D { mat: en9.clone(), ..Default::default() });
    model.set_region(2, RegionProp2D { mat: en9, ..Default::default() });
    model.set_region(3, RegionProp2D { mat: MagMaterial::copper(), sigma_override: Some(0.0), ..Default::default() });
    model.set_region(4, RegionProp2D { mat: MagMaterial::copper(), sigma_override: Some(0.0), ..Default::default() });

    let outer_nodes: Vec<u32> = mesh
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(idx, p)| (p[0].hypot(p[1]) > r_air_out - 0.002).then_some(idx as u32))
        .collect();
    let n_outer = outer_nodes.len();
    model.add_bc(Bc2D::Dirichlet { nodes: outer_nodes, values: vec![0.0; n_outer] });

    // Two 350-turn series poles -> 700 total turns split across the two coil-side regions (each region
    // contains both poles' go or return cross sections, so turns = 700.0 per arm region gives 350 turns/pole).
    model.add_winding(Winding2D {
        name: "SeriesCoils".into(),
        arms: vec![(3, 1.0), (4, -1.0)],
        turns: 700.0,
        solid: false,
        r_dc: 3.09,
        ..Default::default()
    });
    model.prepare().expect("prepare TEAM 24");

    // Step voltage 23.1 V from t = 0 to t = 0.24 s (dt = 4 ms -> 60 steps).
    let dt = 0.004;
    let cf = Coef::be(dt);
    let exc = [TransientExcitation::Voltage(23.1)];
    let (mut i_at_014, mut i_end, mut tq_end) = (0.0, 0.0, 0.0);
    let mut prev_i = 0.0;
    // Published sampled curves (specification Tables III and IV): (t [s], measured current [A], measured torque [N m]).
    // Only the sample times that are multiples of dt = 4 ms are used.
    let table: &[(f64, f64, f64)] = &[
        (0.02, 4.49, 0.96),
        (0.04, 6.05, 1.90),
        (0.06, 6.71, 2.48),
        (0.08, 7.04, 2.82),
        (0.10, 7.22, 3.02),
        (0.12, 7.31, 3.11),
        (0.14, 7.36, 3.17),
        (0.16, 7.38, 3.19),
        (0.20, 7.40, 3.22),
        (0.24, 7.41, 3.22),
    ];
    let mut samples: Vec<(f64, f64, f64, f64, f64)> = Vec::new(); // t, current, current ref, |torque|, torque ref

    for step in 1..=60 {
        let t = step as f64 * dt;
        let sol = model.step_transient(cf, &exc).expect("TEAM 24 transient step");
        model.commit_step(cf);
        let cur = sol.winding_currents[0];
        assert!(cur >= prev_i - 1e-3, "coil current must rise monotonically: step {step}, {cur:.4} < {prev_i:.4}");
        prev_i = cur;
        if (t - 0.14).abs() < 0.5 * dt + 1e-9 {
            i_at_014 = cur;
        }
        if let Some(&(_, i_ref, tq_ref)) = table.iter().find(|r| (r.0 - t).abs() < 0.5 * dt) {
            let tq = arkkio_torque_2d(&model, &sol, [0.0, 0.0], r_rot_out + 2e-4, r_st_bore - 2e-4, Some(&[0]), 1.0)
                .expect("TEAM 24 Arkkio torque");
            samples.push((t, cur, i_ref, tq.abs(), tq_ref));
        }
        if step == 60 {
            i_end = cur;
            tq_end = arkkio_torque_2d(&model, &sol, [0.0, 0.0], r_rot_out + 2e-4, r_st_bore - 2e-4, Some(&[0]), 1.0)
                .expect("TEAM 24 Arkkio torque");
        }
    }

    // Rising part of the measured curves (the DC limit V/R = 7.476 A is far above the early values, so these points
    // test the inductive rise of the nonlinear magnetics, which the steady-state values do not: a solver without
    // inductance would give 7.48 A at 0.02 s, +66 % off). The 2D slice runs ahead of the measured 3D rig because it
    // omits the end windings and end-flux paths of the 25.4 mm stack, which add inductance: observed current
    // deviations +24.2 / +9.8 / +4.9 / +2.5 / +1.3 / +0.7 / +0.5 / +0.5 / +0.6 / +0.6 % at 20 .. 240 ms, decaying as
    // the current approaches V/R; observed torque deviations -4.2 / -7.0 / -7.8 / -7.3 / -6.4 / -4.5 / -3.0 / -1.3 /
    // +0.9 / +2.8 %. The time step (4 ms backward Euler, tau about 20 ms) makes the computed rise lag, not lead, so
    // it does not explain the lead. Tolerances are 1.5x to 1.6x those observed values (current 35 / 15 / 8 / 4 %
    // up to 80 ms and 2 % later; torque 12 % up to 0.12 s and 5 % later).
    let mut rise_failures = Vec::new();
    for &(t, cur, i_ref, tq_mag, tq_ref) in &samples {
        crate::common::measure(&format!("t24_i_{:.0}ms", t * 1e3), cur, i_ref);
        crate::common::measure(&format!("t24_tq_{:.0}ms", t * 1e3), tq_mag, tq_ref);
        let cur_tol = if t <= 0.02 + 1e-9 {
            0.35
        } else if t <= 0.04 + 1e-9 {
            0.15
        } else if t <= 0.06 + 1e-9 {
            0.08
        } else if t <= 0.08 + 1e-9 {
            0.04
        } else {
            0.02
        };
        let tq_tol = if t <= 0.12 + 1e-9 { 0.12 } else { 0.05 };
        if (cur - i_ref).abs() > cur_tol * i_ref {
            rise_failures.push(format!(
                "t = {t:.3} s: I = {cur:.3} A vs measured {i_ref:.2} A (> {:.0} %)",
                100.0 * cur_tol
            ));
        }
        if (tq_mag - tq_ref).abs() > tq_tol * tq_ref {
            rise_failures.push(format!(
                "t = {t:.3} s: |T| = {tq_mag:.3} N m vs measured {tq_ref:.2} N m (> {:.0} %)",
                100.0 * tq_tol
            ));
        }
    }
    assert_eq!(samples.len(), table.len(), "all published sample times must be reached");
    assert!(
        rise_failures.is_empty(),
        "TEAM 24 transient deviates from the measured curves:\n{}",
        rise_failures.join("\n")
    );

    // Measured TEAM 24 current: 7.36 A at 0.14 s, 7.41 A steady (23.1 / 3.09 = 7.476 A ideal DC).
    crate::common::measure("t24_i_014", i_at_014, 7.36);
    crate::common::measure("t24_i_steady", i_end, 7.41);
    crate::common::measure("t24_tq_steady", tq_end.abs(), 3.22);
    assert!(
        (i_at_014 - 7.36).abs() / 7.36 <= 0.015,
        "TEAM 24 I(0.14 s) = {i_at_014:.3} A vs measured 7.36 A (> 1.5%, observed +0.5%)"
    );
    assert!(
        (i_end - 7.41).abs() / 7.41 <= 0.015,
        "TEAM 24 I_steady = {i_end:.3} A vs measured 7.41 A (> 1.5%, observed +0.6%)"
    );
    // Aligning torque tends to rotate the +22 deg rotor back toward 0 deg (negative z torque, magnitude ~3.22 N·m;
    // observed +2.8 % in the 2D slice; 5 % bracket around 3.22 N·m).
    let tq_mag = tq_end.abs();
    assert!(
        tq_end < 0.0 && (tq_mag - 3.22).abs() / 3.22 <= 0.05,
        "TEAM 24 steady torque = {tq_end:.3} N·m (|T| = {tq_mag:.3} vs 3D measured 3.22 N·m)"
    );
}

/// Builds a structured conforming 2D polar `Tri3` mesh over radial rings `radii` and `n_theta`
/// uniform azimuthal sectors (`radii[0] == 0.0` builds a center fan; `radii[0] > 0.0` builds an
/// annulus). Returns `(mesh, inner_edges, outer_edges)` where edges are `[n0, n1, u32::MAX]`.
fn build_polar_tri3_mesh(
    radii: &[f64],
    n_theta: usize,
    reg_fn: impl Fn(f64, f64) -> u32,
) -> (Mesh, Vec<[u32; 3]>, Vec<[u32; 3]>) {
    let has_center = radii[0] <= 1e-12;
    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut ring_start: Vec<usize> = Vec::with_capacity(radii.len());
    for (ri, &r) in radii.iter().enumerate() {
        ring_start.push(nodes.len());
        if ri == 0 && has_center {
            nodes.push([0.0, 0.0, 0.0]);
        } else {
            for k in 0..n_theta {
                let th = 2.0 * PI * k as f64 / n_theta as f64;
                nodes.push([r * th.cos(), r * th.sin(), 0.0]);
            }
        }
    }

    let mut elems: Vec<Vec<u32>> = Vec::new();
    let mut elem_region: Vec<u32> = Vec::new();
    for ri in 0..(radii.len() - 1) {
        let rm = 0.5 * (radii[ri] + radii[ri + 1]);
        if ri == 0 && has_center {
            let c = ring_start[0] as u32;
            let r1 = ring_start[1];
            for k in 0..n_theta {
                let th = 2.0 * PI * (k as f64 + 0.5) / n_theta as f64;
                let a = (r1 + k) as u32;
                let b = (r1 + (k + 1) % n_theta) as u32;
                elems.push(vec![c, a, b]);
                elem_region.push(reg_fn(rm, th));
            }
        } else {
            let r0 = ring_start[ri];
            let r1 = ring_start[ri + 1];
            for k in 0..n_theta {
                let th = 2.0 * PI * (k as f64 + 0.5) / n_theta as f64;
                let reg = reg_fn(rm, th);
                let n00 = (r0 + k) as u32;
                let n01 = (r0 + (k + 1) % n_theta) as u32;
                let n10 = (r1 + k) as u32;
                let n11 = (r1 + (k + 1) % n_theta) as u32;
                if (ri + k) % 2 == 0 {
                    elems.push(vec![n00, n10, n11]);
                    elem_region.push(reg);
                    elems.push(vec![n00, n11, n01]);
                    elem_region.push(reg);
                } else {
                    elems.push(vec![n00, n10, n01]);
                    elem_region.push(reg);
                    elems.push(vec![n10, n11, n01]);
                    elem_region.push(reg);
                }
            }
        }
    }

    let ring_edges = |ri: usize| -> Vec<[u32; 3]> {
        let s = ring_start[ri];
        (0..n_theta).map(|k| [(s + k) as u32, (s + (k + 1) % n_theta) as u32, u32::MAX]).collect()
    };
    let inner_edges = if has_center { vec![] } else { ring_edges(0) };
    let outer_edges = ring_edges(radii.len() - 1);

    let mut mesh = Mesh { nodes, elems, shape: ElemShape::Tri3, elem_region, ..Default::default() };
    mesh.finalize();
    (mesh, inner_edges, outer_edges)
}

#[test]
fn team_30a_single_phase_induction_motor_sliding_band() {
    // TEAM 30a radii [m]: r1=0.02, r2=0.03, r_slide=0.031, r3=0.032, r4=0.052, r5=0.057, r6=0.070.
    let n_theta = 96usize; // 3.75 deg per sector -> exact 12 sectors per 45 deg winding
    let r_slide = 0.031;

    let rotor_radii = [
        0.0, 0.005, 0.010, 0.015, 0.018, 0.020, 0.022, 0.024, 0.026, 0.028, 0.030, 0.0305, r_slide,
    ];
    let (rotor_mesh, _, rotor_gap_edges) = build_polar_tri3_mesh(&rotor_radii, n_theta, |r, _th| {
        if r < 0.020 {
            1 // rotor steel
        } else if r < 0.030 {
            2 // rotor aluminum
        } else {
            0 // inner air gap
        }
    });

    let stator_radii = [r_slide, 0.0315, 0.032, 0.037, 0.042, 0.047, 0.052, 0.0545, 0.057, 0.063, 0.070];
    let (stator_mesh, stator_gap_edges, stator_outer_edges) = build_polar_tri3_mesh(&stator_radii, n_theta, |r, th| {
        if r < 0.032 {
            0 // outer air gap
        } else if r < 0.052 {
            // Phase A (+J) on [-22.5, +22.5] deg; -A (-J) on [157.5, 202.5] deg
            let deg = th.to_degrees();
            if !(22.5..=337.5).contains(&deg) {
                2 // +A winding
            } else if (157.5..=202.5).contains(&deg) {
                3 // -A winding
            } else {
                0 // stator slot air
            }
        } else if r < 0.057 {
            1 // stator steel
        } else {
            0 // exterior air
        }
    });

    let steel_rotor = MagMaterial {
        name: "TEAM30 Rotor Steel".into(),
        bh: BhCurve::linear(30.0),
        sigma: 1.6e6,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: None,
            mu_r_imag: 0.0,
    };
    let al_rotor = MagMaterial {
        name: "TEAM30 Rotor Al".into(),
        bh: BhCurve::linear(1.0),
        sigma: 3.72e7,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: None,
            mu_r_imag: 0.0,
    };
    let steel_stator = MagMaterial {
        name: "TEAM30 Stator Steel".into(),
        bh: BhCurve::linear(30.0),
        sigma: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: None,
            mu_r_imag: 0.0,
    };

    // Total Phase A peak current for J_rms = 310 A/cm^2 across one 45 deg sector (area 6.59734 cm^2):
    // I_rms = 2045.175 A => I_peak = sqrt(2) * 2045.175 A = 2892.314 A.
    let i_peak = 2045.175 * 2.0_f64.sqrt();
    let omega_e = 2.0 * PI * 60.0;

    // TEAM 30a Table III speeds: (omega_r [rad/s], ref_torque [N·m/m], ref_rotor_loss [W/m])
    let speed_cases: &[(f64, f64, f64)] = &[
        (0.0, 0.0, 341.77),
        (159.174, 0.1996, 340.23),
        (278.5546, 0.4421, 317.99),
        (358.1416, -0.0707, 256.64),
    ];

    // Second-order BDF2 at 48 steps/cycle over 6 cycles: eliminates first-order Backward Euler
    // damping on the 117 Hz backward traveling wave at omega_r = 358.14 rad/s (omega_b * dt = 0.255)
    // and allows the low-slip (s_f = 0.05) rotor flux transient to settle (< 0.5% remaining at cycle 6).
    let steps_per_cycle = 48usize;
    let n_cycles = 6usize;
    let dt = 1.0 / (60.0 * steps_per_cycle as f64);
    let cf_be = Coef::be(dt);
    let cf_bdf2 = Coef::bdf2(dt, dt);

    for &(omega_r, tq_ref, loss_ref) in speed_cases {
        let mut stator = Fem2dModel::new(stator_mesh.clone(), 1.0).expect("stator model");
        stator.set_region(0, RegionProp2D { mat: MagMaterial::air(), sigma_override: Some(0.0), ..Default::default() });
        stator.set_region(1, RegionProp2D { mat: steel_stator.clone(), sigma_override: Some(0.0), ..Default::default() });
        stator.set_region(2, RegionProp2D { mat: MagMaterial::air(), sigma_override: Some(0.0), ..Default::default() });
        stator.set_region(3, RegionProp2D { mat: MagMaterial::air(), sigma_override: Some(0.0), ..Default::default() });
        stator.add_bc(Bc2D::KelvinRobin { edges: stator_outer_edges.clone(), center: [0.0, 0.0], radius: Some(0.070) });
        stator.add_winding(Winding2D {
            name: "PhaseA".into(),
            arms: vec![(2, 1.0), (3, -1.0)],
            turns: 1.0,
            solid: false,
            ..Default::default()
        });

        let mut rotor = Fem2dModel::new(rotor_mesh.clone(), 1.0).expect("rotor model");
        rotor.set_region(0, RegionProp2D { mat: MagMaterial::air(), sigma_override: Some(0.0), ..Default::default() });
        rotor.set_region(1, RegionProp2D { mat: steel_rotor.clone(), ..Default::default() });
        rotor.set_region(2, RegionProp2D { mat: al_rotor.clone(), ..Default::default() });

        let iface = SlidingInterface {
            geom: SlidingGeometry::Circular { center: [0.0, 0.0], radius: r_slide, period_rad: 2.0 * PI, anti_periodic: false },
            stator_edges: stator_gap_edges.clone(),
            rotor_edges: rotor_gap_edges.clone(),
        };
        let mut sliding = SlidingModel2D::new(stator, rotor, iface);
        sliding.prepare().expect("prepare TEAM 30a sliding model");

        let (mut tq_acc, mut loss_acc, mut avg_n) = (0.0, 0.0, 0usize);
        let avg_start = (n_cycles - 1) * steps_per_cycle;
        for step in 1..=(n_cycles * steps_per_cycle) {
            let t = step as f64 * dt;
            let shift = omega_r * t;
            let cur = i_peak * (omega_e * t).sin();
            let cf = if step == 1 { cf_be } else { cf_bdf2 };
            let sol = sliding
                .step_transient(cf, shift, &[TransientExcitation::Current(cur)], &[])
                .expect("TEAM 30a sliding step");
            sliding.commit_step(cf);

            if step > avg_start {
                let tq = arkkio_torque_2d(&sliding.rotor, &sol.rotor, [0.0, 0.0], 0.030, r_slide, Some(&[0]), 1.0)
                    .expect("TEAM 30a Arkkio torque");
                tq_acc += tq;
                loss_acc += sol.rotor.total_eddy_loss;
                avg_n += 1;
            }
        }
        let tq_mean = tq_acc / avg_n as f64;
        let loss_mean = loss_acc / avg_n as f64;

        // Torque check: 5 % of the Table III value; the absolute floor (5 % of the peak torque 0.4421 N m/m) only
        // applies at omega_r = 0, where the reference torque is exactly zero.
        crate::common::measure(&format!("t30a_tq_w{omega_r:.0}"), tq_mean, tq_ref);
        crate::common::measure(&format!("t30a_loss_w{omega_r:.0}"), loss_mean, loss_ref);
        let tq_tol = if tq_ref == 0.0 { 0.05 * 0.4421 } else { 0.05 * tq_ref.abs() };
        assert!(
            (tq_mean - tq_ref).abs() <= tq_tol,
            "TEAM 30a omega_r = {omega_r:.2} rad/s: mean torque = {tq_mean:.4} N·m/m vs analytic {tq_ref:.4} (tol = {tq_tol:.4})"
        );
        // Rotor loss check against Davey Table III: observed +0.9 / +1.2 / +1.8 / +2.9 % at the four speeds, tolerance 4 %.
        assert!(
            (loss_mean - loss_ref).abs() / loss_ref <= 0.04,
            "TEAM 30a omega_r = {omega_r:.2} rad/s: rotor loss = {loss_mean:.2} W/m vs analytic {loss_ref:.2} W/m (> 4%)"
        );
    }
}
