//! Remaining mechanical joints and couplings:
//!
//! 1. `generic_joint` DOF mask equivalence: each combination of locked translations/rotations
//!    matches the corresponding standard joint (`revolute`, `prismatic`, `spherical`, `cylindrical`,
//!    `fixed_joint`, `planar`) in both body kinematics and joint constraint reactions (to 1e-5).
//! 2. `planar` joint directly: a body constrained to the x-y plane (normal = z) under a general 3D
//!    force and moment translates freely in x, y (a_x = F_x/m, a_y = F_y/m), spins freely about z
//!    (α_z = M_z/I_z), remains locked in z, ω_x, ω_y, and carries exact constraint reactions
//!    F_z, T_x, T_y (Newton–Euler equations).
//! 3. `mimic_joint` in an assembled two-rotor model: bilateral coupling q_s = k · q_m with k = 2.0
//!    yields effective reflected inertia I_eff = I_m + k²·I_s, steady accelerations
//!    α_m = τ_m / I_eff, α_s = k·α_m, slave effort Q_s = I_s·α_s, and exact virtual-work master
//!    reaction Q_m = −k·Q_s.
//! 4. `heightfield` terrain:
//!    * `"Flat"` matches a rigid `floor` plane in settled height and vertical contact force m·g.
//!    * `"Ramp"` (slope tan θ = amp / lx = 0.25) obeys Coulomb's stick-slip limit tan θ = μ:
//!      a box sticks when μ = 0.40 > tan θ and slides downhill at a = g·(sin θ − μ·cos θ) when
//!      μ = 0.10 < tan θ (Coulomb 1785).
//! 5. `bushing` plastic mode (`"Plastic (translations)"`): elastic-perfectly-plastic translational
//!    yield caps the bushing force at `yield` under overload and leaves permanent plastic set
//!    x_res = x_max − F_yield / k_t upon unloading.
//! 6. `tsda` nonlinear spring law (`law = "Nonlinear table"`): an undamped oscillator released from
//!    rest with a progressive cubic-like force table converts stored elastic energy U(x_0) = ∫₀^{x_0} F(x) dx
//!    into peak kinetic energy ½ m v_max² at zero crossing and conserves total mechanical energy
//!    ½ m v² + U(x) = U(x_0) across the cycle.

use crate::common::*;
use omp::model::{ContactMethod, LinearSolver, SteppingMode};

/// Builds a two-body pair (A: 1 kg, I = 0.02; B: 3 kg, I = 0.06, coincident at origin, zero gravity)
/// connected by `joint_kind` with `extra_params`, loaded on body A by a 3D force and moment.
fn two_body_joint_model(joint_kind: &str, extra_params: &[(&str, Value)]) -> Project {
    let mut bld = B::new("joint_equiv", "");
    let ba = bld.add(
        "body",
        "BodyA",
        0.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(1.0)),
            ("inertia", v3(0.02, 0.02, 0.02)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    bld.set_geom(ba, box_asset("BodyA", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let bb = bld.add(
        "body",
        "BodyB",
        200.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(3.0)),
            ("inertia", v3(0.06, 0.06, 0.06)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    bld.set_geom(bb, box_asset("BodyB", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));

    let mut jp: Vec<(&str, Value)> = vec![("pos", v3(0.0, 0.0, 0.0))];
    if !matches!(joint_kind, "spherical" | "fixed_joint") {
        jp.push(("axis", v3(0.0, 0.0, 1.0)));
    }
    jp.extend_from_slice(extra_params);
    let j = bld.add(joint_kind, "Joint", 100.0, 0.0, &jp);
    bld.con(j, "A", ba, "frame");
    bld.con(j, "B", bb, "frame");

    let fa = bld.add("force", "LoadF", -100.0, 0.0, &[("dir", v3(4.0, -3.0, 5.0))]);
    let ma = bld.add("force", "LoadM", -100.0, 100.0, &[("type", ch("Moment")), ("dir", v3(0.04, -0.03, 0.05))]);
    bld.con(fa, "to", ba, "frame");
    bld.con(ma, "to", ba, "frame");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.25;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.025;
    p
}

#[test]
fn generic_joint_masks_match_standard_joints() {
    // Each standard joint (axis = +Z) and its exact (cx, cy, cz, crx, cry, crz) mask in `generic_joint`.
    let pairs: &[(&str, [bool; 6])] = &[
        ("revolute", [true, true, true, true, true, false]),
        ("prismatic", [true, true, false, true, true, true]),
        ("spherical", [true, true, true, false, false, false]),
        ("cylindrical", [true, true, false, true, true, false]),
        ("fixed_joint", [true, true, true, true, true, true]),
        ("planar", [false, false, true, true, true, false]),
    ];
    let mask_keys = ["cx", "cy", "cz", "crx", "cry", "crz"];

    for &(std_kind, mask) in pairs {
        let r_std = run(&two_body_joint_model(std_kind, &[]), 0);
        let gen_params: Vec<(&str, Value)> =
            mask_keys.iter().zip(mask.iter()).map(|(&k, &v)| (k, b(v))).collect();
        let r_gen = run(&two_body_joint_model("generic_joint", &gen_params), 0);

        for body in ["BodyA", "BodyB"] {
            for ch_name in [
                "position x",
                "position y",
                "position z",
                "velocity x",
                "velocity y",
                "velocity z",
                "angular velocity x",
                "angular velocity y",
                "angular velocity z",
            ] {
                let s_val = last(&r_std, body, ch_name);
                let g_val = last(&r_gen, body, ch_name);
                let tol = 1e-4 * s_val.abs().max(1.0);
                close(g_val, s_val, tol, &format!("generic vs {std_kind}: {body} {ch_name}"));
            }
        }
        for r_name in ["reaction Fx", "reaction Fy", "reaction Fz", "reaction Tx", "reaction Ty", "reaction Tz"] {
            let s_val = last(&r_std, "Joint", r_name);
            let g_val = last(&r_gen, "Joint", r_name);
            let tol = 1e-4 * s_val.abs().max(1.0);
            close(g_val, s_val, tol, &format!("generic vs {std_kind}: Joint {r_name}"));
        }
        close(last(&r_gen, "Joint", "constraint violation"), 0.0, 1e-6, &format!("generic ({std_kind}): violation"));
    }
}

#[test]
fn planar_joint_free_and_locked_newton_euler() {
    let (m, iz) = (2.0, 0.04);
    let (fx, fy, fz) = (6.0, -4.0, 10.0);
    let (mx, my, mz) = (0.08, -0.06, 0.12);
    let t_end = 0.4;

    let mut bld = B::new("planar_direct", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let blk = bld.add(
        "body",
        "Slider",
        150.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(m)),
            ("inertia", v3(0.05, 0.05, iz)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    bld.set_geom(blk, box_asset("Slider", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let pl = bld.add("planar", "Planar", 75.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    bld.con(pl, "A", blk, "frame");
    bld.con(pl, "B", gnd, "frame");

    let lf = bld.add("force", "F", 250.0, 0.0, &[("dir", v3(fx, fy, fz))]);
    let lm = bld.add("force", "M", 250.0, 100.0, &[("type", ch("Moment")), ("dir", v3(mx, my, mz))]);
    bld.con(lf, "to", blk, "frame");
    bld.con(lm, "to", blk, "frame");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.02;

    let r = run(&p, 0);
    // Free DOFs: x, y translation and z rotation obey Newton-Euler directly.
    assert_rel_close(last(&r, "Slider", "velocity x"), (fx / m) * t_end, 2e-3, "planar vx");
    assert_rel_close(last(&r, "Slider", "velocity y"), (fy / m) * t_end, 2e-3, "planar vy");
    assert_rel_close(last(&r, "Slider", "position x"), 0.5 * (fx / m) * t_end * t_end, 5e-3, "planar x");
    assert_rel_close(last(&r, "Slider", "position y"), 0.5 * (fy / m) * t_end * t_end, 5e-3, "planar y");
    assert_rel_close(last(&r, "Slider", "angular velocity z"), (mz / iz) * t_end, 2e-3, "planar wz");

    // Locked DOFs: zero out-of-plane translation and tilt.
    close(last(&r, "Slider", "position z"), 0.0, 1e-6, "planar z locked");
    close(last(&r, "Slider", "velocity z"), 0.0, 1e-6, "planar vz locked");
    close(last(&r, "Slider", "angular velocity x"), 0.0, 1e-6, "planar wx locked");
    close(last(&r, "Slider", "angular velocity y"), 0.0, 1e-6, "planar wy locked");

    // Constraint reactions: out-of-plane force Fz and tipping moments Tx, Ty match applied load;
    // in-plane reactions Fx, Fy, Tz vanish.
    close(last(&r, "Planar", "reaction Fx"), 0.0, 1e-4, "planar free reaction Fx");
    close(last(&r, "Planar", "reaction Fy"), 0.0, 1e-4, "planar free reaction Fy");
    assert_rel_close(last(&r, "Planar", "reaction Fz").abs(), fz.abs(), 2e-3, "planar reaction |Fz|");
    // Tipping reaction at the ground-anchored planar joint frame includes the lever-arm moment r × Fz
    // from the displaced slider (x_end, y_end) plus the applied tipping couple (mx, my).
    let x_end = last(&r, "Slider", "position x");
    let y_end = last(&r, "Slider", "position y");
    let tx = last(&r, "Planar", "reaction Tx");
    let ty = last(&r, "Planar", "reaction Ty");
    let m_tip_expected = (mx + y_end * fz).hypot(my - x_end * fz);
    assert_rel_close(tx.hypot(ty), m_tip_expected, 5e-3, "planar tipping reaction |(Tx, Ty)|");
    close(last(&r, "Planar", "reaction Tz"), 0.0, 1e-4, "planar free reaction Tz");
    close(last(&r, "Planar", "constraint violation"), 0.0, 1e-6, "planar violation");
}

#[test]
fn mimic_joint_ratio_and_bilateral_reaction_torque() {
    let (im, is, ratio, tau_m) = (0.10_f64, 0.20_f64, 2.0_f64, 2.0_f64);
    let i_eff = im + ratio * ratio * is; // 0.10 + 4 * 0.20 = 0.90 kg·m²
    let alpha_m = tau_m / i_eff; // 2.2222 rad/s²
    let alpha_s = ratio * alpha_m; // 4.4444 rad/s²
    let q_slave_exact = is * alpha_s; // 0.8889 N·m
    let q_master_exact = -ratio * q_slave_exact; // -1.7778 N·m

    let mut bld = B::new("mimic_two_rotors", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let bm = bld.add(
        "body",
        "MasterRotor",
        150.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(1.0)),
            ("inertia", v3(0.05, 0.05, im)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    bld.set_geom(bm, cyl_asset("MasterRotor", [0.0, 0.0, -0.05], [0.0, 0.0, 0.05], 0.1));
    let bs = bld.add(
        "body",
        "SlaveRotor",
        150.0,
        150.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(1.0)),
            ("inertia", v3(0.05, 0.05, is)),
            ("pos", v3(0.5, 0.0, 0.0)),
        ],
    );
    bld.set_geom(bs, cyl_asset("SlaveRotor", [0.0, 0.0, -0.05], [0.0, 0.0, 0.05], 0.1));

    let jm = bld.add("revolute", "JMaster", 75.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    let js = bld.add("revolute", "JSlave", 75.0, 150.0, &[("pos", v3(0.5, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))]);
    bld.con(jm, "A", bm, "frame");
    bld.con(jm, "B", gnd, "frame");
    bld.con(js, "A", bs, "frame");
    bld.con(js, "B", gnd, "frame");

    bld.add(
        "mimic_joint",
        "Coupler",
        250.0,
        75.0,
        &[
            ("master", Value::Text("JMaster".into())),
            ("slave", Value::Text("JSlave".into())),
            ("ratio", n(ratio)),
            ("offset", n(0.0)),
            ("kp", n(4.0e3)),
            ("kd", n(40.0)),
            ("bilateral", b(true)),
        ],
    );

    let drv = bld.add("force", "DriveTorque", 250.0, 0.0, &[("type", ch("Moment")), ("dir", v3(0.0, 0.0, tau_m))]);
    bld.con(drv, "to", bm, "frame");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.6;
    p.study.dt = 5e-4;
    p.study.out_dt = 0.01;

    let r = run(&p, 0);
    let wm = last(&r, "MasterRotor", "angular velocity z");
    let ws = last(&r, "SlaveRotor", "angular velocity z");
    let qm = last(&r, "Coupler", "master_coord");
    let qs = last(&r, "Coupler", "slave_coord");
    let err = last(&r, "Coupler", "error");
    let eff = last(&r, "Coupler", "effort");
    let mreac = last(&r, "Coupler", "master_reaction");

    // Tracking ratio q_slave ≈ ratio · q_master and ω_slave ≈ ratio · ω_master.
    assert_rel_close(wm, alpha_m * 0.6, 0.015, "mimic master angular velocity");
    assert_rel_close(ws, alpha_s * 0.6, 0.015, "mimic slave angular velocity");
    assert_rel_close(qs / qm, ratio, 0.01, "mimic coordinate ratio qs/qm");
    assert!(err.abs() < 1e-3, "mimic steady tracking error {err} rad too large");

    // Exact virtual-work bilateral reaction: master_reaction == -ratio * effort.
    assert_rel_close(mreac, -ratio * eff, 1e-9, "mimic bilateral virtual-work reaction");
    // Magnitude of steady effort equals I_s · α_s (sign matches joint orientation).
    assert_rel_close(eff.abs(), q_slave_exact, 0.02, "mimic slave effort |Q_s| = I_s·α_s");
    assert_rel_close(mreac.abs(), q_master_exact.abs(), 0.02, "mimic master reaction |Q_m| = k·I_s·α_s");
}

#[test]
fn heightfield_flat_matches_plane_and_ramp_obeys_stick_slip_limit() {
    let g = 9.81_f64;

    // 1. Heightfield "Flat" vs rigid `floor` plane: identical dropped 1 kg cube settles to same height and weight.
    let run_flat = |use_hf: bool| -> (f64, f64) {
        let mut bld = B::new("flat_compare", "");
        if use_hf {
            bld.add(
                "heightfield",
                "Ground",
                0.0,
                0.0,
                &[
                    ("preset", ch("Flat")),
                    ("nx", i(5)),
                    ("ny", i(5)),
                    ("lx", n(6.0)),
                    ("ly", n(6.0)),
                    ("swept_radius", n(0.0)),
                    ("friction", n(0.5)),
                    ("restitution", n(0.0)),
                    ("young", n(2e7)),
                ],
            );
        } else {
            let fl = bld.add(
                "floor",
                "Ground",
                0.0,
                0.0,
                &[("friction", n(0.5)), ("restitution", n(0.0)), ("young", n(2e7))],
            );
            bld.set_geom(fl, box_asset("Ground", [0.0, 0.0, -0.1], [6.0, 6.0, 0.2], [0.0; 3]));
        }
        let bx = bld.add(
            "body",
            "Cube",
            150.0,
            0.0,
            &[
                ("mass_mode", ch("Given mass (scaled inertia)")),
                ("mass", n(1.0)),
                ("pos", v3(0.0, 0.0, 0.12)),
                ("collide", b(true)),
                ("friction", n(0.5)),
                ("restitution", n(0.0)),
                ("young", n(2e7)),
            ],
        );
        bld.set_geom(bx, box_asset("Cube", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0, 0.0, -g];
        p.study.contact_method = ContactMethod::Nsc;
        p.study.solver = Some(LinearSolver::BarzilaiBorwein);
        p.study.collision_envelope = 0.005;
        p.study.collision_margin = 0.002;
        p.study.t_end = 0.6;
        p.study.dt = 1e-3;
        p.study.out_dt = 0.02;
        let r = run(&p, 0);
        let from = r.time.iter().position(|&t| t >= 0.45).unwrap();
        let z_mean = channel(&r, "Cube", "position z")[from..].iter().sum::<f64>() / (r.time.len() - from) as f64;
        let fz_mean = channel(&r, "Cube", "contact force z")[from..].iter().sum::<f64>() / (r.time.len() - from) as f64;
        (z_mean, fz_mean)
    };

    let (z_plane, fz_plane) = run_flat(false);
    let (z_hf, fz_hf) = run_flat(true);
    close(z_hf, z_plane, 2e-3, "heightfield Flat settled z vs floor plane");
    assert_rel_close(fz_hf, g, 0.02, "heightfield Flat vertical contact force = m·g");
    assert_rel_close(fz_hf, fz_plane, 0.02, "heightfield Flat contact force vs floor plane");

    // 2. Heightfield "Ramp": z(x) = amp * (x / lx + 0.5) => tan(θ) = amp / lx = 2.5 / 10.0 = 0.25.
    //    Downhill direction is -x; normal is (-sin θ, 0, cos θ).
    let (lx, amp) = (10.0_f64, 2.5_f64);
    let tan_th = amp / lx;
    let th = tan_th.atan();
    let half_h = 0.1_f64;
    let x0 = 0.0;
    let z_surf0 = amp * (x0 / lx + 0.5);
    let start_pos = [x0 - half_h * th.sin(), 0.0, z_surf0 + half_h * th.cos()];
    // Euler Y rotation of -θ tilts the box's local +X uphill along the ramp tangent (cos θ, 0, sin θ).
    let rot_y_deg = -th.to_degrees();

    for &(mu, should_stick) in &[(0.40_f64, true), (0.10_f64, false)] {
        let mut bld = B::new("ramp_stick_slip", "");
        bld.add(
            "heightfield",
            "Ramp",
            0.0,
            0.0,
            &[
                ("preset", ch("Ramp")),
                ("nx", i(5)),
                ("ny", i(5)),
                ("lx", n(lx)),
                ("ly", n(4.0)),
                ("amplitude", n(amp)),
                ("swept_radius", n(0.0)),
                ("friction", n(mu)),
                ("restitution", n(0.0)),
                ("young", n(2e7)),
            ],
        );
        let bx = bld.add(
            "body",
            "Block",
            150.0,
            0.0,
            &[
                ("mass_mode", ch("Given mass (scaled inertia)")),
                ("mass", n(1.0)),
                ("pos", v3(start_pos[0], start_pos[1], start_pos[2])),
                ("rot", v3(0.0, rot_y_deg, 0.0)),
                ("collide", b(true)),
                ("friction", n(mu)),
                ("restitution", n(0.0)),
                ("young", n(2e7)),
            ],
        );
        bld.set_geom(bx, box_asset("Block", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.gravity = [0.0, 0.0, -g];
        p.study.contact_method = ContactMethod::Nsc;
        p.study.solver = Some(LinearSolver::BarzilaiBorwein);
        p.study.collision_envelope = 0.005;
        p.study.collision_margin = 0.002;
        p.study.t_end = 1.0;
        p.study.dt = 1e-3;
        p.study.out_dt = 0.02;

        let r = run(&p, 0);
        let x = channel(&r, "Block", "position x");
        let z = channel(&r, "Block", "position z");
        let vx = channel(&r, "Block", "velocity x");
        let vz = channel(&r, "Block", "velocity z");
        // Distance and velocity along downhill tangent t_down = (-cos θ, 0, -sin θ).
        let s_down: Vec<f64> = x
            .iter()
            .zip(&z)
            .map(|(&xi, &zi)| -(xi - start_pos[0]) * th.cos() - (zi - start_pos[2]) * th.sin())
            .collect();
        let v_down: Vec<f64> = vx.iter().zip(&vz).map(|(&vxi, &vzi)| -vxi * th.cos() - vzi * th.sin()).collect();

        if should_stick {
            let max_s = s_down.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
            assert!(
                max_s < 5e-3,
                "Ramp μ={mu} > tan(θ)={tan_th}: block should stick, moved {max_s:.5} m"
            );
        } else {
            let a_exact = g * (th.sin() - mu * th.cos());
            let i0 = r.time.iter().position(|&t| t >= 0.25 - 1e-9).unwrap();
            let i1 = r.time.len() - 1;
            let a_meas = (v_down[i1] - v_down[i0]) / (r.time[i1] - r.time[i0]);
            assert_rel_close(a_meas, a_exact, 0.04, &format!("Ramp μ={mu} < tan(θ)={tan_th}: downhill acceleration"));
            assert_rel_close(
                *s_down.last().unwrap(),
                0.5 * a_exact * 1.0_f64.powi(2),
                0.06,
                "Ramp sliding displacement",
            );
        }
    }
}

#[test]
fn plastic_bushing_caps_force_at_yield_and_retains_permanent_set() {
    let (m, kt, ct, f_yield, f_load) = (1.0_f64, 1000.0_f64, 30.0_f64, 50.0_f64, 70.0_f64);
    let x_yield = f_yield / kt; // 0.05 m

    let mut bld = B::new("plastic_bushing", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let blk = bld.add(
        "body",
        "Block",
        150.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(m)),
            ("inertia", v3(0.05, 0.05, 0.05)),
            ("pos", v3(0.0, 0.0, 0.0)),
        ],
    );
    bld.set_geom(blk, box_asset("Block", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));

    // Prismatic guide along X keeps the motion purely 1D translational.
    let pris = bld.add("prismatic", "Guide", 75.0, 80.0, &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(1.0, 0.0, 0.0))]);
    bld.con(pris, "A", blk, "frame");
    bld.con(pris, "B", gnd, "frame");

    // Elastic-perfectly-plastic translational bushing: yields at 50 N along X.
    let bush = bld.add(
        "bushing",
        "PlasticMount",
        75.0,
        -80.0,
        &[
            ("type", ch("Plastic (translations)")),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("kt", v3(kt, kt, kt)),
            ("ct", v3(ct, ct, ct)),
            ("yield", v3(f_yield, f_yield, f_yield)),
        ],
    );
    bld.con(bush, "A", blk, "frame");
    bld.con(bush, "B", gnd, "frame");

    // Push past yield (70 N > 50 N) for 0.30 s, then unload to 0 N and let settle to 1.8 s.
    let push = bld.add(
        "force",
        "Push",
        250.0,
        0.0,
        &[
            ("dir", v3(f_load, 0.0, 0.0)),
            ("fn", f(FnSpec::Table { pts: vec![[0.0, 1.0], [0.30, 1.0], [0.32, 0.0], [3.0, 0.0]] })),
        ],
    );
    bld.con(push, "to", blk, "frame");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.8;
    p.study.dt = 5e-4;
    p.study.out_dt = 5e-3;

    let r = run(&p, 0);
    let x = channel(&r, "Block", "position x");
    let fx = channel(&r, "PlasticMount", "bushing Fx (local)");

    let x_max = x.iter().cloned().fold(0.0_f64, f64::max);
    let fx_peak = fx.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let x_end = *x.last().unwrap();
    let fx_end = *fx.last().unwrap();

    // Must deform well past elastic yield displacement (0.05 m).
    assert!(x_max > 4.0 * x_yield, "block must yield well past {x_yield} m, got x_max = {x_max:.4} m");
    // Bushing force must cap tightly at yield force (50 N) throughout overload.
    assert_rel_close(fx_peak, f_yield, 0.015, "plastic bushing peak force capped at yield");
    // After unloading, force relaxes to zero and permanent plastic set x_max − F_yield / k_t remains.
    assert!(fx_end.abs() < 0.5, "unloaded bushing force should relax to ~0 N, got {fx_end:.3} N");
    let x_plastic_ref = x_max - x_yield;
    assert_rel_close(x_end, x_plastic_ref, 0.05, "residual permanent plastic set x_max - F_yield/k");
}

#[test]
fn tsda_nonlinear_table_energy_equals_integral_f_dx() {
    let m = 2.0_f64;
    let l0 = 1.0_f64;
    let x0 = 0.40_f64;

    // Progressive hardening force table F(x) ≈ 100·x + 1500·x³ sampled every 0.05 m on [-0.5, 0.5].
    let pts: Vec<[f64; 2]> = (-10..=10)
        .map(|k| {
            let x = 0.05 * k as f64;
            [x, 100.0 * x + 1500.0 * x.powi(3)]
        })
        .collect();

    // Independent piecewise-linear evaluation of F(x) and exact antiderivative U(x) = ∫₀ˣ F(u) du.
    let eval_f = |x: f64| -> f64 {
        if x <= pts[0][0] {
            return pts[0][1];
        }
        for w in pts.windows(2) {
            if x <= w[1][0] {
                let u = (x - w[0][0]) / (w[1][0] - w[0][0]);
                return w[0][1] + u * (w[1][1] - w[0][1]);
            }
        }
        pts.last().unwrap()[1]
    };
    let eval_u = |x: f64| -> f64 {
        let sign = if x < 0.0 { -1.0 } else { 1.0 };
        let ax = x.abs();
        let n_sub = 400;
        let dx = ax / n_sub as f64;
        let mut u = 0.0;
        for k in 0..n_sub {
            let xa = sign * (k as f64) * dx;
            let xb = sign * ((k + 1) as f64) * dx;
            u += 0.5 * (eval_f(xa) + eval_f(xb)) * (xb - xa);
        }
        u
    };

    let mut bld = B::new("tsda_nonlinear_energy", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let blk = bld.add(
        "body",
        "Mass",
        200.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(m)),
            ("inertia", v3(0.05, 0.05, 0.05)),
            ("pos", v3(l0 + x0, 0.0, 0.0)),
        ],
    );
    bld.set_geom(blk, box_asset("Mass", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));

    let pris = bld.add("prismatic", "Track", 100.0, 80.0, &[("pos", v3(l0, 0.0, 0.0)), ("axis", v3(1.0, 0.0, 0.0))]);
    bld.con(pris, "A", blk, "frame");
    bld.con(pris, "B", gnd, "frame");

    let sp = bld.add(
        "tsda",
        "Spring",
        100.0,
        -80.0,
        &[
            ("pa", v3(0.0, 0.0, 0.0)),
            ("pb", v3(l0 + x0, 0.0, 0.0)),
            ("law", ch("Nonlinear table")),
            ("f_defl", f(FnSpec::Table { pts: pts.clone() })),
            ("c", n(0.0)),
            ("l0", n(l0)),
        ],
    );
    bld.con(sp, "A", gnd, "frame");
    bld.con(sp, "B", blk, "frame");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.integrator = Integrator::Hht;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.2;
    p.study.dt = 5e-4;
    p.study.out_dt = 2e-3;

    let r = run(&p, 0);
    let defl = channel(&r, "Spring", "deflection");
    let f_ch = channel(&r, "Spring", "force");
    let vx = channel(&r, "Mass", "velocity x");

    let u0 = eval_u(x0);
    // Analytic continuous integral ∫₀^{0.4} (100x + 1500x³) dx = 50(0.16) + 375(0.0256) = 8.0 + 9.6 = 17.6 J
    // (piecewise-linear table over 0.05 m bins is ~17.675 J).
    assert!((u0 - 17.6).abs() < 0.2, "reference ∫F dx = {u0:.4} J");

    // 1. Instantaneous force channel matches −F_table(deflection) across the oscillation.
    let mut ke_max = 0.0_f64;
    for k in 0..r.time.len() {
        let f_ref = -eval_f(defl[k]);
        close(f_ch[k], f_ref, 5e-3 * f_ref.abs().max(1.0), &format!("tsda nonlinear force at sample {k}"));
        let ke = 0.5 * m * vx[k] * vx[k];
        let pe = eval_u(defl[k]);
        ke_max = ke_max.max(ke);
        // 2. Total energy ½ m v² + ∫₀ˣ F(u) du is conserved to 1.5 % of U(x_0) over 1.2 s (HHT numerical damping).
        assert!(
            (ke + pe - u0).abs() < 0.015 * u0,
            "t = {:.3} s: E = {:.4} J (KE={ke:.4}, PE={pe:.4}) vs U(x0) = {u0:.4} J",
            r.time[k],
            ke + pe
        );
    }
    // 3. Peak kinetic energy at zero crossing equals stored elastic energy ∫₀^{x_0} F(x) dx within 1 %.
    assert_rel_close(ke_max, u0, 0.01, "peak kinetic energy vs stored energy ∫F dx");
}
