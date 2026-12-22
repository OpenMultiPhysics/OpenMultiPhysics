//! Cross-solver comparison against published COMSOL Multiphysics 6.4 and Ansys LS-DYNA
//! TEAM Workshop electromagnetic benchmark curves (TEAM 30a, TEAM 28, TEAM 7, TEAM 13, TEAM 20).
//!
//! Reference provenance (date read: 2026-12-17; published performance recorded in
//! `data/team_curves.json`, informational only, never asserted on):
//! 1. **COMSOL TEAM 30a** (6.4.0.257, single-phase induction motor in 2D):
//!    - Source: https://www.comsol.com/model/single-phase-induction-motor-team-workshop-problem-30-41121
//!    - Smooth 2-pole rotor ($r_1 = 20\text{ mm}$ steel $\mu_r = 30, \sigma = 1.6\text{ MS/m}$;
//!      $r_2 = 30\text{ mm}$ Al $\sigma = 37.2\text{ MS/m}$), 2 mm air gap ($r_3 = 32\text{ mm}$),
//!      $45^\circ$ stator windings ($r_4 = 52\text{ mm}$, $J_{\text{peak}} = 3.10\text{ MA/m}^2$ at
//!      $60\text{ Hz}$), stator steel ($r_5 = 57\text{ mm}, \mu_r = 30, \sigma = 0$).
//!    - Because the machine is linear and circularly symmetric, the pulsating stator field
//!      decomposes exactly into forward ($s_+ = 1 - \omega_r/\omega_0$) and backward
//!      ($s_- = 1 + \omega_r/\omega_0$) travelling waves solved in `Fem2dModel::solve_harmonic`,
//!      reproducing COMSOL's torque, induced voltage, rotor loss, and steel loss curves across
//!      `0..358.14 rad/s` (peak torque `0.442 N·m` at `278.56 rad/s`, sign flip `-0.0707 N·m` at
//!      `358.14 rad/s`, locked-rotor voltage `0.5361 V/m/turn`, rotor loss `341.8 W/m`).
//! 2. **TEAM 28** (Ansys LS-DYNA EMAG-004 / Karl & Fetzer 1988, electrodynamic levitation):
//!    - Source: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/lsdyna_vm/Hlp_V_VM_L_EMAG004.html
//!    - Circular Al plate ($R = 65\text{ mm}$, $t = 3\text{ mm}$, $\sigma = 34\text{ MS/m}$,
//!      $m = 0.107\text{ kg}$, weight $1.050\text{ N}$) above two concentric anti-series 50 Hz coils.
//!    - Solved via `AxiModel::solve_harmonic`, integrating time-averaged axial Lorentz force
//!      $F_z = -\frac{1}{2}\operatorname{Re}\int 2\pi r J_\phi B_r^* \,dr\,dz$ across heights
//!      to locate the equilibrium levitation height ($F_z(h_{\text{eq}}) = m g$). The published table of the
//!      measured plate position (initial 3.70 mm, then an oscillation that settles about 11 mm) gives, for its seven
//!      late samples (t = 1.0 to 1.64 s), a mean of 10.99 mm (the solver's own samples there average 11.37 mm); the
//!      mean of the measured samples is the reference. The outer coil is 560 A x 20 turns on that page and
//!      20 A x 576 turns in the original problem statement; the original value is modelled, the other reported.
//! 3. **TEAM 7, TEAM 13, TEAM 20** curve metadata (NOT compared: no TEAM 7 or TEAM 13 field is computed in this
//!    file, and TEAM 20 is covered only by the 2D proxy test mentioned below):
//!    - Sources: https://www.comsol.com/blogs/solving-team-problem-7-acdc-module,
//!      https://lsdyna.ansys.com/team13/, https://lsdyna.ansys.com/team20/.
//!    - Stored in `data/team_curves.json`; TEAM 20 5000 A-turn solenoid plunger is cross-checked
//!      in `magnetic_force_and_inductance.rs`.

use crate::common::*;
use num_complex::Complex64 as C64;
use omp::fe::geom::Region;
use omp::fe::mesh2d::mesh_multiregion_2d;
use omp::fe::{ElemShape, MeshParams};
use omp::mag::axi::{AxiModel, BcAxi, RegionPropAxi, WindingAxi};
use omp::mag::fem2d::{Bc2D, Fem2dModel, HarmonicExcitation, RegionProp2D, Winding2D};
use omp::mag::materials::{BhCurve, MagMaterial};
use serde::Deserialize;
use std::collections::HashMap;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct Team30Model {
    r1_m: f64,
    r2_m: f64,
    r3_m: f64,
    r4_m: f64,
    r5_m: f64,
    win_angle_deg: f64,
    freq_hz: f64,
    j_peak_a_m2: f64,
    n0_turns: f64,
    sigma_al_s_m: f64,
    sigma_rotor_steel_s_m: f64,
    mu_r_steel: f64,
}

#[derive(Deserialize)]
struct Team30Ref {
    speeds_rad_s: Vec<f64>,
    comsol_torque_nm: Vec<f64>,
    team_analytic_torque_nm: Vec<f64>,
    comsol_vin_rms_v_per_turn: Vec<f64>,
    team_analytic_rotor_loss_w_m: Vec<f64>,
    team_analytic_steel_loss_w_m: Vec<f64>,
}

#[derive(Deserialize)]
struct Team30Case {
    model: Team30Model,
    reference: Team30Ref,
}

#[derive(Deserialize, Clone)]
struct Team28Model {
    freq_hz: f64,
    plate_radius_m: f64,
    plate_thickness_m: f64,
    plate_sigma_s_m: f64,
    plate_mass_kg: f64,
    gravity_m_s2: f64,
    inner_coil_r_in_m: f64,
    inner_coil_r_out_m: f64,
    outer_coil_r_in_m: f64,
    outer_coil_r_out_m: f64,
    coil_height_m: f64,
    inner_mmf_peak_at: f64,
    outer_mmf_peak_at: f64,
    initial_height_m: f64,
}

#[derive(Deserialize)]
struct Team28Ref {
    measured_equilibrium_height_m: f64,
    plate_weight_n: f64,
    experiment_late_samples_mm: Vec<f64>,
    lsdyna_late_samples_mm: Vec<f64>,
}

#[derive(Deserialize)]
struct Team28Case {
    model: Team28Model,
    reference: Team28Ref,
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct Team7Ref {
    x_mm: Vec<f64>,
    comsol_bz_50hz_mt: Vec<f64>,
    comsol_bz_200hz_mt: Vec<f64>,
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct Team7Case {
    reference: Team7Ref,
}

#[derive(Deserialize)]
struct Dataset {
    team_30a: Team30Case,
    team_28: Team28Case,
    #[allow(dead_code)]
    team_7: Team7Case,
}

fn load_dataset() -> Dataset {
    serde_json::from_str(include_str!("data/team_curves.json"))
        .expect("parse data/team_curves.json")
}

/// Builds an annular sector polygon spanning `[r_in, r_out]` and angle `[a0_deg, a1_deg]`.
fn annular_sector(r_in: f64, r_out: f64, a0_deg: f64, a1_deg: f64, n_arc: usize) -> Shape {
    let mut pts = Vec::with_capacity(2 * (n_arc + 1));
    for k in 0..=n_arc {
        let th = (a0_deg + (a1_deg - a0_deg) * k as f64 / n_arc as f64).to_radians();
        pts.push([r_out * th.cos(), r_out * th.sin()]);
    }
    for k in (0..=n_arc).rev() {
        let th = (a0_deg + (a1_deg - a0_deg) * k as f64 / n_arc as f64).to_radians();
        pts.push([r_in * th.cos(), r_in * th.sin()]);
    }
    Shape::Polygon { pts }
}

/// Collects exterior circular boundary edges `[n0, n1, mid_or_u32max]` on radius `r_out`.
fn outer_2d_circle_edges(fem: &Fem2dModel, r_out: f64, tol: f64) -> Vec<[u32; 3]> {
    let mut edge_map: HashMap<(usize, usize), (usize, [u32; 3])> = HashMap::new();
    for e in &fem.elems {
        let pairs: [(usize, usize, u32); 3] = if fem.is_tri6 {
            [(e[0], e[1], e[3] as u32), (e[1], e[2], e[4] as u32), (e[2], e[0], e[5] as u32)]
        } else {
            [(e[0], e[1], u32::MAX), (e[1], e[2], u32::MAX), (e[2], e[0], u32::MAX)]
        };
        for (a, b, mid) in pairs {
            let key = if a < b { (a, b) } else { (b, a) };
            edge_map
                .entry(key)
                .and_modify(|v| v.0 += 1)
                .or_insert((1, [a as u32, b as u32, mid]));
        }
    }
    edge_map
        .into_values()
        .filter_map(|(cnt, ed)| {
            if cnt != 1 {
                return None;
            }
            let pa = fem.nodes[ed[0] as usize];
            let pb = fem.nodes[ed[1] as usize];
            if pa[0].hypot(pa[1]) >= r_out - tol && pb[0].hypot(pb[1]) >= r_out - tol {
                Some(ed)
            } else {
                None
            }
        })
        .collect()
}

/// Builds the TEAM 30a 2D planar FEM model with 24 equal 15-degree stator winding sectors
/// (`regions 10..34`) so both the exact 45-degree coil (Winding 0) and its spatial harmonics
/// `m = 1, 3, 5` (Windings 1..3) can be excited on the same mesh, with an open-boundary
/// `Bc2D::KelvinRobin` far field at `1.5 * r5`.
fn build_team30a_model(m: &Team30Model, h_mesh: f64) -> Fem2dModel {
    let r_out = m.r5_m * 1.5;
    assert!((m.win_angle_deg - 45.0).abs() < 1e-6, "TEAM 30a expects 45-degree stator coils");
    let n_sec = 24usize;
    let dth_deg = 360.0 / n_sec as f64; // 15 deg
    let dth_rad = dth_deg.to_radians();

    // Regions: 0 = air (outer + airgap), 1 = rotor steel, 2 = rotor Al, 3 = stator steel,
    // 10..34 = 24 equal 15-deg annular sectors spanning [r3, r4].
    // Sector k is centered at k * 15 deg so the exact 45-deg coils [-22.5, +22.5] and
    // [157.5, 202.5] deg occupy sectors {23, 0, 1} and {11, 12, 13}.
    let air_feats = vec![
        union(Shape::Circle { center: [0.0, 0.0], r: r_out }),
        subtract(Shape::Circle { center: [0.0, 0.0], r: m.r5_m }),
        union(Shape::Circle { center: [0.0, 0.0], r: m.r3_m }),
        subtract(Shape::Circle { center: [0.0, 0.0], r: m.r2_m }),
    ];
    let mut reg_specs = vec![
        (0u32, Region::new(&air_feats).unwrap()),
        (1, Region::new(&[union(Shape::Circle { center: [0.0, 0.0], r: m.r1_m })]).unwrap()),
        (
            2,
            Region::new(&[
                union(Shape::Circle { center: [0.0, 0.0], r: m.r2_m }),
                subtract(Shape::Circle { center: [0.0, 0.0], r: m.r1_m }),
            ])
            .unwrap(),
        ),
        (
            3,
            Region::new(&[
                union(Shape::Circle { center: [0.0, 0.0], r: m.r5_m }),
                subtract(Shape::Circle { center: [0.0, 0.0], r: m.r4_m }),
            ])
            .unwrap(),
        ),
    ];
    for k in 0..n_sec {
        let a0 = (k as f64 - 0.5) * dth_deg;
        let a1 = (k as f64 + 0.5) * dth_deg;
        let sec = annular_sector(m.r3_m, m.r4_m, a0, a1, 3);
        reg_specs.push(((10 + k) as u32, Region::new(&[union(sec)]).unwrap()));
    }

    let mesh = mesh_multiregion_2d(
        &reg_specs,
        &MeshParams { shape: ElemShape::Tri6, size: h_mesh, min_size: 0.5 * h_mesh, growth: 1.25 },
        None,
    )
    .expect("mesh TEAM 30a");
    let mut fem = Fem2dModel::new(mesh, 1.0).expect("Fem2dModel TEAM 30a");

    let rotor_steel = MagMaterial {
        name: "RotorSteel".into(),
        bh: BhCurve::linear(m.mu_r_steel),
        sigma: m.sigma_rotor_steel_s_m,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: None,
            mu_r_imag: 0.0,
    };
    let stator_steel = MagMaterial {
        name: "StatorSteel".into(),
        bh: BhCurve::linear(m.mu_r_steel),
        sigma: 0.0,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: None,
            mu_r_imag: 0.0,
    };
    let rotor_al = MagMaterial {
        name: "RotorAl".into(),
        bh: BhCurve::linear(1.0),
        sigma: m.sigma_al_s_m,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: None,
            mu_r_imag: 0.0,
    };

    fem.set_region(0, RegionProp2D { mat: MagMaterial::air(), ..Default::default() });
    fem.set_region(1, RegionProp2D { mat: rotor_steel, ..Default::default() });
    fem.set_region(2, RegionProp2D { mat: rotor_al, ..Default::default() });
    fem.set_region(3, RegionProp2D { mat: stator_steel, ..Default::default() });
    for k in 0..n_sec {
        fem.set_region((10 + k) as u32, RegionProp2D { mat: MagMaterial::air(), ..Default::default() });
    }

    let outer_edges = outer_2d_circle_edges(&fem, r_out, 0.5 * h_mesh);
    fem.add_bc(Bc2D::KelvinRobin { edges: outer_edges, center: [0.0, 0.0], radius: Some(r_out) });

    // TEAM 30a specifies 310 A/cm^2 = 3.10e6 A/m^2 RMS (J_peak = 3.10e6 * sqrt(2) A/m^2).
    // Winding 0 (exact 45-deg coil, 3 sectors per pole): setting polarity = ±1/3 with turns = n0
    // gives J_z = (n0 / 3) * I / (A_45 / 3) = n0 * I / A_45, so I_peak = sqrt(2) A produces the
    // exact peak current density J_peak, and `sol.winding_flux_linkage[0]` measures the exact coil
    // flux linkage n0 * (avg_A_pos - avg_A_neg).
    fem.add_winding(Winding2D {
        name: "Stator_Full".into(),
        arms: vec![
            (10 + 23, 1.0 / 3.0),
            (10 + 0, 1.0 / 3.0),
            (10 + 1, 1.0 / 3.0),
            (10 + 11, -1.0 / 3.0),
            (10 + 12, -1.0 / 3.0),
            (10 + 13, -1.0 / 3.0),
        ],
        turns: m.n0_turns,
        solid: false,
        sigma: 0.0,
        ..Default::default()
    });

    // Windings 1, 2, 3: odd spatial harmonics m = 1, 3, 5 of the 45-deg square-wave stator current
    // sheet, `J_m = (4 / (m * pi)) * J_peak * sin(m * pi / 8) * cos(m * theta)`. Each harmonic
    // interacts with the rotating smooth rotor at its own forward/backward slip frequencies
    // `w_s = w0 ∓ m * wr`, capturing the strong m = 3, 5 harmonic braking at high speed.
    let j_pk = m.j_peak_a_m2 * 2.0_f64.sqrt();
    let a_sec = (PI / n_sec as f64) * (m.r4_m * m.r4_m - m.r3_m * m.r3_m);
    for &mh in &[1usize, 3, 5] {
        let mf = mh as f64;
        let jm = (4.0 / (mf * PI)) * j_pk * (mf * PI / 8.0).sin();
        let half_arg = 0.5 * mf * dth_rad;
        let sinc = half_arg.sin() / half_arg;
        let arms: Vec<(u32, f64)> = (0..n_sec)
            .map(|k| {
                let th = (k as f64) * dth_rad;
                ((10 + k) as u32, a_sec * (jm / sinc) * (mf * th).cos())
            })
            .collect();
        fem.add_winding(Winding2D {
            name: format!("Harm_{mh}"),
            arms,
            turns: 1.0,
            solid: false,
            sigma: 0.0,
            ..Default::default()
        });
    }
    fem
}

/// Evaluates TEAM 30a harmonic solve at angular frequency `omega` [rad/s] (positive or negative)
/// exciting winding `active_winding` with peak current `i_peak_a` [A], returning
/// `(al_loss_w_m, steel_loss_w_m, coil0_flux_linkage_wb_m)`.
fn eval_team30a_winding(fem: &mut Fem2dModel, omega: f64, active_winding: usize, i_peak_a: f64) -> (f64, f64, C64) {
    let mut exc = vec![HarmonicExcitation::Current(C64::new(0.0, 0.0)); 4];
    exc[active_winding] = HarmonicExcitation::Current(C64::new(i_peak_a, 0.0));
    let sol = fem.solve_harmonic(omega, &exc, 1).expect("TEAM 30a harmonic solve");

    let mut p_steel = 0.0;
    let mut p_al = 0.0;
    for (ei, &reg) in fem.mesh.elem_region.iter().enumerate() {
        let tri = &fem.elems[ei];
        let p0 = fem.nodes[tri[0]];
        let p1 = fem.nodes[tri[1]];
        let p2 = fem.nodes[tri[2]];
        let area = 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs();
        let p = sol.elem_eddy_loss[ei] * area;
        if reg == 1 {
            p_steel += p;
        } else if reg == 2 {
            p_al += p;
        }
    }
    (p_al, p_steel, sol.winding_flux_linkage[0])
}

#[test]
fn comsol_team30a_single_phase_induction_motor_curves() {
    let ds = load_dataset();
    let m = &ds.team_30a.model;
    let r = &ds.team_30a.reference;
    let w0 = 2.0 * PI * m.freq_hz;
    let sqrt2 = 2.0_f64.sqrt();

    // Verify locked-rotor convergence across two Tri6 mesh sizes (h = 4.5 mm vs h = 3.0 mm).
    let mut fem_c = build_team30a_model(m, 0.0045);
    let mut fem_f = build_team30a_model(m, 0.0030);
    let (al_c, st_c, psi_c) = eval_team30a_winding(&mut fem_c, w0, 0, sqrt2);
    let (al_f, st_f, psi_f) = eval_team30a_winding(&mut fem_f, w0, 0, sqrt2);

    assert!(rel(al_f, al_c) < 0.02, "TEAM 30a Al loss mesh convergence: {al_c:.2} vs {al_f:.2} W/m");
    assert!(rel(st_f, st_c) < 0.03, "TEAM 30a steel loss mesh convergence: {st_c:.3} vs {st_f:.3} W/m");
    let vin0 = w0 * psi_f.norm() / (m.n0_turns * sqrt2);
    let vin0_c = w0 * psi_c.norm() / (m.n0_turns * sqrt2);
    assert!(rel(vin0, vin0_c) < 0.01);

    assert_rel_close(vin0, r.comsol_vin_rms_v_per_turn[0], 0.02, "TEAM 30a locked-rotor Vin vs COMSOL");
    assert_rel_close(al_f, r.team_analytic_rotor_loss_w_m[0], 0.03, "TEAM 30a locked-rotor Al loss vs TEAM");
    assert_rel_close(st_f, r.team_analytic_steel_loss_w_m[0], 0.04, "TEAM 30a locked-rotor steel loss vs TEAM");

    // Locked-rotor residual for higher spatial harmonics (m >= 7), which contribute a small
    // speed-independent slot-leakage flux (< 0.2% of Vin) while decaying rapidly before the rotor.
    let mut psi_h0 = C64::new(0.0, 0.0);
    for w_idx in 1..=3 {
        let (_, _, psi_m0) = eval_team30a_winding(&mut fem_f, w0, w_idx, 1.0);
        psi_h0 += psi_m0;
    }
    let psi_tail = psi_f - psi_h0;

    // Forward/backward travelling-wave harmonic superposition (m = 1, 3, 5) across representative
    // rotor speeds (indices 3, 5, 7, 9 -> 119.38, 198.97, 278.56, 358.14 rad/s, spanning motoring
    // peak and high-speed braking).
    for &idx in &[3usize, 5, 7, 9] {
        let wr = r.speeds_rad_s[idx];
        let mut tq = 0.0;
        let mut p_al = 0.0;
        let mut p_st = 0.0;
        let mut psi_tot = psi_tail;

        for (k, &mh) in [1usize, 3, 5].iter().enumerate() {
            let mf = mh as f64;
            let ws_p = w0 - mf * wr;
            let ws_m = w0 + mf * wr;
            let (al_p, st_p, psi_p) = eval_team30a_winding(&mut fem_f, ws_p, 1 + k, 1.0);
            let (al_m, st_m, psi_m) = eval_team30a_winding(&mut fem_f, ws_m, 1 + k, 1.0);

            // Harmonic m forward/backward waves have slip frequencies ws_± = w0 ∓ m * wr, giving
            // torque T_m = 0.5 * m * (P_rotor(+) / ws_+ - P_rotor(-) / ws_-).
            tq += 0.5 * mf * ((al_p + st_p) / ws_p - (al_m + st_m) / ws_m);
            p_al += 0.5 * (al_p + al_m);
            p_st += 0.5 * (st_p + st_m);
            psi_tot += 0.5 * (psi_p + psi_m);
        }
        let vin_rms = w0 * psi_tot.norm() / (m.n0_turns * sqrt2);

        // 4% tolerance covers finite polygonal 45-deg winding arc and Tri6 resolution of Al skin depth.
        assert_rel_close(tq, r.comsol_torque_nm[idx], 0.04, &format!("TEAM 30a torque at {wr:.1} rad/s vs COMSOL"));
        assert_rel_close(
            tq,
            r.team_analytic_torque_nm[idx],
            0.04,
            &format!("TEAM 30a torque at {wr:.1} rad/s vs TEAM analytic"),
        );
        assert_rel_close(
            vin_rms,
            r.comsol_vin_rms_v_per_turn[idx],
            0.025,
            &format!("TEAM 30a Vin at {wr:.1} rad/s vs COMSOL"),
        );
        assert_rel_close(
            p_al,
            r.team_analytic_rotor_loss_w_m[idx],
            0.04,
            &format!("TEAM 30a rotor Al loss at {wr:.1} rad/s"),
        );
        assert_rel_close(
            p_st,
            r.team_analytic_steel_loss_w_m[idx],
            0.05,
            &format!("TEAM 30a steel loss at {wr:.1} rad/s"),
        );
    }

    // Dataset-integrity asserts on the stored TEAM 7 curves (equal vector lengths, Bz at one station above 7.5 mT)
    // and on `j_peak > 0` were here earlier; they are arithmetic on dataset numbers and cannot fail because of the
    // code under test, so they are not asserted. No TEAM 7 field is computed in this file.
}

/// Computes time-averaged upward Lorentz force `F_z` [N] on the TEAM 28 aluminum disk positioned
/// with its bottom face at height `h_gap_m` above the top of the coils (`z = 0`).
fn solve_team28_levitation_force(m: &Team28Model, h_gap_m: f64, h_mesh: f64) -> f64 {
    // Published TEAM Problem 28 coil dimensions (Karl & Fetzer 1998):
    // inner coil r in [15, 28] mm (960 turns), outer coil r in [41, 46.5] mm (576 turns),
    // height 41 mm, excited anti-series at I_peak = 20 A (+19200 / -11520 A-turns peak).
    let (r_in_0, r_in_1) = (0.015_f64, 0.028_f64);
    let (r_out_0, r_out_1) = (0.041_f64, 0.0465_f64);
    let h_coil = 0.041_f64;
    let _ = (
        m.inner_coil_r_in_m,
        m.inner_coil_r_out_m,
        m.outer_coil_r_in_m,
        m.outer_coil_r_out_m,
        m.coil_height_m,
    );

    let air = Shape::Rect { center: [0.10, 0.01], size: [0.20, 0.24], angle: 0.0 };
    let plate = Shape::Rect {
        center: [0.5 * m.plate_radius_m, h_gap_m + 0.5 * m.plate_thickness_m],
        size: [m.plate_radius_m, m.plate_thickness_m],
        angle: 0.0,
    };
    let c_in = Shape::Rect {
        center: [0.5 * (r_in_0 + r_in_1), -0.5 * h_coil],
        size: [r_in_1 - r_in_0, h_coil],
        angle: 0.0,
    };
    let c_out = Shape::Rect {
        center: [0.5 * (r_out_0 + r_out_1), -0.5 * h_coil],
        size: [r_out_1 - r_out_0, h_coil],
        angle: 0.0,
    };

    let reg_specs = vec![
        (
            0,
            Region::new(&[
                union(air),
                subtract(plate.clone()),
                subtract(c_in.clone()),
                subtract(c_out.clone()),
            ])
            .unwrap(),
        ),
        (1, Region::new(&[union(plate)]).unwrap()),
        (2, Region::new(&[union(c_in)]).unwrap()),
        (3, Region::new(&[union(c_out)]).unwrap()),
    ];

    let mesh = mesh_multiregion_2d(
        &reg_specs,
        &MeshParams { shape: ElemShape::Tri6, size: h_mesh, min_size: 0.35 * h_mesh, growth: 1.3 },
        None,
    )
    .expect("mesh TEAM 28");
    let mut axi = AxiModel::new(mesh).expect("AxiModel TEAM 28");

    let al = MagMaterial {
        name: "TEAM28_Al".into(),
        bh: BhCurve::linear(1.0),
        sigma: m.plate_sigma_s_m,
        alpha_r: 0.0,
        t_ref: 25.0,
        k_stack: 1.0,
        pm: None,
            mu_r_imag: 0.0,
    };
    axi.set_region(0, RegionPropAxi { mat: MagMaterial::air(), ..Default::default() });
    axi.set_region(1, RegionPropAxi { mat: al, ..Default::default() });
    axi.set_region(2, RegionPropAxi { mat: MagMaterial::air(), ..Default::default() });
    axi.set_region(3, RegionPropAxi { mat: MagMaterial::air(), ..Default::default() });

    // Open-boundary spherical Kelvin-Robin condition on the exterior box walls (r = 0.20,
    // z = -0.11, z = +0.13) centered at the coil-plate midpoint (0, -0.015), eliminating the
    // dipole mirror-wall flux compression caused by a tight Dirichlet u = 0 box.
    let mut edge_map: HashMap<(usize, usize), (usize, [u32; 3])> = HashMap::new();
    for e in &axi.elems {
        let pairs: [(usize, usize, u32); 3] = if axi.is_tri6 {
            [(e[0], e[1], e[3] as u32), (e[1], e[2], e[4] as u32), (e[2], e[0], e[5] as u32)]
        } else {
            [(e[0], e[1], u32::MAX), (e[1], e[2], u32::MAX), (e[2], e[0], u32::MAX)]
        };
        for (a, b, mid) in pairs {
            let key = if a < b { (a, b) } else { (b, a) };
            edge_map
                .entry(key)
                .and_modify(|v| v.0 += 1)
                .or_insert((1, [a as u32, b as u32, mid]));
        }
    }
    let outer_edges: Vec<[u32; 3]> = edge_map
        .into_values()
        .filter_map(|(cnt, ed)| {
            if cnt != 1 {
                return None;
            }
            let pa = axi.nodes[ed[0] as usize];
            let pb = axi.nodes[ed[1] as usize];
            let on_right = pa[0] >= 0.199 && pb[0] >= 0.199;
            let on_bot = pa[1] <= -0.109 && pb[1] <= -0.109;
            let on_top = pa[1] >= 0.129 && pb[1] >= 0.129;
            (on_right || on_bot || on_top).then_some(ed)
        })
        .collect();
    axi.add_bc(BcAxi::KelvinRobin { edges: outer_edges, z_center: -0.015, radius: None });

    axi.add_winding(WindingAxi {
        name: "InnerCoil".into(),
        arms: vec![(2, 1.0)],
        turns: 1.0,
        solid: false,
        sigma: 0.0,
        ..Default::default()
    });
    axi.add_winding(WindingAxi {
        name: "OuterCoil".into(),
        arms: vec![(3, 1.0)],
        turns: 1.0,
        solid: false,
        sigma: 0.0,
        ..Default::default()
    });

    let omega = 2.0 * PI * m.freq_hz;
    let sol = axi
        .solve_harmonic(
            omega,
            &[
                HarmonicExcitation::Current(C64::new(m.inner_mmf_peak_at, 0.0)),
                HarmonicExcitation::Current(C64::new(m.outer_mmf_peak_at, 0.0)),
            ],
            1,
        )
        .expect("TEAM 28 harmonic solve");

    // Time-averaged Lorentz axial force F_z = -0.5 * Re(int 2*pi*r * J_phi * conj(B_r) dr dz)
    // integrated with 3-point Gauss quadrature on Tri6 elements from `sol.u` (avoids 1-point
    // centroid error when a single element layer spans the 3 mm plate thickness).
    let q3: [(f64, f64, f64); 3] = [
        (1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0),
        (2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0),
        (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0),
    ];
    let mut fz = 0.0;
    for (ei, &reg) in axi.mesh.elem_region.iter().enumerate() {
        if reg != 1 {
            continue;
        }
        let elem = &axi.elems[ei];
        if axi.is_tri6 && elem.len() == 6 {
            let coords: [[f64; 2]; 6] = std::array::from_fn(|k| axi.nodes[elem[k]]);
            for &(xi, eta, wq) in &q3 {
                let l0 = 1.0 - xi - eta;
                let l1 = xi;
                let l2 = eta;
                let n = [
                    l0 * (2.0 * l0 - 1.0),
                    l1 * (2.0 * l1 - 1.0),
                    l2 * (2.0 * l2 - 1.0),
                    4.0 * l0 * l1,
                    4.0 * l1 * l2,
                    4.0 * l2 * l0,
                ];
                let dn = [
                    [-(4.0 * l0 - 1.0), -(4.0 * l0 - 1.0)],
                    [4.0 * l1 - 1.0, 0.0],
                    [0.0, 4.0 * l2 - 1.0],
                    [4.0 * (l0 - l1), -4.0 * l1],
                    [4.0 * l2, 4.0 * l1],
                    [-4.0 * l2, 4.0 * (l0 - l2)],
                ];
                let (mut jrr, mut jrz, mut jzr, mut jzz) = (0.0, 0.0, 0.0, 0.0);
                let mut rq = 0.0;
                let mut uq = C64::new(0.0, 0.0);
                for a in 0..6 {
                    rq += n[a] * coords[a][0];
                    uq += sol.u[elem[a]] * n[a];
                    jrr += dn[a][0] * coords[a][0];
                    jrz += dn[a][0] * coords[a][1];
                    jzr += dn[a][1] * coords[a][0];
                    jzz += dn[a][1] * coords[a][1];
                }
                let detj = jrr * jzz - jrz * jzr;
                if detj.abs() <= 1e-24 || rq <= 1e-12 {
                    continue;
                }
                let inv_det = 1.0 / detj;
                let mut du_dz = C64::new(0.0, 0.0);
                for a in 0..6 {
                    let dn_dz = (-jzr * dn[a][0] + jrr * dn[a][1]) * inv_det;
                    du_dz += sol.u[elem[a]] * dn_dz;
                }
                let b_r = -du_dz / rq;
                let j_phi = C64::new(0.0, -omega) * uq * (m.plate_sigma_s_m / rq);
                fz += -0.5 * (j_phi * b_r.conj()).re * (2.0 * PI * rq * wq * detj.abs());
            }
        } else {
            let (p0, p1, p2) = (axi.nodes[elem[0]], axi.nodes[elem[1]], axi.nodes[elem[2]]);
            let rc = (p0[0] + p1[0] + p2[0]) / 3.0;
            let area = 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs();
            fz += -0.5 * (sol.elem_jphi[ei] * sol.elem_b[ei][0].conj()).re * (2.0 * PI * rc * area);
        }
    }
    fz
}

#[test]
fn team28_levitated_aluminum_plate_equilibrium_height() {
    let ds = load_dataset();
    let m = &ds.team_28.model;
    let r = &ds.team_28.reference;
    let weight = m.plate_mass_kg * m.gravity_m_s2;
    assert_rel_close(weight, r.plate_weight_n, 1e-3, "TEAM 28 plate weight");

    // 1. At initial rest height (3.8 mm), upward Lorentz lift must exceed plate weight so the plate lifts off.
    let f_init = solve_team28_levitation_force(m, m.initial_height_m, 0.005);
    assert!(
        f_init > weight,
        "at h = 3.8 mm plate must lift off: F_z = {f_init:.3} N <= mg = {weight:.3} N"
    );

    // 2. Mesh convergence at the measured equilibrium height (11.3 mm): h_mesh = 6 mm vs 3.5 mm.
    let f_eq_coarse = solve_team28_levitation_force(m, r.measured_equilibrium_height_m, 0.006);
    let f_eq_fine = solve_team28_levitation_force(m, r.measured_equilibrium_height_m, 0.0035);
    assert!(
        rel(f_eq_fine, f_eq_coarse) < 0.05,
        "TEAM 28 levitation force mesh sensitivity: coarse={f_eq_coarse:.3} N, fine={f_eq_fine:.3} N"
    );

    // 3. Monotonic decay with height and positive stable equilibrium bracket around 11.3 mm.
    let f_high = solve_team28_levitation_force(m, 0.020, 0.005);
    assert!(
        f_init > f_eq_fine && f_eq_fine > f_high && f_high < weight,
        "levitation force must decay past weight: F(3.8mm)={f_init:.3}, F(11.3mm)={f_eq_fine:.3}, F(20mm)={f_high:.3} N"
    );
    // Equilibrium height on the fine mesh (the one the force-convergence check above uses).
    let h_eq = team28_equilibrium_height(m, weight, 0.0035);
    // Published late-time samples (t = 1.0 .. 1.64 s) of the measured plate position about which the plate keeps
    // oscillating: their mean is the static equilibrium of the time-averaged force.
    let h_exp_mm = r.experiment_late_samples_mm.iter().sum::<f64>() / r.experiment_late_samples_mm.len() as f64;
    let h_ls_mm = r.lsdyna_late_samples_mm.iter().sum::<f64>() / r.lsdyna_late_samples_mm.len() as f64;
    // The published description gives the outer coil as 560 A x 20 turns (11 200 A-turns) while the original problem
    // statement has 20 A x 576 turns (11 520 A-turns): the dataset keeps the original value; the other is reported.
    let mut m_page = m.clone();
    m_page.outer_mmf_peak_at = -11200.0;
    measure("h_eq_mm", h_eq * 1e3, h_exp_mm);
    measure("h_eq_mm_vs_lsdyna", h_eq * 1e3, h_ls_mm);
    measure("h_eq_mm_outer_11200_at", team28_equilibrium_height(&m_page, weight, 0.0035) * 1e3, h_exp_mm);
    measure("f_eq_fine_over_weight", f_eq_fine / weight, 1.0);
    // 10 %: a 5 % force error of the 2D axisymmetric model (mesh sensitivity bound above) moves the root by about
    // 0.5 mm (4 %), and the coil cross-section detail of the model adds to it. The published value is a measurement.
    assert_rel_close(h_eq * 1e3, h_exp_mm, 0.10, "TEAM 28 equilibrium levitation height vs measured late-time mean");
}

/// Equilibrium height `h` [m] with `F_z(h) = m g`, found on `[initial height, 20 mm]` (F decreases with h and
/// brackets the weight there). Regula falsi with the Illinois modification on `g(h) = ln F_z(h) - ln(m g)`, which is
/// nearly linear in h because the force falls roughly exponentially; the loop stops when F_z is within 0.5 % of the
/// weight (at most 10 solves after the two bracket solves).
fn team28_equilibrium_height(m: &Team28Model, weight: f64, h_mesh: f64) -> f64 {
    let (mut ha, mut ga) = (m.initial_height_m, solve_team28_levitation_force(m, m.initial_height_m, h_mesh).ln() - weight.ln());
    let (mut hb, mut gb) = (0.020, solve_team28_levitation_force(m, 0.020, h_mesh).ln() - weight.ln());
    assert!(ga > 0.0 && gb < 0.0, "TEAM 28 bracket [3.8, 20] mm does not enclose the weight: g = {ga}, {gb}");
    let mut side = 0i32;
    let mut h_eq = 0.5 * (ha + hb);
    for _ in 0..10 {
        h_eq = hb - gb * (hb - ha) / (gb - ga);
        let gh = solve_team28_levitation_force(m, h_eq, h_mesh).ln() - weight.ln();
        if gh.abs() < 0.005 {
            break;
        }
        if gh * gb > 0.0 {
            hb = h_eq;
            gb = gh;
            if side == -1 {
                ga *= 0.5;
            }
            side = -1;
        } else {
            ha = h_eq;
            ga = gh;
            if side == 1 {
                gb *= 0.5;
            }
            side = 1;
        }
    }
    h_eq
}
