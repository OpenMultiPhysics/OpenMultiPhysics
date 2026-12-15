//! 3D tetrahedral mass-spring crawler with CMA-ES gait frequency and phase optimization.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ContactMethod, ContactModel, FnSpec, Project, StudyKind, Value};
use omp_core::opt::schema::{
    CmpOp, Constraint, DesignVar, DoeSampler, Objective, OptGoal, OptMethod, OptSettings, OptSetup, VarKind,
};
use std::f64::consts::PI;

// Physical parameters (SI):
// 3 flat-bottomed sliding foot pads (0.07 x 0.07 x 0.06 m, mass m = 0.25 kg each, flat bottom at
// z = 0 so they stick-slip cleanly instead of free-rolling) + 1 spherical apex node (r = 0.04 m,
// m = 0.25 kg; total mass M = 1.00 kg) resting on a flat frictional floor (mu = 0.65, PlainCoulomb
// SMC contact, E = 2 MPa, e = 0.05) in a 3D tetrahedral cage connected by 6 pairwise TSDAs:
//   RearNode   (N0) = (0.00,  0.00, 0.03) m
//   FrontLeft  (N1) = (0.30, +0.16, 0.03) m
//   FrontRight (N2) = (0.30, -0.16, 0.03) m
//   ApexNode   (N3) = (0.18,  0.00, 0.28) m
// Initial centroid x_c0 = (0.00 + 0.30 + 0.30 + 0.18) / 4 = 0.195 m.
// Periodic axial actuation on the 2 base longitudinal struts (sin(2*pi*freq*t)) synchronized with
// normal-force-modulating diagonal struts (RearApex at phase [phase], FrontApexL/R at [phase + pi])
// produces strong stick-slip friction ratcheting and net forward locomotion along +X (>= 0.4 m in 2.5 s).
const H_FOOT: f64 = 0.06;
const R_APEX: f64 = 0.04;
const M_NODE: f64 = 0.25;
const MU_FLOOR: f64 = 0.65;
const K_STRUT: f64 = 180.0;
const C_STRUT: f64 = 3.5;
const K_BRACE: f64 = 400.0;
const C_BRACE: f64 = 6.0;
const AMP_BASE: f64 = 11.0;
const AMP_REAR: f64 = 8.5;
const AMP_FRONT: f64 = 6.0;
const G: f64 = 9.81;

const P_REAR: [f64; 3] = [0.00, 0.00, 0.5 * H_FOOT];
const P_FL: [f64; 3] = [0.30, 0.16, 0.5 * H_FOOT];
const P_FR: [f64; 3] = [0.30, -0.16, 0.5 * H_FOOT];
const P_APEX: [f64; 3] = [0.18, 0.00, 0.28];
const X_C0: f64 = (P_REAR[0] + P_FL[0] + P_FR[0] + P_APEX[0]) / 4.0; // 0.195 m

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// 3D tetrahedral mass-spring crawler optimizing gait frequency and phase via CMA-ES (`OptSetup`).
///
/// Physics & analytic scaling check (4 x 0.25 kg nodes, k = 180 N/m, mu = 0.65, g = 9.81 m/s^2):
/// - Total weight W = 9.81 N (~3.43 N on RearNode, ~3.19 N per front foot). Flat-bottomed sliding
///   foot pads (aspect ratio 0.07/0.06 > mu) prevent rolling so Coulomb friction locks loaded feet
///   and lets unloaded feet slip.
/// - Quasi-static axial stroke per base strut is Delta_L ~ F_base / k = 11.0 / 180 = 61 mm, while
///   rear/front diagonal thrusts (8.5 N * 0.81 = 6.9 N and 2 * 6.0 N * 0.78 = 9.4 N) strongly
///   modulate normal load across the cycle.
/// - At nominal (freq = 3.5 Hz, phase = 0.85 rad), normal-force modulation aligns with base
///   extension velocity, yielding ~0.5–0.9 m net +X crawl over t_end = 2.5 s while keeping
///   min(ApexNode.position z) >= 0.18 m; reversing phase by pi reverses crawl toward -X.
/// - CMA-ES maximizes centroid travel `Delta_x_c = x_c(2.5 s) - 0.195 m` over `freq in [1.0, 6.0] Hz`
///   and `phase in [-pi, pi] rad` while constraining `min(ApexNode.position z) >= 0.12 m`.
pub fn build() -> Project {
    let l_base = dist3(P_REAR, P_FL); // 0.3400 m
    let l_width = dist3(P_FL, P_FR); // 0.3200 m
    let l_rear = dist3(P_REAR, P_APEX); // 0.3081 m
    let l_front = dist3(P_FL, P_APEX); // 0.3202 m
    let freq_nom = 3.5;
    let phase_nom = 0.85;

    let mut b = B::new(
        "Tetrahedral spring-cage crawler - gait frequency and phase optimization",
        &format!(
            "A 3D tetrahedral mass-spring locomotion robot composed of three flat-bottomed sliding \
             foot pads (RearNode, FrontLeft, FrontRight: 0.07 x 0.07 x 0.06 m, m = {M_NODE:.2} kg each) \
             and one spherical apex mass (ApexNode: r = {R_APEX:.2} m, m = {M_NODE:.2} kg; total mass \
             1.00 kg) resting on a frictional horizontal floor (mu = {MU_FLOOR:.2}, PlainCoulomb SMC \
             contact, E = 2 MPa) and interconnected by six TSDA spring-dampers (k = {K_STRUT:.0} N/m, \
             c = {C_STRUT:.1} N·s/m; lateral front brace k = {K_BRACE:.0} N/m). The two longitudinal \
             base struts apply harmonic axial forcing {AMP_BASE:.1}·sin(2π·[freq]·t) N while the rear \
             and front diagonal apex struts oscillate out of phase ({AMP_REAR:.1}·sin(2π·[freq]·t + [phase]) N \
             and {AMP_FRONT:.1}·sin(2π·[freq]·t + [phase] + π) N), modulating rear vs. front ground \
             normal forces to create stick-slip friction-rectified forward crawling along +X. CMA-ES \
             optimization (OptSetup) tunes actuation frequency [freq] ∈ [1.0, 6.0] Hz and diagonal phase \
             lag [phase] ∈ [−π, π] rad to maximize net centroid forward displacement \
             Δx_c = x_c(2.5 s) − {X_C0:.3} m subject to min(ApexNode.position z) ≥ 0.12 m. Physics \
             check: flat foot pads prevent rolling slip, quasi-static strut stroke is F/k = 61 mm, and \
             at nominal (freq = {freq_nom:.1} Hz, phase = {phase_nom:.2} rad) the crawler translates \
             ~0.5–0.9 m forward in +X over 2.5 s while remaining upright (min Apex z > 0.18 m). Plot \
             RearNode / FrontLeft / ApexNode | position x and ApexNode | position z."
        ),
    );

    b.note(
        60.0,
        20.0,
        "3D tetrahedral spring-cage crawler (3 sliding foot pads + apex mass, 6 TSDA struts): CMA-ES tunes actuation frequency [freq] and normal-load phase [phase] to maximize +X travel.",
    );

    // Frictional contact floor sized cleanly for the crawl track (2.5 m x 1.5 m)
    let floor = b.add(
        "floor",
        "Floor",
        460.0,
        430.0,
        &[("friction", n(MU_FLOOR)), ("restitution", n(0.05)), ("young", n(2.0e6))],
    );
    b.set_geom(floor, box_asset("Floor", [0.90, 0.0, -0.05], [2.5, 1.5, 0.10], [0.0; 3]));

    // Three flat-bottomed sliding foot pads + one spherical apex node
    let foot_geom = b.add_geom(box_asset("FootPad", [0.0; 3], [0.07, 0.07, H_FOOT], [0.0; 3]));
    let apex_geom = b.add_geom(sphere_asset("ApexSphere", [0.0; 3], R_APEX));
    let mut add_node = |name: &str, pos: [f64; 3], geom_id: u32, mat: &str, x_ui: f32, y_ui: f32| -> u32 {
        let id = b.add(
            "body",
            name,
            x_ui,
            y_ui,
            &[
                ("mass", n(M_NODE)),
                ("pos", v3(pos[0], pos[1], pos[2])),
                ("collide", yes()),
                ("friction", n(MU_FLOOR)),
                ("restitution", n(0.05)),
                ("young", n(2.0e6)),
            ],
        );
        b.bind_geom(id, geom_id);
        b.p.comp_mut(id).unwrap().material = Some(mat.into());
        id
    };
    let n_rear = add_node("RearNode", P_REAR, foot_geom, "natural_rubber_mr", 100.0, 260.0);
    let n_fl = add_node("FrontLeft", P_FL, foot_geom, "natural_rubber_mr", 820.0, 160.0);
    let n_fr = add_node("FrontRight", P_FR, foot_geom, "natural_rubber_mr", 820.0, 360.0);
    let n_apex = add_node("ApexNode", P_APEX, apex_geom, "al_6061_t6", 460.0, 90.0);

    // Helper to add one TSDA strut with optional parameterized sinusoidal axial actuation
    let mut add_strut = |name: &str,
                         a_id: u32,
                         pa: [f64; 3],
                         b_id: u32,
                         pb: [f64; 3],
                         l0: f64,
                         k: f64,
                         c: f64,
                         amp: f64,
                         phase_nom_val: f64,
                         phase_expr: Option<&str>,
                         x_ui: f32,
                         y_ui: f32| {
        let force_spec = if amp > 0.0 {
            FnSpec::Sine { amp, freq: freq_nom, phase: phase_nom_val, offset: 0.0 }
        } else {
            FnSpec::Const { v: 0.0 }
        };
        let sid = b.add(
            "tsda",
            name,
            x_ui,
            y_ui,
            &[
                ("pt_mode", ch("Absolute")),
                ("pa", v3(pa[0], pa[1], pa[2])),
                ("pb", v3(pb[0], pb[1], pb[2])),
                ("k", n(k)),
                ("c", n(c)),
                ("l0", n(l0)),
                ("force", f(force_spec)),
            ],
        );
        if amp > 0.0
            && let Some(comp) = b.p.components.iter_mut().find(|comp| comp.id == sid)
        {
            comp.fn_exprs.insert("force.sine.freq".into(), "freq".into());
            if let Some(pe) = phase_expr {
                comp.fn_exprs.insert("force.sine.phase".into(), pe.into());
            }
        }
        b.con(sid, "A", a_id, "frame");
        b.con(sid, "B", b_id, "frame");
    };

    // 6 tetrahedral TSDA edges
    add_strut("StrutBaseL", n_rear, P_REAR, n_fl, P_FL, l_base, K_STRUT, C_STRUT, AMP_BASE, 0.0, None, 420.0, 220.0);
    add_strut("StrutBaseR", n_rear, P_REAR, n_fr, P_FR, l_base, K_STRUT, C_STRUT, AMP_BASE, 0.0, None, 420.0, 320.0);
    add_strut("StrutFrontWidth", n_fl, P_FL, n_fr, P_FR, l_width, K_BRACE, C_BRACE, 0.0, 0.0, None, 960.0, 260.0);
    add_strut("StrutRearApex", n_rear, P_REAR, n_apex, P_APEX, l_rear, K_STRUT, C_STRUT, AMP_REAR, phase_nom, Some("phase"), 260.0, 150.0);
    add_strut("StrutFrontApexL", n_fl, P_FL, n_apex, P_APEX, l_front, K_STRUT, C_STRUT, AMP_FRONT, phase_nom + PI, Some("phase + pi"), 640.0, 110.0);
    add_strut("StrutFrontApexR", n_fr, P_FR, n_apex, P_APEX, l_front, K_STRUT, C_STRUT, AMP_FRONT, phase_nom + PI, Some("phase + pi"), 640.0, 210.0);

    // ------------------------------------------------------------------ Case & CMA-ES optimization setup
    b.p.cases.cases = vec![Case { name: "Nominal".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "freq".into(), unit: "Hz".into(), description: "periodic strut actuation frequency".into(), values: vec![freq_nom] },
        CaseParam { name: "phase".into(), unit: "rad".into(), description: "diagonal normal-force modulation phase lag".into(), values: vec![phase_nom] },
    ];

    b.p.opt = Some(OptSetup {
        vars: vec![
            DesignVar { param: "freq".into(), kind: VarKind::Continuous { lo: 1.0, hi: 6.0, log_scale: false }, unit: "Hz".into(), initial: Some(1.8) },
            DesignVar { param: "phase".into(), kind: VarKind::Continuous { lo: -PI, hi: PI, log_scale: false }, unit: "rad".into(), initial: Some(-1.0) },
        ],
        objectives: vec![Objective {
            name: "Forward travel distance".into(),
            expr: format!(
                "(final(\"RearNode.position x\") + final(\"FrontLeft.position x\") + final(\"FrontRight.position x\") + final(\"ApexNode.position x\")) / 4.0 - {X_C0:.3}"
            ),
            goal: OptGoal::Maximize,
            weight: 1.0,
            unit: "m".into(),
        }],
        constraints: vec![Constraint {
            name: "Stay upright (Apex z >= 0.12 m)".into(),
            expr: "min(\"ApexNode.position z\")".into(),
            op: CmpOp::Ge,
            limit: 0.12,
            tol: 0.0,
        }],
        settings: OptSettings {
            method: OptMethod::CmaEs,
            doe_sampler: DoeSampler::MaximinLhs,
            doe_samples: 8,
            max_evals: 32,
            seed: 42,
            ..Default::default()
        },
    });

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -G];
    s.t_end = 2.50;
    s.dt = 5e-4;
    s.out_dt = 0.01;
    s.contact_method = ContactMethod::Smc;
    s.contact_model = ContactModel::PlainCoulomb;
    s.solver_qr = false;
    b.p
}
