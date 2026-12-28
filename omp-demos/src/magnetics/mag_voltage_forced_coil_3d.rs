use crate::prelude::*;
use omp_core::fe::{BoolOp, Feature, Shape};

/// 3D voltage-forced stranded electromagnet coil (`mag_domain_3d` with `Edge elements (H(curl) A-V)`
/// in `Transient (MQS)` coupled to an `el_vsource` step supply via `mag_winding` electrical pins).
///
/// Geometry & circuit:
/// - Toroidal stranded copper ring coil: major radius R = 60 mm, minor circular cross-section radius
///   a = 20 mm, N = 100 turns, DC winding resistance R_dc = 0.50 Ohm, inside a 0.24 m air box
///   (Tet4 edge-element mesh, h = 48 mm graded to 12 mm, Tree-cotree gauge, tangential A x n = 0).
/// - Driven by a 10 V step source (`el_vsource` wired to `RingCoil:p` and `GND`).
///
/// Analytic RL check (Leonard & Rodger, IEEE Trans. Magn. 24, 1988; Maxwell-Rosa circular ring
/// inductance):
/// - Free-space ring self-inductance: L_free ~ mu_0 N^2 R (ln(8 R / a) - 7/4) = 1.077 mH
///   (the 0.24 m grounded Dirichlet air box reduces the finite-domain inductance to L ~ 0.96 mH).
/// - Circuit ODE: L dI/dt + R I = V => I(t) = (V / R) (1 - exp(-R t / L)), with steady-state
///   current I_inf = V / R = 20.0 A and inductive time constant tau = L / R ~ 1.92 ms
///   (free-space tau_free = 2.15 ms; by t = 10 ms ~ 5 tau, current reaches > 99 % of 20.0 A).
/// - Steady-state axial center flux density: B_z(0) ~ mu_0 N I_inf / (2 R) = 20.94 mT
///   (finite cross-section integral gives 20.65 mT in free space, ~19.6 mT inside the 0.24 m box).
pub fn build() -> Project {
    let mut b = B::new(
        "Voltage-forced 3D stranded coil - step RL transient (0D circuit + 3D edge elements)",
        "A 100-turn toroidal stranded copper coil (major radius R = 60 mm, minor cross-section radius \
         a = 20 mm, DC resistance R_dc = 0.50 Ohm) inside a 0.24 m air box is solved with the 3D \
         H(curl) A-V edge-element solver (`mag_domain_3d`, Tet4, Tree-cotree gauge, Transient MQS) \
         driven directly by a 10 V step source (`el_vsource`) wired to the winding's electrical pins \
         'p' and 'n'. At each Backward Euler step the 3D Schur-complement voltage-coil coupling \
         (Leonard & Rodger, IEEE Trans. Magn. 24, 1988) solves the 3D vector potential A and winding \
         current I(t) simultaneously from V = R I + dPsi/dt. Analytic check: the Maxwell-Rosa \
         free-space ring inductance is L_free ~ mu_0 N^2 R (ln(8 R / a) - 7/4) = 1.077 mH (trimmed \
         by the 0.24 m A x n = 0 outer box to L ~ 0.96 mH), giving the classic RL current rise \
         I(t) = (V / R) (1 - exp(-R t / L)) toward steady-state I_inf = 20.0 A with time constant \
         tau = L / R ~ 1.92 ms (reaching > 99 % of 20 A by t = 10 ms), steady-state flux linkage \
         Psi_inf = L I_inf ~ 19.2 mWb, stored magnetic energy (1/2) L I_inf^2 ~ 0.192 J, and axial \
         center flux density B_z(0) ~ 19.6 mT (free-space analytic ring integral 20.65 mT).",
    );

    let regions = vec![
        mag_region_sigma(
            "air",
            "Air",
            0.0,
            vec![
                Feature { op: BoolOp::Union, shape: Shape::Box { center: [0.0; 3], size: [0.24; 3], rot: [0.0; 3] } },
                fe_torus_z(0.06, 0.02, BoolOp::Subtract),
            ],
        ),
        mag_region_sigma("coil", "Copper", 0.0, vec![fe_torus_z(0.06, 0.02, BoolOp::Union)]),
    ];

    let supply = b.add(
        "el_vsource",
        "StepSupply",
        100.0,
        140.0,
        &[("wave", ch("Function")), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 1e-6, y1: 10.0 }))],
    );
    let gnd = b.add("el_ground", "GND", 100.0, 300.0, &[]);

    let coil = b.add(
        "mag_winding",
        "RingCoil",
        320.0,
        140.0,
        &[
            ("region", txt("coil")),
            ("type", ch("Stranded")),
            ("turns", i(100)),
            ("polarity", i(1)),
            ("r_dc", n(0.50)),
            ("i_src", fc(0.0)),
            ("coil_shape", ch("Region / Mesh")),
            ("center", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
        ],
    );

    let dom = b.add(
        "mag_domain_3d",
        "CoilDomain",
        540.0,
        140.0,
        &[
            ("formulation", ch("Transient (MQS)")),
            ("solver", ch("Edge elements (H(curl) A-V)")),
            ("elem", ch("Tet4")),
            ("size", n(0.048)),
            ("gauge", ch("Tree-cotree")),
            ("air_bc", ch("Dirichlet (grounded)")),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());

    let probe = b.add(
        "mag_field_probe",
        "CentreBz",
        540.0,
        300.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("Bz"))],
    );

    b.con(supply, "p", coil, "p");
    b.con(coil, "n", gnd, "p");
    b.con(supply, "n", gnd, "p");
    b.con(coil, "domain", dom, "domain");
    b.con(probe, "domain", dom, "domain");

    b.note(
        60.0,
        20.0,
        "RL step (V=10 V, R=0.50 Ohm, L~0.96 mH): I(t) = 20 (1 - exp(-t/1.92 ms)) A, B_z(0) -> ~19.6 mT.",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.010;
    s.dt = 2.5e-4;
    s.out_dt = 2.5e-4;
    s.gravity = [0.0; 3];
    b.p
}
