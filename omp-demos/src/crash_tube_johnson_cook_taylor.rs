//! 3D dynamic axial impact crush of an Al 6061-T6 elastoplastic crash rail by a guided rigid impactor.
#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{Case, CaseParam, Integrator, Project, StudyKind, Value};

/// 3D dynamic axial impact of a guided rigid barrier sled (`v_0 = 10 m/s` along `-x`) striking a
/// clamped Al 6061-T6 elastoplastic crash rail (`120 x 50 x 50 mm`, `Hexa 8` J2 elastoplastic
/// multiphysics elements, 4 elements across thickness) with smooth-penalty surface-mesh SMC contact.
///
/// Analytic checks:
/// - Rail cross-section `A = 50 x 50 mm = 2.5e-3 m^2`, length `L = 0.12 m`, Al 6061-T6 yield
///   `sigma_y = 324 MPa`, `E = 68.9 GPa`, longitudinal bar wave speed `c_0 = sqrt(E/rho) = 5052 m/s`.
/// - Axial yield load `F_y = sigma_y * A = 810 kN`, elastic yield shortening
///   `delta_y = sigma_y * L / E = 0.564 mm`, and maximum elastic strain energy capacity
///   `U_y = (sigma_y^2 / (2 E)) * A * L = 228.5 J`.
/// - **Case 0 (`50 kg` impactor at `10 m/s`)**: initial kinetic energy `KE_0 = 0.5 * 50 * 10^2 = 2500 J`
///   (`10.9 x U_y`) drives deep J2 elastoplastic axial crush (permanent stroke `~2–3 mm`, plastic
///   strain `> 1.5%`, absorbing `> 80%` of the impact kinetic energy).
/// - **Case 1 (`4 kg` impactor at `10 m/s`)**: `KE_0 = 200 J < U_y = 228.5 J`, demonstrating a
///   predominantly elastic rebound with minimal permanent crush stroke.
pub fn build() -> Project {
    let mut b = B::new(
        "EV crash rail dynamic axial impact - guided rigid impactor on Al 6061-T6 J2 solid",
        "3D transient dynamic impact crush of a clamped Al 6061-T6 automotive front crash rail \
(120 x 50 x 50 mm, Hexa 8 Elastoplastic J2 multiphysics, E = 68.9 GPa, nu = 0.33, rho = 2700 kg/m^3, \
sigma_y = 324 MPa, h_iso = 450 MPa, sigma_inf = 420 MPa, voce_delta = 10, 12.5 mm mesh giving 4 layers \
across thickness, node-cloud SMC contact with E_c = 100 MPa and 5 mm contact spheres) struck \
axially at 10 m/s by a guided rigid steel impactor sled on a prismatic track (Euler implicit dynamic integration \
with stiff contact Jacobians, t_end = 4 ms, dt = 20 us, no gravity). Probes track rail bumper-face crush stroke, impactor deceleration \
and rebound velocity, and system kinetic/strain energy balance. Cases compare a 50 kg heavy barrier \
(KE_0 = 2500 J, deep plastic crush) against a 4 kg light striker (KE_0 = 200 J, near-elastic rebound). \
Analytic check: axial yield force F_y = sigma_y * A = 810 kN, elastic yield stroke delta_y = 0.564 mm, \
and elastic energy limit U_y = sigma_y^2 A L / (2 E) = 228.5 J; the 50 kg impactor carries 10.9 x U_y \
and develops ~2–3 mm permanent plastic shortening (mean crush energy absorbed ~2 kJ), whereas the 4 kg \
impactor stays below U_y and rebounds elastically.",
    );

    let rail = b.add(
        "fe_solid",
        "CrashRail",
        320.0,
        200.0,
        &[
            ("physics", ch("Elastoplastic J2 (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(68.9e9)),
            ("nu", n(0.33)),
            ("rho", n(2700.0)),
            ("sy", n(324.0e6)),
            ("h_iso", n(450.0e6)),
            ("sigma_inf", n(420.0e6)),
            ("voce_delta", n(10.0)),
            ("h_kin", n(0.0)),
            ("beta", n(2.0e-4)),
            ("gravity", Value::Bool(false)),
            ("contact", ch("Node cloud (spheres)")),
            ("contact_radius", n(0.005)),
            ("contact_young", n(1.0e8)),
            ("contact_friction", n(0.2)),
            ("contact_restitution", n(0.1)),
        ],
    );
    b.set_geom_mesh(
        rail,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [0.12, 0.05, 0.05],
            vec![
                plane_iface("firewall", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                near_iface("crush_probe", [0.12, 0.025, 0.025]),
            ],
            0.0125,
        ),
        ElemShape::Hex8,
        0.0125,
        0.0125,
        1.3,
    );

    b.fix(rail, "firewall", 100.0, 200.0);

    // Rigid barrier impactor starting 1 mm clear of the rail's 0.125 m contact surface, moving at -10 m/s
    let impactor = b.add(
        "body",
        "Impactor",
        560.0,
        200.0,
        &[
            ("mass_mode", ch("Given mass (scaled inertia)")),
            ("mass", Value::Param("m_impactor".into())),
            ("pos", v3(0.156, 0.025, 0.025)),
            ("vel", v3(-10.0, 0.0, 0.0)),
            ("collide", Value::Bool(true)),
            ("young", n(1.0e8)),
            ("friction", n(0.2)),
            ("restitution", n(0.1)),
        ],
    );
    b.set_geom(
        impactor,
        box_asset("Impactor", [0.0; 3], [0.06, 0.08, 0.08], [0.0; 3]),
    );

    let gnd = b.add("ground", "TestBed", 760.0, 320.0, &[]);
    let guide = b.add(
        "prismatic",
        "ImpactSledGuide",
        660.0,
        320.0,
        &[("pos", v3(0.156, 0.025, 0.025)), ("axis", v3(1.0, 0.0, 0.0))],
    );
    b.con(guide, "A", impactor, "frame");
    b.con(guide, "B", gnd, "frame");

    let stroke_probe = b.add("point_probe", "CrushStrokeProbe", 320.0, 60.0, &[]);
    b.con(stroke_probe, "at", rail, "crush_probe");

    let imp_probe = b.add("point_probe", "ImpactorMotion", 560.0, 60.0, &[]);
    b.con(imp_probe, "at", impactor, "frame");

    b.add("energy_probe", "ImpactEnergy", 760.0, 120.0, &[]);

    b.note(
        380.0,
        360.0,
        "10 m/s guided impactor -> Al 6061-T6 rail (F_y = 810 kN, U_y = 229 J): 50 kg plastic crush vs 4 kg rebound.",
    );

    b.p.cases.cases = vec![
        Case {
            name: "50 kg impactor (2.5 kJ plastic crush)".into(),
            active: true,
        },
        Case {
            name: "4 kg impactor (0.20 kJ elastic rebound)".into(),
            active: true,
        },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "m_impactor".into(),
        unit: "kg".into(),
        description: "guided rigid impactor sled mass".into(),
        values: vec![50.0, 4.0],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.004;
    s.dt = 2.0e-5;
    s.out_dt = 1.0e-4;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 30;
    s.stiff_contact = true;
    s.gravity = [0.0; 3];
    s.solver_qr = true;
    b.p
}
