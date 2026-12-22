use crate::prelude::*;

/// Adiabatic cure of a thick epoxy section (`solid_cure`, mode 'Adiabatic') for four starting temperatures: the reaction heat raises the temperature, which
/// accelerates the reaction (thermal runaway), and the gel time drops from 1.7 h to 18 min.
///
/// Analytic reference: the energy balance c_p dT/dt = H_r d(alpha)/dt integrates to T - T0 = (H_r / c_p)(alpha - alpha0), so that the adiabatic rise of a fully
/// cured resin is H_r / c_p = 4e5 J/kg / 1500 J/(kg K) = 266.67 K (Kamal and Sourour 1973 kinetics with the diffusion factor of Fournier et al. 1996).
pub fn build() -> Project {
    let mut b = B::new(
        "Adiabatic epoxy cure - thermal runaway and gel time against the starting temperature (cases)",
        "Epoxy resin (Kamal-Sourour kinetics with diffusion control, reaction heat H_r = 400 kJ/kg, c_p = 1500 J/(kg K)) cured without heat loss, as in the core of a thick laminate. The case parameter [t0] sets the \
starting temperature to 330, 340, 350 and 360 K; the study runs 2 h with 1 s steps. Analytic check: the energy balance c_p dT/dt = H_r d(alpha)/dt gives T - T0 = (H_r / c_p)(alpha - alpha0), so the \
adiabatic rise of the fully cured resin is H_r / c_p = 266.67 K and the final temperature is T0 + 266.67 K; the metric 'energy balance' is below 4e-12 K in all cases and the rise is 266.666 to 266.667 K (the 330 K case \
reaches alpha = 0.999998). The self-heating shortens the gel time (alpha = 0.5) to 6088, 3282, 1835 and 1060 s (101, 55, 31 and 18 min) and raises the peak cure rate from 0.029 to 0.058 1/s; \
the cured resin ends at Tg = 483 K. Model map: the cure model solves the adiabatic energy balance itself; the starting temperature [t0] is the case parameter shared by the cure model, the coupon part (T0) and the wired InitialTemp node, and the coupon FE is not solved, so no heat flows into or out of the resin.",
    );
    let coupon = b.add(
        "fe_solid",
        "EpoxyCoupon",
        160.0,
        160.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("k", n(0.2)),
            ("rho", n(1200.0)),
            ("cp", n(1500.0)),
            ("T0", Value::Param("t0".into())),
        ],
    );
    b.set_geom_mesh(
        coupon,
        solid_box_asset([0.0, 0.0, 0.0], [0.05, 0.05, 0.05], vec![all_iface("domain")], 0.025),
        ElemShape::Tet4,
        0.025,
        0.025,
        1.3,
    );
    let oven = b.add("th_temperature", "InitialTemp", 400.0, 310.0, &[("T", Value::Param("t0".into()))]);
    let cure = b.add(
        "solid_cure",
        "Epoxy resin",
        400.0,
        160.0,
        &[
            ("a1", n(1.0e5)),
            ("e1", n(70.0e3)),
            ("a2", n(2.0e5)),
            ("e2", n(60.0e3)),
            ("m", n(0.5)),
            ("n", n(1.5)),
            ("diff_c", n(30.0)),
            ("alpha_c0", n(-1.5)),
            ("alpha_ct", n(5.5e-3)),
            ("mode", ch("Adiabatic")),
            ("t0", Value::Param("t0".into())),
            ("h_r", n(4.0e5)),
            ("cp", n(1500.0)),
            ("tg0", n(258.0)),
            ("tg_inf", n(483.0)),
            ("lambda_tg", n(0.4)),
            ("e_0", n(1.0e6)),
            ("e_inf", n(3.5e9)),
            ("alpha_gel", n(0.5)),
            ("alpha_diff", n(0.95)),
            ("v_sh", n(0.06)),
        ],
    );
    b.con(cure, "part", coupon, "domain");
    b.con(cure, "thermal", oven, "node");
    b.note(260.0, 50.0, "Adiabatic cure: T - T0 = (H_r / c_p)(alpha - alpha0), rise 266.67 K; gel at 101 / 55 / 31 / 18 min.");
    let t0 = [330.0, 340.0, 350.0, 360.0];
    b.p.cases.cases = t0.iter().map(|v| Case { name: format!("T0 = {} K", v), active: true }).collect();
    b.p.cases.params = vec![CaseParam { name: "t0".into(), unit: "K".into(), description: "starting temperature".into(), values: t0.to_vec() }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 7200.0;
    s.dt = 1.0;
    s.out_dt = 60.0;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
