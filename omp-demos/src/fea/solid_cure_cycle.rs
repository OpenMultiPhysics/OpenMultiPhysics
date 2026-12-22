use crate::prelude::*;

/// Cure cycle of an epoxy, plus an isothermal n-th order case with a closed form.
///
/// Isothermal check: α(3 h) = 0.76518 = 1 − [1 − (1 − n) k1 t]^{1/(1−n)}, RK4 deviation 2e-15.
pub fn build() -> Project {
    let mut b = B::new(
        "Epoxy cure cycle - Kamal-Sourour kinetics, glass transition, modulus and shrinkage",
        "Cure of an epoxy resin with the Kamal-Sourour model and a diffusion factor (Cure kinetics, RK4, 1 s steps): heated at 2 K/min from 20 C to 450 K and held (3 h in total). The resin gels (alpha = 0.5) after 54 min, at the peak of the cure rate (7.9e-4 1/s); it vitrifies (Tg = T) after 71 min and ends at alpha = 0.999 with Tg = 482 K, the CHILE modulus E = 3.5 GPa and the chemical shrinkage strain -2.04 % = (1 - 0.06 alpha)^(1/3) - 1. Analytic check with the second component (A2 = 0, no diffusion, 420 K): the n-th order closed form alpha = 1 - [1 - (1 - n) k1 t]^(1/(1-n)) = 0.76518 after 3 h; the RK4 result matches it to 2e-15 (metric 'deviation from the closed form'). Model map: the cure model integrates the kinetics with its own schedule (ramp rate, hold temperature, t0 and the isothermal mode); the wired oven node only supplies the hold temperature (read at t = 0, 450 K and 420 K) and the coupon part the domain, and the coupon FE is not solved for a temperature history, so the oven and coupon do not add a heat-conduction lag.",
    );
    // Hold temperatures of the two cure components; the oven nodes carry the same values the cure models use.
    let (t_hold, t_iso) = (450.0, 420.0);
    let coupon1 = b.add(
        "fe_solid",
        "EpoxyCoupon",
        120.0,
        140.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("k", n(0.2)),
            ("rho", n(1200.0)),
            ("cp", n(1500.0)),
            ("T0", n(293.15)),
        ],
    );
    b.set_geom_mesh(
        coupon1,
        solid_box_asset([0.0, 0.0, 0.0], [0.05, 0.05, 0.02], vec![all_iface("domain")], 0.02),
        ElemShape::Tet4,
        0.02,
        0.02,
        1.3,
    );
    let oven1 = b.add("th_temperature", "AutoclaveHold", 340.0, 290.0, &[("T", f(FnSpec::Const { v: t_hold }))]);
    let cure1 = b.add(
        "solid_cure",
        "Epoxy resin",
        340.0,
        140.0,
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
            ("mode", ch("Ramp and hold")),
            ("t0", n(293.15)),
            ("ramp", n(2.0 / 60.0)),
            ("t_hold", n(t_hold)),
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
    b.con(cure1, "part", coupon1, "domain");
    b.con(cure1, "thermal", oven1, "node");
    let coupon2 = b.add(
        "fe_solid",
        "IsoCoupon",
        560.0,
        140.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("k", n(0.2)),
            ("rho", n(1200.0)),
            ("cp", n(1500.0)),
            ("T0", n(t_iso)),
        ],
    );
    b.set_geom_mesh(
        coupon2,
        solid_box_asset([0.0, 0.0, 0.0], [0.05, 0.05, 0.02], vec![all_iface("domain")], 0.02),
        ElemShape::Tet4,
        0.02,
        0.02,
        1.3,
    );
    let oven2 = b.add("th_temperature", "OvenHold", 780.0, 290.0, &[("T", f(FnSpec::Const { v: t_iso }))]);
    let cure2 = b.add(
        "solid_cure",
        "Isothermal check",
        780.0,
        140.0,
        &[
            ("a1", n(1.0e5)),
            ("e1", n(70.0e3)),
            ("a2", n(0.0)),
            ("m", n(0.5)),
            ("n", n(1.5)),
            ("diff_c", n(0.0)),
            ("mode", ch("Isothermal")),
            ("t0", n(t_iso)),
        ],
    );
    b.con(cure2, "part", coupon2, "domain");
    b.con(cure2, "thermal", oven2, "node");
    b.note(340.0, 40.0, "Ramp 2 K/min to 450 K, hold: gel at 54 min, alpha = 0.999. Right: isothermal closed-form check.");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 10800.0;
    s.dt = 1.0;
    s.out_dt = 60.0;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
