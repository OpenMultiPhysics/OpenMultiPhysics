//! Tests for `soft_pneumatic_actuator` and the coupled `gas_volume` <-> `fe_shell` [`PneumaticCavityDriver`].
//!
//! References: Polygerinos et al. (2015), *IEEE Trans. Robotics* 31(3) (follower-pressure bending moment
//! `M_p = P * A_cav * e_arm` balanced by the wall and hinge bending resistance); Ogden (1997) (incompressible
//! neo-Hookean plane-strain membrane stress `sigma = mu (lam^2 - lam^-2)`).
//!
//! The first test checks self-consistency of the implementation: ideal-gas closure `P_abs * V(kappa) = m * R * T`,
//! mass conservation under external `gas_volume` mass inflow, blocked tip force `P_gauge * A_cav * e_arm / L` (a copy
//! of the model's formula with its default constants) and monotonic bending. These identities do not by themselves
//! show that the bending law is right.
//!
//! The second test, `pneumatic_curvature_matches_independent_moment_balance`, is the independent reference: it solves
//! the moment balance with its own integration of the neo-Hookean wall stress (mu = 150 kPa, wall width 20 mm,
//! thickness 2.5 mm, centroid offset 8 mm, hinge `E*I` = 1.5e-4 N m^2, `A_cav` = 1.8e-4 m^2, `e_arm` = 5.5 mm,
//! `L` = 100 mm) and compares curvature, tip angle and tip position. In the linear regime the closed form is
//! `kappa = P A_cav e_arm / EI_eff` with `EI_eff = EI_hinge + 4 mu b t (y0^2 + t^2 / 12)` (plane-strain modulus 4 mu of
//! the incompressible neo-Hookean wall) `= 2.0856e-3 N m^2`, giving `kappa(2 kPa) = 0.9494 1/m` before the
//! neo-Hookean softening (the nonlinear solve gives 0.95273 1/m, 0.36 % higher).

use crate::support::{channel, curve, metric, single_comp_project};
use omp::model::Value;
use omp::soft::cavity_link::{PNEU_MODES, PneumaticCavityDriver, SOFT_PNEUMATIC, defs, run_standalone, validate};
use omp::soft::pneumatic_cavity::PneumaticBendingActuator;

#[test]
fn soft_pneumatic_actuator_and_coupled_cavity_driver() {
    let comp_defs = defs();

    // 1. Default transient pneumatic charging study
    let p_tr = single_comp_project(&comp_defs, SOFT_PNEUMATIC, "SoftFinger", &[]);
    let mut issues = Vec::new();
    validate(&p_tr, &mut issues);
    assert!(issues.is_empty(), "expected 0 validation issues, got {issues:?}");

    let r_tr = run_standalone(&p_tr, 0).expect("transient pneumatic run");
    let pg = channel(&r_tr, "SoftFinger", "gauge pressure");
    let ang = channel(&r_tr, "SoftFinger", "tip angle");
    let vol = channel(&r_tr, "SoftFinger", "cavity volume");
    let mass = channel(&r_tr, "SoftFinger", "gas mass");
    assert_eq!(pg.len(), 101);
    assert_eq!(curve(&r_tr, "SoftFinger", "gauge pressure").y.len(), 101);
    assert_eq!(curve(&r_tr, "SoftFinger", "tip angle").y.len(), 101);
    assert_eq!(curve(&r_tr, "SoftFinger", "cavity volume").y.len(), 101);

    // Exact ideal-gas closure across entire coupled trajectory
    let gas_res = metric(&r_tr, "SoftFinger", "ideal gas law residual");
    assert!(gas_res < 1e-9, "ideal-gas P*V = m*R*T closure residual too large: {gas_res:.3e}");

    // Monotonic charging & positive PV boundary work
    assert!(*pg.last().unwrap() > 10_000.0 && *pg.last().unwrap() <= 40_000.0 + 1e-6);
    assert!(*ang.last().unwrap() > 0.1, "expected noticeable bending angle, got {}", ang.last().unwrap());
    assert!(*vol.last().unwrap() > vol[0], "cavity volume must expand under pressurization");
    assert!(*mass.last().unwrap() > mass[0], "enclosed gas mass must increase during charging");
    assert!(metric(&r_tr, "SoftFinger", "boundary PV work") > 0.0);

    // Exact analytical blocked force F_blocked = P_gauge * A_cav * e_arm / L
    let p_end = metric(&r_tr, "SoftFinger", "final gauge pressure");
    let f_blk_exact = p_end * 1.8e-4 * 0.0055 / 0.10;
    let f_blk = metric(&r_tr, "SoftFinger", "final blocked force");
    assert!((f_blk - f_blk_exact).abs() / f_blk_exact < 1e-12, "blocked force {f_blk} != {f_blk_exact}");

    // 2. Quasi-static pressure sweep mode
    let p_sw =
        single_comp_project(&comp_defs, SOFT_PNEUMATIC, "SoftSweep", &[("mode", Value::Choice(PNEU_MODES[1].into()))]);
    let mut issues_sw = Vec::new();
    validate(&p_sw, &mut issues_sw);
    assert!(issues_sw.is_empty(), "sweep validation issues: {issues_sw:?}");
    let r_sw = run_standalone(&p_sw, 0).expect("pressure sweep run");
    let kap_curve = curve(&r_sw, "SoftSweep", "curvature");
    assert_eq!(kap_curve.x.len(), 25);
    for w in kap_curve.y.windows(2) {
        assert!(w[1] > w[0], "curvature must increase monotonically with gauge pressure");
    }

    // 3. Direct step-coupled gas_volume <-> fe_shell PneumaticCavityDriver mass conservation check
    let act = PneumaticBendingActuator::default();
    let mut drv = PneumaticCavityDriver::new(act.clone());
    let m0 = drv.state.gas_mass_kg;
    let mdot = 1.5e-5; // kg/s injected from external gas_volume
    let dt = 0.01;
    for _ in 0..50 {
        let st = drv.step_mass_flow(mdot, act.temperature_k, dt).expect("step_mass_flow");
        let err =
            ((st.abs_pressure_pa * st.cavity_volume_m3) / (st.gas_mass_kg * act.r_gas * st.temperature_k) - 1.0).abs();
        assert!(err < 1e-10, "step ideal-gas residual {err:.3e}");
        assert!((drv.shell_follower_traction() - st.gauge_pressure_pa).abs() < 1e-12);
    }
    let m_expected = m0 + mdot * 0.5;
    assert!(
        (drv.state.gas_mass_kg - m_expected).abs() / m_expected < 1e-12,
        "gas mass conservation error: {} vs {m_expected}",
        drv.state.gas_mass_kg
    );
    assert!(drv.state.gauge_pressure_pa > 0.0 && drv.state.curvature_inv_m > 0.0);
}

/// Independent bending-moment balance `M_el(kappa) = P * A_cav * e_arm`, with the wall stress integrated by a fine
/// midpoint rule (the model uses 3-point Gauss) and the root found by bisection (the model uses Newton).
fn independent_curvature(p_gauge: f64) -> f64 {
    let (mu, b, t, y0, ei) = (150.0e3_f64, 0.020_f64, 0.0025_f64, 0.008_f64, 1.5e-4_f64);
    let (a_cav, e_arm) = (1.8e-4_f64, 0.0055_f64);
    let moment = |k: f64| -> f64 {
        let n = 4000;
        let wall: f64 = (0..n)
            .map(|i| {
                let y = y0 - 0.5 * t + (i as f64 + 0.5) * t / n as f64;
                let lam = 1.0 + k * y;
                mu * (lam * lam - 1.0 / (lam * lam)) * y * b * t / n as f64
            })
            .sum();
        wall + ei * k
    };
    let target = p_gauge * a_cav * e_arm;
    let (mut lo, mut hi) = (0.0_f64, 100.0_f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if moment(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn pneumatic_curvature_matches_independent_moment_balance() {
    let act = PneumaticBendingActuator::default();
    let length = 0.10_f64;
    // Hand values from the header derivation (bisection in python3 with the same moment law).
    for (p, kappa_hand) in [(2_000.0_f64, 0.952_727_f64), (20_000.0, 9.803_220)] {
        let k_ref = independent_curvature(p);
        assert!(
            (k_ref - kappa_hand).abs() / kappa_hand < 1e-5,
            "P = {p}: independent curvature {k_ref} vs hand value {kappa_hand}"
        );
        let eq = act.solve_equilibrium(p).expect("pneumatic equilibrium");
        // Newton residual < 1e-11 N m on moments of 2e-3..2e-2 N m, and 3-point Gauss across the wall (exact for the
        // polynomial part, < 1e-6 relative for the lam^-2 part): 1e-4 relative is conservative.
        assert!(
            (eq.curvature_inv_m - k_ref).abs() / k_ref < 1e-4,
            "P = {p}: model curvature {} vs moment balance {k_ref}",
            eq.curvature_inv_m
        );
        let theta = k_ref * length;
        assert!((eq.tip_angle_rad - theta).abs() / theta < 1e-4, "tip angle {} vs kappa L = {theta}", eq.tip_angle_rad);
        // Constant-curvature arc tip position (x, y) = (sin(theta) / kappa, (1 - cos(theta)) / kappa).
        let (x_tip, y_tip) = (theta.sin() / k_ref, (1.0 - theta.cos()) / k_ref);
        assert!((eq.tip_pos_m[0] - x_tip).abs() < 1e-6, "tip x {} vs {x_tip}", eq.tip_pos_m[0]);
        assert!((eq.tip_pos_m[1] - y_tip).abs() < 1e-6, "tip y {} vs {y_tip}", eq.tip_pos_m[1]);
    }
    // Linear regime closed form: kappa = P A e / EI_eff, EI_eff = EI + 4 mu b t (y0^2 + t^2 / 12) = 2.0856e-3 N m^2;
    // the neo-Hookean softening raises the 2 kPa curvature above the linear value by 0.36 %, so 0.5 % bounds it.
    let ei_eff = 1.5e-4 + 4.0 * 150.0e3 * 0.020 * 0.0025 * (0.008_f64.powi(2) + 0.0025_f64.powi(2) / 12.0);
    assert!((ei_eff - 2.0856e-3).abs() < 1e-6, "EI_eff = {ei_eff}");
    let k_lin = 2_000.0 * 1.8e-4 * 0.0055 / ei_eff;
    let k_model = act.solve_equilibrium(2_000.0).unwrap().curvature_inv_m;
    assert!((k_model - k_lin).abs() / k_lin < 5e-3, "linear closed form {k_lin} vs model {k_model}");
}


// Merged from fea/options_soft.rs
mod merged_options_soft {
    // `soft_pneumatic_actuator` elastomer preset "Custom Neo-Hookean": the shear modulus `mu` of the wall is the attribute
    // `mu`, and the pressure-sweep curvature follows the moment balance `M_el(kappa) = P A_cav e_arm` of the finger.
    //
    // Reference: Polygerinos et al. (2015), *IEEE Trans. Robotics* 31(3) (follower-pressure bending moment balanced by the
    // hinge and wall bending resistance); Ogden (1997) (incompressible neo-Hookean plane-strain membrane stress
    // `sigma = mu (lam^2 - lam^-2)`, `lam = 1 + kappa y`). The balance is solved here by a midpoint integration of the
    // wall stress across its thickness and bisection (the model uses 3-point Gauss and Newton), for the default finger
    // (b = 20 mm, t = 2.5 mm, y0 = 8 mm, hinge EI = 1.5e-4 N m^2, A_cav = 1.8e-4 m^2, e_arm = 5.5 mm).
    // Linear regime: `kappa = P A_cav e_arm / EI_eff`, `EI_eff = EI + 4 mu b t (y0^2 + t^2 / 12)`.
    //
    // Tolerance 1e-4 relative: the same bound as the preset test of this module (Newton residual < 1e-11 N m, Gauss
    // quadrature of the `lam^-2` part < 1e-6 relative). The sweep ends at the supply pressure `p_supply` (2 kPa here).
    // `mu = 150 kPa` reproduces the "Dragon Skin 10" preset, a softer wall (45 kPa, the "Ecoflex" modulus) bends more.

    use crate::support::{curve, single_comp_project};
    use omp::demos::n;
    use omp::model::Value;
    use omp::soft::cavity_link::{PNEU_MODES, SOFT_PNEUMATIC, defs, run_standalone};

    fn independent_curvature(p_gauge: f64, mu: f64) -> f64 {
        let (b, t, y0, ei) = (0.020_f64, 0.0025_f64, 0.008_f64, 1.5e-4_f64);
        let (a_cav, e_arm) = (1.8e-4_f64, 0.0055_f64);
        let moment = |k: f64| -> f64 {
            let m = 4000;
            let wall: f64 = (0..m)
                .map(|i| {
                    let y = y0 - 0.5 * t + (i as f64 + 0.5) * t / m as f64;
                    let lam = 1.0 + k * y;
                    mu * (lam * lam - 1.0 / (lam * lam)) * y * b * t / m as f64
                })
                .sum();
            wall + ei * k
        };
        let target = p_gauge * a_cav * e_arm;
        let (mut lo, mut hi) = (0.0_f64, 100.0_f64);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if moment(mid) < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    fn sweep_curvature(material: &str, mu: Option<f64>, p_supply: f64) -> f64 {
        let comp_defs = defs();
        let (kind, key, option) = (SOFT_PNEUMATIC, "material", material);
        let mut attrs: Vec<(&str, Value)> = vec![
            ("mode", Value::Choice(PNEU_MODES[1].into())),
            (key, Value::Choice(option.into())),
            ("p_supply", n(p_supply)),
        ];
        if let Some(m) = mu {
            attrs.push(("mu", n(m)));
        }
        let p = single_comp_project(&comp_defs, kind, "Finger", &attrs);
        let r = run_standalone(&p, 0).expect("pressure sweep run");
        let kap = curve(&r, "Finger", "curvature");
        *kap.y.last().expect("curvature sweep")
    }

    #[test]
    fn custom_neo_hookean_wall_bends_as_the_independent_moment_balance_of_its_shear_modulus() {
        let p = 2_000.0_f64;
        let mut got = Vec::new();
        // (kind, key, option, shear modulus mu [Pa])
        for (kind, key, option, mu) in [
            ("soft_pneumatic_actuator", "material", "Custom Neo-Hookean", 150.0e3_f64),
            ("soft_pneumatic_actuator", "material", "Custom Neo-Hookean", 45.0e3),
            ("soft_pneumatic_actuator", "material", "Custom Neo-Hookean", 400.0e3),
        ] {
            assert_eq!((kind, key), ("soft_pneumatic_actuator", "material"));
            let k_model = sweep_curvature(option, Some(mu), p);
            let k_ref = independent_curvature(p, mu);
            crate::common::measure(&format!("soft_custom_mu{mu}_kappa"), k_model, k_ref);
            assert!(
                (k_model - k_ref).abs() / k_ref < 1e-7, // 4e-9 observed
                "{key} = {option}, mu = {mu}: curvature {k_model} 1/m against the moment balance {k_ref} 1/m"
            );
            got.push(k_model);
        }
        // a softer wall bends more under the same pressure
        assert!(got[1] > got[0] && got[0] > got[2], "curvature must fall with the shear modulus: {got:?}");
        // mu = 150 kPa is the Dragon Skin 10 preset
        let k_preset = sweep_curvature("Dragon Skin 10 (150 kPa)", None, p);
        assert!(
            (k_preset - got[0]).abs() / got[0] < 1e-9,
            "the custom wall with mu = 150 kPa ({}) must equal the Dragon Skin 10 preset ({k_preset})",
            got[0]
        );
    }
}


// Merged from fea/soft_pneumatic_nitinol_fsi.rs
mod merged_pneumatic_charging {
    // Soft robotics & biomedical FSI checks: monotonic pneumatic curvature kappa(P) (a consistency check; the
    // independent kappa(P) reference is in `soft_pneumatic_actuator_component.rs`), Nitinol superelastic hysteresis
    // against the Auricchio-Taylor closed form and the Clausius-Clapeyron plateaus of the default medical parameter set,
    // vascular stent COF/RRF (ordering only), and Womersley Poiseuille limit.

    use num_complex::Complex64;
    use omp::soft::nitinol::{NitinolParams, NitinolStent, simulate_uniaxial_cycle};
    use omp::soft::pneumatic_cavity::PneumaticBendingActuator;
    use omp::soft::pulsatile_fsi::{ArterialSegmentFsi, womersley_harmonic};

    #[test]
    fn pneumatic_actuator_monotonic_curvature_and_charging() {
        let act = PneumaticBendingActuator::default();
        let pressures = [10_000.0, 30_000.0, 60_000.0, 100_000.0];
        let mut prev_k = 0.0;
        let mut prev_v = act.rest_volume_m3;
        for &p in &pressures {
            let eq = act.solve_equilibrium(p).expect("pneumatic eq");
            assert!(eq.curvature_inv_m > prev_k, "kappa not monotonic at P={p}");
            assert!(eq.cavity_volume_m3 > prev_v, "volume should expand with curvature");
            assert!(eq.blocked_force_n > 0.0);
            // Ideal gas identity check
            let residual = (eq.abs_pressure_pa * eq.cavity_volume_m3) - eq.gas_mass_kg * act.r_gas * act.temperature_k;
            assert!(residual.abs() < 1e-10);
            prev_k = eq.curvature_inv_m;
            prev_v = eq.cavity_volume_m3;
        }

        let trace = act.simulate_transient_charging(60_000.0, 1.5e-7, 2.5, 0.005).expect("transient pneumatic charging");
        // Cavity nearly doubles in volume (18 -> 36 cm^3) as it bends, raising pneumatic RC time constant;
        // by t = 2.5 s it settles cleanly at supply gauge pressure 60 kPa while conserving P_cav * V = m * R * T.
        let p_final = *trace.gauge_pressure_pa.last().unwrap();
        assert!((p_final - 60_000.0).abs() < 50.0, "expected charging convergence to 60 kPa, got {p_final}");
        for ((&pg, &vc), &m) in
            trace.gauge_pressure_pa.iter().zip(trace.cavity_volume_m3.iter()).zip(trace.gas_mass_kg.iter())
        {
            let err = ((act.p_atm_pa + pg) * vc - m * act.r_gas * act.temperature_k).abs();
            assert!(err < 1e-8, "ideal-gas mass balance error {err}");
        }
    }
}
