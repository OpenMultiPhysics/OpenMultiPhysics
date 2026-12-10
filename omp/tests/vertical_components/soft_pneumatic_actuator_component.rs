//! Validation test for `soft_pneumatic_actuator` and the coupled `gas_volume` <-> `fe_shell`
//! [`PneumaticCavityDriver`].
//!
//! References: Polygerinos et al. (2015), *IEEE Trans. Robotics* 31(3); Ogden (1997).
//! Verifies zero validation issues, exact ideal-gas closure `P_abs * V(kappa) = m * R * T`
//! (< 1e-9 relative residual at every step), exact mass conservation under external `gas_volume`
//! mass inflow, exact blocked tip force `P_gauge * A_cav * e_arm / L`, and monotonic bending.

use crate::support::{channel, curve, metric, single_comp_project};
use omp::model::Value;
use omp::soft::cavity_link::{
    PNEU_MODES, PneumaticCavityDriver, SOFT_PNEUMATIC, defs, run_standalone, validate,
};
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
    let p_sw = single_comp_project(
        &comp_defs,
        SOFT_PNEUMATIC,
        "SoftSweep",
        &[("mode", Value::Choice(PNEU_MODES[1].into()))],
    );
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
        let err = ((st.abs_pressure_pa * st.cavity_volume_m3)
            / (st.gas_mass_kg * act.r_gas * st.temperature_k)
            - 1.0)
            .abs();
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
