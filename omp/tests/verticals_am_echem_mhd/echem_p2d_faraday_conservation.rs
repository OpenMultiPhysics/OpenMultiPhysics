//! Newman P2D & SPMe Li-ion battery verification: Faraday lithium mass conservation across
//! anode, cathode, and electrolyte, and C-rate discharge voltage response.

use omp::electrochem::{FARADAY, LiIonCellParams, P2dBatterySolver, SpmeBatterySolver};

#[test]
fn p2d_and_spme_faraday_conservation_and_discharge() {
    let params = LiIonCellParams::nmc_graphite();
    let mut p2d = P2dBatterySolver::new(params.clone());
    let i_app = 20.0; // A/m^2
    let dt = 10.0;
    let n_steps = 60; // 600 s

    let init = p2d.step(0.0, dt).expect("zero-current init");
    let q_solid_0 = init.solid_li_mol_m2;
    let q_elec_0 = init.electrolyte_li_mol_m2;
    let th_n_0 = init.theta_n_mean;
    let th_p_0 = init.theta_p_mean;

    let res = p2d
        .discharge_constant_current(i_app, dt, n_steps, 2.5)
        .expect("P2D discharge");
    let last = res.steps.last().unwrap();

    // Total solid Li and total electrolyte Li must each remain invariant
    let solid_err = (last.solid_li_mol_m2 - q_solid_0).abs() / q_solid_0;
    let elec_err = (last.electrolyte_li_mol_m2 - q_elec_0).abs() / q_elec_0;
    assert!(solid_err < 1e-8, "solid lithium inventory drift {solid_err:.3e}");
    assert!(elec_err < 1e-8, "electrolyte lithium inventory drift {elec_err:.3e}");

    // Anode Li loss == Cathode Li gain == I * t / F
    let cap_n = params.eps_s_n * params.l_n * params.cs_max_n;
    let cap_p = params.eps_s_p * params.l_p * params.cs_max_p;
    let dq_an = (th_n_0 - last.theta_n_mean) * cap_n;
    let dq_ca = (last.theta_p_mean - th_p_0) * cap_p;
    let dq_faraday = i_app * (n_steps as f64 * dt) / FARADAY;
    assert!(
        (dq_an - dq_faraday).abs() / dq_faraday < 1e-7,
        "anode Faraday dQ {dq_an:.6} vs I*t/F {dq_faraday:.6}"
    );
    assert!(
        (dq_ca - dq_faraday).abs() / dq_faraday < 1e-7,
        "cathode Faraday dQ {dq_ca:.6} vs I*t/F {dq_faraday:.6}"
    );
    assert!(
        last.voltage_v < res.steps[0].voltage_v && last.voltage_v > 3.0,
        "NMC discharge voltage curve invalid: V0={}, Vend={}",
        res.steps[0].voltage_v,
        last.voltage_v
    );

    // SPMe comparison against P2D at moderate rate
    let mut spme = SpmeBatterySolver::new(params);
    let mut spme_v = 0.0;
    for _ in 0..n_steps {
        spme_v = spme.step(i_app, dt).voltage_v;
    }
    assert!(
        (spme_v - last.voltage_v).abs() < 0.05,
        "SPMe V={spme_v:.4} V diverged from P2D V={:.4} V",
        last.voltage_v
    );
}
