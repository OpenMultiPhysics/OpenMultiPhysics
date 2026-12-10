//! Battery pack burst-disc venting & enclosure overpressure margin, mechanical crush-to-short
//! trigger threshold, 6-cell module propagation with spacer mitigation, and UL 9540A evidence-pack
//! report criteria.
//! Sources: Golubkov et al. (2014) RSC Adv. 4:3633; Sahraei et al. (2012) J. Power Sources 201:307;
//! Timoshenko & Woinowsky-Krieger clamped-plate bending stress.

use omp::apps::battery_safety::{
    orifice_mass_flow, simulate_crush_to_runaway, simulate_module_propagation, step_pack_volume,
    ul9540a_evidence_report, CrushTriggerSpec, KineticsParams, ModulePropagationSpec,
    PackVolumeState, VentEnclosureSpec, VentGasComposition, P_ATM,
};
use omp::attest::{checks::Status, DISCLAIMER};

#[test]
fn vent_gas_lfl_choked_flow_and_enclosure_overpressure() {
    let gas = VentGasComposition::nmc_default();
    let lfl = gas.lfl_vol_pct();
    // Le Chatelier check: 1 / (0.28/12.5 + 0.22/4.0 + 0.08/5.0 + 0.06/2.7) = 8.65 vol%
    let exact_lfl = 1.0 / (0.28 / 12.5 + 0.22 / 4.0 + 0.08 / 5.0 + 0.06 / 2.7);
    assert!((lfl - exact_lfl).abs() < 1e-6, "LFL {lfl} vs exact {exact_lfl}");

    // Choked orifice flow check for ideal gas (gamma = 1.4, R = 287.05, p_up = 5 bar, T = 300 K)
    let cd_a = 1.0e-5;
    let mdot = orifice_mass_flow(cd_a, 5.0e5, 300.0, P_ATM, 287.05, 1.4);
    let psi_crit = (1.4_f64 * (2.0 / 2.4_f64).powf(2.4 / 0.4)).sqrt();
    let exact_mdot = cd_a * 5.0e5 * psi_crit / (287.05 * 300.0_f64).sqrt();
    assert!((mdot - exact_mdot).abs() / exact_mdot < 1e-10, "choked mdot {mdot} vs {exact_mdot}");

    // Pack enclosure volume pressurization, PRV relief with reseat hysteresis, and mass conservation
    let spec = VentEnclosureSpec::ev_module_default();
    let mut vol = PackVolumeState::ambient(&spec, 298.15);
    let m_init = vol.total_mass_kg;
    let mdot_in = 0.004;
    let dt = 0.05;
    let mut m_in_tot = 0.0_f64;
    let mut m_out_tot = 0.0_f64;
    for _ in 0..400 {
        let mdot_out = step_pack_volume(&spec, &mut vol, dt, mdot_in, 650.0, 298.15);
        m_in_tot += mdot_in * dt;
        m_out_tot += mdot_out * dt;
    }
    let peak_dp = vol.peak_pressure_pa - P_ATM;
    assert!(vol.prv_ever_opened, "PRV should open during rapid vent gas injection");
    assert!(
        peak_dp >= spec.prv_crack_dp_pa,
        "peak overpressure {peak_dp:.1} Pa should reach/exceed cracking pressure {:.1} Pa",
        spec.prv_crack_dp_pa
    );
    let mass_balance_err = ((vol.total_mass_kg - m_init) - (m_in_tot - m_out_tot)).abs();
    assert!(
        mass_balance_err < 1e-10,
        "enclosure mass conservation error {mass_balance_err:.3e} kg exceeded 1e-10"
    );
    let (sigma, margin) = spec.shell_stress_and_margin(peak_dp);
    let expected_sigma = spec.lid_plate_beta * peak_dp * (spec.lid_span_m / spec.lid_thickness_m).powi(2);
    assert!((sigma - expected_sigma).abs() / expected_sigma < 1e-12);
    assert!(margin > 1.0, "lid stress margin {margin:.2} should remain > 1.0 with PRV relief");
}

#[test]
fn crush_indentation_threshold_triggers_internal_short_and_runaway() {
    let kin = KineticsParams::nmc_18650();
    let crush = CrushTriggerSpec::cell_18650_default();
    let d_crit = crush.critical_indentation_m();

    // Below threshold: no short circuit, cell stays at ambient 298.15 K
    let sub = simulate_crush_to_runaway(&kin, &crush, 0.8 * d_crit, 298.15, 0.25, 0.5, 300.0);
    assert!(!sub.short_triggered, "sub-critical crush must not trigger short");
    assert!(!sub.runaway_triggered, "sub-critical crush must not trigger runaway");
    assert!((sub.t_peak_k - 298.15).abs() < 0.5, "sub-critical peak T = {:.2} K", sub.t_peak_k);

    // Above threshold: internal short activates with exact Joule power -> thermal runaway
    let sup = simulate_crush_to_runaway(&kin, &crush, 1.15 * d_crit, 298.15, 0.25, 0.5, 300.0);
    assert!(sup.short_triggered, "super-critical crush must trigger internal short");
    let r_isc = sup.r_isc_ohm.expect("R_isc present");
    let exact_power = crush.v_oc_v * crush.v_oc_v / (crush.r0_ohm + r_isc);
    assert!(
        (sup.peak_short_power_w - exact_power).abs() < 1e-9,
        "short power {:.4} W vs {:.4} W",
        sup.peak_short_power_w,
        exact_power
    );
    assert!(sup.runaway_triggered, "super-critical internal short must trigger thermal runaway");
    assert!(sup.t_peak_k > 650.0, "runaway peak {:.1} K should exceed 650 K", sup.t_peak_k);
}

#[test]
fn module_propagation_touching_vs_spacer_and_ul9540a_evidence_pack() {
    // Touching cells (R_cc = 1.2 K/W): cell 0 ignites and propagates beyond cell 0
    let touch_spec = ModulePropagationSpec::six_cell_module(1.2);
    let touch_res = simulate_module_propagation(&touch_spec, 0.5, 450.0);
    assert!(
        touch_res.cells[0].runaway_time_s.is_some(),
        "initiating cell 0 must enter thermal runaway in touching configuration (peak {:.1} K)",
        touch_res.cells[0].peak_temp_k
    );
    assert!(
        touch_res.propagating_cells >= 1,
        "touching cells should propagate beyond cell 0, got {} propagating cells",
        touch_res.propagating_cells
    );
    assert!(touch_res.delay_1_to_2_s.is_some(), "expected measurable cell 1 -> 2 propagation delay");
    let touch_rep = ul9540a_evidence_report(&touch_res, 120.0, 1.5);
    assert_eq!(touch_rep.status, Status::Outside);

    // Aerogel spacer (R_cc = 40 K/W): cell 0 ignites cleanly, but runaway stays confined to cell 0
    let spacer_spec = ModulePropagationSpec::six_cell_module(40.0);
    let spacer_res = simulate_module_propagation(&spacer_spec, 0.5, 450.0);
    assert!(
        spacer_res.cells[0].runaway_time_s.is_some(),
        "initiating cell 0 must enter thermal runaway in spacer configuration (peak {:.1} K)",
        spacer_res.cells[0].peak_temp_k
    );
    assert_eq!(
        spacer_res.propagating_cells, 0,
        "spacer module should have 0 propagating cells, got {}",
        spacer_res.propagating_cells
    );
    let spacer_rep = ul9540a_evidence_report(&spacer_res, 120.0, 1.5);
    assert_eq!(spacer_rep.status, Status::Meets);
    assert!(
        spacer_rep.assumptions.iter().any(|a| a.contains(DISCLAIMER)),
        "evidence pack report must carry standard V&V disclaimer"
    );
}
