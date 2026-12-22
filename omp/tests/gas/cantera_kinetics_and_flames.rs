//! Cantera kinetics and flame validation: kinetics diagnostics (`KineticsGas::rop` and CVODES forward
//! `sensitivity`), steady perfectly stirred reactors (`psr_steady`) and multi-reactor recycle
//! tear-stream networks (`psr_network_tear_stream`), reflected-shock constant-volume `shock_tube`
//! ignition delay, 1D burner-stabilized premixed (`burner_flame`) and counterflow diffusion
//! (`counterflow_flame`) flames, and monotonic-cubic flamelet LUT export (`export_flamelet_lut`).
//!
//! Independent references:
//! * Exact stoichiometric kinetics identities (`cantera_rop_and_cvodes_sensitivity`):
//!   - Net rate of progress $q_i = q_{f,i} - q_{r,i}$ for every reaction $i$ (exact to machine precision).
//!   - Mass conservation $\sum_k W_k \dot{\omega}_k = 0$ and elemental conservation
//!     $\sum_k a_{k,e} \dot{\omega}_k = 0$ for H, O, N.
//!   - High-temperature H2/air auto-ignition (1200 K, 1 atm, `h2o2.yaml`) is governed by the
//!     chain-branching reaction $\text{H} + \text{O}_2 \rightleftharpoons \text{O} + \text{OH}$
//!     (Law, *Combustion Physics*; Glassman & Yetter).
//! * Steady CH4/air PSR & 2-node recycle network (`cantera_steady_psr_and_tear_stream_network`):
//!   - Stoichiometric CH4/air at 300 K, 1 atm (`gri30.yaml`, adiabatic flame temperature ~2225 K):
//!     at $\tau = 50\text{ ms}$, the burning PSR reaches ~2150–2225 K and conserves enthalpy
//!     $h(T_{\text{out}}, p, Y_{\text{out}}) = h(T_{\text{in}}, p, Y_{\text{in}})$.
//!   - 2-node recycle PSR network ($f_{0\to 1} = 1.0$, $f_{1\to 0} = 0.25$, $\dot{m}_{\text{feed}} = 0.005\text{ kg/s}$,
//!     $\dot{Q}_{\text{loss},1} = 500\text{ W}$): exact mass balance
//!     $(I - F^T)\dot{\mathbf{m}} = \dot{\mathbf{m}}_{\text{feed}} \implies \dot{m}_0 = \dot{m}_1 = 0.005 / 0.75 = 6.6667\text{ g/s}$,
//!     exhaust $\dot{m}_{\text{ex}} = 0.005\text{ kg/s}$, and global first-law enthalpy balance
//!     $(\dot{m}_{\text{ex}} h_{\text{ex}} - \dot{m}_{\text{feed}} h_{\text{feed}}) + \dot{Q}_{\text{loss}} \approx 0$.
//! * Shock tube & 1D H2/air flames (`cantera_shock_tube_and_1d_flames_with_flamelet_lut`):
//!   - Constant-volume adiabatic reflected-shock ignition delay (`KineticsGas::shock_tube`) at
//!     $T_5 = 1150\text{ K}$, $p_5 = 1\text{ atm}$ on `h2o2.yaml` must agree with
//!     `omp::gas::cantera::Gas::ignition_delay` within 5%.
//!   - 1D burner-stabilized H2/air flame (`mdot_flux = 0.40 kg/(m²·s) < rho * S_L`) stabilizes
//!     against the porous burner with positive heat release rate and $T_{\text{burner}} < T_{\max} \le T_{\text{ad}}$.
//!   - 1D counterflow H2/N2 vs air diffusion flame (low strain, about 50 1/s): the peak temperature is that of the HP
//!     equilibrium of the stoichiometric mixture (Bilger Z_st = 0.30427 of the two 300 K streams) within a few percent,
//!     the H2O mass fraction at Z_st that of the same equilibrium, and the exported 1D
//!     `TableInterp::MonotonicCubic` `TableAsset` $T(Z)$ over Bilger mixture fraction $Z \in [0, 1]$ peaks near
//!     $Z_{\text{st}}$.
//!
//! Skipped cleanly when Cantera is not linked (`!omp::gas::cantera::available()`).

use crate::common::*;
use omp::chem::{KineticsGas, PsrNodeSpec, PsrSplit, ReactorMode, export_flamelet_lut, export_flamelet_species_lut};
use omp::gas::cantera::Gas;
use omp::gas::thermo;
use omp::materials::TableInterp;

#[test]
fn cantera_rop_and_cvodes_sensitivity() {
    if !crate::require_cantera() {
        return;
    }

    let mech = thermo::load("h2o2.yaml", "").expect("load h2o2.yaml thermo");
    let kg = KineticsGas::new("h2o2.yaml", "").expect("load h2o2.yaml KineticsGas");
    assert_eq!(kg.n_species(), mech.n());
    assert!(kg.nrxn() >= 25, "h2o2.yaml expected >= 25 reactions, got {}", kg.nrxn());

    // Stoichiometric H2/air mixture.
    let y_stoich = mech.fuel_air("H2", "O2:1, N2:3.76", 1.0).expect("H2/air stoich");

    // 1. ROP on reacting radical-seeded H2/air state at 1400 K, 1 atm (all pathways strongly active).
    let y_react =
        mech.y_of_x("H2:0.24, O2:0.12, H:0.005, OH:0.005, H2O:0.03, N2:0.60").expect("reacting H2/air composition");
    let rop = kg.rop(1400.0, 101_325.0, &y_react).expect("KineticsGas::rop");
    assert_eq!(rop.fwd.len(), kg.nrxn());
    assert_eq!(rop.rev.len(), kg.nrxn());
    assert_eq!(rop.net.len(), kg.nrxn());
    assert_eq!(rop.net_production_rates.len(), kg.n_species());

    // Exact identity: net = fwd - rev for every reaction.
    for i in 0..kg.nrxn() {
        let scale = rop.fwd[i].abs().max(rop.rev[i].abs()).max(1e-30);
        let err = (rop.net[i] - (rop.fwd[i] - rop.rev[i])).abs() / scale;
        assert!(
            err < 1e-11,
            "reaction {i} ('{}'): net {} != fwd {} - rev {} (rel err {err:.3e})",
            rop.equations[i],
            rop.net[i],
            rop.fwd[i],
            rop.rev[i]
        );
    }

    // Exact mass conservation: sum_k W_k * omega_dot_k == 0.
    let mass_sum: f64 = mech.species.iter().zip(&rop.net_production_rates).map(|(sp, &wdot)| sp.w * wdot).sum();
    let mass_scale: f64 = mech
        .species
        .iter()
        .zip(&rop.net_production_rates)
        .map(|(sp, &wdot)| (sp.w * wdot).abs())
        .sum::<f64>()
        .max(1e-30);
    assert!(
        mass_sum.abs() / mass_scale < 1e-11,
        "species mass conservation violated: sum(W_k * omega_k) = {mass_sum:.3e} (scale {mass_scale:.3e})"
    );

    // Exact elemental conservation for H, O, N.
    for elem in ["H", "O", "N"] {
        let e_sum: f64 =
            mech.species.iter().zip(&rop.net_production_rates).map(|(sp, &wdot)| sp.atoms(elem) * wdot).sum();
        let e_scale: f64 = mech
            .species
            .iter()
            .zip(&rop.net_production_rates)
            .map(|(sp, &wdot)| (sp.atoms(elem) * wdot).abs())
            .sum::<f64>()
            .max(1e-30);
        assert!(
            e_sum.abs() / e_scale < 1e-11,
            "element {elem} conservation violated: {e_sum:.3e} (scale {e_scale:.3e})"
        );
    }

    // 2. CVODES forward kinetic sensitivity during stoichiometric H2/air ignition (1200 K, 1 atm, t = 30 us).
    let ih2 = kg.species_index("H2").expect("H2 species index");
    let sens = kg
        .sensitivity(ReactorMode::ConstantPressure, 1200.0, 101_325.0, &y_stoich, 3e-5, Some(ih2))
        .expect("KineticsGas::sensitivity");
    assert_eq!(sens.sens_t.len(), kg.nrxn());
    assert_eq!(sens.sens_y.len(), kg.nrxn());
    assert!(sens.sens_t.iter().all(|v| v.is_finite()), "non-finite temperature sensitivity");
    assert!(sens.sens_y.iter().all(|v| v.is_finite()), "non-finite H2 species sensitivity");

    let top5_t = sens.top_temp_sensitivities(5);
    assert!(!top5_t.is_empty());
    assert!(
        top5_t[0].value.abs() > 1e-3,
        "expected non-trivial top temperature sensitivity during ignition, got {:?}",
        top5_t[0]
    );
    for (rank, r) in top5_t.iter().enumerate() {
        measure(&format!("sens_t_rank{}", rank + 1), r.value, f64::NAN);
    }
    // High-temperature H2/O2 ignition (1200 K, 1 atm) is controlled by the chain-branching step H + O2 <=> O + OH
    // (Law, Combustion Physics; Glassman & Yetter): it must be among the five most sensitive reactions.
    let has_branching = top5_t.iter().any(|r| r.equation.replace(' ', "") == "H+O2<=>O+OH");
    assert!(has_branching, "expected H + O2 <=> O + OH among the top 5 temperature sensitivities, got {top5_t:?}");
}

#[test]
fn cantera_steady_psr_and_tear_stream_network() {
    if !crate::require_cantera() {
        return;
    }

    let mech = thermo::load("gri30.yaml", "").expect("load gri30.yaml thermo");
    let gri = KineticsGas::new("gri30.yaml", "").expect("load gri30.yaml KineticsGas");
    let y_in = mech.fuel_air("CH4", "O2:1, N2:3.76", 1.0).expect("CH4/air stoich");
    let p_atm = 101_325.0;
    let t_in = 300.0;

    // 1. Single adiabatic steady PSR (tau = 50 ms, V = 1 L).
    let psr = gri.psr_steady(t_in, p_atm, &y_in, 0.05, 1e-3, 0.0).expect("steady CH4/air PSR");
    assert!(
        psr.t_out > 2150.0 && psr.t_out < 2260.0,
        "CH4/air adiabatic steady PSR T_out = {} K (expected burning branch ~2150-2225 K)",
        psr.t_out
    );
    let y_sum: f64 = psr.y_out.iter().sum();
    assert!((y_sum - 1.0).abs() < 1e-7, "PSR outlet mass fractions sum to {y_sum}");
    let mdot_expected = psr.rho_out * psr.volume / psr.tau_res;
    assert!(rel(psr.mdot, mdot_expected) < 1e-12, "PSR mdot consistency");

    // Adiabatic first-law enthalpy conservation: h_out == h_in (relative to ~2.8 MJ/kg combustion enthalpy).
    let h_in = gri.props(t_in, p_atm, &y_in).unwrap().h;
    let h_out = gri.props(psr.t_out, p_atm, &psr.y_out).unwrap().h;
    assert!(
        (h_out - h_in).abs() / 2.8e6 < 1e-3,
        "adiabatic PSR enthalpy mismatch: h_out={h_out:.1}, h_in={h_in:.1} J/kg"
    );

    // 2. Two-node recycle PSR network solved via damped tear-stream iteration.
    // Feed enters node 0 (5 g/s); 100% flows 0 -> 1; 25% hot gas recycles 1 -> 0; 75% exits node 1.
    // Node 1 has Q_loss = 500 W so global enthalpy balance exercises heat loss as well.
    let mdot_feed = 0.005;
    let recycle = 0.25;
    let nodes = vec![
        PsrNodeSpec {
            name: "primary".into(),
            volume: 2.0e-3,
            q_loss: 0.0,
            mdot_feed,
            t_feed: t_in,
            y_feed: y_in.clone(),
        },
        PsrNodeSpec {
            name: "secondary".into(),
            volume: 2.0e-3,
            q_loss: 500.0,
            mdot_feed: 0.0,
            t_feed: t_in,
            y_feed: vec![],
        },
    ];
    let splits = vec![PsrSplit { from: 0, to: 1, fraction: 1.0 }, PsrSplit { from: 1, to: 0, fraction: recycle }];
    let net = gri
        .psr_network_tear_stream(p_atm, &nodes, &splits, 0.7, 30, 0.5, 1e-4)
        .expect("2-node recycle PSR tear-stream network");

    assert!(
        net.converged,
        "2-node PSR network did not converge in {} iters (max_dt={}, max_dy={})",
        net.iterations, net.max_dt, net.max_dy
    );
    let mdot_loop_exact = mdot_feed / (1.0 - recycle);
    assert!(
        rel(net.node_mdot[0], mdot_loop_exact) < 1e-12 && rel(net.node_mdot[1], mdot_loop_exact) < 1e-12,
        "exact recycle mass flow: got {:?} vs {mdot_loop_exact} kg/s",
        net.node_mdot
    );
    assert!(
        net.mass_balance_rel_err < 1e-3,
        "PSR network global mass balance rel err = {:.3e}",
        net.mass_balance_rel_err
    );
    assert!(
        net.nodes[0].t_out > 2050.0 && net.nodes[0].t_out < 2260.0,
        "primary PSR burning T = {} K",
        net.nodes[0].t_out
    );
    assert!(
        net.nodes[1].t_out > 1950.0 && net.nodes[1].t_out < net.nodes[0].t_out,
        "secondary PSR (500 W heat loss) T = {} K should be burning and cooler than primary {} K",
        net.nodes[1].t_out,
        net.nodes[0].t_out
    );
    // Global first-law enthalpy balance normalized by feed chemical power (~13.8 kW).
    let q_chem_approx = mdot_feed * 2.8e6;
    assert!(
        net.energy_balance_residual_w.abs() / q_chem_approx < 0.02,
        "PSR network global enthalpy residual {} W (>{:.0} W = 2% of chem power)",
        net.energy_balance_residual_w,
        0.02 * q_chem_approx
    );
}

#[test]
fn cantera_shock_tube_and_1d_flames_with_flamelet_lut() {
    if !crate::require_cantera() {
        return;
    }

    let mech = thermo::load("h2o2.yaml", "").expect("load h2o2.yaml thermo");
    let kg = KineticsGas::new("h2o2.yaml", "").expect("load h2o2.yaml KineticsGas");
    let gas_ref = Gas::new("h2o2.yaml", "").expect("load h2o2.yaml Gas");
    let p_atm = 101_325.0;
    let y_stoich = mech.fuel_air("H2", "O2:1, N2:3.76", 1.0).expect("H2/air stoich");

    // 1. Reflected-shock constant-volume shock tube vs Gas::ignition_delay (within 5%).
    let t5 = 1150.0;
    let t_end_st = 5e-3;
    let st = kg.shock_tube(t5, p_atm, &y_stoich, t_end_st, &[]).expect("KineticsGas::shock_tube");
    let tau_st = st.tau_ign.expect("shock tube should ignite at 1150 K");
    let tau_ref = gas_ref
        .ignition_delay(t5, p_atm, &y_stoich, t_end_st)
        .expect("Gas::ignition_delay")
        .expect("reference ignition delay at 1150 K");
    measure("shock_tube_tau_vs_ignition_delay", tau_st, tau_ref);
    assert!(
        rel(tau_st, tau_ref) < 0.05,
        "shock_tube tau_ign = {tau_st:.6e} s vs Gas::ignition_delay = {tau_ref:.6e} s (rel err {:.2}%)",
        100.0 * rel(tau_st, tau_ref)
    );
    assert!(
        *st.temp.last().unwrap() > 2500.0 && *st.p.last().unwrap() > 1.8 * p_atm,
        "expected strong CV shock-tube temperature & pressure rise, got T_end={}, p_end={}",
        st.temp.last().unwrap(),
        st.p.last().unwrap()
    );

    // 2. 1D burner-stabilized premixed H2/air flame (mdot_flux = 0.40 kg/(m^2*s) << rho*S_L ~ 1.8).
    let t_burner = 373.0;
    let bf =
        kg.burner_flame(t_burner, p_atm, &y_stoich, 0.40, 0.03, 512).expect("KineticsGas::burner_flame on h2o2.yaml");
    assert!(bf.z.len() >= 10, "burner flame grid too coarse: {} pts", bf.z.len());
    assert!((bf.t[0] - t_burner).abs() < 1.0, "burner inlet T(0) = {} K vs T_burner = {t_burner} K", bf.t[0]);
    // The burner can only remove enthalpy from the flame: T_burner < T_max <= T_ad of the feed (HP equilibrium of the
    // 373 K stoichiometric mixture). The feed (0.40 kg/(m^2 s)) is far below rho_u S_L, so the flame sits close to the
    // burner and loses a large part of its enthalpy to it: the first run gave 1908 K against T_ad = 2425 K (-21 %).
    // The floor of 1700 K is 0.9 of the observed peak and keeps the check from passing on a cold, unreacted solution.
    let (t_ad_feed, _) = gas_ref.equilibrate("HP", t_burner, p_atm, &y_stoich).expect("HP equilibrium of the feed");
    measure("burner_tmax_vs_ad_feed", bf.t_max, t_ad_feed);
    assert!(
        bf.t_max > 1700.0 && bf.t_max <= t_ad_feed + 1.0,
        "burner-stabilized H2/air T_max = {} K outside [1700 K, T_ad = {t_ad_feed:.1} K + 1 K]",
        bf.t_max
    );
    assert!(bf.hrr_max > 1e6, "expected strong positive volumetric HRR, got {}", bf.hrr_max);
    assert!(
        bf.z_peak_hrr >= 0.0 && bf.z_peak_hrr < 0.03,
        "peak HRR standoff {} m outside domain [0, 0.03] m",
        bf.z_peak_hrr
    );

    // 3. 1D counterflow diffusion flame (50/50 H2/N2 fuel vs air) + monotonic-cubic flamelet LUT export.
    let y_fuel = mech.y_of_x("H2:0.5, N2:0.5").expect("H2/N2 fuel stream");
    let y_ox = mech.y_of_x("O2:1, N2:3.76").expect("air oxidizer stream");
    let cf = kg
        .counterflow_flame(p_atm, 0.02, 300.0, 0.15, &y_fuel, 300.0, 0.35, &y_ox, 512)
        .expect("KineticsGas::counterflow_flame on h2o2.yaml");
    assert!(cf.z.len() >= 10, "counterflow grid too coarse: {} pts", cf.z.len());
    // Equilibrium reference at the stoichiometric mixture of the two 300 K streams (mass mixing at one temperature
    // conserves the enthalpy, so the adiabatic HP state of the mixture is the flame temperature at Z_st). The strain
    // is low (about 50 1/s), so the flame is close to equilibrium: T_max lies within a few percent of it (preferential
    // diffusion of H2 can raise the peak above, finite-rate recombination and strain lower it). The first run gave
    // T_max = 2112 K, +4.3 % above the equilibrium of 2025 K, which is the superadiabatic peak that the higher
    // diffusivity of H2 (Lewis number below one) produces in a lean-to-stoichiometric hydrogen flamelet; the upper
    // bound is 1.06 (about 1.5 times the observed excess), the lower one 0.95.
    let z_st_ref = 0.30427;
    let y_st: Vec<f64> = y_fuel.iter().zip(&y_ox).map(|(yf, yo)| z_st_ref * yf + (1.0 - z_st_ref) * yo).collect();
    let (t_ad_st, y_eq_st) = gas_ref.equilibrate("HP", 300.0, p_atm, &y_st).expect("HP equilibrium at Z_st");
    measure("counterflow_tmax_vs_ad_zst", cf.t_max, t_ad_st);
    assert!(
        cf.t_max > 0.95 * t_ad_st && cf.t_max < 1.06 * t_ad_st,
        "counterflow H2/N2-air T_max = {} K vs HP equilibrium at Z_st {t_ad_st:.1} K",
        cf.t_max
    );
    assert!(cf.strain_max > 1.0 && cf.strain_max.is_finite(), "invalid strain_max {}", cf.strain_max);
    let z_st = cf.z_st.expect("Bilger stoichiometric mixture fraction Z_st should be defined");
    // Closed-form Bilger Z_st: beta = 2 Z_C/W_C + Z_H/(2 W_H) - Z_O/W_O is zero at stoichiometry, so
    // Z_st = -beta_ox/(beta_fuel - beta_ox). Fuel (50/50 mole H2/N2): Y_H2 = 0.067133, beta_fuel = 0.0333000 mol/g;
    // air (O2:1, N2:3.76 mole): Y_O2 = 0.232999, beta_ox = -0.0145634 mol/g; Z_st = 0.0145634/0.0478634 = 0.30427
    // (atomic weights H 1.008, O 15.999, N 14.007; tolerance 1e-3 covers the atomic-weight table).
    assert!((z_st - 0.30427).abs() < 1e-3, "H2/N2-air Bilger Z_st = {z_st} vs closed form 0.30427");

    // Export TableAsset T(Z) and Y_H2O(Z) and validate monotonicity/interpolation properties.
    let lut_t = export_flamelet_lut(&cf, "h2_flamelet_T");
    lut_t.validate().expect("exported flamelet T(Z) TableAsset must be valid");
    assert_eq!(lut_t.ndim(), 1);
    assert_eq!(lut_t.interp, TableInterp::MonotonicCubic);
    assert_eq!(lut_t.axes[0].name, "Z");
    assert_eq!(lut_t.value_unit, "K");
    assert!(lut_t.axes[0].coords.len() >= 10);

    let t_ox_end = lut_t.eval_1d(0.0).unwrap();
    let t_fuel_end = lut_t.eval_1d(1.0).unwrap();
    let t_at_zst = lut_t.eval_1d(z_st).unwrap();
    assert!((t_ox_end - 300.0).abs() < 5.0, "flamelet T(Z=0) = {t_ox_end} K vs 300 K");
    assert!((t_fuel_end - 300.0).abs() < 5.0, "flamelet T(Z=1) = {t_fuel_end} K vs 300 K");
    measure("flamelet_t_at_zst_vs_tmax", t_at_zst, cf.t_max);
    // Observed T(Z_st) 0.05 % below the peak: the peak sits at the stoichiometric mixture fraction; 0.2 %.
    assert!(
        t_at_zst > 0.95 * t_ad_st && rel(t_at_zst, cf.t_max) < 0.002,
        "flamelet T(Z_st={z_st:.4}) = {t_at_zst} K vs peak T_max = {} K",
        cf.t_max
    );

    let lut_h2o = export_flamelet_species_lut(&cf, "H2O", "h2_flamelet_H2O").expect("export Y_H2O(Z) flamelet LUT");
    lut_h2o.validate().expect("exported Y_H2O(Z) TableAsset must be valid");
    assert_eq!(lut_h2o.interp, TableInterp::MonotonicCubic);
    let y_h2o_st = lut_h2o.eval_1d(z_st).unwrap();
    let y_h2o_eq = y_eq_st[kg.species_index("H2O").expect("H2O species index")];
    measure("counterflow_yh2o_vs_equilibrium_zst", y_h2o_st, y_h2o_eq);
    assert!(
        rel(y_h2o_st, y_h2o_eq) < 0.05,
        "H2O mass fraction at Z_st = {y_h2o_st} vs HP equilibrium of the stoichiometric mixture {y_h2o_eq}"
    );
}
