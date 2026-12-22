//! Air-source heat pump outdoor coil (example `ref_ashp_frost_defrost`, 1 °C, 90 % RH, 4 h).
//!
//! * Moisture mass balance (exact by construction, 1e-6 kg): moisture removed = frost on the coil + condensate drained
//!   (the melt water of a defrost counts as drained), at every output time.
//! * Frost growth trend: between defrosts the frost mass rises, the air flow ratio and the UA ratio fall (2e-3 slack for the density's dependence on the surface temperature), and the
//!   thickness is the mass over the density (δ·ρ·A = M, A = 10 m², 0.1 %); the surface is below 0 °C while frosting.
//! * Defrost: it starts (at least twice in four hours), the compressor does not run while the coil is defrosting
//!   (from the second sample of the defrost on, the first one is the step that triggered it), the frost is gone after each
//!   defrost (the first sample after it may hold the frost regrown since it ended: at most 30 s at the initial rate of about
//!   0.9 kg/h = 0.0075 kg, so < 0.01 kg), and the heater energy matches the melted frost: 0.7·E_heater ≥ m_melted·h_if and ≤ m_melted·(h_if + 2100·15 K)
//!   plus one heater step per defrost (0.7·3000 W·10 s), as the heater is on for whole steps.
//! * Coil channels against the evaporator: latent + sensible heat = heat absorbed by the refrigerant while running.
//! Skipped when Cantera is not available.

use crate::common::*;
use omp::psychro::{CP_ICE, H_IF};

#[test]
fn frost_grows_defrost_clears_and_the_moisture_balance_closes() {
    let mut p = demo_id("ref_ashp_frost_defrost");
    crate::set_comp_fluid(&mut p, "R-134a (Tillner-Roth EOS)");
    let r = run(&p, 0);
    let t = &r.time;
    let ch = |n: &str| channel(&r, "FrostCoil", n);
    let (frost, thick, rho, flow, uar, defr) = (
        ch("frost mass"),
        ch("frost thickness"),
        ch("frost density"),
        ch("air flow ratio"),
        ch("UA ratio"),
        ch("defrosting"),
    );
    let (removed, drained, e_heat, t_fs) = (
        ch("moisture removed"),
        ch("condensate drained"),
        ch("defrost heater energy"),
        ch("frost surface temperature"),
    );
    let (lat, sens) = (ch("latent heat"), ch("sensible heat"));
    let running = channel(&r, "Compressor", "running");
    let q_evap = channel(&r, "Evaporator", "heat absorbed");
    let area = 10.0;
    let mut n_def = 0;
    for j in 0..t.len() {
        assert!(
            (removed[j] - drained[j] - frost[j]).abs() < 1e-6,
            "t = {} s: removed {} kg vs frost {} + drained {} kg",
            t[j],
            removed[j],
            frost[j],
            drained[j]
        );
        if frost[j] > 1e-6 {
            assert!(
                (thick[j] * 1e-3 * rho[j] * area - frost[j]).abs() <= 1e-3 * frost[j] + 1e-9,
                "t = {} s: thickness {} mm × ρ {} × A vs mass {} kg",
                t[j],
                thick[j],
                rho[j],
                frost[j]
            );
        }
        if j > 0 {
            if defr[j] > 0.5 && defr[j - 1] < 0.5 {
                n_def += 1;
            }
            if defr[j] < 0.5 && defr[j - 1] < 0.5 {
                // frosting between defrosts: a growing layer, a falling flow and conductance
                assert!(
                    frost[j] >= frost[j - 1] - 1e-9,
                    "t = {} s: frost mass fell between defrosts ({} -> {} kg)",
                    t[j],
                    frost[j - 1],
                    frost[j]
                );
                assert!(
                    flow[j] <= flow[j - 1] + 2e-3 && uar[j] <= uar[j - 1] + 2e-3,
                    "t = {} s: flow ratio {} -> {}, UA ratio {} -> {}",
                    t[j],
                    flow[j - 1],
                    flow[j],
                    uar[j - 1],
                    uar[j]
                );
                if frost[j] > frost[j - 1] + 1e-9 {
                    assert!(t_fs[j] < 273.16, "t = {} s: frost deposits on a surface at {} K", t[j], t_fs[j]);
                }
            }
            if defr[j] < 0.5 && defr[j - 1] > 0.5 {
                assert!(frost[j] < 0.01, "t = {} s: {} kg of frost left after the defrost", t[j], frost[j]);
            }
            if defr[j] > 0.5 && defr[j - 1] > 0.5 {
                assert!(running[j] < 0.5, "t = {} s: the compressor runs during the defrost", t[j]);
            }
        }
        if running[j] > 0.5 && defr[j] < 0.5 && q_evap[j] > 100.0 {
            assert!(
                (lat[j] + sens[j] - q_evap[j]).abs() < 1e-3 * q_evap[j],
                "t = {} s: latent {} + sensible {} vs heat absorbed {} W",
                t[j],
                lat[j],
                sens[j],
                q_evap[j]
            );
        }
    }
    assert!(n_def >= 2, "{n_def} defrosts in 4 h");
    let max_frost = frost.iter().cloned().fold(0.0, f64::max);
    assert!(max_frost > 0.1 && max_frost < 1.5, "largest frost mass {max_frost} kg");
    let min_flow = flow.iter().cloned().fold(1.0, f64::min);
    assert!(min_flow < 0.8, "the air flow ratio never fell below 0.8 (minimum {min_flow})");
    // heater energy against the melted frost (the melt water is all of the drained water: nothing condenses as water below 0 °C)
    let melted = *drained.last().unwrap();
    let e = *e_heat.last().unwrap();
    let step_energy = 0.7 * 3000.0 * 10.0 * n_def as f64;
    assert!(
        0.7 * e + 1e-6 >= melted * H_IF,
        "0.7·E_heater = {} kJ < m·h_if = {} kJ",
        0.7 * e / 1e3,
        melted * H_IF / 1e3
    );
    assert!(
        0.7 * e <= melted * (H_IF + CP_ICE * 15.0) + step_energy,
        "0.7·E_heater = {} kJ vs at most {} kJ",
        0.7 * e / 1e3,
        (melted * (H_IF + CP_ICE * 15.0) + step_energy) / 1e3
    );
}


// Merged from thermal/options_thermal.rs
mod merged_timed_defrost_option {
    use crate::common::*;

    fn channel_of(r: &CaseResult, comp: &str, name: &str) -> Vec<f64> {
        channel(r, comp, name)
    }

    #[test]
    fn timed_defrost_starts_on_the_interval_and_melts_the_frost_with_the_heater_energy() {
        let rows = [("th_moist_coil", "defrost", "Timed (interval)")];
        for (kind, key, option) in rows {
            let mut p = demo_id("th_moist_coil_defrost_modes_cases");
            set_attr(&mut p, kind, key, ch(option));
            p.study.t_end = 2400.0;
            let r = run(&p, 0);
            let (t, d) = (r.time.clone(), channel_of(&r, "FrostCoil", "defrosting"));
            let frost = channel_of(&r, "FrostCoil", "frost mass");
            let e_h = channel_of(&r, "FrostCoil", "defrost heater energy");
            let t_s = channel_of(&r, "FrostCoil", "frost surface temperature");
            let start = d.iter().position(|v| *v > 0.5).expect("a defrost starts");
            let end = (start..d.len()).find(|&k| d[k] < 0.5).expect("the defrost ends");
            measure("timed_defrost_start_s", t[start], 1800.0);
            assert!(t[start] >= 1800.0 - 1e-9 && t[start] <= 1800.0 + 10.0, "defrost starts at {} s, the interval is 1800 s", t[start]);
            assert!(d[..start].iter().all(|v| *v < 0.5), "no defrost before the interval");
            // the defrost ends because the frost has melted, before the longest defrost of 300 s
            assert!(t[end] - t[start] < 300.0, "defrost lasts {} s", t[end] - t[start]);
            assert!(frost[end] < 1e-4 * frost[start - 1].max(1e-12) + 1e-9, "frost left after the defrost: {} kg of {} kg", frost[end], frost[start - 1]);
            // energy of melting: eta E_heater = m (h_sf + c_ice (273.15 - T_frost))
            let m_frost = frost[start - 1];
            let e_def = e_h[end] - e_h[start - 1];
            let eta = 0.7;
            let q_need = m_frost * (333.55e3 + 2100.0 * (273.15 - t_s[start - 1]));
            measure("timed_defrost_energy_ratio", eta * e_def / q_need, 1.0);
            assert!((eta * e_def / q_need - 1.0).abs() < 0.03, "defrost heater energy {e_def} J x 0.7 against {q_need} J to melt {m_frost} kg of frost");
            // moisture balance, exact: removed from the air = frost + condensate drained
            let removed = *channel_of(&r, "FrostCoil", "moisture removed").last().unwrap();
            let drained = *channel_of(&r, "FrostCoil", "condensate drained").last().unwrap();
            let held = *frost.last().unwrap();
            assert!((removed - held - drained).abs() < 1e-6 * removed, "moisture removed {removed} kg against frost {held} + condensate {drained} kg");
        }
    }

}
