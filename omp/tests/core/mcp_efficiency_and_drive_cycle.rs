//! `efficiency_map` and `drive_cycle` through the tool layer, on the PMSM example (psi_f = 0.095 Wb, Ld = 0.2 mH,
//! Lq = 0.6 mH, 4 pole pairs, 400 A current limit, 400 V bus, voltage utilization 0.95).
//!
//! Reference 1, peak torque. For a salient machine T = 1.5 pp (psi iq + (Ld - Lq) id iq). At the current limit I the
//! maximum torque per ampere has id = (-psi + sqrt(psi^2 + 8 dL^2 I^2)) / (4 dL) with dL = Ld - Lq, iq = sqrt(I^2 - id^2).
//! The tool also respects the voltage limit, which is not active at the peak (base speed lies above it), so the closed
//! form is the value. Tolerance 0.5 % (the tool searches a current grid).
//!
//! Reference 2, base speed. At the peak-torque current the stator voltage amplitude is
//! w_e sqrt((Lq iq)^2 + (psi + Ld id)^2) and equals k_u Vdc / sqrt(3) at the base speed; the tool also includes the winding
//! resistance drop, so 5 % is allowed.
//!
//! Reference 3, drive cycle. The WLTP class 3 cycle is 1800 s long and covers 23.27 km (public cycle definition), and
//! Wh/km is the battery energy divided by that distance. A heavier vehicle (2000 kg against 1650 kg) must use more energy
//! per km: rolling resistance and inertia scale with the mass, aerodynamic drag does not, so the ratio lies strictly
//! between 1 and 2000/1650 = 1.21; a larger drag area uses more energy as well.

use omp::mcp::tools::{Local, call_tool};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

fn call(l: &Local, tool: &str, args: Value) -> Result<String, String> {
    call_tool(l, tool, &args, &Arc::new(AtomicBool::new(false)))
}

fn ok(l: &Local, tool: &str, args: Value) -> String {
    call(l, tool, args.clone()).unwrap_or_else(|e| panic!("{tool} {args}: {e}"))
}

/// The number that follows `key` in `text` (up to the next space).
fn after(text: &str, key: &str) -> f64 {
    let rest = text.split_once(key).unwrap_or_else(|| panic!("no '{key}' in:\n{text}")).1;
    rest.trim_start()
        .split(|c: char| c.is_whitespace() || c == ',')
        .next()
        .unwrap()
        .parse()
        .unwrap_or_else(|_| panic!("number after '{key}' in:\n{text}"))
}

fn loaded() -> Local {
    let l = Local::new();
    ok(&l, "load_example", json!({"name": "eff_pmsm_wltp"}));
    l
}

#[test]
fn efficiency_map_peak_torque_and_base_speed_match_closed_forms() {
    let l = loaded();
    let t = ok(&l, "efficiency_map", json!({"n_speed": 9, "n_torque": 9, "speed_max_rpm": 8000}));
    assert!(t.contains("efficiency map: 9 speeds x 9 torques"), "{t}");

    let (psi, ld, lq, pp, imax) = (0.095f64, 0.2e-3f64, 0.6e-3f64, 4.0f64, 400.0f64);
    let dl = ld - lq;
    let id = (-psi + (psi * psi + 8.0 * dl * dl * imax * imax).sqrt()) / (4.0 * dl);
    let iq = (imax * imax - id * id).sqrt();
    let t_peak = 1.5 * pp * (psi * iq + dl * id * iq);
    let got = after(&t, "peak torque");
    assert!((got - t_peak).abs() < 0.005 * t_peak, "peak torque {got} vs {t_peak}\n{t}");

    let vmax = 0.95 * 400.0 / 3f64.sqrt();
    let w_e = vmax / ((lq * iq).powi(2) + (psi + ld * id).powi(2)).sqrt();
    let n_base = w_e / pp * 60.0 / (2.0 * std::f64::consts::PI);
    let got = after(&t, "base speed");
    assert!((got - n_base).abs() < 0.05 * n_base, "base speed {got} vs {n_base}\n{t}");

    // efficiency stays below 100 % and the corner of the table outside the envelope is marked
    let eta = after(&t, "peak efficiency");
    assert!(eta > 90.0 && eta < 100.0, "{eta}");
    assert!(t.contains("- outside the envelope"), "{t}");
}

#[test]
fn efficiency_map_can_install_lookup_tables() {
    let l = loaded();
    let t = ok(&l, "efficiency_map", json!({"n_speed": 9, "n_torque": 9, "install_prefix": "effx"}));
    assert!(
        t.contains("stored lookup tables: effx_eta, effx_loss_w, effx_id, effx_iq, effx_v_amp, effx_t_max, effx_t_min"),
        "{t}"
    );
    let tables = ok(&l, "manage_tables", json!({"action": "list"}));
    assert!(tables.contains("\"effx_eta\"") && tables.contains("\"effx_t_max\""), "{tables}");
}

#[test]
fn efficiency_map_rejects_bad_arguments() {
    let l = loaded();
    let e = call(&l, "efficiency_map", json!({"speed_max_rpm": -5})).unwrap_err();
    assert!(e.contains("'speed_max_rpm' must be positive"), "{e}");
    // without a machine in the model there is nothing to map
    let empty = Local::new();
    let e = call(&empty, "efficiency_map", json!({})).unwrap_err();
    assert!(e.contains("the model has no el_pmsm"), "{e}");
}

#[test]
fn wltp_distance_and_specific_energy_are_consistent() {
    let l = loaded();
    let t = ok(&l, "drive_cycle", json!({"cycle": "wltp", "n_speed": 17, "n_torque": 15}));
    assert!(t.starts_with("WLTP class 3: 1800 s"), "{t}");
    let km = after(&t, "s, ");
    assert!((km - 23.27).abs() < 0.1, "distance {km} km\n{t}");
    let battery = after(&t, "battery ");
    let per_km = after(&t, "(");
    assert!((per_km - battery / km).abs() < 0.005 * per_km, "{per_km} vs {battery}/{km}\n{t}");
    // the battery supplies the net wheel energy and the losses: more than traction minus regeneration
    let traction = after(&t, "wheel traction ");
    let regen = after(&t, "regenerated ");
    assert!(battery > traction - regen, "{t}");
    assert!(after(&t, "mean machine efficiency") > 90.0, "{t}");
}

#[test]
fn heavier_or_draggier_vehicle_uses_more_energy() {
    let l = loaded();
    let args = |v: Value| json!({"cycle": "wltp", "n_speed": 17, "n_torque": 15, "vehicle": v});
    let base = after(&ok(&l, "drive_cycle", json!({"cycle": "wltp", "n_speed": 17, "n_torque": 15})), "(");
    let heavy = after(&ok(&l, "drive_cycle", args(json!({"mass_kg": 2000}))), "(");
    let ratio = heavy / base;
    assert!(ratio > 1.0 && ratio < 2000.0 / 1650.0, "mass ratio {ratio} ({heavy} vs {base} Wh/km)");
    let slim = after(&ok(&l, "drive_cycle", args(json!({"cd_a_m2": 0.31}))), "(");
    assert!(slim < base, "lower drag area must use less energy: {slim} vs {base}");
}

#[test]
fn drive_cycle_rejects_bad_arguments() {
    let l = loaded();
    let e = call(&l, "drive_cycle", json!({"cycle": "foo"})).unwrap_err();
    assert!(e.contains("unknown cycle 'foo' (wltp, ftp75, us06, nedc)"), "{e}");
    let e = call(&l, "drive_cycle", json!({"cycle": "wltp", "vehicle": {"mass_kg": -5}})).unwrap_err();
    assert!(e.contains("must be positive"), "{e}");
    let e = call(&l, "drive_cycle", json!({"cycle": "wltp", "vehicle": {"bogus": 1}})).unwrap_err();
    assert!(e.contains("unknown vehicle field 'bogus' (fields: mass_kg, cd_a_m2"), "{e}");
    let e = call(&Local::new(), "drive_cycle", json!({"cycle": "wltp"})).unwrap_err();
    assert!(e.contains("the model has no el_pmsm"), "{e}");
}

#[test]
fn other_cycles_report_their_public_distances() {
    let l = loaded();
    // public cycle definitions: FTP-75 17.77 km (1874 s), US06 12.89 km (600 s), NEDC 10.80 km (1180 s)
    for (cycle, label, secs, km) in
        [("ftp75", "FTP-75", 1874.0, 17.77), ("us06", "US06", 600.0, 12.89), ("nedc", "NEDC", 1180.0, 10.8)]
    {
        let t = ok(&l, "drive_cycle", json!({"cycle": cycle, "n_speed": 17, "n_torque": 15}));
        assert!(t.starts_with(&format!("{label}: {secs} s")), "{t}");
        let got = after(&t, "s, ");
        assert!((got - km).abs() < 0.1, "{cycle}: {got} vs {km}\n{t}");
    }
}
