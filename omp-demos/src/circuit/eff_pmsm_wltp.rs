use crate::prelude::*;
use omp_core::studies::effmap::{EffMapSettings, MotorDrive, compute_map, drive_from_project};

/// EV traction PMSM (400 V, i_max 400 A): FOC torque step on a flywheel; the efficiency-map study and the WLTP drive-cycle study read the same component data.
pub fn build() -> Project {
    let mut b = B::new(
        "PMSM efficiency map and WLTP drive-cycle energy (EV traction machine)",
        "How much battery energy does an electric car's PMSM traction drive take over the WLTP cycle? The machine model has no iron losses, so its efficiencies are upper bounds (peak 99.5 %, cycle mean 97.7 %) and the energy is on the low side. The map shows the drive with a torque step; the efficiency-map and drive-cycle studies read the same machine data.\n\n\
Model: 4 pole pairs, R_s = 15 mΩ, L_d = 0.2 mH, L_q = 0.6 mH, ψ_f = 95 mWb, 400 V DC link, current limit 400 A. The transient run is a 100 N·m torque step (0.01 to 0.3 s) of the FOC controller on a 0.5 kg·m² flywheel (α = T/J = 200 rad/s²), below base speed, with MTPA current references (T = 1.5·p·(ψ_f·i_q + (L_d − L_q)·i_d·i_q), i_d < 0 because L_q > L_d). `omp-cli efficiency-map` (MCP efficiency_map) computes the torque-speed map with MTPA, field weakening and MTPV from the current limit and the voltage limit k_u·V_dc/√3. `omp-cli drive-cycle --cycle wltp` (MCP drive_cycle) drives a 1650 kg car (C_d·A = 0.62 m², c_rr = 0.009, 0.32 m wheels, gear 9) through WLTP class 3 (1800 s, 23.27 km, 131.3 km/h) with the map; the eff_pmsm_* tables of this model are a coarse copy of it.\n\n\
Checks: characteristic current ψ_f/L_d = 475 A (> 400 A: finite speed range); MTPA angle cos β = (−ψ_f + √(ψ_f² + 8·ΔL²·i²))/(4·ΔL·i) with ΔL = L_q − L_d; base speed ≈ 2530 rpm closed form (study 2541 rpm) at the peak torque of 367 N·m, 97.7 kW there; peak power 127.9 kW further up in field weakening; WLTP battery energy 134.9 Wh/km with regeneration and machine losses (viscous friction 1e-4 N·m·s/rad included) reported separately.",
    );
    let vdc = b.add("el_vsource", "Vdc", 60.0, 120.0, &[("dc", n(400.0))]);
    let inv = b.add("el_inverter3", "Inverter", 240.0, 120.0, &[("fsw", n(10e3)), ("vdc_nom", n(400.0))]);
    let g = b.add("el_ground", "GND", 60.0, 260.0, &[]);
    let m = b.add(
        "el_pmsm",
        "Motor",
        440.0,
        120.0,
        &[("preset", ch("Custom")), ("pp", i(4)), ("rs", n(0.015)), ("ld", n(0.2e-3)), ("lq", n(0.6e-3)), ("psif", n(0.095))],
    );
    let torque = FnSpec::Table { pts: vec![[0.0, 0.0], [0.01, 0.0], [0.0101, 100.0], [0.3, 100.0], [0.3001, 0.0], [0.5, 0.0]] };
    let foc = b.add("el_foc", "FOC", 340.0, 20.0, &[("mode", ch("Torque")), ("ref", f(torque)), ("alpha_c", n(800.0)), ("i_max", n(400.0))]);
    let sh = b.add("shaft", "Flywheel", 620.0, 120.0, &[("inertia", n(0.5))]);
    b.con(vdc, "p", inv, "dcp");
    b.con(vdc, "n", g, "p");
    b.con(inv, "dcn", g, "p");
    b.con(inv, "a", m, "a");
    b.con(inv, "b", m, "b");
    b.con(inv, "c", m, "c");
    b.con(foc, "meas", m, "sense");
    b.con(foc, "cmd", inv, "cmd");
    b.con(m, "shaft", sh, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.5;
    s.dt = 1e-4;
    s.out_dt = 2e-3;
    // coarse copy of the efficiency map as E1 lookup tables (the study computes it at full resolution)
    if let Ok((_, spec, lim)) = drive_from_project(&b.p) {
        let drive = MotorDrive::new(spec, lim);
        if let Ok(map) = compute_map(&drive, &EffMapSettings { speed_max_rpm: 12000.0, n_speed: 25, n_torque: 21 })
            && let Ok(tables) = map.to_tables("eff_pmsm")
        {
            b.p.tables.extend(tables);
        }
    }
    b.p
}
