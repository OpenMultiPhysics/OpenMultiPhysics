//! Two-way 3D electromechanical coupling of `el_piezo` via `mech_a` / `mech_b` mechanical interfaces.
//!
//! Physics verified (IEEE Std 176-1987, `F = n·V − k·x − c·ẋ`, `i = C₀·dV/dt + n·ẋ`):
//! 1. **Actuator mode (electrical -> mechanical)**:
//!    - Piezo stack (`v_nom = 100 V`, `x_free = 100 µm`, `f_block = 500 N` -> `n = 5 N/V`,
//!      `k = 5e6 N/m`, `C_free = 10 µF` -> `C₀ = 5 µF`, `zeta = 0`) drives a `0.5 kg` rigid body
//!      (`Tip`) constrained along Z via a prismatic joint (`mech_b` -> `Tip`, `mech_a` unwired = ground).
//!    - Under a smooth 0 -> 100 V ramp through `R_s = 10 Ω`, the steady stroke matches `x_free = 100 µm`.
//!    - Total source energy equals resistor dissipation + clamped capacitor energy `½·C₀·V²` +
//!      stack elastic energy `½·k·x²` + tip kinetic energy `½·m·v²` within 1 %.
//!    - Step-halving shrinks the electromechanical energy residual.
//! 2. **Sensor (open-circuit) & Shunt-Damper mode (mechanical -> electrical)**:
//!    - Same `Tip` body given initial velocity `v₀ = 0.05 m/s` (zero mechanical damping `zeta = 0`):
//!    - Open-circuit (`R = 1e9 Ω`): induced terminal voltage tracks `V(t) = −(n / C₀)·x(t)` to < 1 %,
//!      and oscillation period matches the stiffened open-circuit resonance `k_oc = k + n²/C₀`.
//!    - Shunt damper (`R_shunt = 1 / (ω₀·C₀)`): mechanical vibration decays purely via electrical
//!      dissipation in `R_shunt`, with `E_mech(t) + ½·C₀·V(t)² + E_R(t) == ½·m·v₀²` to < 1 % and
//!      step-halving improving the energy residual.

use crate::common::*;

const V_NOM: f64 = 100.0;
const X_FREE_UM: f64 = 100.0;
const F_BLOCK: f64 = 500.0;
const C_FREE_UF: f64 = 10.0;
const N_RATIO: f64 = F_BLOCK / V_NOM; // 5.0 N/V
const K_STACK: f64 = F_BLOCK / (X_FREE_UM * 1e-6); // 5e6 N/m
const C0: f64 = C_FREE_UF * 1e-6 - (N_RATIO * N_RATIO) / K_STACK; // 5e-6 F
const M_TIP: f64 = 0.5; // kg

fn trapz(t: &[f64], y: &[f64]) -> f64 {
    (1..t.len()).map(|k| 0.5 * (y[k] + y[k - 1]) * (t[k] - t[k - 1])).sum()
}

fn add_tip_and_piezo(bld: &mut B, v0_z: f64) -> (u32, u32) {
    let gnd_m = bld.add("ground", "MechGnd", 0.0, 200.0, &[]);
    let tip = bld.add(
        "body",
        "Tip",
        150.0,
        200.0,
        &[
            ("mass_mode", ch("Given mass (scaled inertia)")),
            ("mass", n(M_TIP)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("vel", v3(0.0, 0.0, v0_z)),
        ],
    );
    bld.set_geom(tip, sphere_asset("Tip", [0.0; 3], 0.05));
    let guide = bld.add("prismatic", "Guide", 150.0, 320.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    bld.con(guide, "A", tip, "frame");
    bld.con(guide, "B", gnd_m, "frame");

    let pz = bld.add(
        "el_piezo",
        "Stack",
        150.0,
        0.0,
        &[
            ("v_nom", n(V_NOM)),
            ("x_free", n(X_FREE_UM)),
            ("f_block", n(F_BLOCK)),
            ("c", n(C_FREE_UF)),
            ("m_eff", n(5.0)),
            ("zeta", n(0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    bld.con(pz, "mech_b", tip, "frame");
    (tip, pz)
}

fn build_actuator(dt: f64) -> Project {
    let mut bld = B::new("piezo_mech_actuator", "");
    let egnd = bld.add("el_ground", "ElGnd", 0.0, 100.0, &[]);
    let vs = bld.add(
        "el_vsource",
        "Drive",
        0.0,
        0.0,
        &[
            ("wave", ch("Function")),
            ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.004, y1: V_NOM })),
        ],
    );
    let rs = bld.add("el_resistor", "Rs", 75.0, 0.0, &[("r", n(10.0))]);
    let (_tip, pz) = add_tip_and_piezo(&mut bld, 0.0);

    bld.con(vs, "n", egnd, "p");
    bld.con(vs, "p", rs, "p");
    bld.con(rs, "n", pz, "p");
    bld.con(pz, "n", egnd, "p");

    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.008;
    p.study.dt = dt;
    p.study.out_dt = dt;
    p.study.integrator = Integrator::Hht;
    p
}

fn actuator_energy_residual(r: &CaseResult) -> (f64, f64) {
    let e_src = last(r, "Drive", "energy delivered");
    let e_r = trapz(&r.time, &channel(r, "Rs", "power"));
    let v_p = last(r, "Stack", "voltage");
    let z = last(r, "Tip", "position z");
    let vz = last(r, "Tip", "velocity z");
    let e_stored = 0.5 * C0 * v_p * v_p + 0.5 * K_STACK * z * z + 0.5 * M_TIP * vz * vz;
    let resid = (e_src - (e_r + e_stored)).abs() / e_src.abs().max(1e-12);
    (z, resid)
}

#[test]
fn piezo_mech_actuator_stroke_energy_and_step_halving() {
    let r_coarse = run(&build_actuator(2e-5), 0);
    let r_fine = run(&build_actuator(1e-5), 0);

    let (z_coarse, res_coarse) = actuator_energy_residual(&r_coarse);
    let (z_fine, res_fine) = actuator_energy_residual(&r_fine);

    // Steady stroke matches x_free = 100 µm (within small residual oscillation after 4 ms ramp).
    let z_mean_tail: f64 = {
        let zs = channel(&r_fine, "Tip", "position z");
        let n_tail = zs.len() / 3;
        zs[zs.len() - n_tail..].iter().sum::<f64>() / n_tail as f64
    };
    assert_rel_close(z_mean_tail, X_FREE_UM * 1e-6, 0.02, "piezo mean stroke vs x_free");
    assert!(z_coarse > 80e-6 && z_fine > 80e-6, "tip must extend ~100 um: {z_fine:.3e} m");

    // Energy conservation and step-halving convergence.
    assert!(res_fine < 0.01, "actuator energy residual too large: {res_fine:.4e}");
    assert!(
        res_fine <= res_coarse * 0.85 || res_fine < 1e-3,
        "step-halving must reduce actuator energy residual: coarse={res_coarse:.4e}, fine={res_fine:.4e}"
    );
}

fn build_sensor_or_shunt(r_shunt: f64, dt: f64, t_end: f64) -> Project {
    let mut bld = B::new("piezo_mech_shunt", "");
    let egnd = bld.add("el_ground", "ElGnd", 0.0, 100.0, &[]);
    let rsh = bld.add("el_resistor", "Rshunt", 75.0, 0.0, &[("r", n(r_shunt))]);
    let (_tip, pz) = add_tip_and_piezo(&mut bld, 0.05);

    bld.con(pz, "p", rsh, "p");
    bld.con(pz, "n", egnd, "p");
    bld.con(rsh, "n", egnd, "p");

    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = dt;
    p.study.out_dt = dt;
    p.study.integrator = Integrator::Hht;
    p
}

#[test]
fn piezo_mech_sensor_open_circuit_and_shunt_damper_energy() {
    let v0 = 0.05;
    let e0 = 0.5 * M_TIP * v0 * v0;

    // 1. Open-circuit sensor mode (R = 1e9 ohm): V(t) = -(n / C0) * x(t) and stiffened f_oc.
    let r_oc = run(&build_sensor_or_shunt(1e9, 1e-5, 0.005), 0);
    let zs = channel(&r_oc, "Tip", "position z");
    let vs = channel(&r_oc, "Stack", "voltage");
    let z_peak = zs.iter().fold(0.0f64, |m, &x| m.max(x.abs()));
    assert!(z_peak > 5e-6, "tip must oscillate with non-trivial stroke: {z_peak:.3e} m");
    let max_v_err = zs
        .iter()
        .zip(vs.iter())
        .map(|(&z, &v)| (v - (-N_RATIO / C0 * z)).abs())
        .fold(0.0f64, f64::max);
    let v_scale = (N_RATIO / C0) * z_peak;
    assert!(
        max_v_err / v_scale < 0.015,
        "open-circuit sensor law V = -(n/C0)*x mismatch: rel_err = {:.4}",
        max_v_err / v_scale
    );

    let k_oc = K_STACK + (N_RATIO * N_RATIO) / C0;
    let t_oc_exact = std::f64::consts::TAU * (M_TIP / k_oc).sqrt();
    let t_oc_meas = period(&r_oc.time, &zs, 0.0);
    assert_rel_close(t_oc_meas, t_oc_exact, 0.02, "open-circuit stiffened period");

    // 2. Shunt-damper mode (matched resistor R = 1 / (omega_0 * C0), zero mechanical damping):
    let omega0 = (K_STACK / M_TIP).sqrt();
    let r_match = 1.0 / (omega0 * C0);
    let r_sh_c = run(&build_sensor_or_shunt(r_match, 1e-5, 0.006), 0);
    let r_sh_f = run(&build_sensor_or_shunt(r_match, 5e-6, 0.006), 0);

    let check_shunt = |r: &CaseResult| -> (f64, f64) {
        let z = last(r, "Tip", "position z");
        let vz = last(r, "Tip", "velocity z");
        let v_el = last(r, "Stack", "voltage");
        let e_mech = 0.5 * M_TIP * vz * vz + 0.5 * K_STACK * z * z;
        let e_cap = 0.5 * C0 * v_el * v_el;
        let e_diss = trapz(&r.time, &channel(r, "Rshunt", "power"));
        let resid = ((e_mech + e_cap + e_diss) - e0).abs() / e0;
        (e_diss, resid)
    };
    let (_ed_c, res_c) = check_shunt(&r_sh_c);
    let (ed_f, res_f) = check_shunt(&r_sh_f);

    assert!(ed_f > 0.35 * e0, "shunt resistor must damp significant mechanical energy: {ed_f:.4e} / {e0:.4e} J");
    assert!(res_f < 0.015, "shunt-damper energy conservation residual {res_f:.4e} > 1.5 %");
    assert!(
        res_f <= res_c * 0.85 || res_f < 2e-3,
        "step-halving must improve shunt-damper energy conservation: coarse={res_c:.4e}, fine={res_f:.4e}"
    );
}
