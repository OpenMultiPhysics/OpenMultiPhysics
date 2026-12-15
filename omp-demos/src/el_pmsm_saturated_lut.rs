#![allow(unused_imports)]
use super::*;
use omp_core::mag::link::MachineLut;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Side-by-side linear vs. 2D nonlinear saturated `MachineLut` PMSM drive under identical FOC torque steps.
///
/// Both motors use the 2.2 kW / 400 V interior-magnet preset (`p = 3`, `R_s = 3.6 Ω`, `L_d = 36 mH`,
/// `L_q = 51 mH`, `ψ_f = 0.545 Wb`) with built-in frictionless rotor inertia `J = 0.08 kg·m²` (`b = 0`),
/// fed from a shared 540 V DC link through identical averaged 10 kHz SVPWM inverters and torque-mode
/// MTPA FOC controllers commanding a 20 N·m pulse from `t = 0.01 s` to `0.25 s` (`Δt = 0.24 s`), followed
/// by a zero-torque coast to `0.40 s`.
///
/// `MotorSat` consumes an inline 25×25 2D `MachineLut` (`id, iq ∈ [-12, 12] A`, step `1.0 A`) with
/// smooth magnetic saturation (`i_sat = 6.0 A`) and d-q cross-saturation (`k_cross = 0.035 Wb`):
///
///   ψ_d(i_d, i_q) = ψ_f + L_d·i_sat·tanh(i_d / i_sat) − k_cross·i_q² / (i_sat² + i_q²),
///   ψ_q(i_d, i_q) = L_q·i_sat·tanh(i_q / i_sat),
///   T_e(i_d, i_q) = 1.5·p·(ψ_d(i_d, i_q)·i_q − ψ_q(i_d, i_q)·i_d).
///
/// Analytic checks at the 20 N·m MTPA load plateau (peak stator voltage ≈ 139 V linear / 116 V saturated,
/// well inside the 296 V linear SVPWM limit):
/// - `MotorLin` (constant `L_d, L_q, ψ_f`): `i_d ≈ −1.61 A`, `i_q ≈ 7.81 A` (`|i| ≈ 7.97 A`),
///   `ψ_d ≈ 0.487 Wb`, `ψ_q ≈ 0.398 Wb`, `T_e = 20.00 N·m`, coasting speed `ω = T_e·Δt/J = 60.0 rad/s` (573 rpm).
/// - `MotorSat` (2D nonlinear `MachineLut`, zero-current `L_d0 ≈ 35.7 mH`, `L_q0 ≈ 50.5 mH`):
///   `i_d ≈ −1.60 A`, `i_q ≈ 7.82 A` (`|i| ≈ 7.98 A`); q-axis saturation compresses `ψ_q` to `0.264 Wb`
///   (−33.9 % vs. `L_q·i_q = 0.399 Wb`) and d-q cross-saturation lowers `ψ_d` to `0.467 Wb` (−0.020 Wb / −4.2 %).
///   Maxwell torque droops to `T_e ≈ 18.32 N·m` (−1.68 N·m, −8.4 %), and coasting speed drops to
///   `ω ≈ 55.0 rad/s` (525 rpm, −8.4 %).
/// - Mapped component losses (`ω_ref = 60 rad/s`, `α_core = 1.6`): during no-load coasting at `55.0 rad/s`,
///   stator core loss ≈ `15.6 W`, rotor loss ≈ `5.0 W`, winding AC loss ≈ `1.7 W`.
fn build_saturated_lut() -> String {
    let (pp, ld, lq, psif) = (3_i32, 0.036_f64, 0.051_f64, 0.545_f64);
    let (i_sat, k_cross) = (6.0_f64, 0.035_f64);
    let (w_ref, alpha_core) = (60.0_f64, 1.6_f64);
    let (p_core0, p_rot0, p_ac0) = (18.0_f64, 6.0_f64, 2.0_f64);

    let grid: Vec<f64> = (0..25).map(|k| -12.0 + 1.0 * k as f64).collect();
    let id_grid = grid.clone();
    let iq_grid = grid;
    let angles_rad = vec![0.0];

    let psi_d: Vec<Vec<Vec<f64>>> = id_grid
        .iter()
        .map(|&id| {
            iq_grid
                .iter()
                .map(|&iq| {
                    let pd = psif + ld * i_sat * (id / i_sat).tanh()
                        - k_cross * (iq * iq) / (i_sat * i_sat + iq * iq);
                    vec![pd]
                })
                .collect()
        })
        .collect();
    let psi_q: Vec<Vec<Vec<f64>>> = id_grid
        .iter()
        .map(|_| {
            iq_grid
                .iter()
                .map(|&iq| vec![lq * i_sat * (iq / i_sat).tanh()])
                .collect()
        })
        .collect();
    let torque: Vec<Vec<Vec<f64>>> = id_grid
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            iq_grid
                .iter()
                .enumerate()
                .map(|(j, &iq)| vec![1.5 * pp as f64 * (psi_d[i][j][0] * iq - psi_q[i][j][0] * id)])
                .collect()
        })
        .collect();

    let stator_core_loss_w: Vec<Vec<f64>> = id_grid
        .iter()
        .map(|&id| {
            iq_grid
                .iter()
                .map(|&iq| p_core0 + 0.40 * (id * id + iq * iq))
                .collect()
        })
        .collect();
    let rotor_loss_w: Vec<Vec<f64>> = id_grid
        .iter()
        .map(|&id| {
            iq_grid
                .iter()
                .map(|&iq| p_rot0 + 0.15 * (id * id + iq * iq))
                .collect()
        })
        .collect();
    let winding_ac_loss_w: Vec<Vec<f64>> = id_grid
        .iter()
        .map(|&id| {
            iq_grid
                .iter()
                .map(|&iq| p_ac0 + 0.35 * (id * id + iq * iq))
                .collect()
        })
        .collect();

    let lut = MachineLut {
        domain: "saturated_ipm_2d_lut".into(),
        pole_pairs: pp,
        angles_rad,
        id_grid,
        iq_grid,
        psi_d,
        psi_q,
        torque,
        stator_core_loss_w,
        rotor_loss_w,
        winding_ac_loss_w,
        loss_ref_speed_rad_s: w_ref,
        core_loss_speed_exp: alpha_core,
    };
    serde_json::to_string(&lut).expect("serialize PMSM MachineLut")
}

pub fn build() -> Project {
    let mut b = B::new(
        "PMSM nonlinear 2D flux-linkage LUT - linear versus saturated drive",
        "Side-by-side drive study comparing a constant-inductance 2.2 kW / 400 V interior-magnet PMSM (MotorLin: p = 3, R_s = 3.6 Ω, L_d = 36 mH, L_q = 51 mH, ψ_f = 0.545 Wb) against an identical machine equipped with a 2D nonlinear magnetic flux-linkage and loss MachineLut (MotorSat: q-axis and d-axis saturation with i_sat = 6 A plus d-q cross-saturation k_cross = 0.035 Wb). Both drives share a 540 V DC link and receive the same 20 N·m MTPA torque-mode FOC pulse from 0.01 s to 0.25 s (Δt = 0.24 s, frictionless inertia J = 0.08 kg·m²), then coast to 0.40 s.\n\n\
Analytic check (T_e = 1.5·p·(ψ_d(i_d, i_q)·i_q − ψ_q(i_d, i_q)·i_d)): at the 20 N·m MTPA command (i_d ≈ −1.61 A, i_q ≈ 7.81 A), MotorLin develops 20.00 N·m (ψ_d ≈ 0.487 Wb, ψ_q ≈ 0.398 Wb) and coasts at ω = T_e·Δt/J = 60.0 rad/s (573 rpm). On MotorSat, q-axis saturation lowers ψ_q to 0.264 Wb (−33.9 % vs. L_q·i_q) and cross-saturation lowers ψ_d to 0.467 Wb (−0.020 Wb / −4.2 %), cutting electromagnetic torque to ≈ 18.32 N·m (−8.4 %) and coasting speed to ≈ 55.0 rad/s (525 rpm). Overlay MotorLin and MotorSat torque, speed, and flux-linkage channels directly in Plots, and inspect MotorSat's component-resolved core, rotor, and AC winding loss channels.",
    );

    let vdc = b.add("el_vsource", "Vdc", 60.0, 220.0, &[("dc", n(540.0))]);
    let gnd = b.add("el_ground", "GND", 60.0, 360.0, &[]);

    let torque_pulse = FnSpec::Table {
        pts: vec![
            [0.0, 0.0],
            [0.01, 0.0],
            [0.0101, 20.0],
            [0.25, 20.0],
            [0.2501, 0.0],
            [0.40, 0.0],
        ],
    };

    // Upper branch: constant-parameter linear PMSM reference
    let foc_lin = b.add(
        "el_foc",
        "FOC_Lin",
        340.0,
        20.0,
        &[
            ("mode", ch("Torque")),
            ("ref", f(torque_pulse.clone())),
            ("alpha_c", n(400.0)),
            ("i_max", n(12.0)),
        ],
    );
    let inv_lin = b.add(
        "el_inverter3",
        "InvLin",
        240.0,
        140.0,
        &[("fsw", n(10e3)), ("vdc_nom", n(540.0))],
    );
    let mot_lin = b.add(
        "el_pmsm",
        "MotorLin",
        460.0,
        140.0,
        &[("j", n(0.08)), ("b", n(0.0))],
    );

    // Lower branch: nonlinear 2D saturated MachineLut PMSM
    let foc_sat = b.add(
        "el_foc",
        "FOC_Sat",
        340.0,
        260.0,
        &[
            ("mode", ch("Torque")),
            ("ref", f(torque_pulse)),
            ("alpha_c", n(400.0)),
            ("i_max", n(12.0)),
        ],
    );
    let inv_sat = b.add(
        "el_inverter3",
        "InvSat",
        240.0,
        360.0,
        &[("fsw", n(10e3)), ("vdc_nom", n(540.0))],
    );
    let mot_sat = b.add(
        "el_pmsm",
        "MotorSat",
        460.0,
        360.0,
        &[
            ("j", n(0.08)),
            ("b", n(0.0)),
            ("machine_lut", Value::Text(build_saturated_lut())),
        ],
    );

    // Shared DC bus
    b.con(vdc, "n", gnd, "p");
    b.con(vdc, "p", inv_lin, "dcp");
    b.con(inv_lin, "dcn", gnd, "p");
    b.con(vdc, "p", inv_sat, "dcp");
    b.con(inv_sat, "dcn", gnd, "p");

    // Linear drive connections
    b.con(inv_lin, "a", mot_lin, "a");
    b.con(inv_lin, "b", mot_lin, "b");
    b.con(inv_lin, "c", mot_lin, "c");
    b.con(foc_lin, "meas", mot_lin, "sense");
    b.con(foc_lin, "cmd", inv_lin, "cmd");

    // Saturated 2D LUT drive connections
    b.con(inv_sat, "a", mot_sat, "a");
    b.con(inv_sat, "b", mot_sat, "b");
    b.con(inv_sat, "c", mot_sat, "c");
    b.con(foc_sat, "meas", mot_sat, "sense");
    b.con(foc_sat, "cmd", inv_sat, "cmd");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.40;
    s.dt = 1e-4;
    s.out_dt = 2e-3;
    b.p
}
