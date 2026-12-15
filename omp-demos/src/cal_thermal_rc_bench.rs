#![allow(unused_imports)]
use super::*;
use omp_core::materials::{TableAsset, TableExtrap, TableInterp};
use omp_core::model::{CaseParam, FnSpec, Project, StudyKind, Value};

/// Hidden truth of the synthetic measurement: thermal resistance [K/W] and heat capacity [J/K].
const R_TRUE: f64 = 0.8;
const C_TRUE: f64 = 45.0;
const POWER: f64 = 50.0;
const T_AMB: f64 = 298.15;

/// Deterministic uniform noise in [-1, 1) (64-bit LCG), so that the shipped measurement is reproducible.
fn noise(state: &mut u64) -> f64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// Calibration bench on a lumped thermal model: a 50 W heater warms a thermal mass that leaks to a 25 °C ambient through a thermal resistance.
pub fn build() -> Project {
    let mut b = B::new(
        "Calibration bench - thermal RC fitted to a measured temperature record",
        "Guided calibration of a lumped thermal model against a measurement. A 50 W heater warms a thermal mass 'Chip' (heat capacity [c_th]) that leaks to a 25 °C ambient through a thermal resistance [r_th]. The 'measured' chip temperature (table meas_Chip_temperature: 181 samples at 1 Hz, noise ±0.08 K, generated from hidden values R = 0.8 K/W, C = 45 J/K) ships with the model as a project table; the case parameters start from a wrong guess (r_th = 0.5 K/W, c_th = 30 J/K). Analytic response: T(t) = T_amb + P·R·(1 − exp(−t/(R·C))), final value 338.15 K, time constant R·C = 36 s. Workflow: run the model once (the first curve is the wrong guess), then run the calibration bench (`omp-cli calibrate`, MCP calibrate_model, or opt::calibrate::guide_setup + calibrate_project on the tables): measured channel 'meas_Chip_temperature' maps to Chip.temperature, r_th and c_th are fitted (Nelder-Mead start, L-BFGS-B polish, on the normalized RMS error); the fit recovers R = 0.800 K/W and C = 45.0 J/K within about 1 % with 95 % confidence intervals from the Jacobian, and the normalized RMS error drops to the noise level (≈ 1 % of the 40 K rise). Apply the result to the case parameters and run again to overlay model and measurement.",
    );
    let q = b.add("th_heat_source", "Heater", 60.0, 140.0, &[("P", f(FnSpec::Const { v: POWER }))]);
    let chip = b.add("th_mass", "Chip", 260.0, 140.0, &[("c", Value::Param("c_th".into())), ("T0", n(T_AMB))]);
    let leak = b.add("th_conduction", "Leak", 460.0, 140.0, &[("mode", ch("Thermal resistance")), ("r", Value::Param("r_th".into()))]);
    let amb = b.add("th_temperature", "Ambient", 660.0, 140.0, &[("T", f(FnSpec::Const { v: T_AMB }))]);
    b.con(q, "node", chip, "node");
    b.con(chip, "node", leak, "a");
    b.con(leak, "b", amb, "node");
    b.p.cases.params = vec![
        CaseParam { name: "r_th".into(), unit: "K/W".into(), description: "thermal resistance chip to ambient (to be calibrated; truth 0.8)".into(), values: vec![0.5] },
        CaseParam { name: "c_th".into(), unit: "J/K".into(), description: "heat capacity of the chip (to be calibrated; truth 45)".into(), values: vec![30.0] },
    ];
    // the synthetic measurement
    let mut state = 0x5EED_CAFE_u64;
    let t: Vec<f64> = (0..=180).map(|k| k as f64).collect();
    let y: Vec<f64> = t.iter().map(|&tt| T_AMB + POWER * R_TRUE * (1.0 - (-tt / (R_TRUE * C_TRUE)).exp()) + 0.08 * noise(&mut state)).collect();
    if let Ok(mut tbl) = TableAsset::new_1d("meas_Chip_temperature", "time", "s", t, y, "K", TableInterp::Linear, TableExtrap::Clamp) {
        tbl.description = "synthetic measurement of the chip temperature (R = 0.8 K/W, C = 45 J/K, noise +-0.08 K)".into();
        b.p.tables.push(tbl);
    }
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 180.0;
    s.dt = 0.1;
    s.out_dt = 1.0;
    b.p
}
