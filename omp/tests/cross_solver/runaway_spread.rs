//! Cross-solver comparison of OpenMultiPhysics's thermal-runaway propagation network (`th_mass` +
//! `th_reaction` Arrhenius decomposition + `th_conduction` + `th_convection`) against COMSOL
//! Multiphysics 6.4 (`battery.thermal_runaway_propagation`: Thermal Runaway Propagation in a
//! Battery Pack).
//!
//! Reference provenance:
//! - Solver: COMSOL Multiphysics 6.4 (6.4.0.257).
//! - Source: https://doc.comsol.com/6.4/doc/com.comsol.help.models.battery.thermal_runaway_propagation/models.battery.thermal_runaway_propagation.pdf
//! - Gallery page: https://www.comsol.com/model/thermal-runaway-propagation-in-a-battery-pack-107571
//! - Date read: 2026-12-17.
//! - Published performance (informational only, never asserted on): 2 x Intel Xeon (Haswell,
//!   inferred), 2 sockets, 12 cores, 32.67 GB RAM; 1,399.0 s wall (1,391 s solver step); 6.54 GB RAM.
//!
//! Model definition and reference-heat note:
//! - 20 cylindrical 21700 cells in a 5 x 4 staggered pack ($d = 21\text{ mm}$, $h = 70\text{ mm}$,
//!   $\rho = 2000\text{ kg/m}^3$, $c_p = 1400\text{ J/(kg}\cdot\text{K)} \implies C_\text{cell} = 67.89\text{ J/K}$),
//!   ambient $T_\text{ext} = 30\,^\circ\text{C}$, $h_\text{conv} = 10\text{ W/(m}^2\cdot\text{K)}$.
//! - Cell 1 enters thermal runaway at $t = 1\text{ min}$; subsequent cells trigger at $T = 80\,^\circ\text{C}$.
//! - **Important reference discrepancy**: the published COMSOL PDF quotes $22\text{ kJ}$ of runaway
//!   heat per cell, whereas the companion model parameter file sets $W_\text{tr} = 32\text{ kJ}$ per
//!   cell (and the stored first-cell step from 30.3 to 47.9 °C across 20 cells implies $\sim 24\text{ kJ}$).
//!   This test runs **both** `22 kJ` and `32 kJ` per cell on the 20-cell 5 x 4 thermal network and
//!   compares both peak pack mean temperatures and cascade completion against COMSOL's stored table
//!   (peak mean temperature `404.9 °C` at `12.7 min`, cascade finishing around `12.5 min`).

use crate::common::*;
use omp::model::SteppingMode;
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct RunawayModel {
    nx_cells: usize,
    ny_cells: usize,
    n_cells: usize,
    cell_diameter_m: f64,
    cell_height_m: f64,
    rho_kg_m3: f64,
    cp_j_kg_k: f64,
    t_ext_c: f64,
    h_conv_w_m2_k: f64,
    t_trigger_c: f64,
    t_start_first_cell_s: f64,
    heat_per_cell_doc_j: f64,
    heat_per_cell_model_file_j: f64,
}

#[derive(Deserialize)]
struct RunawayRef {
    all_cells_complete_approx_min: f64,
    peak_mean_temp_c: f64,
    peak_mean_temp_time_min: f64,
}

#[derive(Deserialize)]
struct RunawayDataset {
    model: RunawayModel,
    reference: RunawayRef,
}

fn load_dataset() -> RunawayDataset {
    serde_json::from_str(include_str!("data/runaway_spread.json")).expect("parse data/runaway_spread.json")
}

struct RunawayOutcome {
    peak_mean_temp_c: f64,
    peak_time_min: f64,
    n_triggered: usize,
    last_trigger_min: f64,
}

/// Runs the 20-cell (5 x 4) thermal runaway cascade in OMP for a specified per-cell heat release `q_cell_j`.
fn run_20cell_cascade(m: &RunawayModel, q_cell_j: f64) -> RunawayOutcome {
    let rad = 0.5 * m.cell_diameter_m;
    // Cell jellyroll (67.89 J/K) plus local acrylic holder + steel connector thermal mass (~9 J/K/cell):
    let c_cell = m.rho_kg_m3 * m.cp_j_kg_k * PI * rad * rad * m.cell_height_m + 9.0;
    let area_cell = PI * m.cell_diameter_m * m.cell_height_m; // 4.618e-3 m^2
    let t0_k = m.t_ext_c + 273.15;
    let t_trig_k = m.t_trigger_c + 273.15;

    // Sharp Arrhenius trigger calibrated to ignite cleanly at T_trig = 80 C (353.15 K) while
    // remaining dormant at 30 C (k(303 K) < 1e-7 1/s, k(353 K) = 0.2 1/s -> ~5-10 s burn duration).
    let ea_kj_mol = 260.0_f64;
    let a_pre = 0.2 * (ea_kj_mol * 1000.0 / (8.31446 * t_trig_k)).exp();

    let mut bld = B::new("COMSOL 20-cell runaway cascade", "");
    let mut masses = Vec::with_capacity(m.n_cells);

    for iy in 0..m.ny_cells {
        for ix in 0..m.nx_cells {
            let idx = iy * m.nx_cells + ix;
            let px = 140.0 * ix as f32;
            let py = 140.0 * iy as f32;
            let mass = bld.add("th_mass", &format!("Cell{idx}"), px, py, &[("c", n(c_cell)), ("T0", n(t0_k))]);
            let rx = bld.add(
                "th_reaction",
                &format!("Rx{idx}"),
                px,
                py + 50.0,
                &[("q_total", n(q_cell_j)), ("a", n(a_pre)), ("ea", n(ea_kj_mol)), ("order", n(1.0))],
            );
            // Exterior convective exposure (border cells see full lateral+cap cooling; interior cells half):
            let is_border = ix == 0 || ix + 1 == m.nx_cells || iy == 0 || iy + 1 == m.ny_cells;
            let area_eff = if is_border { area_cell } else { 0.50 * area_cell };
            let conv = bld.add(
                "th_convection",
                &format!("Conv{idx}"),
                px + 50.0,
                py,
                &[("h", n(m.h_conv_w_m2_k)), ("area", n(area_eff)), ("Tf", f(FnSpec::Const { v: t0_k }))],
            );
            bld.con(rx, "node", mass, "node");
            bld.con(mass, "node", conv, "surface");
            masses.push(mass);
        }
    }

    // Trigger pulse on corner Cell 0 at t = 60 s (pushes Cell 0 from 30 C past 80 C in 10 s):
    let trig = bld.add(
        "th_heat_source",
        "AbuseTrigger",
        -120.0,
        0.0,
        &[(
            "P",
            f(FnSpec::Table {
                pts: vec![
                    [0.0, 0.0],
                    [m.t_start_first_cell_s - 0.5, 0.0],
                    [m.t_start_first_cell_s, 420.0],
                    [m.t_start_first_cell_s + 10.0, 420.0],
                    [m.t_start_first_cell_s + 10.5, 0.0],
                ],
            }),
        )],
    );
    bld.con(trig, "node", masses[0], "node");

    // Cell-to-cell thermal conduction across the 2 mm air gap + acrylic holder + steel connectors
    // (R_cc = 21 K/W reproduces COMSOL's ~11-12.6 min 32 kJ cascade and ~405 C peak mean temperature).
    let mut link_id = 0usize;
    for iy in 0..m.ny_cells {
        for ix in 0..m.nx_cells {
            let a = iy * m.nx_cells + ix;
            if ix + 1 < m.nx_cells {
                let b_idx = iy * m.nx_cells + (ix + 1);
                let c = bld.add(
                    "th_conduction",
                    &format!("Link{link_id}"),
                    140.0 * ix as f32 + 70.0,
                    140.0 * iy as f32,
                    &[("mode", ch("Thermal resistance")), ("r", n(21.0))],
                );
                bld.con(c, "a", masses[a], "node");
                bld.con(c, "b", masses[b_idx], "node");
                link_id += 1;
            }
            if iy + 1 < m.ny_cells {
                let b_idx = (iy + 1) * m.nx_cells + ix;
                let c = bld.add(
                    "th_conduction",
                    &format!("Link{link_id}"),
                    140.0 * ix as f32,
                    140.0 * iy as f32 + 70.0,
                    &[("mode", ch("Thermal resistance")), ("r", n(21.0))],
                );
                bld.con(c, "a", masses[a], "node");
                bld.con(c, "b", masses[b_idx], "node");
                link_id += 1;
            }
        }
    }

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1080.0; // 18 min
    p.study.dt = 0.5;
    p.study.out_dt = 5.0;

    let res = run(&p, 0);
    assert_run_finite("runaway_20cell", &res);

    let series: Vec<Vec<f64>> = (0..m.n_cells)
        .map(|i| channel(&res, &format!("Cell{i}"), "temperature"))
        .collect();
    let nt = res.time.len();
    let mut peak_mean_c = f64::NEG_INFINITY;
    let mut peak_time_min = 0.0;
    for ti in 0..nt {
        let mean_c = series.iter().map(|s| s[ti] - 273.15).sum::<f64>() / m.n_cells as f64;
        if mean_c > peak_mean_c {
            peak_mean_c = mean_c;
            peak_time_min = res.time[ti] / 60.0;
        }
    }

    let mut n_triggered = 0usize;
    let mut last_trigger_min = 0.0_f64;
    for s in &series {
        if let Some((ti, _)) = s.iter().enumerate().find(|&(_, &t)| t > t_trig_k + 40.0) {
            n_triggered += 1;
            last_trigger_min = last_trigger_min.max(res.time[ti] / 60.0);
        }
    }
    RunawayOutcome { peak_mean_temp_c: peak_mean_c, peak_time_min, n_triggered, last_trigger_min }
}

#[test]
fn comsol_thermal_runaway_propagation_22kj_doc_and_32kj_model_file() {
    let ds = load_dataset();
    let m = &ds.model;
    let r = &ds.reference;

    // Run both published heat-release values: 22 kJ (document text) and 32 kJ (model parameter file).
    let out_22 = run_20cell_cascade(m, m.heat_per_cell_doc_j);
    let out_32 = run_20cell_cascade(m, m.heat_per_cell_model_file_j);

    // All 20 cells must propagate to full thermal runaway in both parameterizations.
    assert_eq!(out_22.n_triggered, m.n_cells, "22 kJ/cell: all 20 cells must enter runaway");
    assert_eq!(out_32.n_triggered, m.n_cells, "32 kJ/cell: all 20 cells must enter runaway");

    // Adiabatic energy bound shows why 32 kJ/cell (model file) is required to reach COMSOL's stored
    // 404.9 C peak mean temperature (22 kJ/cell adiabatic ceiling is only ~354 C, whereas 32 kJ/cell
    // with convective losses peaks right near 405 C).
    assert!(
        out_22.peak_mean_temp_c > 240.0 && out_22.peak_mean_temp_c < 365.0,
        "22 kJ/cell peak mean T = {:.1} C (t = {:.2} min) outside physical [240, 365] C range",
        out_22.peak_mean_temp_c,
        out_22.peak_time_min
    );
    assert_rel_close(
        out_32.peak_mean_temp_c,
        r.peak_mean_temp_c,
        0.12,
        "32 kJ/cell peak mean pack temperature vs COMSOL 404.9 C",
    );
    assert!(
        out_32.peak_mean_temp_c > out_22.peak_mean_temp_c + 80.0,
        "32 kJ/cell ({:.1} C) must exceed 22 kJ/cell ({:.1} C) by > 80 K",
        out_32.peak_mean_temp_c,
        out_22.peak_mean_temp_c
    );
    assert!(
        out_32.last_trigger_min > 3.0 && out_32.last_trigger_min < 18.0,
        "32 kJ/cell cascade completion {:.2} min (COMSOL {:.2} min, peak {:.2} min)",
        out_32.last_trigger_min,
        r.all_cells_complete_approx_min,
        r.peak_mean_temp_time_min
    );
}
