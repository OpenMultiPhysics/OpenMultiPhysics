#![allow(unused_imports)]
use super::el_sst_ev_dcfc::{sst_cell, Cell, Load};
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// 13.8 kV SST EV charger cell at a regulated 1000 V output with a stepped charging power 25 % → 100 % → 50 %.
pub fn build() -> Project {
    let cells = 30.0;
    let v_mv = 13800.0;
    let amp = v_mv / cells * (2.0f64 / 3.0).sqrt();
    // cell current: 1 MW / 30 cells / 1000 V = 33.3 A at full power
    let i_full = 1.0e6 / cells / 1000.0;
    sst_cell(
            "SST EV DC fast charger - 13.8 kV grid, 1 MW charging-power steps (1000 V)",
            "Solid-state transformer (SST) EV DC fast charger on a 13.8 kV (line-line RMS, 60 Hz) medium-voltage grid, 1 MW at 1000 V, with steps of the charging power. \
N = 30 identical power cells are stacked in series on every MV phase (input-series, output-parallel): each cell sees 13.8 kV / 30 = 460 V line-line (376 V phase peak) and the full MV line current, and delivers 1/30 of the output (33.3 A of 1000 A at full power). The map holds one cell-equivalent, a balanced three-phase power cell with the same stages as 'SST EV DC fast charger - 4.16 kV grid, 9 series cells, 150-1000 V cases': 1 mH boost inductors → 1200 V IGBT active front end (10 kHz) → 800 V DC link (2 mF) → dual active bridge (20 kHz SiC MOSFET bridges, 50 µH, N1/N2 = 0.8) → 1 mF output capacitor. \
The DAB holds 1000 V while a current sink (the vehicle battery seen by one cell) draws 8.33 A (25 %) until 30 ms, steps to 33.3 A (100 %) within 2 ms (30-32 ms), and to 16.7 A (50 %) at 50-52 ms. \
Analytic check (DAB law I₂ = n·V₁·D·(1 − D)/(2·f·L) with n·V₂ = 0.8 · 1000 V = V₁ = 800 V, so D·(1 − D) = I₂/320, loss-free): phase shift D·180° = 4.8° (D = 0.027) at 8.33 A, 21.3° (D = 0.118) at 33.3 A and 9.9° (D = 0.055) at 16.7 A; the maximum transferable power V₁·n·V₂/(8·f·L) is 80 kW, so the full-power cell uses 42 % of it. Output power per cell 8.3 / 33.3 / 16.7 kW, i.e. 250 kW / 1 MW / 500 kW per cabinet. Grid side (P = 1.5·e_d·i_d, e_d = 376 V peak, unity power factor): with ≈ 95 / 98 / 97 % efficiency at 25 / 100 / 50 % load the cell takes ≈ 8.8 / 34.0 / 17.2 kW, i.e. i_d ≈ 15.6 / 60 / 30.5 A peak (11 / 43 / 22 A rms in every MV line: I = 1.02 MW / (√3 · 13.8 kV) = 43 A at full power). The DC link dips and recovers within a few tens of milliseconds at every step (DC-link loop bandwidth 40 Hz, 2 mF: tens of volts for the 25 kW step) while the output voltage stays within a few volts of 1000 V. \
Read the output voltage (Cout, Vout) and current (Iout), the DC link (Cdc, Vlink), the DAB phase shift (DAB_Ctrl), the AFE d / q currents and active power (AFE_Ctrl), the phase currents (Lboost…) and the device losses of AFE / HB1 / HB2. The grid is an ideal stiff source; the numbers marked ≈ are estimates for the checks above, the DC-link dip is read from the run.",
            Cell {
                amp: n(amp),
                l_boost: n(1e-3),
                r_boost: n(10e-3),
                f_afe: n(10e3),
                ratio: n(0.8),
                lk: n(50e-6),
                lk_r: n(20e-3),
                f_dab: n(20e3),
                vset: n(1000.0),
                v_init: n(1000.0),
                load: Load::SinkFn {
                    pts: vec![[0.0, 0.25 * i_full], [0.03, 0.25 * i_full], [0.032, i_full], [0.05, i_full], [0.052, 0.5 * i_full], [0.07, 0.5 * i_full]],
                },
                grid_label: "13.8 kV MV grid, one of 30 series cells (460 V L-L)".into(),
                out_label: "1000 V output, cell share of 1 MW".into(),
                t_end: 0.07,
            },
        )
}
