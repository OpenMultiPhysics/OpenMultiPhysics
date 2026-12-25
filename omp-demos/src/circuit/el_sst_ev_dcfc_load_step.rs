use super::el_sst_ev_dcfc::{sst_cell, Cell, Load};
use crate::prelude::*;

/// 13.8 kV SST EV charger cell at a regulated 1000 V output with a stepped charging power 25 % → 100 % → 50 %.
///
/// DAB law I2 = n V1 D (1 - D) / (2 f L) with n V2 = 0.8 * 1000 V = V1 = 800 V, so D (1 - D) = I2 / 320 (loss-free):
/// phase shift D * 180 deg: D = 0.027 (4.8 deg) at 8.33 A, 0.118 (21.3 deg) at 33.3 A, 0.055 (9.9 deg) at 16.7 A. The maximum transferable
/// power V1 n V2 / (8 f L) is 80 kW. Grid side (P = 1.5 e_d i_d, e_d = 376 V peak, unity power factor):
/// i_d ~ 15.6 / 60 / 30.5 A peak (11 / 43 / 22 A rms; I = 1.02 MW / (sqrt(3) 13.8 kV) = 43 A at full power).
pub fn build() -> Project {
    let cells = 30.0;
    let v_mv = 13800.0;
    let amp = v_mv / cells * (2.0f64 / 3.0).sqrt();
    // cell current: 1 MW / 30 cells / 1000 V = 33.3 A at full power
    let i_full = 1.0e6 / cells / 1000.0;
    sst_cell(
            "SST EV DC fast charger - 13.8 kV grid, 1 MW charging-power steps (1000 V)",
            "How far does the DC link move when a 1 MW charger steps its charging power? In the run it dips to 775 V at the step from 25 % to 100 % and rises to 816 V at the step down to 50 %, while the output stays between 994 and 1005 V.\n\n\
Model: a solid-state transformer charger on a 13.8 kV (line-line RMS, 60 Hz) grid, 1 MW at 1000 V. N = 30 identical cells are in series on every phase (460 V line-line, 376 V phase peak per cell, full line current), each delivering 1/30 of the output (33.3 A of 1000 A at full power). The map holds one cell-equivalent with the stages of 'SST EV DC fast charger - 4.16 kV grid, 9 series cells, 150-1000 V cases': 1 mH boost inductors → 1200 V IGBT active front end (10 kHz) → 800 V DC link (2 mF) → dual active bridge (20 kHz SiC, 50 µH, N1/N2 = 0.8) → 1 mF output capacitor.\n\n\
Load: the dual active bridge holds 1000 V while a current sink (the vehicle battery seen by one cell) draws 8.33 A (25 %) until 30 ms, steps to 33.3 A (100 %) within 2 ms (30-32 ms), and to 16.7 A (50 %) at 50-52 ms.\n\n\
Checks: loss-free phase shift 4.8° at 8.33 A, 21.3° at 33.3 A and 9.9° at 16.7 A; full power uses 42 % of the maximum transferable 80 kW. Output 8.3 / 33.3 / 16.7 kW per cell, i.e. 250 kW / 1 MW / 500 kW per cabinet. With ≈ 95 / 98 / 97 % efficiency at 25 / 100 / 50 % load the cell takes ≈ 8.8 / 34.0 / 17.2 kW: 11 / 43 / 22 A rms in every MV line.\n\n\
Step response: the DC link dips and recovers within a few tens of milliseconds (DC-link loop bandwidth 40 Hz, 2 mF: to 775 V at the 25 kW step up and to 816 V at the step down) while the output stays within a few volts of 1000 V. Read Cout, Vout and Iout, Cdc and Vlink, the DAB_Ctrl phase shift, the AFE_Ctrl d / q currents and active power, the phase currents (Lboost…) and the losses of AFE / HB1 / HB2.\n\n\
Limits: the grid is an ideal stiff source; the numbers marked ≈ are estimates for the checks, the DC-link dip is read from the run.",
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
