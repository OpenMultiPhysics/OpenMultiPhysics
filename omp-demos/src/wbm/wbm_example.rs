//! Pulsating sphere swept over frequency (100 Hz to 1 kHz) at two field points, built on the model map from acoustic
//! components. The original WBM application example has an exact reference solution.
#![allow(unused_imports)]
use super::*;
use omp_core::model::{Project, Value};

pub fn build() -> Project {
    let sphere = super::ac_part_geom(
        "ac_obstacle",
        "Pulsating sphere",
        vec![("bc", ch("Normal velocity (vibrating)")), ("vn", n(1e-3))],
        sphere_asset("Pulsating sphere", [0.0; 3], 0.2),
    );
    let mut p = super::wbm_map("pulsating_sphere", super::ac_dom3(0.0), vec![sphere]);
    p.name = "WBM acoustic model sweep".into();
    p.description = "A sphere (radius 0.2 m) whose surface vibrates uniformly with 1 mm/s: a monopole radiator with an exact reference solution. The acoustic components (fluid domain, obstacle with a normal-velocity condition, microphones) are wired to the Acoustics (WBM) analysis, which sweeps the model over 100 Hz to 1 kHz; the SPL at (1, 0, 0) and (0, 0, 2) is the result. Change the obstacle, add walls, sources or a plane wave to build other models, or choose the 'WBM example model' analysis mode for the examples of the original WBM application. Check: the exact monopole field |p| = rho c v (ka / sqrt(1 + (ka)^2)) (a / r) (a = 0.2 m, v = 1 mm/s, rho = 1.225, c = 340 m/s) gives SPL = 60.18 dB at (1, 0, 0) and 54.16 dB at (0, 0, 2) at 100 Hz, rising to 69.07 dB / 63.05 dB at 1 kHz (run: 60.181 / 54.160 dB and 69.075 / 63.055 dB).".into();
    // microphones of the sweep and the truncation factor of this example
    let mic = p.components.iter().find(|c| c.kind == "ac_mic").map(|c| c.id);
    if let Some(id) = mic {
        p.set(id, "layout", ch("Point list"));
        p.set(id, "points", Value::Text("1 0 0; 0 0 2".into()));
    }
    let ac = p.components.iter().find(|c| c.kind == "wbm_acoustics").map(|c| c.id);
    if let Some(id) = ac {
        p.set(id, "n_trunc", n(1.5));
    }
    super::acoustic_sweep(&mut p, 100.0, 1000.0, 10);
    p
}
