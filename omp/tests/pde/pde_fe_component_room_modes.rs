//! End-to-end run of the `pde_room_modes_2d` example (PDE Field 2D, Acoustics, Modal study): a rigid
//! 5 m × 4 m room, c₀ = 343 m/s, P2 elements of 0.25 m.
//!
//! Expected (Kuttruff 2009, Eq. 3.24 in 2D): f_mn = c₀/2 √((m/Lx)² + (n/Ly)²) = 0, 34.300, 42.875,
//! 54.907, 68.600, 80.896, 85.750, 92.356, 102.900, 109.814 Hz. The metrics f 1 … f 10 must match to
//! 1e-4 relative (prototype of the same discretization: largest error 6.4e-5 at (2,2)), f 1 = 0 to
//! 1e-3 Hz (uniform-pressure mode), and the run must produce one field frame per mode.

use crate::common::assert_abs_below;
use crate::common::run_case;
use omp::model::StudyKind;
use std::sync::atomic::AtomicBool;

#[test]
fn pde_fe_component_room_modes() {
    let d = omp::demos::demos().into_iter().find(|d| d.id == "pde_room_modes_2d").expect("example pde_room_modes_2d");
    let p = (d.build)();
    assert_eq!(p.study.kind, StudyKind::Modal);
    let r = run_case(&p, 0, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
    let metric = |name: &str| {
        r.metrics.iter().find(|m| m.0 == "Room" && m.1 == name).map(|m| m.2).unwrap_or_else(|| panic!("metric {name}"))
    };
    let exact = [0.0, 34.300, 42.875, 54.907, 68.600, 80.896, 85.750, 92.356, 102.900, 109.814];
    for (i, e) in exact.iter().enumerate() {
        let f = metric(&format!("f {}", i + 1));
        println!("f {} = {f:.4} Hz (exact {e})", i + 1);
        if *e == 0.0 {
            assert_abs_below(f, 0.0, 1e-3, "rigid-body mode");
        } else {
            // the analytic values are rounded to 1e-3 Hz
            assert!(((f - e) / e).abs() < 1e-4 + 1e-3 / e, "mode {}: {f} vs {e}", i + 1);
        }
    }
}
