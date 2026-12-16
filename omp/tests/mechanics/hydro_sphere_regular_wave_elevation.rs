//! Floating sphere in regular waves (Chrono::FSI-TDPF, HydroChrono sphere data): the wave elevation at the body is the
//! Airy wave of height 5 m and period 5 s (amplitude 2.5 m), and the heave of the sphere oscillates at the wave period
//! about its initial position once the start-up transient has decayed. Skipped when Chrono was built without
//! Chrono::FSI-TDPF.

use crate::common::*;

#[test]
fn sphere_in_regular_waves_follows_the_wave_period() {
    if !omp::chrono::tdpf_available() {
        eprintln!(
            "skipped: Chrono was built without Chrono::FSI-TDPF (reconfigure Chrono with -DCH_ENABLE_MODULE_FSI=ON -DCH_ENABLE_MODULE_FSI_TDPF=ON)"
        );
        return;
    }
    let p = demo_id("hydro_sphere_regular_waves");
    let r = run(&p, 0);
    let t = &r.time;
    let eta = channel(&r, "Waves", "wave elevation");
    let heave = channel(&r, "Waves", "heave");
    // steady part: after the 10 s ramp and the transient
    let late: Vec<f64> = t.iter().zip(&eta).filter(|(ti, _)| **ti > 25.0).map(|(_, e)| *e).collect();
    let amp = late.iter().cloned().fold(0.0f64, |a, e| a.max(e.abs()));
    assert!((amp - 2.5).abs() < 0.05, "wave elevation amplitude {amp} vs H/2 = 2.5 m");
    assert!((period(t, &eta, 25.0) - 5.0).abs() < 0.05, "wave period {}", period(t, &eta, 25.0));
    assert!((period(t, &heave, 25.0) - 5.0).abs() < 0.15, "heave period {}", period(t, &heave, 25.0));
    let fz = channel(&r, "Waves", "hydro force z");
    assert!(fz.iter().any(|f| f.abs() > 1e3), "no hydrodynamic force was applied");
}
