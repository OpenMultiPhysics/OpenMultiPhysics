//! Torque balance of a planetary gear set (example `shaft_planetary_torque_balance`) with t0 = ω_sun/ω_ring (carrier held)
//! = −2.5, the sun driven at 100 rad/s, the ring at 20 rad/s, and a −5 N·m load on the carrier. Willis:
//! ω_sun = t0·ω_ring + (1 − t0)·ω_carrier gives ω_carrier = 42.857 rad/s. The set transmits no net torque to the housing
//! and no net power: T_sun + T_ring + T_carrier = 0, T_sun·ω_sun + T_ring·ω_ring + T_carrier·ω_carrier = 0, and
//! T_ring = −t0·T_sun, T_carrier = −(1 − t0)·T_sun. The shafts run at constant speed, so the torques are those of the
//! constraint; tolerance 1e-6 relative (the constraint is solved to round-off in this linear problem) and 1e-9 of the
//! largest power term for the power sum.

use crate::common::*;

#[test]
fn planetary_gear_torque_and_power_balance() {
    let p = demo_id("shaft_planetary_torque_balance");
    let r = run(&p, 0);
    let t0 = -2.5;
    let (ws, wr) = (100.0, 20.0);
    let wc = (ws - t0 * wr) / (1.0 - t0);
    assert_rel_close(last(&r, "Carrier", "speed"), wc, 1e-6, "carrier speed (Willis)");
    let tc = last(&r, "Gear", "torque on carrier");
    let tr = last(&r, "Gear", "torque on ring");
    let ts = last(&r, "Gear", "torque on sun");
    assert_rel_close(tc, 5.0, 1e-4, "torque on the carrier balances the −5 N·m load");
    assert_rel_close(tr / ts, -t0, 1e-6, "T_ring / T_sun");
    assert_rel_close(tc / ts, -(1.0 - t0), 1e-6, "T_carrier / T_sun");
    close(ts + tr + tc, 0.0, 1e-9 * tc.abs(), "sum of the gear torques");
    let pw = ts * ws + tr * wr + tc * wc;
    close(pw, 0.0, 1e-9 * (tc * wc).abs(), "net power of the gear set");
    // the speed sources supply what the load takes
    assert_rel_close(
        last(&r, "SunDrive", "power") + last(&r, "RingDrive", "power"),
        5.0 * wc,
        1e-4,
        "source power against load power",
    );
}


// Merged from mechanics/planetary_reduction.rs
mod merged_planetary_reduction {
    // planetary reduction.

    use crate::common::*;

    #[test]
    fn planetary_reduction() {
        let r = run(&demo("Planetary gear"), 0);
        let carrier = channel(&r, "Carrier", "speed");
        let sun = channel(&r, "Sun", "speed");
        // ring held by the brake: ω_carrier = ω_sun / (1 − t0), t0 = −2.5
        let (wc, ws) = (*carrier.last().unwrap(), *sun.last().unwrap());
        assert!((wc - ws / 3.5).abs() < 1e-3 * ws, "{wc} vs {}", ws / 3.5);
    }
}
