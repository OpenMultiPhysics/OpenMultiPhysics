//! Spark timing sweep of the `gas_spark_sweep` example (single cylinder, port-injected CH4, 3000 rpm, φ = 1, six cases of
//! spark advance 0, 10, ..., 50° BTDC): the timing chain spark plug -> flame development -> burn angle, and the classic
//! spark-timing trends of a spark-ignition engine (Heywood, Internal Combustion Engine Fundamentals, ch. 9).
//!
//! References and tolerances:
//! * The 'spark advance' metric is the case value (exact).
//! * The ignition delay and the burn duration of the model do not depend on the spark time, so the 50 % burn angle
//!   moves one for one with the advance: CA50(adv) − CA50(adv + 10°) = 10° (the spark-timing sweeps in Heywood, ch. 9, show the same
//!   proportionality at constant speed and load). The crank-angle resolution of the metric is 0.36° (one 20 μs
//!   step) and the burn depends slightly on the pressure history; tolerance ±1° for each 10° step (observed 9.7° to 10.1°).
//! * Peak cylinder pressure rises monotonically with the advance (more of the charge burns before TDC, compressed by the
//!   piston) and the angle of the peak moves towards TDC (Heywood, ch. 9): strictly monotonic over the six cases (observed
//!   32 -> 103 bar and 37.4° -> 0°).
//! * Net IMEP has an interior maximum (maximum brake torque, MBT): late burning (little expansion work) and early
//!   burning (compression work against the flame) both lose torque. The maximum is not at either end and both ends lie
//!   at least 10 % below it (observed 9.8 and 9.6 bar against 11.7 bar). With a parabola through the best case and its
//!   neighbours the MBT advance has a CA50 of 8° – 10° after TDC for a typical engine (Heywood, ch. 9, the textbook value
//!   quoted in the example description); the window 5° – 13° is used (observed 6.7°) as the Wiebe law of the model is a
//!   fit, not a measured burn.

use crate::common::*;

const ADV: [f64; 6] = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0];

#[test]
fn spark_advance_moves_ca50_one_for_one_and_imep_peaks_at_mbt() {
    let p = demo_id("gas_spark_sweep");
    let mut ca50 = vec![];
    let mut pk = vec![];
    let mut apk = vec![];
    let mut imep = vec![];
    for (c, adv) in ADV.iter().enumerate() {
        let r = run(&p, c);
        assert!(
            (metric(&r, "Cylinder1", "spark advance (final)") - adv).abs() < 1e-9,
            "case {c}: spark advance metric {}",
            metric(&r, "Cylinder1", "spark advance (final)")
        );
        assert!(metric(&r, "Cylinder1", "misfires") < 0.5, "case {c}: misfires");
        ca50.push(metric(&r, "Cylinder1", "CA50"));
        pk.push(metric(&r, "Cylinder1", "peak pressure"));
        apk.push(metric(&r, "Cylinder1", "angle of peak pressure"));
        imep.push(metric(&r, "Cylinder1", "IMEP (net, last cycle)"));
    }
    for k in 0..5 {
        let shift = ca50[k] - ca50[k + 1];
        assert!(
            (shift - 10.0).abs() < 1.0,
            "CA50 {}° -> {}° for the advance {}° -> {}°: shift {shift}° vs 10°",
            ca50[k],
            ca50[k + 1],
            ADV[k],
            ADV[k + 1]
        );
        assert!(
            pk[k + 1] > pk[k],
            "peak pressure {} bar -> {} bar not rising with the advance {}° -> {}°",
            pk[k],
            pk[k + 1],
            ADV[k],
            ADV[k + 1]
        );
        assert!(apk[k + 1] < apk[k], "angle of peak pressure {}° -> {}° not moving towards TDC", apk[k], apk[k + 1]);
    }
    // MBT: interior maximum of the IMEP
    let best = (0..6).fold(0, |b, k| if imep[k] > imep[b] { k } else { b });
    assert!(best > 0 && best < 5, "IMEP maximum at the end of the sweep: {imep:?}");
    assert!(
        imep[0] < 0.9 * imep[best] && imep[5] < 0.9 * imep[best],
        "IMEP at the ends {} and {} bar vs maximum {} bar",
        imep[0],
        imep[5],
        imep[best]
    );
    // parabola through the best case and its neighbours: MBT advance and its CA50
    let (y0, y1, y2) = (imep[best - 1], imep[best], imep[best + 1]);
    let h = ADV[1] - ADV[0];
    let d1 = (y2 - y0) / (2.0 * h);
    let d2 = (y2 - 2.0 * y1 + y0) / (h * h);
    assert!(d2 < 0.0, "IMEP is not concave around its maximum");
    let adv_mbt = ADV[best] - d1 / d2;
    // CA50 at the MBT advance, linear between the cases around it
    let (lo, hi) = if adv_mbt < ADV[best] { (best - 1, best) } else { (best, best + 1) };
    let ca50_mbt = ca50[lo] + (adv_mbt - ADV[lo]) / h * (ca50[hi] - ca50[lo]);
    assert!(adv_mbt > ADV[best - 1] && adv_mbt < ADV[best + 1], "MBT advance {adv_mbt}° outside the bracket");
    assert!(
        ca50_mbt > 5.0 && ca50_mbt < 13.0,
        "CA50 at MBT ({adv_mbt:.1}° BTDC) is {ca50_mbt:.1}° ATDC, textbook 8° - 10° (IMEP {imep:?})"
    );
}
