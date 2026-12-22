//! Thermoelectric module with one heat interface open: the module conductance K keeps conducting between the wired
//! side and the open side, which sits at the ambient temperature of the circuit setup (25 °C = 298.15 K). With no
//! current (0 A source) there is no Peltier and no Joule heat, so a hot plate (C = 20 J/K, 398.15 K) on the hot side
//! cools as C·dT/dt = −K·(T − T_amb), K = 0.5 W/K: T(t) = 298.15 + 100·exp(−K·t/C) with τ = 40 s, and the heat
//! released at the hot side is Q_h = −K·(T_h − T_c). Without the conduction link (old code) the plate stays at 398.15 K.
//! Tolerance 0.2 K (0.2 % of the 100 K excursion): the thermal network integrates with a first-order scheme, dt/τ = 0.0025
//! (error ≈ 0.05 K); the cold side must stay at the ambient 298.15 K.

use crate::common::*;

#[test]
fn peltier_with_open_cold_side_conducts_to_ambient() {
    let (k, c, ta) = (0.5, 20.0, 298.15);
    let mut m = B::new("TEC open side", "");
    let src = m.add("el_isource", "Drive", 0.0, 0.0, &[("dc", n(0.0))]);
    let spec_row = ("el_peltier", "spec", "Module parameters (α, R, K)"); // the model receives exactly this row
    let tec = m.add(
        spec_row.0,
        "TEC",
        150.0,
        0.0,
        &[(spec_row.1, ch(spec_row.2)), ("alpha", n(0.05)), ("r", n(2.0)), ("k", n(k))],
    );
    let gnd = m.add("el_ground", "GND", 75.0, 120.0, &[]);
    let plate = m.add("th_mass", "HotPlate", 300.0, 120.0, &[("c", n(c)), ("T0", n(ta + 100.0))]);
    m.con(src, "p", tec, "p");
    m.con(src, "n", gnd, "p");
    m.con(tec, "n", gnd, "p");
    m.con(tec, "hot", plate, "node");
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 120.0;
    p.study.dt = 0.1;
    p.study.out_dt = 1.0;
    let r = run(&p, 0);
    let (th, tc, qh) = (
        channel(&r, "HotPlate", "temperature"),
        channel(&r, "TEC", "cold side temperature"),
        channel(&r, "TEC", "heat rejected Q_h"),
    );
    for q in 0..r.time.len() {
        let ex = ta + 100.0 * (-k * r.time[q] / c).exp();
        assert!((th[q] - ex).abs() < 0.2, "t = {}: plate {} K vs {ex} K", r.time[q], th[q]);
        assert!((tc[q] - ta).abs() < 1e-6, "cold side {} K vs ambient {ta} K", tc[q]);
        if q > 0 {
            let qx = -k * (th[q] - ta);
            assert!((qh[q] - qx).abs() < 0.01 * k * 100.0, "t = {}: Q_h {} W vs −K·ΔT = {qx} W", r.time[q], qh[q]);
        }
    }
}
