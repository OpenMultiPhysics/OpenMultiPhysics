//! Fuel–air Otto cycle in a closed adiabatic engine cylinder (valves shut, CR 10, lean methane–air φ = 0.8 from
//! 1 bar / 300 K): isentropic compression, a 2° Wiebe burn at TDC (practically constant volume), isentropic
//! expansion. With the same ideal-gas thermodynamics (NASA polynomials, frozen complete-combustion products) the
//! work is W = m·[e_u(T1) − e_u(T2) + e_b(T3) − e_b(T4)], with s(T2, V2) = s(T1, V1), e_b(T3) = e_u(T2) and
//! s(T4, V1) = s(T3, V2); the efficiency W/(m·Y_f·LHV) lies below the air-standard limit 1 − r^(1−γ).

use crate::common::*;

const CR: f64 = 10.0;

#[test]
fn fired_closed_cylinder_does_the_fuel_air_cycle_work() {
    let (bore, stroke, rpm) = (0.086, 0.086, 1200.0);
    let mut b = B::new("fuel–air Otto cycle", "");
    b.add(
        "gas_cylinder",
        "Cylinder",
        0.0,
        0.0,
        &[
            ("bore", n(bore)),
            ("stroke", n(stroke)),
            ("rod", n(0.145)),
            ("cr", n(CR)),
            ("rpm", n(rpm)),
            ("phase", n(-180.0)),
            ("iv_lift", n(0.0)),
            ("ev_lift", n(0.0)),
            ("comb", ch("Wiebe (prescribed burn rate)")),
            ("soc", n(-1.0)),
            ("dur", n(2.0)),
            ("wiebe_a", n(6.9)),
            ("eta_c", n(1.0)),
            ("ht", ch("Adiabatic")),
            ("p0", n(1e5)),
            ("T0", n(300.0)),
            ("comp", ch("Fuel–air mixture")),
            ("fuel", Value::Text("CH4".into())),
            ("phi", n(0.8)),
        ],
    );
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    // BDC (−180°) to the next BDC (+180°): compression and expansion
    s.t_end = 60.0 / rpm;
    s.dt = 1e-5;
    s.out_dt = 1e-5;
    let r = run(&b.p, 0);
    let (p, v) = (channel(&r, "Cylinder", "pressure"), channel(&r, "Cylinder", "volume"));
    let w_sim: f64 = (1..p.len()).map(|k| 0.5 * (p[k] + p[k - 1]) * (v[k] - v[k - 1])).sum();
    // the fuel–air cycle with the same thermodynamics
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let yu = mech.fuel_air("CH4", "O2:1, N2:3.76", 0.8).unwrap();
    let yb = mech.complete_combustion(&yu).unwrap();
    let (mu, mb) = (mech.mix(&yu), mech.mix(&yb));
    let area = 0.25 * std::f64::consts::PI * bore * bore;
    let v1 = area * stroke * CR / (CR - 1.0);
    let m = 1e5 * v1 / (mu.r * 300.0);
    // isentrope at a volume ratio: s0(T) − R·ln T = s0(Ta) − R·ln Ta ± R·ln r
    let isentrope = |mix: &omp::gas::thermo::Mix, ta: f64, ln_ratio: f64| -> f64 {
        let target = mix.s0(ta) - mix.r * ta.ln() + mix.r * ln_ratio;
        let (mut lo, mut hi) = (100.0, 6000.0);
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            if mix.s0(mid) - mix.r * mid.ln() > target { hi = mid } else { lo = mid }
        }
        0.5 * (lo + hi)
    };
    let t1 = 300.0;
    let t2 = isentrope(&mu, t1, CR.ln());
    let t3 = mb.t_from_e(mu.e(t2), 2500.0);
    let t4 = isentrope(&mb, t3, -CR.ln());
    let w_th = m * (mu.e(t1) - mu.e(t2) + mb.e(t3) - mb.e(t4));
    assert!(
        rel(w_sim, w_th) < 0.02,
        "work {w_sim} J vs fuel–air cycle {w_th} J (T2 {t2:.0} K, T3 {t3:.0} K, T4 {t4:.0} K)"
    );
    // peak temperature of the constant-volume burn
    let tmax = channel(&r, "Cylinder", "temperature").into_iter().fold(0.0, f64::max);
    assert!(rel(tmax, t3) < 0.02, "peak temperature {tmax} K vs {t3} K");
    // efficiency against the fuel energy, below the air-standard Otto limit
    let eta = w_sim / (m * mech.fuel_energy(&yu));
    let otto = 1.0 - CR.powf(1.0 - 1.4);
    assert!(eta > 0.4 && eta < otto, "efficiency {eta} (air-standard Otto {otto})");
}
