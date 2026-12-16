//! Flash round trips for every fluid: (p, T) → h, s → p–h and p–s flashes back to T (single phase:
//! compressed liquid, superheated vapor, supercritical), and (T, q) → (p, h) → p–h flash back to q and T
//! inside the dome; T_sat(p_sat(T)) = T.

use omp::fluids::{ids, pure_fluid};

#[test]
fn flashes_invert_each_other() {
    for id in ids() {
        let f = pure_fluid(id).unwrap();
        let t0 = (0.7 * f.tc).max(f.t_triple + 5.0);
        let p0 = f.sat_t(t0).unwrap().p;
        let mut states = vec![];
        for (t, p) in [
            (t0 - 3.0, 2.0 * p0),
            (0.9 * f.tc, 1.2 * f.sat_t(0.9 * f.tc).unwrap().p),
            (t0 + 30.0, 0.5 * p0),
            (1.05 * f.tc, 0.5 * f.pc),
            (1.02 * f.tc, 1.1 * f.pc),
            (1.3 * f.tc, 2.0 * f.pc),
        ] {
            states.push(f.pt(p, t).unwrap_or_else(|e| panic!("{id}: (p, T) = ({p}, {t}): {e}")));
        }
        for s in &states {
            // the flashes stop at |Δh| < 1e-10·scale, i.e. |ΔT| ≲ 1e-7 K; 1e-6 K leaves a decade
            let a = f.ph(s.p, s.h).unwrap();
            assert!(
                (a.t - s.t).abs() < 1e-6 && (a.rho / s.rho - 1.0).abs() < 1e-6,
                "{id}: p–h flash at {} K, {} Pa gave {} K",
                s.t,
                s.p,
                a.t
            );
            let b = f.ps(s.p, s.s).unwrap();
            assert!((b.t - s.t).abs() < 1e-6, "{id}: p–s flash at {} K, {} Pa gave {} K", s.t, s.p, b.t);
        }
        for x in [0.75, 0.9, 0.98] {
            let t = (x * f.tc).max(f.t_triple + 5.0);
            let sat = f.sat_t(t).unwrap();
            assert!((f.sat_p(sat.p).unwrap().t - t).abs() < 1e-8, "{id}: T_sat(p_sat({t}))");
            for q in [0.0, 0.3, 1.0] {
                let s = f.tq(t, q).unwrap();
                let a = f.ph(s.p, s.h).unwrap();
                let qa = a.q.unwrap_or(if a.rho > sat.rho_l * 0.5 + sat.rho_v * 0.5 { 0.0 } else { 1.0 });
                assert!(
                    (a.t - t).abs() < 1e-6 && (qa - q).abs() < 1e-6,
                    "{id}: (T, q) = ({t}, {q}) → p–h flash gave {} K, q {:?}",
                    a.t,
                    a.q
                );
                let pq = f.pq(s.p, q).unwrap();
                assert!((pq.h - s.h).abs() < 1e-6 * s.h.abs().max(1e5), "{id}: p–q {} vs T–q {} J/kg", pq.h, s.h);
            }
        }
    }
}
