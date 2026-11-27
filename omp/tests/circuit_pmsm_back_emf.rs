//! PMSM driven at a constant speed with open terminals (1 MΩ to ground): the line-to-line no-load voltage has
//! the amplitude √3·p·ω·ψ_f and the electrical frequency p·ω/(2π) (amplitude-invariant dq model, ψ_f peak).

mod common;
use common::*;

#[test]
fn pmsm_no_load_back_emf() {
    let (pp, psif, w) = (3.0, 0.545, 100.0);
    let mut b = B::new("emf", "");
    let g = b.add("el_ground", "GND", 0.0, 0.0, &[]);
    let m = b.add("el_pmsm", "Motor", 0.0, 0.0, &[("j", n(1e6)), ("b", n(0.0)), ("w0", n(w))]);
    for ph in ["a", "b", "c"] {
        let r = b.add("el_resistor", &format!("R{ph}"), 0.0, 0.0, &[("r", n(1e6))]);
        b.con(m, ph, r, "p");
        b.con(r, "n", g, "p");
    }
    let vab = b.add("el_voltmeter", "Vab", 0.0, 0.0, &[]);
    b.con(vab, "p", m, "a");
    b.con(vab, "n", m, "b");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.2;
    p.study.dt = 1e-5;
    p.study.out_dt = 1e-5;
    let r = run(&p, 0);
    let v = channel(&r, "Vab", "voltage");
    let k0 = r.time.iter().position(|t| *t >= 0.05).unwrap();
    let peak = v[k0..].iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let exact = 3f64.sqrt() * pp * w * psif;
    println!("line voltage amplitude {peak} V vs {exact} V");
    assert!(rel(peak, exact) < 5e-3, "{peak} vs {exact}");
    let per = period(&r.time, &v, 0.05);
    let f_exact = pp * w / (2.0 * std::f64::consts::PI);
    assert!(rel(1.0 / per, f_exact) < 2e-3, "frequency {} vs {f_exact}", 1.0 / per);
}
