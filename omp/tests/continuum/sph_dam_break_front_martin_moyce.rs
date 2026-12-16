//! SPH dam break: surge front arrival times against the collapse-of-a-water-column experiment.
//!
//! Source: Martin & Moyce, "An experimental study of the collapse of liquid columns on a rigid
//! horizontal plane", Phil. Trans. R. Soc. A 244 (1952) 312-324, Table 2 (rectangular section,
//! `n^2 = H/a = 2`, mean column). The front position `Z = z/a` (measured from the plane of symmetry)
//! is tabulated against `T = n t sqrt(g/a)`:
//!
//! | Z    | 1.89 | 2.11 | 3.00 | 3.89 | 4.11 |
//! | T    | 1.63 | 1.83 | 2.51 | 3.11 | 3.33 |
//!
//! so `Z = 2` (T = 1.73), `Z = 3` (T = 2.51) and `Z = 4` (T = 3.22, linear between the neighbouring
//! rows). The example `sph_dam_break_2d` has `a = 0.05 m`, `H = 0.10 m`, `g = 9.81 m/s^2`:
//! `t = T / (sqrt(2) * sqrt(g/a)) = T / 19.81 s^-1`, giving `t = 0.0873, 0.1267, 0.1625 s` at
//! `x = Z a = 0.10, 0.15, 0.20 m`.
//!
//! The front arrival is the time at which the fill fraction of a probe 8 mm above the floor crosses
//! 0.5. Tolerance 10 %: the experiment scatters by about 3 %, the front tongue is only a few
//! particle spacings (2.5 mm) thick, and the probe kernel (radius 2h = 6.5 mm) smears the arrival
//! by the time the front needs for that distance (about 5 ms at 1.3 m/s, 3 to 6 % of the arrival time).

use crate::common::*;

/// Time at which `y` first rises through `level` (linear interpolation between samples).
fn rising_crossing(t: &[f64], y: &[f64], level: f64) -> Option<f64> {
    (1..y.len())
        .find(|&i| y[i - 1] < level && y[i] >= level)
        .map(|i| t[i - 1] + (t[i] - t[i - 1]) * (level - y[i - 1]) / (y[i] - y[i - 1]))
}

#[test]
fn sph_dam_break_front_matches_martin_moyce() {
    const A: f64 = 0.05;
    const G: f64 = 9.81;
    // (probe name, x [m], T from Martin & Moyce Table 2).
    const POINTS: [(&str, f64, f64); 3] =
        [("Front Z=2", 0.10, 1.73), ("Floor probe", 0.15, 2.51), ("Front Z=4", 0.20, 3.22)];

    let mut p = demo_id("sph_dam_break_2d");
    let dom = p.components.iter().find(|c| c.kind == "sph_domain").expect("sph_domain").id;
    for (name, x, _) in POINTS {
        if name == "Floor probe" {
            continue; // already in the example, at x = 0.15 m, 8 mm above the floor
        }
        let id = p.add("sph_probe", [620.0, 100.0]);
        let c = p.comp_mut(id).unwrap();
        c.name = name.into();
        c.params.insert("pos".into(), v3(x, 0.008, 0.0));
        assert!(p.connect((id, "domain"), (dom, "objects")));
    }
    let probe = p.components.iter().find(|c| c.name == "Floor probe").expect("Floor probe");
    assert!(
        matches!(probe.params.get("pos"), Some(Value::Vec3(v)) if (v[0] - 0.15).abs() < 1e-12 && (v[1] - 0.008).abs() < 1e-12)
    );

    let r = run(&p, 0);
    assert!((last(&r, "Dam tank", "liquid mass") - 0.2995).abs() < 1e-3, "liquid mass not conserved");

    let scale = std::f64::consts::SQRT_2 * (G / A).sqrt();
    let mut times = Vec::new();
    for (name, x, big_t) in POINTS {
        let phi = channel(&r, name, "fill fraction φ");
        let t_front =
            rising_crossing(&r.time, &phi, 0.5).unwrap_or_else(|| panic!("{name}: front never reaches x = {x} m"));
        let t_ref = big_t / scale;
        assert!(
            rel(t_front, t_ref) < 0.10,
            "{name} (x = {x} m, Z = {:.1}): front arrival {t_front:.4} s vs Martin & Moyce {t_ref:.4} s",
            x / A
        );
        times.push(t_front);
    }
    assert!(times[0] < times[1] && times[1] < times[2], "front must advance monotonically: {times:?}");
}
