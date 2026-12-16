//! The default pressure stiffness of a peridynamic liquid is stiff enough for a water column. The liquid pressure is
//! p = k·(ρ − ρ0) with k = c² (m²/s², c the numerical speed of sound), so a column of height H at rest under gravity
//! compresses by Δρ/ρ = g·H/k, and the flow stays weakly compressible (Mach number below 0.1) when c ≥ 10·v_max
//! (the usual rule for weakly compressible particle liquids, Monaghan 1994). A 1 m column falling freely reaches
//! v = √(2·g·H) = 4.43 m/s.
//! The default of 100 (c = 10 m/s) compressed the column by 10 % and was only 2 times above v_max; the default of 2500
//! (c = 50 m/s) gives 0.39 % and c = 11·v_max. The attribute is in m²/s².

#[test]
fn peri_liquid_pressure_stiffness_default() {
    let def = omp::library::def("peri_solid").expect("peri_solid");
    let k = def.params.iter().find(|p| p.key == "pstiff").expect("pstiff");
    let omp::model::Value::Num(k_def) = &k.default else { panic!("pstiff default is not a number") };
    let k_def = *k_def;
    let (g, h) = (9.81f64, 1.0f64);
    let compression = g * h / k_def;
    let v_max = (2.0 * g * h).sqrt();
    assert!(compression < 0.01, "default pstiff {k_def}: a 1 m column compresses by {:.1} %", compression * 100.0);
    assert!(
        k_def.sqrt() >= 10.0 * v_max,
        "default pstiff {k_def}: speed of sound {} m/s vs 10·v_max = {}",
        k_def.sqrt(),
        10.0 * v_max
    );
}
