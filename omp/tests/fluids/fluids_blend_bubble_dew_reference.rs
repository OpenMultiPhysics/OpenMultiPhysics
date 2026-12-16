//! Refrigerant blends of the multi-fluid mixture model (Kunz & Wagner 2012 form with CoolProp's binary
//! parameters and departure functions): bubble and dew pressures and the coexisting molar densities at fixed
//! overall composition against CoolProp 8.1.0 (HEOS backend, same parameters; QT_INPUTS with Q = 0 and 1),
//! and the critical point estimate against CoolProp's `all_critical_points`.
//!
//! The pressures agree to ≤ 1.1e-6 and the densities to ≤ 4e-7 (both models solve the same equations; the
//! remainder is the convergence tolerance of the flashes), so 1e-5 leaves a decade. The critical point is
//! estimated as the end of the bubble line traced in pressure (the flash stops when the phases come within
//! 2 % in density): measured within 0.14 K and 9e-4 in pressure (R-454C, where the bubble line is flat near
//! the critical point), within 2e-5 for the near-azeotropes.

use omp::fluids::blend;

#[test]
fn blend_bubble_and_dew_points_match_coolprop() {
    // (blend, T [K], p_bubble [Pa], p_dew [Pa], ρ_L at the bubble point [mol/m³], ρ_V at the dew point [mol/m³])
    let pts: [(&str, f64, f64, f64, f64, f64); 12] = [
        ("R454B", 243.15, 259895.97086229583, 246230.93284626075, 18826.593710606, 131.62736887512875),
        ("R454B", 283.15, 1042095.6666043656, 996950.3318470928, 16703.866325564817, 517.9411379884399),
        ("R454B", 323.15, 2922707.083748326, 2831576.458473923, 13761.43444739913, 1669.036755794505),
        ("R454C", 243.15, 198520.14344991604, 140210.0689492064, 13536.110665528535, 73.08085512740077),
        ("R454C", 283.15, 780923.1486913075, 611110.713109266, 12131.033689902199, 300.5832143749167),
        ("R454C", 323.15, 2133979.30153881, 1818177.1279984235, 10265.640001871958, 951.3812874739561),
        ("R513A", 243.15, 98825.02164007312, 98348.10523224653, 12108.771829958874, 50.861921580348266),
        ("R513A", 283.15, 451085.67419078137, 450941.4742167662, 10957.2413012079, 218.5468192702294),
        ("R513A", 323.15, 1369786.3251792043, 1369637.4066026562, 9494.2264679243, 694.732481565596),
        ("R515B", 243.15, 60982.28666807665, 60977.33880852894, 11430.658450808114, 31.071826626678554),
        ("R515B", 283.15, 308157.67805040855, 308152.7801969366, 10450.327446551471, 144.29856593717534),
        ("R515B", 323.15, 997123.0750773412, 997120.2920670001, 9261.125993974056, 470.7093727272305),
    ];
    for (id, t, pb, pd, rl, rv) in pts {
        let m = blend(id).unwrap();
        let b = m.flash_t_beta(t, 0.0, None).unwrap();
        let d = m.flash_t_beta(t, 1.0, None).unwrap();
        assert!((b.p / pb - 1.0).abs() < 1e-5, "{id} at {t} K: bubble pressure {} vs CoolProp {pb}", b.p);
        assert!((d.p / pd - 1.0).abs() < 1e-5, "{id} at {t} K: dew pressure {} vs CoolProp {pd}", d.p);
        assert!((b.liq.rhom / rl - 1.0).abs() < 1e-5, "{id} at {t} K: bubble liquid {} vs {rl} mol/m³", b.liq.rhom);
        assert!((d.vap.rhom / rv - 1.0).abs() < 1e-5, "{id} at {t} K: dew vapor {} vs {rv} mol/m³", d.vap.rhom);
        // the incipient phase is a different composition: at the bubble point the liquid is the overall
        // composition, at the dew point the vapor
        for i in 0..m.n() {
            assert!((b.x[i] - m.z[i]).abs() < 1e-9 && (d.y[i] - m.z[i]).abs() < 1e-9, "{id}: feed composition");
        }
    }
    // (blend, T_c [K], p_c [Pa]) of CoolProp
    for (id, tc, pc) in [
        ("R454B", 351.4302134113888, 5304109.387130548),
        ("R454C", 360.79335993192433, 4370459.634067418),
        ("R513A", 368.5606762141028, 3655094.0091395746),
        ("R515B", 381.77928205812566, 3589421.5235046484),
    ] {
        let (t, p, _) = blend(id).unwrap().crit.unwrap();
        assert!(
            (t - tc).abs() < 0.2 && (p / pc - 1.0).abs() < 2e-3,
            "{id}: critical point estimate {t} K {p} Pa vs {tc} K {pc} Pa"
        );
    }
}
