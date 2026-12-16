//! Temperature glide of the zeotropic blends R-454B (R-32/R-1234yf 68.9/31.1 % by mass) and R-454C
//! (21.5/78.5 %): at constant pressure the two-phase temperature rises from the bubble point to the dew point
//! as the vapor fraction grows (the more volatile R-32 boils off first). Bubble, mid-quality and dew
//! temperatures against CoolProp 8.1.0 (PQ_INPUTS, Q the molar vapor fraction), the glide of R-454B of about
//! 1.3–1.5 K (manufacturer data: about 1.5 K at typical evaporating and condensing pressures) and of R-454C
//! of 5–8 K, and the near-azeotropic R-513A and R-515B below 0.03 K.
//!
//! The model reproduces CoolProp to ≤ 5.3e-5 K at these points (same equations, flash tolerance), so 1e-3 K.
//! The refrigerant table of the ref_* components (bubble and dew rows, 16 two-phase nodes per row, linear in
//! ln p between rows) adds ≤ 1.2e-2 K on the glide (R-454C), so 0.03 K there.

use omp::fluids::blend;
use omp::refrig::fluid::fluid;

#[test]
fn zeotropic_blends_glide_at_constant_pressure() {
    // (blend, p [Pa], T_bubble, T at molar vapor fraction 0.5, T_dew) [K] of CoolProp
    let pts = [
        ("R454B", 3e5, 246.70345716768858, 247.101838119208, 248.03783394218684),
        ("R454B", 1e6, 281.7574770350469, 282.2717507943057, 283.25286882659196),
        ("R454B", 2e6, 307.20811660300683, 307.7732391062811, 308.70310948080026),
        ("R454B", 3e6, 324.30338128317686, 324.85415428505854, 325.6619816722448),
        ("R454C", 1e6, 291.9885588687426, 296.13173464081626, 299.9443423123701),
        ("R454C", 2e6, 320.21572549846314, 323.8418020889554, 327.1464346829959),
        ("R513A", 2e6, 339.52236768734963, 339.5282472604852, 339.53456209804665),
        ("R515B", 2e6, 352.95436720591795, 352.9543681644379, 352.9543684358701),
    ];
    for (id, p, tb, tm, td) in pts {
        let m = blend(id).unwrap();
        let (b, d) = m.bubble_dew(p, None).unwrap();
        let mid = m.flash_p_beta(p, 0.5, Some(&b)).unwrap();
        assert!(
            (b.t - tb).abs() < 1e-3 && (mid.t - tm).abs() < 1e-3 && (d.t - td).abs() < 1e-3,
            "{id} at {p} Pa: bubble {} mid {} dew {} K vs CoolProp {tb} {tm} {td}",
            b.t,
            mid.t,
            d.t
        );
        let glide = d.t - b.t;
        match id {
            "R454B" => assert!(glide > 1.3 && glide < 1.55, "R-454B glide {glide} K at {p} Pa"),
            "R454C" => assert!(glide > 5.0 && glide < 8.5, "R-454C glide {glide} K at {p} Pa"),
            _ => assert!(glide < 0.03, "{id} near-azeotropic, glide {glide} K"),
        }
        // the refrigerant table: dew point = saturation temperature, bubble point = liquid end of the dome,
        // the two-phase temperature rises monotonically with enthalpy between them
        let label = match id {
            "R454B" => "R-454B (R-32/R-1234yf blend)",
            "R454C" => "R-454C (R-32/R-1234yf blend)",
            "R513A" => "R-513A (R-1234yf/R-134a blend)",
            _ => "R-515B (R-1234ze(E)/R-227ea blend)",
        };
        let tab = fluid(label).unwrap();
        assert!(tab.glide, "{label} is tabulated with glide");
        let sat = tab.sat(p);
        assert!(
            (sat.t - td).abs() < 0.03 && (sat.tl - tb).abs() < 0.03,
            "{label}: table bubble {} dew {} vs {tb} {td}",
            sat.tl,
            sat.t
        );
        assert!((tab.tsat(p) - sat.t).abs() < 1e-12, "{label}: T_sat is the dew point");
        let mut last = sat.tl - 1e-9;
        for k in 0..=20 {
            let h = sat.hl + (sat.hv - sat.hl) * k as f64 / 20.0;
            let st = tab.state(p, h);
            assert!(st.t >= last - 1e-9, "{label}: two-phase T not monotonic in h at {p} Pa: {} after {last}", st.t);
            assert!((st.tsat - sat.t).abs() < 1e-12 && (st.tsat_l - sat.tl).abs() < 1e-12);
            last = st.t;
        }
        assert!((last - sat.t).abs() < 0.03, "{label}: saturated vapor at the dew point ({last} vs {})", sat.t);
    }
}
