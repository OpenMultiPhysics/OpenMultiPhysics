#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// A 400 s mission profile built from signal blocks: hot-spot temperature 85 degC +- 20 K (100 s period), junction temperature square wave 90 degC +- 20 K
/// (20 s period, 20 cycles), bearing load 8 kN +- 2 kN (10 s period) at 1500 rpm. Capacitor (10 K rule, V/V_r = 0.8, n = 4, L_ref = 10000 h at 105 degC):
/// acceleration = 2^((T - 105)/10) (0.8)^4, mean 0.1578 -> damage 1.75e-6, life 63 357 h. Bayerer: N = 3.69e5 at dT = 40 K, rainflow counts 20.0 cycles (19.5 at 40 K + 0.5 initial 20 K half-cycle), damage ≈ 19.5/N = 5.3e-5.
/// Roller bearing: P_m = (mean P^(10/3))^(3/10) = 8280 N, L10 = (C/P_m)^(10/3) = 4041 Mrev (44 905 h at 1500 rpm).
pub fn build() -> Project {
    let mut b = B::new(
        "Life monitors on a mission profile - capacitor and insulation aging, bond-wire power cycling, bearing L10",
        "Four life monitors (post-processing, no feedback on the run) evaluated on a synthetic 400 s mission profile made of signal blocks (ctl_math expressions): a capacitor hot-spot temperature T = 85 °C + 20 K·sin(2πt/100 s), a junction temperature square wave 90 °C ± 20 K with 20 s period (tanh-rounded edges), a bearing load 8 kN + 2 kN·sin(2πt/10 s) and a constant speed of 1500 rpm. Cases (Case Setup choice parameters [bw] and [brg]): Case 1 uses the Bayerer power-cycling law and a roller bearing, Case 2 the LESIT law and a ball bearing. Analytic checks. Capacitor (electrolytic, 10 K rule, V/V_rated = 0.8, exponent 4, L_ref = 10 000 h at 105 °C): acceleration a(T) = 2^((T − 105)/10)·0.8⁴; its mean over the sine is 2⁻²·I₀(2 ln 2)·0.4096 = 0.25·1.5414·0.4096 = 0.1578, so damage = 400 s·0.1578/10 000 h = 1.75×10⁻⁶ and life = 10 000 h/0.1578 = 63 360 h (Modified Bessel function I₀). Insulation (Arrhenius, E_a = 1 eV, reference 105 °C): mean acceleration = mean exp[E_a/k·(1/T_ref − 1/T)] = 0.340; damage 1.89×10⁻⁶. Bond wire, Bayerer (CIPS 2008) with ΔT = 40 K, T_min = 70 °C, t_on = 10 s, I = 100 A, 1200 V class, d = 300 µm: N = 9.34×10¹⁴·ΔT^−4.416·exp(1285/T_min)·t_on^−0.463·I^−0.716·(V/100)^−0.761·d^−0.5 = 3.69×10⁵ cycles; the rainflow count of the run is 20.0 cycles (19.5 cycles of ΔT = 40 K plus the initial 0.5 half-cycle of ΔT = 20 K from 90 °C to 110 °C, which contributes < 0.2% of the damage), so the Miner damage is ≈ 19.5/N = 5.3×10⁻⁵. LESIT (Case 2, Held et al. 1997 constants A = 3.025×10⁵, α = −5.039, E_a = 9.89×10⁻²⁰ J): N = A·ΔT^α·exp(E_a/(k_B·T_jm)) = 9.43×10⁵ at T_jm = 363.15 K, damage ≈ 19.5/N = 2.07×10⁻⁵. Bearing, roller (p = 10/3, C = 100 kN): P_m = (mean P^(10/3))^(3/10) = 8280 N, L10 = (C/P_m)^(10/3) = 4041 Mrev = 44 900 h at 1500 rpm, damage = 10⁴ rev/L10 = 2.5×10⁻⁶; ball (Case 2, p = 3): P_m = 8242 N, L10 = 1786 Mrev = 19 840 h. Read the metrics of the monitors in the summary table.",
    );
    b.add("ctl_math", "HotSpot", 60.0, 100.0, &[("op", ch("CustomExpr")), ("expr", txt("85+20*sin(2*pi*t/100)"))]);
    b.add("ctl_math", "Junction", 60.0, 260.0, &[("op", ch("CustomExpr")), ("expr", txt("90+20*tanh(50*sin(2*pi*t/20))"))]);
    b.add("ctl_math", "Load", 60.0, 420.0, &[("op", ch("CustomExpr")), ("expr", txt("8000+2000*sin(2*pi*t/10)"))]);
    b.add("ctl_math", "Speed", 60.0, 540.0, &[("op", ch("CustomExpr")), ("expr", txt("1500"))]);
    b.add("ctl_life_aging", "Capacitor", 420.0, 60.0, &[("meas", txt("HotSpot | out")), ("t_unit", ch("°C")), ("model", ch("Electrolytic capacitor (10 K rule, voltage derated)")), ("l_ref", n(10000.0)), ("t_ref_c", n(105.0)), ("doubling", n(10.0)), ("v_ratio", n(0.8)), ("v_exp", n(4.0))]);
    b.add("ctl_life_aging", "Insulation", 420.0, 180.0, &[("meas", txt("HotSpot | out")), ("t_unit", ch("°C")), ("model", ch("Arrhenius (insulation)")), ("l_ref", n(20000.0)), ("t_ref_c", n(105.0)), ("ea_ev", n(1.0))]);
    b.add("ctl_life_aging", "Rule10K", 420.0, 300.0, &[("meas", txt("HotSpot | out")), ("t_unit", ch("°C")), ("model", ch("10 K rule")), ("l_ref", n(20000.0)), ("t_ref_c", n(105.0)), ("doubling", n(10.0))]);
    b.add("ctl_life_bondwire", "BondWires", 420.0, 420.0, &[("meas", txt("Junction | out")), ("t_unit", ch("°C")), ("model", Value::Param("bw".into())), ("a", n(302500.0)), ("alpha", n(-5.039)), ("ea_ev", n(0.6172852)), ("t_on", n(10.0)), ("i_foot", n(100.0)), ("v_class", n(1200.0)), ("d_wire", n(300.0)), ("gate", n(1.0))]);
    b.add("ctl_life_bearing", "Bearing", 420.0, 560.0, &[("meas", txt("Load | out")), ("speed_meas", txt("Speed | out")), ("type", Value::Param("brg".into())), ("c_dyn", n(100000.0)), ("life_mod", ch("Basic L10"))]);
    b.p.cases.cases = vec![
        Case { name: "Bayerer, roller".into(), active: true },
        Case { name: "LESIT, ball".into(), active: true },
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "bw".into(), description: "bond-wire power-cycling law".into(), options: vec!["Bayerer (CIPS 2008)".into(), "LESIT (Coffin-Manson-Arrhenius)".into()], values: vec!["Bayerer (CIPS 2008)".into(), "LESIT (Coffin-Manson-Arrhenius)".into()] },
        ChoiceCaseParam { name: "brg".into(), description: "bearing type (life exponent)".into(), options: vec!["Ball (deep groove, angular contact)".into(), "Roller (cylindrical, tapered, spherical)".into()], values: vec!["Roller (cylindrical, tapered, spherical)".into(), "Ball (deep groove, angular contact)".into()] },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 400.0;
    s.dt = 0.5;
    s.out_dt = 0.5;
    b.p
}
