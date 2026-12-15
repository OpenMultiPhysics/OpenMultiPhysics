#![allow(unused_imports)]
use super::*;
use omp_core::life::domains::{CRACK_GEOMS, CRACK_LAWS, CREEP_ALLOYS, CREEP_MODELS, GEAR_PRESETS, WEAR_MODELS};
use omp_core::life::project::WINDOW_MODES;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Five signal blocks (ctl_math expressions of time, 60 s period, ten periods in the 600 s run) drive six life monitors, each with a closed form:
/// creep rupture (Larson-Miller and Norton-Bailey with Monkman-Grant), fatigue crack growth (Paris law, infinite plate), gear tooth durability
/// (ISO 6336 rating of the FZG type C spur pair) and wear (Archard sliding wear and cavitation erosion).
pub fn build() -> Project {
    let mut b = B::new(
        "Life monitors for creep, fatigue crack growth, gears and wear - closed-form checks of five damage laws",
        "Five signal blocks (ctl_math expressions of time with a 60 s period, ten periods in the 600 s run, sampled every 0.5 s) feed six life monitors (post-processing, no feedback on the run). \
Creep: the stress 100 MPa·(1 + 0.2 sin(2πt/60 s)) acts at 650 °C (923.15 K) on the 316 Stainless Steel preset. Larson-Miller (a0 = 32 700 K, a1 = 5 600 K, C = 20, C_MG = 0.08): t_r(σ) = 10^[(a0 − a1·log10(σ/MPa))/T − C] = 1 949 h at 100 MPa, so the Robinson life fraction D = ∫dt/t_r(σ(t)) = 600 s/(3600·1 949 h)·mean[(σ/100 MPa)^6.066] = 1.126×10⁻⁴ (the exponent is a1/T) and Monkman-Grant creep strain C_MG·D = 9.01×10⁻⁴ %. \
Norton-Bailey (A = 520 1/(h·MPa^n), n = 5.5, Q = 320 kJ/mol, C_MG = 0.08): the secondary creep rate is 4.07×10⁻⁵ 1/h at 100 MPa, the Monkman-Grant rupture time is t_r = 0.08/ε̇ = 1 965 h and the creep strain accumulated in the run is 8.50×10⁻⁴ % (damage 1.063×10⁻⁴). \
Crack growth: the far-field stress 150 MPa + 100 MPa·sin(2πt/60 s) (Δσ = 200 MPa, σmax = 250 MPa; the monitor evaluates the periodic window of 60 s, one cycle) opens a through crack of initial length a0 = 1 mm in an infinite plate (Y = 1).Paris law da/dN = C·ΔK^m with C = 6.9×10⁻¹² m/cycle/(MPa√m)^m, m = 3, ΔK = Δσ√(πa); fracture occurs at K_Ic = 60 MPa√m, a_c = (K_Ic/σmax)²/π = 18.33 mm. The cycles to fracture N = [a0^(1 − m/2) − a_c^(1 − m/2)]/[(m/2 − 1)·C·(Δσ√π)^m] = 1.577×10⁵ cycles. \
Gear: the pinion torque 150 N·m + 50 N·m·sin(2πt/60 s) at 1 500 rpm loads the FZG type C spur pair (ISO 6336 root bending and flank pitting, K_A = 1): the monitor reports the safety factors, peak stresses and damages of gear_fatigue_life_from_duty for the same duty (the pinion turns 25 times per second). \
Wear: the normal force 500 N + 200 N·sin(2πt/60 s) at the sliding speed 2 m/s (K = 1×10⁻⁵, hardness 2 GPa, contact area 1 cm²): Archard V = (K/H)·∫F·v dt = 3.0×10⁻⁹ m³, depth h = V/A = 30 µm, sliding distance 1 200 m. Cavitation: the pressure 2 338 Pa − 8 kPa·sin(2πt/60 s) falls below the vapour pressure 2 338 Pa for half of each period (peak underpressure 8 kPa); Knapp erosion rate ḣ = ḣ_ref·(v/v_ref)^6·(Δp/Δp_ref) with ḣ_ref = 10 nm/s at 20 m/s and 100 kPa, flow speed 30 m/s: mean underpressure 8 kPa/π gives an erosion depth of 1.74 µm in the run. \
Read the metrics of the monitors in the summary table.",
    );
    b.add("ctl_math", "Stress", 60.0, 60.0, &[("op", ch("CustomExpr")), ("expr", txt("100e6*(1+0.2*sin(2*pi*t/60))"))]);
    b.add("ctl_math", "FarField", 60.0, 180.0, &[("op", ch("CustomExpr")), ("expr", txt("150e6+100e6*sin(2*pi*t/60)"))]);
    b.add("ctl_math", "Torque", 60.0, 300.0, &[("op", ch("CustomExpr")), ("expr", txt("150+50*sin(2*pi*t/60)"))]);
    b.add("ctl_math", "Force", 60.0, 420.0, &[("op", ch("CustomExpr")), ("expr", txt("500+200*sin(2*pi*t/60)"))]);
    b.add("ctl_math", "Pressure", 60.0, 540.0, &[("op", ch("CustomExpr")), ("expr", txt("2338-8000*sin(2*pi*t/60)"))]);
    let creep = |name: &str, y: f32, model: &str| {
        (
            name.to_string(),
            y,
            vec![
                ("meas", txt("Stress | out")),
                ("model", ch(model)),
                ("alloy", ch(CREEP_ALLOYS[0])),
                ("t_const_c", n(650.0)),
            ],
        )
    };
    for (name, y, params) in [creep("CreepLM", 40.0, CREEP_MODELS[0]), creep("CreepNorton", 150.0, CREEP_MODELS[1])] {
        b.add("ctl_life_creep", &name, 420.0, y, &params);
    }
    b.add(
        "ctl_life_crack",
        "Crack",
        420.0,
        260.0,
        &[
            ("meas", txt("FarField | out")),
            ("input_mode", ch("Far-field stress [Pa]")),
            ("law", ch(CRACK_LAWS[0])),
            ("geometry", ch(CRACK_GEOMS[2])),
            ("c_paris", n(6.9e-12)),
            ("m_exp", n(3.0)),
            ("dk_th", n(0.0)),
            ("k_ic", n(60.0)),
            ("a0_m", n(1.0e-3)),
            ("a_max_m", n(2.0e-2)),
            ("window_mode", ch(WINDOW_MODES[1])),
            ("cycle_period", n(60.0)),
        ],
    );
    b.add("ctl_life_gear", "Gear", 420.0, 370.0, &[("meas", txt("Torque | out")), ("preset", ch(GEAR_PRESETS[0])), ("rpm", n(1500.0)), ("k_a", n(1.0))]);
    b.add(
        "ctl_life_wear",
        "WearArchard",
        420.0,
        480.0,
        &[
            ("meas", txt("Force | out")),
            ("model", ch(WEAR_MODELS[0])),
            ("v_const", n(2.0)),
            ("archard_k", n(1.0e-5)),
            ("hardness_pa", n(2.0e9)),
            ("contact_area_m2", n(1.0e-4)),
            ("wear_limit_m", n(1.0e-3)),
        ],
    );
    b.add(
        "ctl_life_wear",
        "WearCavitation",
        420.0,
        590.0,
        &[
            ("meas", txt("Pressure | out")),
            ("model", ch(WEAR_MODELS[1])),
            ("v_const", n(30.0)),
            ("p_vapor_pa", n(2338.0)),
            ("cav_rate_ref", n(1.0e-8)),
            ("cav_v_ref", n(20.0)),
            ("cav_vel_exp", n(6.0)),
            ("cav_dp_ref", n(1.0e5)),
            ("wear_limit_m", n(1.0e-3)),
        ],
    );
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 600.0;
    s.dt = 0.5;
    s.out_dt = 0.5;
    b.p
}
