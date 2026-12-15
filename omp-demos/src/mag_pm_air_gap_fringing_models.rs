#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// NdFeB magnet (Br = 1.28 T, mu_rec = 1.05, l = 10 mm, A = 4 cm^2) driving a 2 mm air gap. Norton recoil branch: flux source Phi_c = Br A = 0.512 mWb
/// with internal reluctance R_m = l / (mu0 mu_rec A) = 1.895e7 1/H, so Phi = Phi_c R_m / (R_m + R_g). Gap reluctance R_g = g / (mu0 A_eff): square pole
/// A_eff = (a + g)(b + g) = 4.84 cm^2 (R_g = 3.288e6, Phi = 0.436 mWb), McLyman A_eff = A (1 + g/sqrt(A) ln(2 G / g)) = 5.20 cm^2 (R_g = 3.062e6,
/// Phi = 0.441 mWb), Carter R_g = k_c g / (mu0 A) with k_c = 1.0708 (R_g = 4.260e6, Phi = 0.418 mWb); without fringing R_g = 3.979e6, Phi = 0.423 mWb.
pub fn build() -> Project {
    let mut b = B::new(
        "Permanent-magnet circuit with air-gap fringing - Square pole, McLyman and Carter (cases)",
        "Permanent-magnet magnetic circuit: a mag_pm (N42 NdFeB grade, B_r = 1.28 T, μ_rec = 1.05, length 10 mm, area 4 cm²) is closed through a 2 mm air gap (mag_reluctance, Geometry model, area 4 cm², gap window 20 mm, slot pitch 10 mm, slot opening 3 mm) and a magnetic ground. Static study, three cases (Case Setup choice parameter [frm]) select the fringing correction of the gap: Square pole, McLyman and Carter. Analytic check: the magnet is a Norton recoil branch with flux source Φ_c = B_r·A = 0.512 mWb and internal reluctance R_m = l/(μ0·μ_rec·A) = 1.895×10⁷ H⁻¹, so the gap flux is Φ = Φ_c·R_m/(R_m + R_g). Without fringing R_g = g/(μ0·A) = 3.979×10⁶ H⁻¹ and Φ = 0.4231 mWb (B_gap = 1.058 T). Square pole: A_eff = (a+g)(b+g) = 4.84 cm² (a = b = 20 mm), R_g = 3.288×10⁶ H⁻¹, Φ = 0.4363 mWb, B_gap = 1.091 T. McLyman: A_eff = A·(1 + g/√A·ln(2G/g)) = 5.20 cm² with G = 20 mm, R_g = 3.062×10⁶ H⁻¹, Φ = 0.4408 mWb, B_gap = 1.102 T. Carter: the gap grows to k_c·g with k_c = τ/(τ − γg), γ = (4/π)[(w/2g)·atan(w/2g) − ln√(1+(w/2g)²)] = 0.3304 for slot opening w = 3 mm and pitch τ = 10 mm, giving k_c = 1.0708, R_g = 4.260×10⁶ H⁻¹ and Φ = 0.4180 mWb, B_gap = 1.045 T. Read \"Gap | reluctance\", \"Gap | flux density\" and \"Magnet | field\" (the operating point stays far from the demagnetization limit: margin > 80 %). References: McLyman, Transformer and Inductor Design Handbook (fringing factor); Carter, Electrical Review 28 (1901) 884; Hanselman, Brushless Permanent Magnet Motor Design.",
    );
    let magnet = b.add("mag_pm", "Magnet", 60.0, 200.0, &[("grade", ch("N42 NdFeB")), ("length", n(0.01)), ("area", n(0.0004))]);
    let gap = b.add("mag_reluctance", "Gap", 320.0, 200.0, &[("model", ch("Geometry")), ("gap", n(0.002)), ("area", n(0.0004)), ("fringing", yes()), ("fringing_model", Value::Param("frm".into())), ("window_len", n(0.02)), ("slot_pitch", n(0.01)), ("slot_opening", n(0.003))]);
    let magref = b.add("mag_ground", "MagRef", 190.0, 340.0, &[]);
    b.con(magref, "m", magnet, "a");
    b.con(magnet, "b", gap, "a");
    b.con(gap, "b", magref, "m");
    b.p.cases.cases = vec![
        Case { name: "Square pole".into(), active: true },
        Case { name: "McLyman".into(), active: true },
        Case { name: "Carter".into(), active: true },
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "frm".into(), description: "".into(), options: vec!["Carter".into(), "McLyman".into(), "Square pole".into()], values: vec!["Square pole".into(), "McLyman".into(), "Carter".into()] },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    b.p
}
