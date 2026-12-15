#![allow(unused_imports)]
use super::*;
use omp_core::fe::{BoolOp, Feature, Shape};
use omp_core::mag::link::MagInlineRegion;
use omp_core::model::{Case, ChoiceCaseParam, Project, StudyKind, Value};

fn reg(id: u32, name: &str, material: &str, features: Vec<Feature>) -> MagInlineRegion {
    MagInlineRegion {
        id: Some(id),
        name: name.into(),
        material: material.into(),
        features,
        sigma: None,
        j_src: None,
        pm_dir: None,
        bh_points: None,
        use_total_potential: None,
    }
}

fn circle(r: f64, op: BoolOp) -> Feature {
    Feature { op, shape: Shape::Circle { center: [0.0, 0.0], r } }
}

/// Ideal permanent-magnet Halbach dipole cylinder (inner radius 20 mm, outer radius 40 mm, one pole pair, magnetization angle 2 phi)
/// in 2D planar magnetostatics with quadratic elements and a Kelvin far-field boundary (`mag_domain_2d`, `mag_magnet` with
/// `dir_mode = Halbach`), for the four built-in magnet grades.
///
/// Analytic bore field. Halbach (Nucl. Instrum. Methods 169:1, 1980) gives B = B_r ln(r_o / r_i) for a magnet of unit relative
/// recoil permeability. For recoil permeability mu = mu_rec the magnetostatic boundary-value problem in the scalar potential
/// (psi = [M0 r ln r + a r + b / r] cos(phi) in the ring, alpha r cos(phi) in the bore and beta cos(phi) / r outside, matched at
/// both radii; M0 = B_r / (mu_0 mu)) has the closed-form solution
/// B_bore = B_r * 2 / (mu + 1) * ln(r_o / r_i) / [1 - ((mu - 1) / (mu + 1))^2 (r_i / r_o)^2].
pub fn build() -> Project {
    let mut b = B::new(
        "Halbach dipole cylinder - bore field for four magnet grades (2D, Tri6, Kelvin far-field, cases)",
        "A Halbach ring (r_i = 20 mm, r_o = 40 mm, magnetization angle twice the polar angle, 'Halbach' pattern, one pole pair) is meshed with quadratic \
triangles (4 mm) inside a circle of radius 0.12 m closed by the Kelvin far-field boundary (Static study, 2D planar domain with 50 mm depth). The case parameter [grade] \
selects the built-in grade: N42 NdFeB (B_r = 1.28 T, mu_rec = 1.05), SmCo (1.08 T, 1.05), Ferrite Y30 (0.39 T, 1.10) and Alnico 5 (1.25 T, 2.5). The bore field is uniform; \
for a unit recoil permeability it is B_r ln(r_o/r_i) (Halbach 1980). With the recoil permeability of the grade, matching the 2D multipole solution at both radii gives \
B_bore = B_r 2/(mu+1) ln(r_o/r_i) / [1 - ((mu-1)/(mu+1))^2 (r_i/r_o)^2] = 0.8657 T (N42), 0.7304 T (SmCo), 0.2576 T (Ferrite Y30) and 0.5189 T (Alnico 5), against the \
computed 'Bore Bx' of 0.8652, 0.7300, 0.2574 and 0.5186 T (within 0.07 %). The Alnico ring leaks: its exterior |B| at r = 80 mm is 14 mT (2.7 % of the bore field) against \
about 1 mT for the other grades, which keep the field outside nearly zero. The field values assume linear recoil: the minimum demagnetization margin of the \
magnet is negative for N42 (-2 %), Ferrite Y30 (-18 %) and Alnico 5 (-712 %), so in this geometry those grades would be partly demagnetized; only SmCo stays inside its linear range.",
    );
    let regions = vec![
        reg(0, "air", "Air", vec![circle(0.12, BoolOp::Union), circle(0.04, BoolOp::Subtract), circle(0.02, BoolOp::Union)]),
        reg(1, "magnet", "Custom", vec![circle(0.04, BoolOp::Union), circle(0.02, BoolOp::Subtract)]),
    ];
    let dom = b.add(
        "mag_domain_2d",
        "HalbachDomain",
        300.0,
        180.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("depth", n(0.05)),
            ("elem", ch("Tri6")),
            ("size", n(0.004)),
            ("air_bc", ch("Kelvin far-field")),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());
    let pm = b.add(
        "mag_magnet",
        "HalbachRing",
        120.0,
        180.0,
        &[("region", txt("magnet")), ("grade", Value::Param("grade".into())), ("dir_mode", ch("Halbach")), ("pole_pairs", i(1))],
    );
    let bore = b.add("mag_field_probe", "Bore", 480.0, 120.0, &[("pos", v3(0.0, 0.0, 0.0)), ("component", ch("Bx"))]);
    let outside = b.add("mag_field_probe", "Outside", 480.0, 240.0, &[("pos", v3(0.08, 0.0, 0.0)), ("component", ch("|B|"))]);
    for c in [pm, bore, outside] {
        b.con(c, "domain", dom, "domain");
    }
    let grades = ["N42 NdFeB", "SmCo", "Ferrite Y30", "Alnico 5"];
    b.p.cases.cases = grades.iter().map(|g| Case { name: (*g).into(), active: true }).collect();
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "grade".into(),
        description: "built-in permanent magnet grade".into(),
        options: ["N42 NdFeB", "SmCo", "Ferrite Y30", "Alnico 5", "Custom"].iter().map(|s| (*s).into()).collect(),
        values: grades.iter().map(|g| (*g).into()).collect(),
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
