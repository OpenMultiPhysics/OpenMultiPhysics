#![allow(unused_imports)]
use super::*;
use omp_core::materials::{MaterialAppearance, find_builtin_material};
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

const LINEAR: &str = "Linear elastic state-based (ChMatterPeriLinearElastic)";
const SPRINGS: &str = "Springs (ChMatterPeriSprings)";
const BREAKABLE: &str = "Breakable springs (ChMatterPeriSpringsBreakable)";
const LIQUID: &str = "Liquid (ChMatterPeriLiquid)";

/// A 0.8 x 0.8 x 1.0 m column of peridynamic matter (spacing 0.1 m, 640 particles) dropped 5 cm onto the floor of a frictionless
/// tank, run with four constitutive models as cases: the state-based linear elastic solid, springs, breakable springs and a liquid.
pub fn build() -> Project {
    let mut b = B::new(
        "Peridynamic column in a tank - linear elastic, springs, breakable springs and liquid (cases)",
        "A 0.8 m x 0.8 m x 1.0 m column of peridynamic matter (spacing h = 0.1 m, 8 x 8 x 10 = 640 particles of 1 kg, density 1000 kg/m^3) falls 5 cm (0.99 m/s at the floor) onto the floor of a frictionless tank (floor and four fixed walls). The constitutive model is the case choice parameter [material]: the state-based linear elastic solid (E = 1 MPa, nu = 1/4; Silling, Epton, Weckner, Xu and Askari 2007), pairwise springs (damped, r = 100 N s/m), springs that break beyond a relative stretch s0 = 1.2 % (case parameter [s0]), and a weakly compressible liquid (pressure p = k (rho - rho0) with k = 2500 m^2/s^2, a sound speed of 50 m/s, viscosity 0.01 Pa s; the smoothed-particle form of Monaghan 1992). The spring stiffness is matched to the solid: for a cubic lattice with bonds to the 18 neighbours within 1.6 h the strain energy gives C11 = 3 k / h and C12 = C44 = k / h, so nu = 1/4 and E = 5 k / (2 h); k = 40 kN/m gives E = 1 MPa. Checks: (1) the bonds are the lattice pairs within 1.6 h: 1696 along the axes (7 x 8 x 10 + 8 x 7 x 10 + 8 x 8 x 9) and 2996 along the face diagonals, 4692 in total, in every case (run: 4692). (2) At rest the tank floor carries the weight m g = 640 kg x 9.81 m/s^2 = 6278 N; the time average of the Floor 'contact force z' over the last second (momentum balance, the walls are frictionless) is 6294 / 6281 / 6345 to 6360 / 6297 to 6347 N for linear elastic / springs / breakable springs / liquid (the broken column and the liquid still slosh, so their averages vary between runs with the contact order), i.e. +0.3 / +0.1 / +1.1 to +1.3 / +0.3 to +1.1 %. The damped springs are at rest at 2 s (mean particle speed 2 mm/s); the linear elastic solid has no bond damping in Chrono and keeps ringing (0.28 m/s), the liquid and the grains of the breakable column are still moving at 0.1 to 0.2 m/s. (3) Fracture: the stress wave of the impact (axial strain v / c = 3 % for c = sqrt(E / rho) = 31.6 m/s, lateral strain nu v / c) exceeds s0 = 1.2 % and 77 % of the 4692 bonds of the breakable column are broken at 2 s; the other solids stay intact (the linear elastic column reports 0 broken bonds; springs and liquid have no breakage model and report -1). The liquid reaches the floor already at 0.03 s, because its free surface expands at the start (the pressure of the surface particles is negative), the solids at 0.11 s (free fall of 5.1 cm: 0.10 s).",
    );
    // Transparent polycarbonate/glass tank walls so the peridynamic column is clearly visible from all angles
    if let Some(mut m) = find_builtin_material("nbk7") {
        m.id = "peri_tank_clear_acrylic".into();
        m.name = "Transparent Acrylic Tank Wall".into();
        m.color = [210, 232, 246, 255];
        m.appearance = Some(MaterialAppearance {
            color: [210, 232, 246, 255],
            metallic: 0.02,
            roughness: 0.06,
            opacity: 0.22,
            transmission: 0.88,
            ior: 1.49,
            ..Default::default()
        });
        b.p.materials.push(m);
    }

    let floor = b.add("floor", "Floor", 540.0, 300.0, &[("friction", n(0.0)), ("restitution", n(0.1)), ("young", n(1e8))]);
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.1], [3.0, 3.0, 0.2], [0.0; 3]));
    b.p.comp_mut(floor).unwrap().material = Some("steel_s355".into());
    let column = b.add(
        "peri_solid",
        "Column",
        300.0,
        200.0,
        &[
            ("material", Value::Param("material".into())),
            ("E", n(1e6)),
            ("nu", n(0.25)),
            ("damping", n(0.0)),
            ("max_stretch", Value::Param("s0".into())),
            ("k", n(4e4)),
            ("r", n(100.0)),
            ("viscosity", n(0.01)),
            ("pstiff", n(2500.0)),
            ("density", n(1000.0)),
            ("pos", v3(0.0, 0.0, 0.54)),
            ("spacing", n(0.1)),
            ("horizon", n(1.6)),
            ("collision", n(0.4)),
            ("young", n(1e8)),
            ("friction", n(0.0)),
        ],
    );
    b.set_geom(column, box_asset("Column", [0.0; 3], [0.8, 0.8, 1.0], [0.0; 3]));
    for (name, x, y, sx, sy, px, py) in [("WallE", 0.55, 0.0, 0.2, 1.3, 520.0, 40.0), ("WallW", -0.55, 0.0, 0.2, 1.3, 620.0, 40.0), ("WallN", 0.0, 0.55, 0.9, 0.2, 520.0, 130.0), ("WallS", 0.0, -0.55, 0.9, 0.2, 620.0, 130.0)] {
        let w = b.add("body", name, px, py, &[("fixed", yes()), ("collide", yes()), ("friction", n(0.0)), ("restitution", n(0.1)), ("young", n(1e8)), ("pos", v3(x, y, 1.0))]);
        b.set_geom(w, box_asset(name, [0.0; 3], [sx, sy, 2.0], [0.0; 3]));
        b.p.comp_mut(w).unwrap().material = Some("peri_tank_clear_acrylic".into());
    }
    b.p.cases.cases = vec![Case { name: "Linear elastic".into(), active: true }, Case { name: "Springs".into(), active: true }, Case { name: "Breakable springs".into(), active: true }, Case { name: "Liquid".into(), active: true }];
    b.p.cases.params = vec![CaseParam { name: "s0".into(), unit: "-".into(), description: "critical bond stretch (only the breakable springs use it)".into(), values: vec![0.0, 0.0, 0.012, 0.0] }];
    b.p.cases.choice_params = vec![ChoiceCaseParam { name: "material".into(), description: "peridynamic constitutive model".into(), options: vec![LINEAR.into(), SPRINGS.into(), BREAKABLE.into(), LIQUID.into()], values: vec![LINEAR.into(), SPRINGS.into(), BREAKABLE.into(), LIQUID.into()] }];
    let s = &mut b.p.study;
    s.t_end = 2.0;
    s.dt = 2e-4;
    s.out_dt = 0.01;
    s.solver_qr = false;
    b.p
}
