#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};

/// Training set for a parametric field ROM: steady conduction in a heat-spreader plate (0.1 m × 0.05 m,
/// 1 m deep) with a uniform volumetric source `q` [W/m³], conductivity `k` [W/(m K)], the left edge held at
/// 300 K by a heat sink and the other edges insulated (`pde_field_2d`, Heat conduction, P2), swept over
/// 4 × 4 cases of (k, q).
///
/// Analytic check (1D conduction with uniform generation, Incropera et al. 2007, *Fundamentals of Heat and
/// Mass Transfer*, 6th ed., §3.5): `T(x) = 300 K + q/k (L x − x²/2)`, maximum at the insulated end
/// `T_max = 300 K + q L²/(2k)`: 350 K for k = 100, q = 1e6; 400 K for k = 100, q = 2e6; 320 K for k = 250,
/// q = 1e6; 380 K for k = 250, q = 4e6. Every case is `300 K + (q/k) g(x)` with one shape `g`, so the
/// centered POD of the 16 fields has rank 1 and a field ROM (`omp::rom::FieldRom`, snapshots
/// `FieldSource::PdeField { comp: "Plate" }` with `last_only`) reproduces any (k, q) in the range with
/// only its regression error on q/k.
pub fn build() -> Project {
    let mut b = B::new(
        "Heat spreader - parametric training set for a field ROM",
        "Steady 2D conduction in a 0.1 m x 0.05 m heat-spreader plate with a uniform volumetric heat source q [W/m^3] and \
conductivity k [W/(m K)]: the left edge is held at 300 K by a heat sink, the other edges are insulated (PDE Field 2D, Heat \
conduction, quadratic triangles, Static study). The 16 cases sweep k = 100 ... 250 W/(m K) and q = 1e6 ... 4e6 W/m^3 as a \
training set for a reduced-order field model: run all cases, then train a field ROM on the node temperature of 'Plate' \
(assistant tool train_rom, or omp::rom::collect with FieldSource::PdeField and last_only, then FieldRom::from_snapshots) and \
explore it with sliders in the design-space explorer. Analytic check (1D conduction with uniform generation): \
T(x) = 300 K + q/k (L x - x^2/2), so 'T max' = 300 K + q L^2/(2 k) = 350 K for k = 100, q = 1e6 (case 1), 400 K for k = 100, \
q = 2e6, 320 K for k = 250, q = 1e6 and 380 K for k = 250, q = 4e6 (case 16); the heat inflow through the left edge equals \
-q L H = -5000 W per MW/m^3 of source (energy balance). Every field is 300 K + (q/k) g(x): the centered POD of the cases has \
rank 1.",
    );
    let part = b.add(
        "fe_solid",
        "HeatSpreader",
        140.0,
        160.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("k", n(100.0)),
            ("rho", n(2700.0)),
            ("cp", n(897.0)),
        ],
    );
    b.set_geom_mesh(
        part,
        solid_box_asset([0.0, 0.0, 0.0], [0.1, 0.05, 0.02], vec![all_iface("domain")], 0.02),
        ElemShape::Tet4,
        0.02,
        0.02,
        1.3,
    );
    let sink = b.add("th_temperature", "HeatSink", 280.0, 310.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    let qsrc = b.add("th_heat_source", "VolumetricHeat", 480.0, 310.0, &[("P", f(FnSpec::Const { v: 5000.0 }))]);
    let mut params: Vec<(&str, Value)> = vec![
        ("shape", ch("Rectangle")),
        ("lx", n(0.1)),
        ("ly", n(0.05)),
        ("element", ch("P2 (Tri6)")),
        ("h", n(0.005)),
        ("physics", ch("Heat conduction")),
        ("c", txt("k_plate")),
        ("da", txt("2700*897")),
        ("f", txt("q_src")),
        ("u0", txt("300")),
        ("probe", v3(0.1, 0.025, 0.0)),
        ("depth", n(1.0)),
        ("bc_left", ch("Dirichlet")),
        ("left_val", txt("300")),
    ];
    for bc in ["bc_right", "bc_bottom", "bc_top"] {
        params.push((bc, ch("Zero flux")));
    }
    let pde = b.add("pde_field_2d", "Plate", 380.0, 160.0, &params);
    b.con(pde, "part", part, "domain");
    b.con(pde, "thermal", sink, "node");
    b.con(pde, "thermal", qsrc, "node");
    b.note(260.0, 50.0, "Heat sink (300 K) on the left edge, insulated elsewhere, uniform source q. T max = 300 K + q L^2/(2k): 350 K in case 1, 380 K in case 16.");
    let ks = [100.0, 150.0, 200.0, 250.0];
    let qs = [1e6, 2e6, 3e6, 4e6];
    let mut kv = vec![];
    let mut qv = vec![];
    let mut cases = vec![];
    for &k in &ks {
        for &q in &qs {
            cases.push(Case { name: format!("k {k:.0}, q {:.0} MW/m3", q / 1e6), active: true });
            kv.push(k);
            qv.push(q);
        }
    }
    b.p.cases.cases = cases;
    b.p.cases.params = vec![
        CaseParam { name: "k_plate".into(), unit: "W/(m K)".into(), description: "thermal conductivity of the plate".into(), values: kv },
        CaseParam { name: "q_src".into(), unit: "W/m^3".into(), description: "uniform volumetric heat source".into(), values: qv },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
