#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::geom::{GeomDim, GeomEntityKind, GeomInterfaceDef, GeomOp, GeomSelector, GeometryAsset};
use omp_core::model::{Case, CaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// Permittivity of vacuum [F/m].
const E0: f64 = 8.8541878128e-12;
/// Relaxation time of the two-material case (Maxwell–Wagner interfacial relaxation: Haus & Melcher, Electromagnetic Fields and Energy, 1989, sec. 7.9) [s].
const TAU_MW: f64 = 0.25;

/// Volume region (all nodes inside the box, not only surface nodes): elements of space charge and materials.
fn region(name: &str, min: [f64; 3], max: [f64; 3]) -> GeomInterfaceDef {
    GeomInterfaceDef { name: name.into(), entity_kind: GeomEntityKind::Volume, selectors: vec![GeomSelector::Box { min, max }], surface_only: false, frame_axis: None, default_domain: None }
}

pub fn build() -> Project {
    // insert of the two-material case: ε_r = 4 and the conductivity that gives the series layers the relaxation time
    // τ = (ε_L d_R + ε_R d_L) / (σ_L d_R + σ_R d_L) = (ε_0 + 4 ε_0) / σ_R (equal halves, insulating left half)
    let sig_ins = 5.0 * E0 / TAU_MW;
    let desc = format!(
        "After demo_FEA_electrostatics: the electric potential between two electrodes in a dielectric block (0.1 × 0.1 × 0.02 m, \
         ε_0) with a hole (r = 20 mm), ChContinuumElectrostatics. The left electrode is ramped from 0 to 21 V over 0.05 s \
         (Transient, quasi-static: the field follows the electrodes), the right one is grounded. Three cases: \
         (1) Laplace, as the Chrono demo: the potential stays within 0…21 V and averages about 10.5 V by the antisymmetry of the \
         electrodes (the graded mesh has more nodes around the hole); capacitance C = 1.375e-13 F (2D reference with the hole, \
         0.777 of the 1.771e-13 F of the full block; linear tetrahedra overestimate it slightly), stored energy W = ½ C (21 V)² = \
         3.03e-11 J, and the electrode charges are equal and opposite. \
         (2) Space charge: an ion cloud of ρ = 5e-8 C/m³ in the left half raises the potential over the Laplace solution, by less \
         than the ρ d²/(8 ε) ≈ 7 V of a cloud filling the whole gap (d = 0.1 m); the electrode charges sum to minus the cloud's total charge (exact). \
         (3) Two materials: the right half is a leaky insert (ε_r = 4, σ = {sig:.3e} S/m, ChContinuumConductiveDielectric) next \
         to the insulating left half: right after the ramp the halves divide the voltage as capacitors (about 4.2 V at the \
         middle plane); 'capacitance C' is this instantaneous capacitance, about 1.6 times case 1 and constant. Charge then \
         builds up at the interface (Maxwell–Wagner, τ = 0.25 s) until the insert is equipotential with the ground electrode \
         and the whole 21 V lie across the left half: the 'charge ratio Q/ΔV' of the electrodes grows from 'capacitance C' to \
         'capacitance C (relaxed, DC)', about twice case 1 (equipotential-plane estimates; the hole and the one-element-wide \
         interface make them approximate). The interface charge comes from the ground electrode by conduction, so the ground \
         electrode's charge falls to about 0 while 'free charge (total)' (the charge inside the part) tends to minus the charge \
         of the 21 V electrode: the three always sum to zero.",
        sig = sig_ins
    );
    let mut b = B::new("Electrostatics (Tetra 4_P)", &desc);
    let bl = b.add(
        "fe_solid",
        "Dielectric",
        360.0,
        220.0,
        &[("physics", ch("Scalar field: electrostatics (Tetra 4_P)")), ("element", ch("Tetra 4_P (scalar field)")), ("eps", n(E0)), ("sigma", n(0.0))],
    );
    let asset = GeometryAsset {
        name: "Dielectric".into(),
        dim: GeomDim::D3,
        features: vec![
            geom_union(GeomOp::Box { center: pv3([0.05, 0.05, 0.01]), size: pv3([0.1, 0.1, 0.02]), rot_deg: pv3([0.0; 3]) }),
            geom_sub(GeomOp::Cylinder { a: pv3([0.05, 0.05, -0.01]), b: pv3([0.05, 0.05, 0.03]), radius: pnum(0.02) }),
        ],
        interfaces: vec![
            plane_iface("electrode +", [0.0; 3], [1.0, 0.0, 0.0]),
            plane_iface("electrode 0", [0.1, 0.0, 0.0], [1.0, 0.0, 0.0]),
            region("left half", [-0.01, -0.01, -0.01], [0.05, 0.11, 0.03]),
            region("right half", [0.05, -0.01, -0.01], [0.11, 0.11, 0.03]),
        ],
        ..Default::default()
    };
    b.set_geom_mesh(bl, asset, ElemShape::Tet4, 0.01, 0.005, 1.3);
    // electrodes left and right of the part, the region components above it
    let v1 = b.add("voltage_bc", "Plus21V", 130.0, 220.0, &[("V", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.05, y1: 21.0 }))]);
    b.con(v1, "surface", bl, "electrode +");
    let v0 = b.add("voltage_bc", "Ground0V", 590.0, 220.0, &[("V", f(FnSpec::Const { v: 0.0 }))]);
    b.con(v0, "surface", bl, "electrode 0");
    let ion = b.add("space_charge", "Ion cloud", 250.0, 80.0, &[("rho", Value::Param("rho".into()))]);
    b.con(ion, "region", bl, "left half");
    let ins = b.add("dielectric_region", "Insert", 470.0, 80.0, &[("eps", Value::Param("eps_ins".into())), ("sigma", Value::Param("sigma_ins".into()))]);
    b.con(ins, "region", bl, "right half");
    b.p.cases.cases = ["Laplace", "space charge", "two materials"].iter().map(|c| Case { name: c.to_string(), active: true }).collect();
    b.p.cases.params = vec![
        CaseParam { name: "rho".into(), unit: "C/m^3".into(), description: "space charge density of the ion cloud".into(), values: vec![0.0, 5e-8, 0.0] },
        CaseParam { name: "eps_ins".into(), unit: "F/m".into(), description: "permittivity of the right half".into(), values: vec![E0, E0, 4.0 * E0] },
        CaseParam { name: "sigma_ins".into(), unit: "S/m".into(), description: "conductivity of the right half".into(), values: vec![0.0, 0.0, sig_ins] },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.5;
    s.dt = 0.01;
    s.out_dt = 0.01;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
