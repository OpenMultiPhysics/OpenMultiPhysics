#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::geom::{GeomDim, GeomEntityKind, GeomInterfaceDef, GeomOp, GeomSelector, GeometryAsset};
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Permittivity of vacuum [F/m].
const E0: f64 = 8.8541878128e-12;

/// Parallel-plate capacitor (20 x 20 mm, d = 1 mm, eps_r = 100, insulating side faces) as a finite-element electrostatics part;
/// its top electrode takes the voltage of a circuit node through the 'pin' interface and charges through 100 kOhm from 10 V.
/// C = eps_r eps_0 A / d = 354.2 pF, tau = R C = 35.42 us, v(t) = V0 (1 - exp(-t/tau)), Q = C v.
pub fn build() -> Project {
    let (d, w, eps_r, r_ohm, v0) = (1e-3_f64, 0.02_f64, 100.0_f64, 1e5_f64, 10.0_f64);
    let c = eps_r * E0 * w * w / d;
    let tau = r_ohm * c;
    let mut b = B::new(
        "FE parallel-plate capacitor on a circuit node - electrode pin wired through a resistor",
        "A parallel-plate capacitor, a finite-element electrostatics part (20 × 20 mm plates, gap d = 1 mm, ε_r = 100, insulating side faces), is charged from a 10 V DC source through R = 100 kΩ. Its top electrode is a voltage boundary condition whose 'pin' interface is wired to the circuit node after the resistor: the electrode then takes the voltage of that node (its own V attribute is ignored) and the part loads the circuit as its capacitance matrix. The bottom electrode is the grounded potential reference. Analytic check: C = ε_r ε_0 A / d = 354.2 pF exactly for linear tetrahedra in a uniform field, τ = R C = 35.42 µs, and the electrode potential follows V(t) = V0 (1 − exp(−t/τ)) (6.32 V at τ, 9.93 V at 5τ); the electrode charge is Q = C V (3.52 nC at 5τ), the bottom electrode carries −Q, the stored energy is ½ C V², and the resistor current is (V0 − V)/R.",
    );
    let cap = b.add("fe_solid", "Capacitor", 400.0, 200.0, &[("physics", ch("Scalar field: electrostatics (Tetra 4_P)")), ("element", ch("Tetra 4_P (scalar field)")), ("eps", n(eps_r * E0)), ("sigma", n(0.0))]);
    b.set_geom_mesh(cap, solid_box_asset([0.0; 3], [d, w, w], vec![plane_iface("plus", [0.0; 3], [1.0, 0.0, 0.0]), plane_iface("zero", [d, 0.0, 0.0], [1.0, 0.0, 0.0])], 1e-3), ElemShape::Tet4, 1e-3, 1e-3, 1.3);
    let top = b.add("voltage_bc", "Top plate", 250.0, 200.0, &[("V", fc(0.0))]);
    b.con(top, "surface", cap, "plus");
    let bottom = b.add("voltage_bc", "Bottom plate", 550.0, 200.0, &[("V", fc(0.0))]);
    b.con(bottom, "surface", cap, "zero");
    let src = b.add("el_vsource", "Source", 0.0, 100.0, &[("dc", n(v0))]);
    let res = b.add("el_resistor", "R", 120.0, 100.0, &[("r", n(r_ohm))]);
    let gnd = b.add("el_ground", "GND", 0.0, 300.0, &[]);
    b.con(src, "p", res, "p");
    b.con(res, "n", top, "pin");
    b.con(src, "n", gnd, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 5.0 * tau;
    s.dt = tau / 100.0;
    s.out_dt = tau / 100.0;
    s.gravity = [0.0; 3];
    s.circuit.dc_init = false;
    b.p
}
