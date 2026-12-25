use crate::prelude::*;
use omp_core::cfd::defs::{DIMS, ROTOR_MODELS};

/// A two-blade propeller spinning in still air, with its blades modelled as an actuator disk (blade element theory), as re-voxelized mesh blades
/// and as immersed-boundary blades with element-wise loads (the three values of the rotor's 'Rotor model').
///
/// Reference for the actuator disk (Rankine-Froude momentum theory of a hovering rotor, Leishman, Principles of Helicopter Aerodynamics, 2nd ed.,
/// Cambridge 2006, sec. 2.2-2.3): the induced velocity at the disk v_i = sqrt(T/(2 rho A)), the ideal power T v_i and the figure of merit
/// FM = T v_i / P <= 1. The resolved models have no closed form: they are compared with each other and with the disk.
pub fn build() -> Project {
    let mut b = B::new(
        "Static propeller - three ways to put blades into the lattice: set-up and cost (3D CFD, cases)",
        "How are the three rotor models of the 3D lattice set up, and what does each cost? Only the actuator disk is checked against theory here. The two resolved-blade cases are a set-up and cost demonstration: on this lattice (2 to 3 cells through a blade, 0.05 s) they give 3.5 to 4.5 times the torque of the disk and are not steady, so their loads are not a comparison of accuracy.\n\nA two-blade propeller (D = 0.254 m, constant geometric pitch 0.152 m, root chord 63.5 mm, tip chord 38.1 mm, 12 % thick symmetric sections, 5000 rpm, tip speed 66 m/s) in still air (ρ = 1.204 kg/m³) in a 0.508 × 0.33 × 0.33 m box (far-field faces, D3Q19 lattice with 203 cells along the box: Δx = 2.5 mm, 100 cells across the diameter, 25 across the root chord) \
with the case parameter [model] choosing how the blades enter the lattice: 'Actuator disk (blade element theory)' (annular body force from the section loads of blade element theory and the inflow the lattice computes at the disk), 'Resolved blades (re-voxelized mesh)' (the turning blades are voxelized every 12 LBM steps, loads from the momentum exchange on the staircase) and \
'Resolved blades (immersed boundary, element-wise loads)' (markers on the blade surfaces force the fluid to the blade velocity, loads are the marker forces). The resolved models need ≥ 100 cells across the diameter and ≥ 10 across the chord, which this lattice just meets. 12 LBM steps (Δt = 3.4 µs) are 1.2° of rotation, 1.1 cells of tip travel. The rotor channels thrust, torque, power and figure of merit are the readouts. \
Analytic check for the actuator disk (Rankine–Froude momentum theory of a hovering rotor; Leishman, Principles of Helicopter Aerodynamics, sec. 2.2–2.3): with the thrust T ≈ 4.2 to 4.3 N (mean over the second half of the 0.05 s run; two runs gave 4.34 and 4.19 N, the GPU summation order changes the start-up slightly) the induced velocity at the disk is v_i = √(T/(2ρA)) ≈ 5.9 to 6.0 m/s (A = π·D²/4 = 0.0507 m²), the channel 'disk inflow velocity' samples about 6.2 m/s (+4 %), and the ideal power T·v_i ≈ 25 to 26 W against the measured 38 to 40 W (torque 0.073 to 0.076 N·m × 523.6 rad/s) gives a figure of merit of 0.64 to 0.65 (≤ 1 for any rotor). \
The resolved models have no closed form. Measured over the second half of the 0.05 s run (4.2 revolutions): re-voxelized blades thrust about 1.6 N, torque 0.27 N·m (power 140 W, figure of merit 0.04); immersed-boundary blades thrust about 2.5 to 2.6 N, torque 0.34 N·m (180 W, 0.065); that is 0.38 and 0.58 of the disk's thrust and 3.5 and 4.5 times its torque. The resolved thrust is still falling at 0.05 s (the impulsive start overshoots to 5 and 8 N, the induced flow then builds up; \
a 0.07 s run in a box twice the size gave 0.91 N and 1.34 N), so the resolved numbers are start-up values, not steady state; and the disagreement of the resolved blades with blade element theory in torque (a factor 4) is not understood: the blade element polar assumes attached flow at a high Reynolds number (Re_chord ≈ 2×10⁵), while the boundary layer of the blade (≈ 0.5 mm) is thinner than a cell (2.5 mm) and the sections are only 2 to 3 cells thick. \
Cost: on an Apple M4 Max about 4 s for the disk and 40 to 70 s for each resolved model (3.5 million cells, 14 600 LBM steps for the resolved models). CFD view: the speed field shows the slipstream of the disk and the helical blade wakes of the resolved models.",
    );
    let dom = b.add(
        "cfd_domain",
        "Test section",
        520.0,
        260.0,
        &[
            ("dim", ch(DIMS[1])),
            ("cells", i(203)),
            ("gravity", no()),
            ("u_inf", fc(0.0)),
            ("revox", i(12)),
        ],
    );
    b.set_geom(dom, box_asset("Test section", [0.1016, 0.0, 0.0], [0.508, 0.33, 0.33], [0.0; 3]));
    let rotor = b.add(
        "cfd_rotor",
        "Propeller",
        200.0,
        260.0,
        &[
            ("model", Value::Param("model".into())),
            ("blades", i(2)),
            ("diameter", n(0.254)),
            ("pitch", n(0.1524)),
            ("hub", n(0.0508)),
            ("chord_root", n(0.0635)),
            ("chord_tip", n(0.0381)),
            ("tc", n(0.12)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("rpm", fc(5000.0)),
            ("rpm_max", n(5500.0)),
        ],
    );
    b.con(rotor, "domain", dom, "objects");
    b.p.cases.cases = vec![
        Case::new("Actuator disk"),
        Case::new("Re-voxelized blades"),
        Case::new("Immersed-boundary blades"),
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "model".into(),
        description: "how the blades enter the lattice".into(),
        options: ROTOR_MODELS.iter().map(|s| s.to_string()).collect(),
        values: ROTOR_MODELS.iter().map(|s| s.to_string()).collect(),
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.05;
    s.dt = 0.005;
    s.out_dt = 0.005;
    b.p
}
