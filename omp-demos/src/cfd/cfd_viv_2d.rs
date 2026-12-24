use crate::prelude::*;

/// Vortex-induced vibration: a spring-mounted cylinder (Chrono) in the 2D lattice Boltzmann flow (`omp-lbm`).
pub fn build() -> Project {
    let mut b = B::new(
        "Vortex-induced vibration of a spring-mounted cylinder (2D CFD + Chrono)",
        "Fluid–structure interaction: a rigid cylinder (D = 10 mm, 1 m span, mass ratio m* ≈ 10) slides on a vertical rail between springs whose natural frequency (2.5 Hz) is tuned to the vortex shedding of the Re = 100 wake (St ≈ 0.165 at U∞ = 0.15 m/s). Every Run Setup step `omp-lbm` (D2Q9) gets the cylinder's position and velocity from Chrono (a moving boundary re-placed on the lattice), runs the flow over the step, and the mean fluid force acts on the Chrono body. At lock-in the cylinder oscillates across the flow at ≈ 2.50 Hz (f/f_n ≈ 1.0: the shedding frequency follows the spring; reduced velocity U* = U∞/(f_n·D) = 6) with an amplitude of ≈ 0.40 D (0.41 D when the lattice of this model is refined to convergence; 2D laminar simulations at Re = 100 with m* ≈ 10 and low damping give 0.5–0.6 D at the peak of the lock-in range, less with this mass-damping, m*·ζ ≈ 0.1, and away from the peak), and the mean drag coefficient rises from ≈ 1.41 (fixed) to ≈ 1.9. The cylinder starts with a small transverse velocity (0.01 m/s) that breaks the symmetry of the wake. The CFD body takes its outline from the Chrono cylinder ('Shape of the wired body'). The domain refines the lattice in a box around the cylinder ('Grid refinement', on by default: 32 cells across the cylinder instead of 16); the cylinder moves inside the box, and the box follows it by whole cells ('Refinement travel' of the CFD body is automatic; a length there gives a fixed box of that travel instead). Compare with the fixed cylinder example: drag and lift grow with the motion.",
    );
    let gnd = b.add("ground", "Ground", 80.0, 380.0, &[]);
    let cyl = b.add(
        "body",
        "Cylinder",
        300.0,
        120.0,
        &[("mass", n(9.45e-4)), ("pos", v3(-0.1, 0.0, 0.0)), ("vel", v3(0.0, 0.01, 0.0))],
    );
    b.set_geom(cyl, cyl_asset("Cylinder", [0.0, 0.0, -0.5], [0.0, 0.0, 0.5], 0.005));
    let rail = b.add("prismatic", "Rail", 180.0, 260.0, &[("pos", v3(-0.1, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
    let spring = b.add("tsda", "Spring", 420.0, 260.0, &[("pa", v3(-0.1, 0.0, 0.0)), ("pb", v3(-0.1, -0.05, 0.0)), ("k", n(0.233)), ("c", n(3.0e-4))]);
    let dom = b.add(
        "cfd_domain",
        "Channel",
        560.0,
        380.0,
        &[("dim", ch("2D (D2Q9, x–y plane)")), ("cells", i(640)), ("u_inf", f(FnSpec::Const { v: 0.15 })), ("frame_px", i(320))],
    );
    b.set_geom(dom, rect_asset("Channel", [0.0, 0.0], [0.4, 0.16], 0.0));
    let fsi = b.add("cfd_body", "Cylinder flow", 560.0, 120.0, &[("source", ch("Wired body"))]);
    b.con(rail, "A", cyl, "frame");
    b.con(rail, "B", gnd, "frame");
    b.con(spring, "A", cyl, "frame");
    b.con(spring, "B", gnd, "frame");
    b.con(fsi, "body", cyl, "frame");
    b.con(fsi, "domain", dom, "objects");
    let probe = b.add("point_probe", "Cylinder motion", 300.0, 20.0, &[]);
    b.con(probe, "at", cyl, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 8.0;
    s.dt = 4e-3;
    s.out_dt = 0.02;
    b.p
}
