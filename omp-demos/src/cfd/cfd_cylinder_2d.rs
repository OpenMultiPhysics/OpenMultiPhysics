use crate::prelude::*;

/// Laminar vortex shedding behind a circular cylinder at Re = 100 (2D lattice Boltzmann, `omp-lbm`).
pub fn build() -> Project {
    let mut b = B::new(
        "Karman vortex street behind a cylinder (2D CFD, Re = 100)",
        "Air at U∞ = 0.15 m/s past a fixed cylinder of D = 10 mm (Re = U∞·D/ν ≈ 100) in a 40 D × 16 D box, simulated with the `omp-lbm` lattice Boltzmann solver on the GPU (D2Q9, 640 × 256 cells, 16 cells across the cylinder; far-field faces). The wake becomes unsteady and sheds alternating vortices: the lift oscillates at the Strouhal frequency f = St·U∞/D with St ≈ 0.16–0.17 (≈ 2.5 Hz), the drag coefficient settles near C_d ≈ 1.41 once the shedding is periodic, after about 5 s (measured 1.370 over the second half of this run, in which the shedding still grows, and 1.408 over whole cycles of a longer one; St 0.168 here and 0.170 there) and oscillates at twice that frequency (an unconfined cylinder at Re = 100 has C_d ≈ 1.33–1.39; the tunnel blocks D/H = 1/16 of its height, which raises the drag). The domain refines the lattice in a box around the cylinder ('Grid refinement', on by default: 32 cells across the cylinder inside the box), which gives the values of a lattice twice as fine everywhere (C_d 1.408, St 0.170); with it off the 16 cells give C_d 1.418 and St 0.169. The cylinder has precise (interpolated) walls; with 'Precise walls' off on the domain the staircase wall adds about 3 % to the drag at 16 cells across. The cylinder sits 0.05 D off the center line to trigger the shedding early. CFD view: speed, vorticity and pressure of the wake; Plots: lift and drag of the cylinder, the velocity at a wake probe (FFT for the Strouhal frequency). Forces are for a 1 m span (z size of the box).",
    );
    let dom = b.add(
        "cfd_domain",
        "Wind tunnel",
        320.0,
        260.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(640)),
            ("u_inf", f(FnSpec::Const { v: 0.15 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("frame_px", i(320)),
        ],
    );
    b.set_geom(dom, rect_asset("Wind tunnel", [0.0, 0.0], [0.4, 0.16], 0.0));
    let cyl = b.add("cfd_body", "Cylinder", 120.0, 100.0, &[("source", ch("Geometry asset"))]);
    b.set_geom(cyl, circle_asset("Cylinder", [-0.1, 0.0005], 0.005));
    let probe = b.add("cfd_probe", "Wake probe", 520.0, 100.0, &[("pos", v3(-0.06, 0.004, 0.0))]);
    b.con(cyl, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 6.0;
    s.dt = 5e-3;
    s.out_dt = 0.02;
    b.p
}
