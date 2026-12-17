use crate::prelude::*;

/// Side-by-side comparison of two-way (`cfd_two_way = true`) versus one-way (`cfd_two_way = false`)
/// CFD–DEM coupling on Chrono `particle_cloud` settling swarms in identical quiescent liquid tanks.
///
/// Analytic check:
/// - 120 heavy ceramic spheres (r = 5 mm, d = 10 mm, rho_p = 4000 kg/m^3) falling through a viscous
///   liquid (rho_f = 998 kg/m^3, nu = 5.0e-5 m^2/s) inside a closed 0.24 x 0.24 x 0.40 m tank
///   (24 x 24 x 40 D3Q19 cells, dx = 10 mm).
/// - Single-sphere submerged weight: W_sub = (rho_p - rho_f) * g * (4/3)*pi*r^3 = 0.01542 N;
///   total cloud submerged weight across 120 spheres: F_sub,tot = 1.850 N.
/// - Single-sphere Schiller–Naumann terminal velocity:
///   C_D = (24 / Re) * (1 + 0.15 * Re^0.687) with g' = g*(rho_p/rho_f - 1) = 29.51 m/s^2 gives
///   Re_t ≈ 144, C_D ≈ 0.93, v_t ≈ 0.72 m/s.
/// - One-way lane (`CloudOneWay`, `cfd_two_way = false`): fluid receives zero momentum feedback, so
///   `ProbeOneWay | velocity z` stays identically 0 m/s throughout settling.
/// - Two-way lane (`CloudTwoWay`, `cfd_two_way = true`): equal-and-opposite drag impulse (~1.85 N)
///   accelerates the fluid downward in the plume (`ProbeTwoWay | velocity z < 0`) with upward wall
///   return circulation, conserving total fluid + particle momentum and drafting the settling swarm.
pub fn build() -> Project {
    let mut b = B::new(
        "CFD-DEM particle cloud two-way versus one-way coupling - fluid entrainment",
        "Two identical 3D quiescent liquid tanks (0.24 × 0.24 × 0.40 m, 24 × 24 × 40 D3Q19 lattice, \
         ρ_f = 998 kg/m³, ν = 5.0×10⁻⁵ m²/s, no-slip walls, gravity enabled) run side by side to \
         contrast two-way (`cfd_two_way = true`, top lane) against one-way (`cfd_two_way = false`, \
         bottom lane) CFD–DEM coupling on Chrono Particle Clouds (`particle_cloud`). Each cloud releases \
         120 heavy spheres (r = 5 mm, ρ_p = 4000 kg/m³, single-sphere submerged weight 0.01542 N, \
         total cloud submerged weight 1.850 N, single-sphere Schiller–Naumann terminal speed v_t ≈ 0.72 m/s \
         at Re ≈ 144) from the upper region z ∈ [0.06, 0.16] m above a solid floor at z = −0.20 m. \
         Analytic check: in the one-way tank (`DomainOneWay` / `CloudOneWay`), particles feel buoyancy \
         and Schiller–Naumann drag without returning momentum to the fluid, so `ProbeOneWay | velocity z` \
         remains identically 0 m/s; in the two-way tank (`DomainTwoWay` / `CloudTwoWay`), equal-and-opposite \
         drag feedback entrains a downward fluid plume (`ProbeTwoWay | velocity z < 0`) with upward wall \
         recirculation, demonstrating momentum exchange and collective swarm drafting.",
    );

    b.note(
        40.0,
        -40.0,
        "Top lane: two-way CFD–DEM (`cfd_two_way = true`) entrains a downward fluid plume at ProbeTwoWay. Bottom lane: one-way (`cfd_two_way = false`) leaves ProbeOneWay at 0 m/s.",
    );

    // Shared tank floor beneath both separated columns (x = 0.0 and x = 0.60 m)
    let floor = b.add("floor", "TankFloor", 680.0, 220.0, &[("friction", n(0.4)), ("young", n(2.0e6))]);
    b.set_geom(floor, box_asset("TankFloor", [0.30, 0.0, -0.25], [1.20, 0.40, 0.10], [0.0; 3]));

    let dom_params = [
        ("dim", ch("3D (D3Q19)")),
        ("cells", i(24)),
        ("fluid", ch("Custom")),
        ("rho", n(998.0)),
        ("nu", n(5.0e-5)),
        ("k", n(0.60)),
        ("cp", n(4180.0)),
        ("beta", n(2.0e-4)),
        ("gravity", yes()),
        ("u_inf", fc(0.0)),
        ("init_flow", no()),
        ("bc_x", ch("No-slip walls")),
        ("bc_y", ch("No-slip walls")),
        ("bc_z", ch("No-slip walls")),
        ("u_ref", n(1.0)),
        ("u_lat", n(0.06)),
        ("precision", ch("FP32")),
        ("frame_px", i(96)),
        ("vol_cells", i(10_000)),
    ];

    // ------------------------------------------------------------------ Lane 1: Two-way ON (x = 0.0 m)
    let dom_2w = b.add("cfd_domain", "DomainTwoWay", 280.0, 120.0, &dom_params);
    b.set_geom(dom_2w, box_asset("DomainTwoWay", [0.0, 0.0, 0.0], [0.24, 0.24, 0.40], [0.0; 3]));
    let cloud_2w = b.add(
        "particle_cloud",
        "CloudTwoWay",
        80.0,
        120.0,
        &[
            ("n", i(120)),
            ("radius", n(0.005)),
            ("density", n(4000.0)),
            ("friction", n(0.4)),
            ("young", n(2.0e6)),
            ("seed", i(11)),
            ("cfd_buoyancy", yes()),
            ("cfd_two_way", yes()),
        ],
    );
    b.set_geom(cloud_2w, box_asset("FillTwoWay", [0.0, 0.0, 0.11], [0.10, 0.10, 0.10], [0.0; 3]));
    let probe_2w = b.add("cfd_probe", "ProbeTwoWay", 480.0, 120.0, &[("pos", v3(0.0, 0.0, 0.0))]);
    b.con(cloud_2w, "domain", dom_2w, "objects");
    b.con(probe_2w, "domain", dom_2w, "objects");

    // ------------------------------------------------------------------ Lane 2: One-way OFF (x = 0.60 m)
    let dom_1w = b.add("cfd_domain", "DomainOneWay", 280.0, 320.0, &dom_params);
    b.set_geom(dom_1w, box_asset("DomainOneWay", [0.60, 0.0, 0.0], [0.24, 0.24, 0.40], [0.0; 3]));
    let cloud_1w = b.add(
        "particle_cloud",
        "CloudOneWay",
        80.0,
        320.0,
        &[
            ("n", i(120)),
            ("radius", n(0.005)),
            ("density", n(4000.0)),
            ("friction", n(0.4)),
            ("young", n(2.0e6)),
            ("seed", i(11)),
            ("cfd_buoyancy", yes()),
            ("cfd_two_way", no()),
        ],
    );
    b.set_geom(cloud_1w, box_asset("FillOneWay", [0.60, 0.0, 0.11], [0.10, 0.10, 0.10], [0.0; 3]));
    let probe_1w = b.add("cfd_probe", "ProbeOneWay", 480.0, 320.0, &[("pos", v3(0.60, 0.0, 0.0))]);
    b.con(cloud_1w, "domain", dom_1w, "objects");
    b.con(probe_1w, "domain", dom_1w, "objects");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 0.60;
    s.dt = 2.0e-3;
    s.out_dt = 0.01;
    s.solver_qr = false;
    b.p
}
