use crate::prelude::*;
use omp_core::cfd::defs::{BCS, BODY_SOURCES, DIMS, FLUIDS, HEAT_MODES};
use omp_core::geom::convert::box_face_interfaces;
use omp_core::library::Domain;

/// 3D ventilated room with Local Mean Age of Air (`age_of_air = true`, `sc_t = 0.7`), fresh-air
/// supply diffuser (`cfd_inlet`), buoyant heated wall radiator (`cfd_body`), and interior air-age
/// and temperature probes (`cfd_probe`).
///
/// Reference parameters & Sandberg (1981) indoor-ventilation checks:
/// - Room box: 3.0 x 2.4 x 2.4 m (V_room = 17.28 m^3; minus heated panel 1.6 x 0.10 x 1.0 m =
///   0.16 m^3 => V_air = 17.12 m^3), discretized on 60 x 48 x 48 D3Q19 LES cells (dx = 50 mm).
/// - Fresh air supply (`FreshAirInlet` on `face y0`, 0.60 x 0.40 m diffuser at x in [0.30, 0.90],
///   z in [1.80, 2.20], A_in = 0.24 m^2): Q = 0.432 m^3/s (mdot = 0.5201 kg/s, U_in = 1.80 m/s,
///   T_in = 293.15 K = 20 deg C, age tau = 0 at inlet).
/// - Exhaust pressure outlet on `face x1` (bc_x = Parabolic inlet / pressure outlet with u_inf = 0
///   closes x = 0 and opens x = 3.0 m as a zero-gauge Zou-He pressure outlet).
/// - Heated wall radiator (`HeatedWall`, 1.60 x 0.10 x 1.00 m mounted along the y = 2.4 m wall,
///   T_wall = 313.15 K = 40 deg C, resolved LBM thermal boundary with Boussinesq buoyancy).
/// - Analytic ventilation & thermal comfort checks (Sandberg, Build. Environ. 16:123-135, 1981;
///   ISO 7726):
///   - Nominal turnover time constant: tau_n = V_air / Q = 17.12 / 0.432 = 39.63 s.
///   - Steady-state exhaust mean age equals tau_out = tau_n = 39.63 s for any internal flow pattern.
///   - Ideal complete-mixing transient rise: tau_out(t) = tau_n (1 - exp(-t / tau_n)), giving
///     19.8 s at t = 27.5 s and 30.8 s at t = 60 s; ideal piston-flow room average <tau> = 19.8 s.
///   - Area-weighted enclosure mean radiant temperature (MRT) at room center: 20.9 deg C (rising
///     locally to ~25.4 deg C adjacent to the 40 deg C radiator panel).
pub fn build() -> Project {
    let mut b = B::new(
        "Ventilated room - Local Mean Age of Air and thermal plume (3D CFD)",
        "3D turbulent indoor ventilation and thermal buoyancy simulation of a 3.0 x 2.4 x 2.4 m room \
         (V_air = 17.12 m^3, 60 x 48 x 48 D3Q19 LES lattice, dx = 50 mm) showcasing Local Mean Age of \
         Air (LMA) scalar transport (`age_of_air = true`, volumetric source 1 s/s, turbulent Schmidt \
         number Sc_t = 0.7) coupled with Boussinesq thermal convection. Fresh 20 deg C air (tau = 0) \
         enters at Q = 0.432 m^3/s (mdot = 0.520 kg/s, U_in = 1.80 m/s) through a high-level \
         0.60 x 0.40 m supply diffuser on the y = 0 wall ('FreshAirInlet') and exits through the \
         zero-gauge exhaust outlet at x = 3.0 m, while a 40 deg C wall radiator panel ('HeatedWall', \
         1.60 x 0.10 x 1.00 m along the opposite wall, resolved LBM heat transfer) drives an upward \
         buoyant plume. Analytic check (Sandberg, Build. Environ. 16, 1981): the room's nominal time \
         constant is tau_n = V_air / Q = 39.63 s, which equals the exact steady-state exhaust mean \
         age regardless of internal mixing; ideal piston flow yields room-mean age tau_n / 2 = 19.8 s \
         (air-change efficiency 100 %) while ideal complete mixing yields room-mean age tau_n = 39.6 s \
         (50 %) and transient rise tau_out(t) = tau_n (1 - exp(-t / tau_n)) = 30.8 s at t = 60 s. \
         Four probes ('SupplyProbe', 'OccupiedProbe' at breathing height z = 1.1 m, 'CornerProbe' in \
         the far recirculation zone, and 'ExhaustProbe') contrast fresh jet penetration, stagnant \
         dead-zone air age, and thermal stratification alongside the ISO 7726 enclosure mean radiant \
         temperature reference (20.9 deg C room-center MRT, ~25.4 deg C near the 40 deg C panel).",
    );

    let has_rad = b.add_pbr_color(
        "steel_aisi304",
        "radiator_enamel",
        "Heated Hydronic Panel",
        [218, 92, 64, 255],
        0.15,
        0.35,
    );

    // Room box: x in [0, 3.0], y in [0, 2.4], z in [0, 2.4] => center [1.5, 1.2, 1.2].
    let dom = b.add(
        "cfd_domain",
        "Room",
        380.0,
        260.0,
        &[
            ("dim", ch(DIMS[1])),
            ("cells", i(60)),
            ("fluid", ch(FLUIDS[0])),
            ("u_inf", fc(0.0)),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", no()),
            ("bc_x", ch(BCS[3])), // x = 0 closed wall (u = 0), x = 3.0 m Zou-He pressure exhaust
            ("bc_y", ch(BCS[2])), // No-slip walls (y = 0 carries FreshAirInlet)
            ("bc_z", ch(BCS[2])), // Floor and ceiling no-slip walls
            ("gravity", yes()),
            ("thermal", yes()),
            ("buoyancy", yes()),
            ("T0", n(293.15)),
            ("sc", n(0.7)),
            ("sc_t", n(0.7)),
            ("age_of_air", yes()),
            ("u_ref", n(2.5)),
            ("u_lat", n(0.08)),
            ("revox", i(1)),
            ("frame_px", i(240)),
            ("vol_cells", i(50000)),
        ],
    );
    let mut dom_asset = box_asset("VentilatedRoom", [1.5, 1.2, 1.2], [3.0, 2.4, 2.4], [0.0; 3]);
    dom_asset.interfaces = box_face_interfaces(
        [1.5, 1.2, 1.2],
        [3.0, 2.4, 2.4],
        ["face x0", "face x1", "face y0", "face y1", "face z0", "face z1"],
        Some(Domain::Fluid),
    );
    b.set_geom(dom, dom_asset);

    // Fresh-air supply diffuser on face y0: (u, v) = (x, z), center (0.60, 2.00), size 0.60 x 0.40 m.
    let inlet = b.add(
        "cfd_inlet",
        "FreshAirInlet",
        110.0,
        260.0,
        &[
            ("flow", fc(0.5201)), // rho * Q = 1.204 * 0.432 kg/s
            ("T", fc(293.15)),
            ("depth", i(2)),
        ],
    );
    b.set_geom(inlet, rect_asset("SupplyDiffuser", [0.60, 2.00], [0.60, 0.40], 0.0));

    // Heated radiator panel strictly inside the room along the y = 2.4 m wall:
    // x in [0.70, 2.30], y in [2.25, 2.35], z in [0.30, 1.30] (40 deg C resolved thermal wall).
    let heated_wall = b.add(
        "cfd_body",
        "HeatedWall",
        380.0,
        460.0,
        &[
            ("source", ch(BODY_SOURCES[1])),
            ("gravity", no()),
            ("heat", ch(HEAT_MODES[2])),
            ("T_wall", fc(313.15)),
        ],
    );
    b.set_geom(heated_wall, box_asset("RadiatorPanel", [1.50, 2.30, 0.80], [1.60, 0.10, 1.00], [0.0; 3]));
    if has_rad && let Some(c) = b.p.comp_mut(heated_wall) {
        c.material = Some("radiator_enamel".into());
    }

    // Interior probes: fresh supply jet, occupied breathing zone, far corner dead-zone, and exhaust.
    let p_sup = b.add("cfd_probe", "SupplyProbe", 660.0, 80.0, &[("pos", v3(0.65, 0.55, 1.95))]);
    let p_occ = b.add("cfd_probe", "OccupiedProbe", 660.0, 200.0, &[("pos", v3(1.50, 1.20, 1.10))]);
    let p_cor = b.add("cfd_probe", "CornerProbe", 660.0, 320.0, &[("pos", v3(0.35, 2.05, 0.45))]);
    let p_exh = b.add("cfd_probe", "ExhaustProbe", 660.0, 440.0, &[("pos", v3(2.80, 1.20, 1.20))]);

    b.con(inlet, "domain", dom, "face y0");
    for c in [heated_wall, p_sup, p_occ, p_cor, p_exh] {
        b.con(c, "domain", dom, "objects");
    }

    b.note(
        60.0,
        15.0,
        "Sandberg (1981): nominal turnover tau_n = V/Q = 39.63 s; exhaust age -> tau_n, dead-zone corner > tau_n, fresh supply jet < tau_n.",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, -9.81];
    s.t_end = 60.0;
    s.dt = 0.25;
    s.out_dt = 1.0;
    b.p
}
