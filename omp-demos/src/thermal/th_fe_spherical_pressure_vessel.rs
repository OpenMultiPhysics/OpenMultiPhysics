//! Transient coupled thermo-elastic analysis of a 1/8 hollow spherical pressure vessel under
//! linearly ramped internal pressure and inner-wall temperature with outer convective cooling
//! (Afkar, Camari & Paykani 2014).
use crate::prelude::*;
use omp_core::geom::ImportSource;
use std::collections::HashMap;
use std::f64::consts::FRAC_PI_4;

/// Builds a conforming, pole-free 3-block equiangular cube-sphere Hex8 Gmsh v2.2 mesh of the
/// positive octant (`x >= 0, y >= 0, z >= 0`) of a hollow sphere with inner radius `r_i`, outer
/// radius `r_e`, `n` angular cells per cube-face edge, and `nr` radial layers through the wall.
fn octant_sphere_hex8_msh(r_i: f64, r_e: f64, n: usize, nr: usize) -> String {
    let mut node_map: HashMap<(usize, usize, usize, usize), usize> = HashMap::new();
    let mut coords: Vec<[f64; 3]> = Vec::new();

    let mut get_node = |ix: usize, iy: usize, iz: usize, k: usize| -> usize {
        if let Some(&id) = node_map.get(&(ix, iy, iz, k)) {
            return id;
        }
        let ux = (FRAC_PI_4 * ix as f64 / n as f64).tan();
        let uy = (FRAC_PI_4 * iy as f64 / n as f64).tan();
        let uz = (FRAC_PI_4 * iz as f64 / n as f64).tan();
        let inv = 1.0 / (ux * ux + uy * uy + uz * uz).sqrt();
        let r = r_i + (r_e - r_i) * (k as f64 / nr as f64);
        let id = coords.len() + 1;
        coords.push([r * ux * inv, r * uy * inv, r * uz * inv]);
        node_map.insert((ix, iy, iz, k), id);
        id
    };

    let mut elems: Vec<[usize; 8]> = Vec::with_capacity(3 * n * n * nr);
    for k in 0..nr {
        // Block X (ix = n): (+y) x (+z) = +x (radially outward)
        for iy in 0..n {
            for iz in 0..n {
                elems.push([
                    get_node(n, iy, iz, k),
                    get_node(n, iy + 1, iz, k),
                    get_node(n, iy + 1, iz + 1, k),
                    get_node(n, iy, iz + 1, k),
                    get_node(n, iy, iz, k + 1),
                    get_node(n, iy + 1, iz, k + 1),
                    get_node(n, iy + 1, iz + 1, k + 1),
                    get_node(n, iy, iz + 1, k + 1),
                ]);
            }
        }
        // Block Y (iy = n): (+z) x (+x) = +y (radially outward)
        for iz in 0..n {
            for ix in 0..n {
                elems.push([
                    get_node(ix, n, iz, k),
                    get_node(ix, n, iz + 1, k),
                    get_node(ix + 1, n, iz + 1, k),
                    get_node(ix + 1, n, iz, k),
                    get_node(ix, n, iz, k + 1),
                    get_node(ix, n, iz + 1, k + 1),
                    get_node(ix + 1, n, iz + 1, k + 1),
                    get_node(ix + 1, n, iz, k + 1),
                ]);
            }
        }
        // Block Z (iz = n): (+x) x (+y) = +z (radially outward)
        for ix in 0..n {
            for iy in 0..n {
                elems.push([
                    get_node(ix, iy, n, k),
                    get_node(ix + 1, iy, n, k),
                    get_node(ix + 1, iy + 1, n, k),
                    get_node(ix, iy + 1, n, k),
                    get_node(ix, iy, n, k + 1),
                    get_node(ix + 1, iy, n, k + 1),
                    get_node(ix + 1, iy + 1, n, k + 1),
                    get_node(ix, iy + 1, n, k + 1),
                ]);
            }
        }
    }

    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{}\n", coords.len());
    for (idx, p) in coords.iter().enumerate() {
        s.push_str(&format!("{} {:.12e} {:.12e} {:.12e}\n", idx + 1, p[0], p[1], p[2]));
    }
    s.push_str(&format!("$EndNodes\n$Elements\n{}\n", elems.len()));
    for (idx, e) in elems.iter().enumerate() {
        s.push_str(&format!(
            "{} 5 2 0 1 {} {} {} {} {} {} {} {}\n",
            idx + 1,
            e[0],
            e[1],
            e[2],
            e[3],
            e[4],
            e[5],
            e[6],
            e[7]
        ));
    }
    s.push_str("$EndElements\n");
    s
}

/// Transient thermo-elastic pressure vessel (1/8 hollow sphere, `R_i = 0.19 m`, `R_e = 0.20 m`,
/// steel `E = 190 GPa`, `ν = 0.305`, `ρ = 7750 kg/m³`, `α = 9.7e-6 1/K`, `c_p = 486 J/(kg·K)`,
/// `k = 20 W/(m·K)`, `T_0 = 300 K`). Over `t = 0..5 s`, internal pressure ramps linearly
/// `P(t) = 0.2 MPa/s · t` (`0 → 1 MPa`) and inner-wall temperature ramps `T_i(t) = 300 + 40 t`
/// (`300 → 500 K`), while the outer wall convects to `T_∞ = 300 K` at `h = 90 W/(m²·K)`.
///
/// Reference (Afkar, Camari & Paykani 2014; Lamé thick-sphere elasticity):
/// - Pure mechanical Lamé inner-wall hoop stress at `P_i = 1.0 MPa`: `σ_θ,mech(R_i) = 9.52 MPa`
///   (`σ_r = -1.00 MPa`, mechanical von Mises `10.52 MPa`); outer hoop stress `9.02 MPa`.
/// - Thermal diffusivity `κ = k / (ρ c_p) = 5.31e-6 m²/s` (`Fo = κ t / h² = 0.266` at `t = 5 s`):
///   at `t = 5 s`, inner wall reaches `500 K`, outer wall lags at `~345 K` (`ΔT ≈ 155 K`), and
///   thermal bending through the wall dominates stress (`E α ΔT / (1 - ν) ≈ 411 MPa` total span,
///   giving high compressive inner-wall von Mises stress ~280–310 MPa and tensile outer-wall
///   von Mises stress ~110–130 MPa).
pub fn build() -> Project {
    let (r_i, r_e) = (0.19_f64, 0.20_f64);
    let inv_sqrt3 = 1.0 / 3.0_f64.sqrt();

    let mut b = B::new(
        "Spherical pressure vessel - transient thermo-elastic ramp (1/8 octant)",
        "Transient coupled thermo-elastic analysis of a 1/8 hollow steel spherical pressure vessel \
         (R_i = 0.19 m, R_e = 0.20 m, 10 mm wall; E = 190 GPa, nu = 0.305, rho = 7750 kg/m^3, \
         alpha = 9.7e-6 1/K, cp = 486 J/(kg*K), k = 20 W/(m*K), T0 = 300 K) on a structured 3-block \
         equiangular cube-sphere Hexa 8 mesh (576 elements, 3 radial layers; Afkar, Camari & Paykani \
         2014). Roller symmetry constraints hold u_x = 0 on x = 0, u_y = 0 on y = 0, and u_z = 0 on \
         z = 0. Over t = 0..5 s, internal pressure ramps P(t) = 0.2 MPa/s * t (0 to 1 MPa) and \
         inner-wall temperature ramps T(t) = 300 + 40*t (300 to 500 K), while the outer wall \
         convects at h = 90 W/(m^2*K) to 300 K. Reference checks at t = 5 s: pure mechanical Lame \
         inner hoop stress is 9.52 MPa (von Mises 10.52 MPa), whereas the transient through-wall \
         gradient (inner 500 K vs outer ~345 K, Fo = 0.266) drives the dominant thermo-elastic \
         hoop stress (~280-310 MPa compressive at R_i, dropping through a neutral radius to \
         ~110-130 MPa tensile at R_e).",
    );

    b.add_pbr_color(
        "steel_s355",
        "vessel_stainless_steel",
        "Brushed 316L Pressure Vessel Steel",
        [182, 190, 198, 255],
        0.90,
        0.24,
    );

    // Center: 1/8 hollow spherical pressure vessel (thermo-elastic multiphysics Hexa 8).
    let vessel = b.add(
        "fe_solid",
        "VesselOctant",
        400.0,
        220.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(190.0e9)),
            ("nu", n(0.305)),
            ("rho", n(7750.0)),
            ("alpha", n(9.7e-6)),
            ("cp", n(486.0)),
            ("k", n(20.0)),
            ("T0", n(300.0)),
            ("gravity", no()),
        ],
    );
    if let Some(c) = b.p.comp_mut(vessel) {
        c.size = Some([150.0, 86.0]);
        c.material = Some("vessel_stainless_steel".into());
    }

    let msh = octant_sphere_hex8_msh(r_i, r_e, 8, 3);
    let src = ImportSource::from_embedded("spherical_vessel_octant.msh", msh.as_bytes());
    let asset = GeometryAsset {
        name: "VesselOctant".into(),
        dim: GeomDim::D3,
        features: vec![geom_union(GeomOp::VolumeImport { src })],
        interfaces: vec![
            plane_iface("sym_x", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
            plane_iface("sym_y", [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            plane_iface("sym_z", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            geom_iface(
                "inner_wall",
                GeomEntityKind::Face,
                GeomSelector::Tangent {
                    seed: [r_i * inv_sqrt3, r_i * inv_sqrt3, r_i * inv_sqrt3],
                    angle_deg: 25.0,
                },
            ),
            geom_iface(
                "outer_wall",
                GeomEntityKind::Face,
                GeomSelector::Tangent {
                    seed: [r_e * inv_sqrt3, r_e * inv_sqrt3, r_e * inv_sqrt3],
                    angle_deg: 25.0,
                },
            ),
            near_iface("inner_pole", [0.0, 0.0, r_i]),
            near_iface("outer_pole", [0.0, 0.0, r_e]),
        ],
        ..Default::default()
    };
    b.set_geom_mesh(vessel, asset, ElemShape::Hex8, 0.015, 0.0033, 1.3);

    // Left column: three orthogonal symmetry-plane roller supports (u_x = 0, u_y = 0, u_z = 0).
    let sym_x = b.add(
        "fixed_support",
        "SymX",
        120.0,
        110.0,
        &[("cx", yes()), ("cy", no()), ("cz", no()), ("crx", no()), ("cry", no()), ("crz", no())],
    );
    b.con(sym_x, "to", vessel, "sym_x");

    let sym_y = b.add(
        "fixed_support",
        "SymY",
        120.0,
        220.0,
        &[("cx", no()), ("cy", yes()), ("cz", no()), ("crx", no()), ("cry", no()), ("crz", no())],
    );
    b.con(sym_y, "to", vessel, "sym_y");

    let sym_z = b.add(
        "fixed_support",
        "SymZ",
        120.0,
        330.0,
        &[("cx", no()), ("cy", no()), ("cz", yes()), ("crx", no()), ("cry", no()), ("crz", no())],
    );
    b.con(sym_z, "to", vessel, "sym_z");

    // Right column: internal pressure ramp, inner-wall temperature ramp, outer convective cooling.
    let press = b.add(
        "pressure",
        "InnerPressure",
        680.0,
        110.0,
        &[("p", n(1.0e6)), ("fn", f(FnSpec::Ramp { y0: 0.0, slope: 0.2 }))],
    );
    b.con(press, "surface", vessel, "inner_wall");

    let temp_in = b.add(
        "temperature_bc",
        "InnerTempRamp",
        680.0,
        220.0,
        &[("T", f(FnSpec::Ramp { y0: 300.0, slope: 40.0 }))],
    );
    b.con(temp_in, "surface", vessel, "inner_wall");

    let conv_out = b.add(
        "convection_bc",
        "OuterConvection",
        680.0,
        330.0,
        &[("h", n(90.0)), ("Tinf", fc(300.0))],
    );
    b.con(conv_out, "surface", vessel, "outer_wall");

    b.note(
        100.0,
        25.0,
        "Afkar et al. (2014) 1/8 sphere (R_i = 0.19 m, R_e = 0.20 m): inner P = 0.2t MPa and \
         T = 300 + 40t K over 5 s, outer h = 90 W/(m^2*K) at 300 K.",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 5.0;
    s.dt = 0.1;
    s.out_dt = 0.25;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 20;
    s.tol = 1e-6;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
