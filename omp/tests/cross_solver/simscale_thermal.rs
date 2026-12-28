//! Cross-solver thermal, radiation, and thermomechanics agreement comparisons against publicly
//! accessible SimScale OpenFOAM and Code_Aster results:
//!
//! 1. **Case #31 — Radiation in a closed cylinder (`radiation-validation-case-1`)**:
//!    - Cylinder `r = 25 mm`, `h = 150 mm`, black walls (`eps = 1.0`): bottom `A1` and side `A2`
//!      at `1773 K`, top `A3` at `300.15 K`.
//!    - Analytic coaxial-disk view factor `F_13 = 19 - 6*sqrt(10) = 0.026334`:
//!      `Q_A1 = -28.95 W`, `Q_A2 = -1070.36 W`, `Q_A3 = +1099.31 W` (absorbed-positive sign).
//!    - SimScale OpenFOAM (2.5M tet, fine radiation resolution):
//!      `Q_A1 = -28.847 W`, `Q_A2 = -1073.188 W`, `Q_A3 = +1099.619 W` (balance `-2.416 W`).
//!    - Compared in OMP using (i) `omp::radiation::Enclosure` with exact coaxial-disk view factors,
//!      (ii) 3D BVH ray-casting S2S (`omp::radiation::view_factors_raycast`), and (iii) 3D
//!      discrete-ordinates `DoSolver` (`Quadrature::Product`, transparent cavity).
//! 2. **Case #83 — Hollow sphere with convection and radiation (`hollow-sphere-convection-radiation`,
//!    Code_Aster TPNV01)**:
//!    - Hollow sphere `R_i = 0.300 m`, `R_e = 0.392 m`, `k = 40 W/(m*K)`. Outer convection
//!      `h = 133.5 W/(m^2*K)` to `20 C`; inner radiation `eps = 0.6` from `500 C`.
//!    - SimScale Code_Aster: Tet4 (1,372 nodes) `91.743 / 71.209 C`, Tet10 (9,608 nodes)
//!      `91.771 / 71.220 C` (TPNV01 reference `91.77 / 71.22 C` using `sigma = 5.73e-8`).
//!    - Compared in OMP with 3D `fe_solid` (`Thermal (multiphysics)`, structured spherical Hexa 8
//!      sector) + `convection_bc` + `radiation_bc`, explicitly distinguishing the TPNV01 constant
//!      `5.73e-8` (via scaled emissivity) from CODATA 2018 `5.670374419e-8` (`~91.055 / 70.709 C`).
//! 3. **Case #84 — Volumetric power release in a hollow sphere (`release-of-power-in-a-hollow-sphere`,
//!    Code_Aster TPLV06)**:
//!    - Hollow sphere `R_i = 1.0 m`, `R_e = 2.0 m`, `k = 1.0 W/(m*K)`, `T(R_i) = T(R_e) = 20 C`,
//!      uniform volumetric source `Q = 100 W/m^3`.
//!    - Analytic & SimScale Code_Aster (Hex20 / Tet10) at `r = 1.25, 1.50, 1.75 m`:
//!      `30.625 / 32.500 / 28.482 C` (Hex8 245n: `30.510 / 32.390 / 28.418 C`; Tet4 2,094n:
//!      `30.549 / 32.426 / 28.447 C`).
//!    - Compared in OMP with 3D `fe_solid` (`Thermal (multiphysics)`, structured spherical Hexa 8
//!      sector) + `heat_source` at two radial resolutions (`nr = 8` and `nr = 16`).
//! 4. **Case #95 — Thick hollow thermoelastic cylinder (`thermoelastic-cylinder`, Code_Aster HPLA100)**:
//!    - Quarter hollow cylinder `R_i = 19.5 m`, `R_e = 20.5 m`, `L = 10.0 m`, `E = 200 GPa`
//!      (`2.0e11 Pa`; the SimScale page prints `20 Pa` as a unit typo), `nu = 0.3`,
//!      `alpha = 1e-5 1/C`, `T_ref = 0 C`, plane-strain ends (`DZ = 0`) and symmetry rollers.
//!    - Uniform `T = +0.1 C`: analytic & SimScale Tet10 `sigma_zz = -0.2000 MPa`.
//!    - Radial gradient `T_i = -0.5 C`, `T_e = +0.5 C`: HPLA100 `sigma_zz = +1.43214 / -1.42500 MPa`,
//!      SimScale Tet10 `+1.4342 / -1.4228 MPa` (Tet4 `+1.1593 / -1.1943 MPa`).
//!    - Compared in OMP with 3D `fe_solid` (`Thermo-elastic (multiphysics)`, cosine-clustered
//!      Hexa 8 quarter cylinder).
//!
//! Reference provenance:
//! - SimScale Case #31 (OpenFOAM): https://www.simscale.com/docs/validation-cases/radiation-validation-case-1/
//! - SimScale Case #83 (Code_Aster): https://www.simscale.com/docs/validation-cases/hollow-sphere-convection-radiation/
//! - SimScale Case #84 (Code_Aster): https://www.simscale.com/docs/validation-cases/release-of-power-in-a-hollow-sphere/
//! - SimScale Case #95 (Code_Aster): https://www.simscale.com/docs/validation-cases/thermoelastic-cylinder/
//! - Date read: 2026-12-27.
//! - Published performance metrics: none published (recorded in `data/simscale_thermal.json`).

use crate::common::*;
use omp::model::SteppingMode;
use omp::pde::fvm::mesh::{CellShape, Mesh, MeshBuilder, V3};
use omp::pde::fvm::radiation_do::{DoSolver, Quadrature, RadBc, Spectral};
use omp::radiation::{Enclosure, Scene, Surface, ViewFactors, f_coaxial_disks, view_factors_raycast};
use omp::thermal_net::SIGMA;
use serde::Deserialize;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

#[derive(Deserialize)]
struct RadCylGeom {
    radius_m: f64,
    height_m: f64,
}

#[derive(Deserialize)]
struct RadCylBc {
    t_a1_bottom_k: f64,
    t_a2_side_k: f64,
    t_a3_top_k: f64,
    emissivity: f64,
}

#[derive(Deserialize)]
struct RadFluxTriple {
    a1_bottom: f64,
    a2_side: f64,
    a3_top: f64,
}

#[derive(Deserialize)]
struct RadSimScaleSets {
    fine: RadFluxTriple,
}

#[derive(Deserialize)]
struct RadCylCase {
    geometry: RadCylGeom,
    bc: RadCylBc,
    analytic_q_w: RadFluxTriple,
    simscale_q_w: RadSimScaleSets,
}

#[derive(Deserialize)]
struct SphereGeom {
    r_inner_m: f64,
    r_outer_m: f64,
}

#[derive(Deserialize)]
struct SphereMat {
    k_w_m_k: f64,
    rho_kg_m3: f64,
    cp_j_kg_k: f64,
}

#[derive(Deserialize)]
struct SphereConvRadBc {
    h_outer_w_m2_k: f64,
    t_conv_c: f64,
    emissivity_inner: f64,
    t_rad_c: f64,
    sigma_tpnv01_w_m2_k4: f64,
    sigma_codata_w_m2_k4: f64,
}

#[derive(Deserialize)]
struct SphereTempPair {
    t_inner: f64,
    t_outer: f64,
}

#[derive(Deserialize)]
struct SphereSimScaleSets {
    tet4_1372n: SphereTempPair,
    tet10_9608n: SphereTempPair,
}

#[derive(Deserialize)]
struct HollowSphereConvRadCase {
    geometry: SphereGeom,
    material: SphereMat,
    bc: SphereConvRadBc,
    reference_c: SphereTempPair,
    simscale_c: SphereSimScaleSets,
}

#[derive(Deserialize)]
struct PowerBc {
    t_wall_c: f64,
    q_vol_w_m3: f64,
}

#[derive(Deserialize)]
struct PowerSimScale {
    hex8_245n: [f64; 3],
    hex20_515n: [f64; 3],
    tet4_2094n: [f64; 3],
    tet10_14939n: [f64; 3],
}

#[derive(Deserialize)]
struct HollowSpherePowerCase {
    geometry: SphereGeom,
    material: SphereMat,
    bc: PowerBc,
    radii_m: [f64; 3],
    analytic_c: [f64; 3],
    simscale_c: PowerSimScale,
}

#[derive(Deserialize)]
struct CylGeom {
    r_inner_m: f64,
    r_outer_m: f64,
    length_m: f64,
}

#[derive(Deserialize)]
struct CylMat {
    e_pa: f64,
    nu: f64,
    rho_kg_m3: f64,
    alpha_1_c: f64,
    t_ref_c: f64,
}

#[derive(Deserialize)]
struct CylBending {
    t_inner_c: f64,
    t_outer_c: f64,
    analytic_sigma_zz_inner_mpa: f64,
    analytic_sigma_zz_outer_mpa: f64,
    simscale_tet10_inner_mpa: f64,
    simscale_tet10_outer_mpa: f64,
}

#[derive(Deserialize)]
struct CylUniform {
    t_uniform_c: f64,
    analytic_sigma_zz_mpa: f64,
    simscale_tet10_inner_mpa: f64,
    simscale_tet10_outer_mpa: f64,
}

#[derive(Deserialize)]
struct ThermoelasticCylCase {
    geometry: CylGeom,
    material: CylMat,
    bending_case: CylBending,
    uniform_case: CylUniform,
}

#[derive(Deserialize)]
struct SimScaleThermalCases {
    radiation_cylinder: RadCylCase,
    hollow_sphere_convection_radiation: HollowSphereConvRadCase,
    hollow_sphere_power_release: HollowSpherePowerCase,
    thermoelastic_cylinder: ThermoelasticCylCase,
}

#[derive(Deserialize)]
struct SimScaleThermalDataset {
    cases: SimScaleThermalCases,
}

fn load_dataset() -> SimScaleThermalDataset {
    cross_solver::parse_typed_checked("simscale_thermal", include_str!("data/simscale_thermal.json"))
}

/// Builds a 3D quarter-cylinder FVM mesh (`r in [0, r_cyl]`, `theta in [0, pi/2]`, `z in [0, h]`)
/// with triangular prisms on the axis and hexahedra on outer radial rings.
fn quarter_cylinder_fvm_mesh(r_cyl: f64, height: f64, nr: usize, nt: usize, nz: usize) -> Mesh {
    let mut mb = MeshBuilder::new(3, 1.0);
    let per_layer = 1 + nr * (nt + 1);
    for k in 0..=nz {
        let z = height * (k as f64 / nz as f64);
        mb.points.push([0.0, 0.0, z]);
        for ir in 1..=nr {
            let r = r_cyl * (ir as f64 / nr as f64);
            for it in 0..=nt {
                let th = FRAC_PI_2 * (it as f64 / nt as f64);
                mb.points.push([r * th.cos(), r * th.sin(), z]);
            }
        }
    }
    let axis = |k: usize| k * per_layer;
    let ring = |k: usize, ir: usize, it: usize| k * per_layer + 1 + (ir - 1) * (nt + 1) + it;
    for k in 0..nz {
        for it in 0..nt {
            mb.cells.push(CellShape::Prism([
                axis(k),
                ring(k, 1, it),
                ring(k, 1, it + 1),
                axis(k + 1),
                ring(k + 1, 1, it),
                ring(k + 1, 1, it + 1),
            ]));
            for ir in 1..nr {
                mb.cells.push(CellShape::Hex([
                    ring(k, ir, it),
                    ring(k, ir + 1, it),
                    ring(k, ir + 1, it + 1),
                    ring(k, ir, it + 1),
                    ring(k + 1, ir, it),
                    ring(k + 1, ir + 1, it),
                    ring(k + 1, ir + 1, it + 1),
                    ring(k + 1, ir, it + 1),
                ]));
            }
        }
    }
    let eps = 1e-7;
    mb.build(
        &|c: V3, n: V3| {
            if c[2] < eps {
                "a1_bottom".into()
            } else if (c[2] - height).abs() < eps {
                "a3_top".into()
            } else if c[0] < eps && n[0] < -0.5 {
                "sym_x".into()
            } else if c[1] < eps && n[1] < -0.5 {
                "sym_y".into()
            } else {
                "a2_side".into()
            }
        },
        &[],
    )
    .expect("build quarter-cylinder FVM mesh")
}

/// Builds a closed 3D triangulated cylinder with inward-facing radiating normals (`A1` bottom,
/// `A2` curved side wall, `A3` top) for BVH S2S ray-casting.
fn closed_cylinder_s2s_surfaces(r: f64, h: f64, n_seg: usize, eps: f64) -> Vec<Surface> {
    let mut bottom_tris = Vec::with_capacity(n_seg);
    let mut top_tris = Vec::with_capacity(n_seg);
    let mut side_tris = Vec::with_capacity(2 * n_seg);
    let c_bot = [0.0, 0.0, 0.0];
    let c_top = [0.0, 0.0, h];
    for k in 0..n_seg {
        let th0 = TAU * (k as f64) / (n_seg as f64);
        let th1 = TAU * ((k + 1) as f64) / (n_seg as f64);
        let b0 = [r * th0.cos(), r * th0.sin(), 0.0];
        let b1 = [r * th1.cos(), r * th1.sin(), 0.0];
        let t0 = [r * th0.cos(), r * th0.sin(), h];
        let t1 = [r * th1.cos(), r * th1.sin(), h];
        // Bottom A1 radiates into +z: (b0 - c_bot) x (b1 - c_bot) -> +z
        bottom_tris.push([c_bot, b0, b1]);
        // Top A3 radiates into -z: (t1 - c_top) x (t0 - c_top) -> -z
        top_tris.push([c_top, t1, t0]);
        // Side A2 radiates radially inward (-r_hat): (t0 - b0) x (t1 - b0) = (+z) x (+theta) = -r_hat
        side_tris.push([b0, t0, t1]);
        side_tris.push([b0, t1, b1]);
    }
    vec![
        Surface { name: "A1".into(), tris: bottom_tris, emissivity: eps, absorptivity: eps },
        Surface { name: "A2".into(), tris: side_tris, emissivity: eps, absorptivity: eps },
        Surface { name: "A3".into(), tris: top_tris, emissivity: eps, absorptivity: eps },
    ]
}

/// Writes a structured Gmsh v2.2 Hex8 mesh of a first-octant spherical shell sector
/// (`r in [ri, re]`, `alpha in [0, half_angle]`, `beta in [0, half_angle]`) so that the radial
/// ray `(r, 0, 0)` lies on the mesh boundary surface, and returns exact outer-surface vertex
/// coordinates for `Selector::Paint`.
fn write_sphere_sector_hex_mesh(
    path: &str,
    ri: f64,
    re: f64,
    nr: usize,
    na: usize,
    nb: usize,
    half_angle: f64,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let id = |ir: usize, ia: usize, ib: usize| (ir * (na + 1) + ia) * (nb + 1) + ib + 1;
    let n_nodes = (nr + 1) * (na + 1) * (nb + 1);
    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{n_nodes}\n");
    let mut inner_pts = Vec::with_capacity((na + 1) * (nb + 1));
    let mut outer_pts = Vec::with_capacity((na + 1) * (nb + 1));
    for ir in 0..=nr {
        let r = ri + (re - ri) * (ir as f64) / (nr as f64);
        for ia in 0..=na {
            let alpha = half_angle * (ia as f64) / (na as f64);
            for ib in 0..=nb {
                let beta = half_angle * (ib as f64) / (nb as f64);
                let pt = [r * beta.cos() * alpha.cos(), r * beta.cos() * alpha.sin(), r * beta.sin()];
                if ir == 0 {
                    inner_pts.push(pt);
                } else if ir == nr {
                    outer_pts.push(pt);
                }
                s += &format!("{} {:.17e} {:.17e} {:.17e}\n", id(ir, ia, ib), pt[0], pt[1], pt[2]);
            }
        }
    }
    s += &format!("$EndNodes\n$Elements\n{}\n", nr * na * nb);
    let mut eid = 0usize;
    for ir in 0..nr {
        for ia in 0..na {
            for ib in 0..nb {
                eid += 1;
                // (e_r x e_alpha) . e_beta = +1 > 0 everywhere on [0, half_angle]^2
                let c = [
                    id(ir, ia, ib),
                    id(ir + 1, ia, ib),
                    id(ir + 1, ia + 1, ib),
                    id(ir, ia + 1, ib),
                    id(ir, ia, ib + 1),
                    id(ir + 1, ia, ib + 1),
                    id(ir + 1, ia + 1, ib + 1),
                    id(ir, ia + 1, ib + 1),
                ];
                s += &format!(
                    "{eid} 5 2 0 1 {} {} {} {} {} {} {} {}\n",
                    c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]
                );
            }
        }
    }
    s += "$EndElements\n";
    std::fs::write(path, s).expect("write spherical sector Hex8 mesh");
    (inner_pts, outer_pts)
}

/// Solves the steady spherical convection-radiation problem analytically by Newton iteration for
/// a given Stefan-Boltzmann constant `sigma`. Returns `(t_inner_c, t_outer_c)`.
fn hollow_sphere_conv_rad_exact(
    ri: f64,
    re: f64,
    k: f64,
    h: f64,
    t_conv_c: f64,
    eps: f64,
    t_rad_c: f64,
    sigma: f64,
) -> (f64, f64) {
    let r_cond = ri * ri * (1.0 / ri - 1.0 / re) / k;
    let r_conv = (ri / re).powi(2) / h;
    let r_tot = r_cond + r_conv;
    let t_conv_k = t_conv_c + 273.15;
    let t_rad_k = t_rad_c + 273.15;
    let mut ti = 365.0_f64;
    for _ in 0..60 {
        let q = eps * sigma * (t_rad_k.powi(4) - ti.powi(4));
        let f = (ti - t_conv_k) - q * r_tot;
        let df = 1.0 + 4.0 * eps * sigma * ti.powi(3) * r_tot;
        ti -= f / df;
    }
    let q = eps * sigma * (t_rad_k.powi(4) - ti.powi(4));
    let te = t_conv_k + q * r_conv;
    (ti - 273.15, te - 273.15)
}

#[test]
fn simscale_case31_radiation_in_cylinder() {
    let ds = load_dataset();
    let c = &ds.cases.radiation_cylinder;
    let (r, h) = (c.geometry.radius_m, c.geometry.height_m);
    let (t1, t2, t3, eps) = (c.bc.t_a1_bottom_k, c.bc.t_a2_side_k, c.bc.t_a3_top_k, c.bc.emissivity);

    // 1. Exact coaxial-disk S2S Enclosure network
    let a1 = PI * r * r;
    let a3 = a1;
    let a2 = TAU * r * h;
    let f13 = f_coaxial_disks(r, r, h);
    let f12 = 1.0 - f13;
    let f31 = f13;
    let f32 = 1.0 - f31;
    let f21 = (a1 / a2) * f12;
    let f23 = (a3 / a2) * f32;
    let f22 = 1.0 - f21 - f23;
    let vf_exact = ViewFactors {
        n: 3,
        area: vec![a1, a2, a3],
        f: vec![0.0, f12, f13, f21, f22, f23, f31, f32, 0.0],
        f_env: vec![0.0; 3],
        rays: 0,
    };
    let enc_exact = Enclosure::new(&vf_exact, &[eps, eps, eps]).unwrap();
    // Negate `net_flux` (emitted-positive) to match SimScale's absorbed-positive convention.
    let q_exact: Vec<f64> = enc_exact.net_flux(&[t1, t2, t3], t3).into_iter().map(|q| -q).collect();

    // 2. 3D BVH ray-casting S2S on closed 96-sided cylinder (`view_factors_raycast`)
    let surfs = closed_cylinder_s2s_surfaces(r, h, 96, eps);
    let scene = Scene::new(&surfs).unwrap();
    let mut vf_ray = view_factors_raycast(&scene, 80_000);
    vf_ray.enforce_reciprocity(true);
    let enc_ray = Enclosure::new(&vf_ray, &[eps, eps, eps]).unwrap();
    let q_ray: Vec<f64> = enc_ray.net_flux(&[t1, t2, t3], t3).into_iter().map(|q| -q).collect();

    // 3. 3D Discrete Ordinates (`DoSolver`) on quarter-cylinder mesh, transparent medium
    let mesh = quarter_cylinder_fvm_mesh(r, h, 6, 12, 24);
    let bcs: Vec<RadBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "a1_bottom" => RadBc::Wall { t: t1, emissivity: eps },
            "a2_side" => RadBc::Wall { t: t2, emissivity: eps },
            "a3_top" => RadBc::Wall { t: t3, emissivity: eps },
            _ => RadBc::Symmetry,
        })
        .collect();
    let mut do_solver = DoSolver::new(
        &mesh,
        Quadrature::Product { n_polar: 20, n_azimuth: 16 },
        Spectral::Gray { kappa: 0.0 },
        0.0,
        bcs,
    )
    .unwrap();
    do_solver.tol = 1e-10;
    do_solver.max_iter = 200;
    let temps = vec![t3; mesh.n_cells()];
    let do_res = do_solver.solve(&mesh, &temps).unwrap();
    assert!(do_res.converged, "3D DO solver did not converge");
    let patch_q = |name: &str| -> f64 {
        let pi = mesh.patch(name).unwrap();
        4.0 * mesh.patches[pi]
            .faces()
            .map(|f| do_res.wall_flux[f - mesh.n_internal] * mesh.mag_sf[f])
            .sum::<f64>()
    };
    let (q_do_a1, q_do_a2, q_do_a3) = (patch_q("a1_bottom"), patch_q("a2_side"), patch_q("a3_top"));
    let do_bal = (q_do_a1 + q_do_a2 + q_do_a3).abs() / q_do_a3.abs();

    let ss = &c.simscale_q_w.fine;
    let an = &c.analytic_q_w;
    println!(
        "SimScale #31 cylinder radiation [W] (A1 / A2 / A3): \
         exact S2S = ({:.2}, {:.2}, {:.2}), BVH raycast S2S = ({:.2}, {:.2}, {:.2}), \
         3D DO = ({q_do_a1:.2}, {q_do_a2:.2}, {q_do_a3:.2}, bal={do_bal:.1e}); \
         SimScale OpenFOAM = ({:.3}, {:.3}, {:.3}), analytic = ({:.2}, {:.2}, {:.2})",
        q_exact[0], q_exact[1], q_exact[2],
        q_ray[0], q_ray[1], q_ray[2],
        ss.a1_bottom, ss.a2_side, ss.a3_top,
        an.a1_bottom, an.a2_side, an.a3_top,
    );

    measure("rad_cyl_s2s_a1_vs_simscale", q_ray[0], ss.a1_bottom);
    measure("rad_cyl_s2s_a2_vs_simscale", q_ray[1], ss.a2_side);
    measure("rad_cyl_s2s_a3_vs_simscale", q_ray[2], ss.a3_top);
    measure("rad_cyl_do_a1_vs_simscale", q_do_a1, ss.a1_bottom);
    measure("rad_cyl_do_a2_vs_simscale", q_do_a2, ss.a2_side);
    measure("rad_cyl_do_a3_vs_simscale", q_do_a3, ss.a3_top);

    // Exact S2S reproduces analytical view-factor solution to < 0.05 % and agrees with SimScale
    // OpenFOAM (which includes minor convective fluid heating) within 0.5 %.
    assert_rel_below(q_exact[0], an.a1_bottom, 5e-4, "exact S2S A1 vs analytic");
    assert_rel_below(q_exact[1], an.a2_side, 5e-4, "exact S2S A2 vs analytic");
    assert_rel_below(q_exact[2], an.a3_top, 5e-4, "exact S2S A3 vs analytic");
    assert_rel_below(q_exact[0], ss.a1_bottom, 5e-3, "exact S2S A1 vs SimScale OpenFOAM");
    assert_rel_below(q_exact[1], ss.a2_side, 5e-3, "exact S2S A2 vs SimScale OpenFOAM");
    assert_rel_below(q_exact[2], ss.a3_top, 5e-3, "exact S2S A3 vs SimScale OpenFOAM");

    // 3D BVH ray-casting S2S (80k Halton rays, 96-gon) agrees with SimScale OpenFOAM within 3 %
    // on the small 2.6 % end-to-end A1 exchange and 1 % on A2 and A3, with zero energy imbalance.
    assert_rel_below(q_ray[0], ss.a1_bottom, 0.03, "BVH S2S A1 vs SimScale OpenFOAM");
    assert_rel_below(q_ray[1], ss.a2_side, 0.01, "BVH S2S A2 vs SimScale OpenFOAM");
    assert_rel_below(q_ray[2], ss.a3_top, 0.01, "BVH S2S A3 vs SimScale OpenFOAM");
    assert!((q_ray[0] + q_ray[1] + q_ray[2]).abs() < 1e-9 * q_ray[2].abs(), "BVH S2S energy balance");

    // 3D DO closes the radiative balance to < 1e-6 and agrees with SimScale OpenFOAM within 2 % on
    // A3 (total absorbed) and 3 % on A2 (dominant side emission). On the slender h/r = 6 tube,
    // first-order step upwind false scattering smears part of the small 2.6 % A1->A3 beam onto A2,
    // justifying a 30 % band on A1 while confirming sign and magnitude.
    assert!(do_bal < 1e-6, "3D DO energy balance {do_bal:.2e}");
    assert_rel_below(q_do_a3, ss.a3_top, 0.02, "3D DO A3 vs SimScale OpenFOAM");
    assert_rel_below(q_do_a2, ss.a2_side, 0.03, "3D DO A2 vs SimScale OpenFOAM");
    assert!(q_do_a1 < 0.0, "3D DO A1 must emit net radiation (got {q_do_a1:.2} W)");
    assert_rel_below(q_do_a1, ss.a1_bottom, 0.30, "3D DO A1 vs SimScale OpenFOAM (h/r=6 step false scattering)");
}

#[test]
fn simscale_case83_hollow_sphere_convection_radiation() {
    let ds = load_dataset();
    let c = &ds.cases.hollow_sphere_convection_radiation;
    let (ri, re) = (c.geometry.r_inner_m, c.geometry.r_outer_m);
    let (k, rho, cp) = (c.material.k_w_m_k, c.material.rho_kg_m3, c.material.cp_j_kg_k);
    let (h, t_conv_c, eps, t_rad_c) =
        (c.bc.h_outer_w_m2_k, c.bc.t_conv_c, c.bc.emissivity_inner, c.bc.t_rad_c);

    // Independent analytical verification of both TPNV01 (sigma = 5.73e-8) and CODATA 2018.
    let (ti_tpnv_exact, te_tpnv_exact) =
        hollow_sphere_conv_rad_exact(ri, re, k, h, t_conv_c, eps, t_rad_c, c.bc.sigma_tpnv01_w_m2_k4);
    let (ti_codata_exact, te_codata_exact) =
        hollow_sphere_conv_rad_exact(ri, re, k, h, t_conv_c, eps, t_rad_c, c.bc.sigma_codata_w_m2_k4);
    assert_abs_below(ti_tpnv_exact, c.reference_c.t_inner, 0.01, "TPNV01 analytic T_inner check");
    assert_abs_below(te_tpnv_exact, c.reference_c.t_outer, 0.01, "TPNV01 analytic T_outer check");

    let run_sphere = |nr: usize, eff_eps: f64, tag: &str| -> (f64, f64) {
        let path = std::env::temp_dir()
            .join(format!("omp_simscale_sphere83_{}_{tag}_{nr}.msh", std::process::id()))
            .to_string_lossy()
            .to_string();
        let (inner_pts, outer_pts) = write_sphere_sector_hex_mesh(&path, ri, re, nr, 4, 4, PI / 12.0);
        let mut bld = B::new("SimScale #83 hollow sphere conv-rad", "");
        let sph = bld.add(
            "fe_solid",
            "Sphere",
            300.0,
            100.0,
            &[
                ("physics", ch("Thermal (multiphysics)")),
                ("element", ch("Hexa 8 (corotational)")),
                ("k", n(k)),
                ("rho", n(rho)),
                ("cp", n(cp)),
                ("T0", n(t_conv_c + 273.15 + 60.0)),
            ],
        );
        bld.set_fe(
            sph,
            FePart {
                dim: PartDim::Solid,
                features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
                plane: Plane::default(),
                areas: vec![
                    fe::Area {
                        name: "inner".into(),
                        sel: vec![fe::Selector::Paint { pts: inner_pts, radius: 1e-4 }],
                        surface_only: true,
                    },
                    fe::Area {
                        name: "outer".into(),
                        sel: vec![fe::Selector::Paint { pts: outer_pts, radius: 1e-4 }],
                        surface_only: true,
                    },
                ],
            },
        );
        let rad = bld.add(
            "radiation_bc",
            "InnerRad",
            100.0,
            100.0,
            &[("Tenv", f(FnSpec::Const { v: t_rad_c + 273.15 })), ("emissivity", n(eff_eps))],
        );
        bld.con(rad, "surface", sph, "inner");
        let conv = bld.add(
            "convection_bc",
            "OuterConv",
            500.0,
            100.0,
            &[("h", n(h)), ("Tinf", f(FnSpec::Const { v: t_conv_c + 273.15 }))],
        );
        bld.con(conv, "surface", sph, "outer");
        let mut p = bld.p;
        // Diffusion time (re - ri)^2 / (k/(rho*cp)) = 2.1e-4 s, lumped convective tau = 6.9e-4 s;
        // 0.05 s (> 70 tau) with 20 implicit Euler steps reaches steady state to < 1e-10.
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.integrator = Integrator::EulerImplicit;
        p.study.gravity = [0.0; 3];
        p.study.t_end = 0.05;
        p.study.dt = 0.0025;
        p.study.out_dt = 0.01;
        let r = run(&p, 0);
        let _ = std::fs::remove_file(&path);
        assert_run_finite("simscale_case83", &r);
        (
            last(&r, "Sphere", "inner temperature mean") - 273.15,
            last(&r, "Sphere", "outer temperature mean") - 273.15,
        )
    };

    // (i) Matched TPNV01 Stefan-Boltzmann constant (5.73e-8 via scaled emissivity): direct
    // cross-solver comparison with SimScale Code_Aster Tet4 (1,372n) and Tet10 (9,608n).
    let eps_tpnv01 = eps * (c.bc.sigma_tpnv01_w_m2_k4 / SIGMA);
    let (ti_c, te_c) = run_sphere(4, eps_tpnv01, "tpnv");
    let (ti_f, te_f) = run_sphere(8, eps_tpnv01, "tpnv");

    // (ii) Nominal emissivity with OMP's CODATA 2018 Stefan-Boltzmann constant (5.670374419e-8).
    let (ti_cod, te_cod) = run_sphere(8, eps, "codata");

    let ss_tet4 = &c.simscale_c.tet4_1372n;
    let ss_tet10 = &c.simscale_c.tet10_9608n;
    println!(
        "SimScale #83 hollow sphere [C]: OMP TPNV01 coarse=({ti_c:.3}, {te_c:.3}) fine=({ti_f:.3}, {te_f:.3}) \
         vs SimScale Tet4 ({:.3}, {:.3}) / Tet10 ({:.3}, {:.3}); \
         OMP CODATA=({ti_cod:.3}, {te_cod:.3}) vs exact CODATA ({ti_codata_exact:.3}, {te_codata_exact:.3})",
        ss_tet4.t_inner, ss_tet4.t_outer, ss_tet10.t_inner, ss_tet10.t_outer
    );

    measure("sphere83_ti_vs_simscale_tet10", ti_f, ss_tet10.t_inner);
    measure("sphere83_te_vs_simscale_tet10", te_f, ss_tet10.t_outer);
    measure("sphere83_ti_codata_vs_exact", ti_cod, ti_codata_exact);
    measure("sphere83_te_codata_vs_exact", te_cod, te_codata_exact);

    // 0.5 % (~0.4 C) tolerance on nr = 8 linear Hexa8 spherical shell (angular chord factor cancels
    // identically between inner and outer faces; only O(dr^2) radial discretization remains).
    assert_rel_below(ti_f, ss_tet10.t_inner, 5e-3, "TPNV01 T_inner vs SimScale Code_Aster Tet10");
    assert_rel_below(te_f, ss_tet10.t_outer, 5e-3, "TPNV01 T_outer vs SimScale Code_Aster Tet10");
    assert_rel_below(ti_f, ss_tet4.t_inner, 5e-3, "TPNV01 T_inner vs SimScale Code_Aster Tet4");
    assert_rel_below(te_f, ss_tet4.t_outer, 5e-3, "TPNV01 T_outer vs SimScale Code_Aster Tet4");
    assert!((ti_f - ti_c).abs() < 0.5 && (te_f - te_c).abs() < 0.5, "sphere83 mesh shift too large");

    assert_rel_below(ti_cod, ti_codata_exact, 5e-3, "CODATA T_inner vs analytic");
    assert_rel_below(te_cod, te_codata_exact, 5e-3, "CODATA T_outer vs analytic");
    assert!(
        ti_f - ti_cod > 0.4 && ti_f - ti_cod < 1.1,
        "expected ~0.72 K shift between TPNV01 (5.73e-8) and CODATA (5.6704e-8), got {:.3} K",
        ti_f - ti_cod
    );
}

#[test]
fn simscale_case84_hollow_sphere_power_release() {
    let ds = load_dataset();
    let c = &ds.cases.hollow_sphere_power_release;
    let (ri, re) = (c.geometry.r_inner_m, c.geometry.r_outer_m);
    let (k, rho, cp) = (c.material.k_w_m_k, c.material.rho_kg_m3, c.material.cp_j_kg_k);
    let (t_wall_c, q_vol) = (c.bc.t_wall_c, c.bc.q_vol_w_m3);

    // Independent analytical formula check (Code_Aster TPLV06)
    let exact_c = |r: f64| -> f64 {
        t_wall_c
            + (q_vol / (6.0 * k))
                * ((re * re - ri * ri) * (1.0 / ri - 1.0 / r) / (1.0 / ri - 1.0 / re) - (r * r - ri * ri))
    };
    for (&r, &ref_c) in c.radii_m.iter().zip(&c.analytic_c) {
        assert_abs_below(exact_c(r), ref_c, 0.002, "TPLV06 analytic check");
    }

    let run_power = |nr: usize| -> [f64; 3] {
        let path = std::env::temp_dir()
            .join(format!("omp_simscale_sphere84_{}_{nr}.msh", std::process::id()))
            .to_string_lossy()
            .to_string();
        let (inner_pts, outer_pts) = write_sphere_sector_hex_mesh(&path, ri, re, nr, 4, 4, PI / 12.0);
        let mut bld = B::new("SimScale #84 hollow sphere volumetric power", "");
        let sph = bld.add(
            "fe_solid",
            "Sphere",
            300.0,
            100.0,
            &[
                ("physics", ch("Thermal (multiphysics)")),
                ("element", ch("Hexa 8 (corotational)")),
                ("k", n(k)),
                ("rho", n(rho)),
                ("cp", n(cp)),
                ("T0", n(t_wall_c + 273.15)),
            ],
        );
        bld.set_fe(
            sph,
            FePart {
                dim: PartDim::Solid,
                features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
                plane: Plane::default(),
                areas: vec![
                    fe::Area {
                        name: "inner".into(),
                        sel: vec![fe::Selector::Paint { pts: inner_pts, radius: 1e-4 }],
                        surface_only: true,
                    },
                    fe::Area {
                        name: "outer".into(),
                        sel: vec![fe::Selector::Paint { pts: outer_pts, radius: 1e-4 }],
                        surface_only: true,
                    },
                    all_area("all"),
                    near_area("r125", [c.radii_m[0], 0.0, 0.0]),
                    near_area("r150", [c.radii_m[1], 0.0, 0.0]),
                    near_area("r175", [c.radii_m[2], 0.0, 0.0]),
                ],
            },
        );
        for (name, area, y) in [("WallIn", "inner", 100.0f32), ("WallOut", "outer", 180.0)] {
            let tb = bld.add("temperature_bc", name, 100.0, y, &[("T", f(FnSpec::Const { v: t_wall_c + 273.15 }))]);
            bld.con(tb, "surface", sph, area);
        }
        let src = bld.add("heat_source", "Power", 500.0, 100.0, &[("q", f(FnSpec::Const { v: q_vol }))]);
        bld.con(src, "region", sph, "all");
        let mut p = bld.p;
        // Diffusion time (re - ri)^2 / (pi^2 * alpha) = 0.101 s -> 5 s (50 tau) reaches steady state.
        p.study.kind = StudyKind::Transient;
        p.study.substeps.mode = SteppingMode::Fixed;
        p.study.integrator = Integrator::EulerImplicit;
        p.study.gravity = [0.0; 3];
        p.study.t_end = 5.0;
        p.study.dt = 0.25;
        p.study.out_dt = 1.0;
        let r = run(&p, 0);
        let _ = std::fs::remove_file(&path);
        assert_run_finite("simscale_case84", &r);
        [
            last(&r, "Sphere", "r125 temperature mean") - 273.15,
            last(&r, "Sphere", "r150 temperature mean") - 273.15,
            last(&r, "Sphere", "r175 temperature mean") - 273.15,
        ]
    };

    let t_coarse = run_power(8);
    let t_fine = run_power(16);
    println!(
        "SimScale #84 hollow sphere power [C] at r=1.25/1.50/1.75 m: \
         OMP nr=8 {:?}, nr=16 {:?}; SimScale Hex8 {:?}, Hex20 {:?}, Tet4 {:?}, Tet10 {:?}",
        t_coarse, t_fine, c.simscale_c.hex8_245n, c.simscale_c.hex20_515n, c.simscale_c.tet4_2094n, c.simscale_c.tet10_14939n
    );

    for (idx, (&r, (&tc, &tf))) in c.radii_m.iter().zip(t_coarse.iter().zip(&t_fine)).enumerate() {
        let ref_c = c.analytic_c[idx];
        let ss_hex20 = c.simscale_c.hex20_515n[idx];
        let ss_tet10 = c.simscale_c.tet10_14939n[idx];
        measure(&format!("sphere84_r{:.2}_vs_tet10", r), tf, ss_tet10);
        // Linear Hex8 radial error scales as O(dr^2); at nr = 16 (dr = 62.5 mm), error is < 0.3 % of T.
        assert_rel_below(tf, ref_c, 5e-3, &format!("TPLV06 r={r} vs analytic"));
        assert_rel_below(tf, ss_hex20, 5e-3, &format!("TPLV06 r={r} vs SimScale Hex20"));
        assert_rel_below(tf, ss_tet10, 5e-3, &format!("TPLV06 r={r} vs SimScale Tet10"));
        assert!(
            (tf - ref_c).abs() < (tc - ref_c).abs() + 0.01,
            "TPLV06 r={r}: fine err {:.4} not smaller than coarse err {:.4}",
            (tf - ref_c).abs(),
            (tc - ref_c).abs()
        );
    }
}

/// Writes a structured Gmsh v2.2 Hex8 quarter hollow cylinder (`R_i`, `R_e`, `L`) with cosine
/// radial clustering toward both walls (`nr` radial, `nt` angular, `nz = 1` axial) and returns
/// exact inner-wall and outer-wall vertex lists plus the polygonal quarter cross-section area.
fn write_quarter_cylinder_hex_mesh(
    path: &str,
    ri: f64,
    re: f64,
    len: f64,
    nr: usize,
    nt: usize,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>, f64) {
    let id = |ir: usize, it: usize, iz: usize| (ir * (nt + 1) + it) * 2 + iz + 1;
    let n_nodes = (nr + 1) * (nt + 1) * 2;
    let mut s = format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{n_nodes}\n");
    let mut inner_pts = Vec::with_capacity((nt + 1) * 2);
    let mut outer_pts = Vec::with_capacity((nt + 1) * 2);
    let r_mid = 0.5 * (ri + re);
    let r_half = 0.5 * (re - ri);
    for ir in 0..=nr {
        let r = r_mid - r_half * (PI * (ir as f64) / (nr as f64)).cos();
        for it in 0..=nt {
            let th = FRAC_PI_2 * (it as f64) / (nt as f64);
            for iz in 0..2 {
                let pt = [r * th.cos(), r * th.sin(), len * (iz as f64)];
                if ir == 0 {
                    inner_pts.push(pt);
                } else if ir == nr {
                    outer_pts.push(pt);
                }
                s += &format!("{} {:.17e} {:.17e} {:.17e}\n", id(ir, it, iz), pt[0], pt[1], pt[2]);
            }
        }
    }
    s += &format!("$EndNodes\n$Elements\n{}\n", nr * nt);
    let mut eid = 0usize;
    for ir in 0..nr {
        for it in 0..nt {
            eid += 1;
            let c = [
                id(ir, it, 0),
                id(ir + 1, it, 0),
                id(ir + 1, it + 1, 0),
                id(ir, it + 1, 0),
                id(ir, it, 1),
                id(ir + 1, it, 1),
                id(ir + 1, it + 1, 1),
                id(ir, it + 1, 1),
            ];
            s += &format!(
                "{eid} 5 2 0 1 {} {} {} {} {} {} {} {}\n",
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]
            );
        }
    }
    s += "$EndElements\n";
    std::fs::write(path, s).expect("write quarter-cylinder Hex8 mesh");
    let dth = FRAC_PI_2 / (nt as f64);
    let area_poly = 0.5 * (nt as f64) * dth.sin() * (re * re - ri * ri);
    (inner_pts, outer_pts, area_poly)
}

#[test]
fn simscale_case95_thermoelastic_cylinder() {
    let ds = load_dataset();
    let c = &ds.cases.thermoelastic_cylinder;
    let (ri, re, len) = (c.geometry.r_inner_m, c.geometry.r_outer_m, c.geometry.length_m);
    let (e_pa, nu, rho, alpha, t_ref_c) =
        (c.material.e_pa, c.material.nu, c.material.rho_kg_m3, c.material.alpha_1_c, c.material.t_ref_c);
    let t_ref_k = t_ref_c + 273.15;

    let run_cyl = |t_in_c: f64, t_out_c: f64, tag: &str| -> (f64, f64, f64) {
        let is_uniform = (t_in_c - t_out_c).abs() < 1e-12;
        let path = std::env::temp_dir()
            .join(format!("omp_simscale_cyl95_{}_{tag}.msh", std::process::id()))
            .to_string_lossy()
            .to_string();
        // Cosine-clustered nr = 16 puts boundary element centres within 0.0048 m (0.96 % of wall
        // half-thickness) of R_i and R_e; nz = 1 suffices because plane-strain DZ = 0 is uniform in z.
        let (inner_pts, outer_pts, area_poly) = write_quarter_cylinder_hex_mesh(&path, ri, re, len, 16, 12);

        // Steady T(r) and static thermo-elastic stress are independent of rho * cp; for the
        // radial-gradient transient march to steady state, small rho = 10, cp = 10 gives diffusion
        // time (re - ri)^2 / (pi^2 * k/(rho*cp)) = 0.20 s so t_end = 20 s (100 tau) reaches steady state.
        let rho_eff = if is_uniform { rho } else { 10.0 };
        let cp_eff = if is_uniform { 450.0 } else { 10.0 };

        let mut bld = B::new("SimScale #95 thermoelastic cylinder", "");
        let cyl = bld.add(
            "fe_solid",
            "Cylinder",
            300.0,
            100.0,
            &[
                ("physics", ch("Thermo-elastic (multiphysics)")),
                ("element", ch("Hexa 8 (corotational)")),
                ("E", n(e_pa)),
                ("nu", n(nu)),
                ("rho", n(rho_eff)),
                ("alpha", n(alpha)),
                ("k", n(50.0)),
                ("cp", n(cp_eff)),
                ("T0", n(t_ref_k)),
                ("gravity", b(false)),
            ],
        );
        bld.set_fe(
            cyl,
            FePart {
                dim: PartDim::Solid,
                features: vec![u(Shape::VolumeMesh { path: path.clone(), scale: 1.0, offset: [0.0; 3] })],
                plane: Plane::default(),
                areas: vec![
                    plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                    plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                    plane_area("z0", [0.0; 3], [0.0, 0.0, 1.0]),
                    plane_area("z1", [0.0, 0.0, len], [0.0, 0.0, 1.0]),
                    all_area("all"),
                    fe::Area {
                        name: "inner".into(),
                        sel: vec![fe::Selector::Paint { pts: inner_pts, radius: 1e-3 }],
                        surface_only: true,
                    },
                    fe::Area {
                        name: "outer".into(),
                        sel: vec![fe::Selector::Paint { pts: outer_pts, radius: 1e-3 }],
                        surface_only: true,
                    },
                ],
            },
        );
        for (k_idx, (area, mask)) in [("x0", "cx"), ("y0", "cy"), ("z0", "cz"), ("z1", "cz")].iter().enumerate() {
            let prm: Vec<(&str, Value)> =
                ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|ch_name| (*ch_name, b(ch_name == mask))).collect();
            let sp = bld.add("fixed_support", &format!("Roller_{area}"), 100.0, 80.0 * k_idx as f32, &prm);
            bld.con(sp, "to", cyl, area);
        }

        let mut p = if is_uniform {
            // Fix all thermal nodes so `StudyKind::Static` solves linear thermo-elasticity directly.
            let tu_bc = bld.add(
                "temperature_bc",
                "UniformT",
                500.0,
                100.0,
                &[("T", f(FnSpec::Const { v: t_in_c + 273.15 }))],
            );
            bld.con(tu_bc, "surface", cyl, "all");
            let mut p = bld.p;
            p.study.kind = StudyKind::Static;
            p.study.static_nonlinear = false;
            p
        } else {
            // Interior thermal nodes are free under inner/outer boundary temperatures, so march
            // implicit transient conduction + thermo-elasticity to steady state.
            let ti_bc =
                bld.add("temperature_bc", "InnerT", 500.0, 80.0, &[("T", f(FnSpec::Const { v: t_in_c + 273.15 }))]);
            bld.con(ti_bc, "surface", cyl, "inner");
            let to_bc =
                bld.add("temperature_bc", "OuterT", 500.0, 180.0, &[("T", f(FnSpec::Const { v: t_out_c + 273.15 }))]);
            bld.con(to_bc, "surface", cyl, "outer");
            let mut p = bld.p;
            p.study.kind = StudyKind::Transient;
            p.study.substeps.mode = SteppingMode::Fixed;
            p.study.integrator = Integrator::EulerImplicit;
            p.study.t_end = 20.0;
            p.study.dt = 1.0;
            p.study.out_dt = 5.0;
            p
        };
        p.study.gravity = [0.0; 3];
        let r = run(&p, 0);
        let _ = std::fs::remove_file(&path);
        assert_run_finite(&format!("simscale_case95_{tag}"), &r);

        let fz0 = last(&r, "Roller_z0", "reaction Fz");
        let fz1 = last(&r, "Roller_z1", "reaction Fz");
        assert!(
            (fz0 + fz1).abs() < 1e-3 * fz0.abs().max(1.0),
            "{tag}: axial end reactions {fz0:.2e} and {fz1:.2e} N do not balance"
        );
        // Support at z = 0 pushes in +z when the cylinder is compressed in z -> sigma_zz_mean = -fz0 / A.
        let sigma_zz_mean_mpa = -(fz0 / area_poly) * 1e-6;
        let smax_mpa = last(&r, "Cylinder", "max principal stress") * 1e-6;
        let smin_mpa = last(&r, "Cylinder", "min principal stress") * 1e-6;
        (sigma_zz_mean_mpa, smax_mpa, smin_mpa)
    };

    // 1. Uniform radial expansion (T = +0.1 C): plane strain gives uniform sigma_zz = -E*alpha*dT = -0.2 MPa.
    let u_ref = &c.uniform_case;
    let (sig_u_mean, sig_u_max, sig_u_min) = run_cyl(u_ref.t_uniform_c, u_ref.t_uniform_c, "uniform");
    println!(
        "SimScale #95 uniform (+0.1 C): OMP sigma_zz_mean={sig_u_mean:.5} MPa, \
         min_princ={sig_u_min:.5} MPa, max_princ={sig_u_max:.5} MPa \
         (SimScale Tet10 {:.5} MPa, HPLA100 {:.4} MPa)",
        u_ref.simscale_tet10_inner_mpa, u_ref.analytic_sigma_zz_mpa
    );
    measure("cyl95_uniform_sigma_zz", sig_u_mean, u_ref.simscale_tet10_inner_mpa);
    assert_rel_below(sig_u_mean, u_ref.analytic_sigma_zz_mpa, 5e-3, "HPLA100 uniform sigma_zz_mean vs analytic");
    assert_rel_below(sig_u_min, u_ref.simscale_tet10_outer_mpa, 5e-3, "HPLA100 uniform min principal vs SimScale Tet10");
    assert!(sig_u_max.abs() < 5e-3 * u_ref.analytic_sigma_zz_mpa.abs(), "uniform max principal should vanish: {sig_u_max}");

    // 2. Radial thermal gradient (T_i = -0.5 C, T_e = +0.5 C): steady cylindrical logarithmic T(r)
    // yields tensile inner wall (sigma_zz = +1.4357 MPa, sigma_tt = +1.4524 MPa) and compressive
    // outer wall (sigma_zz = -1.4214 MPa), plus net curvature-induced axial compression -E*alpha*T_bar_log.
    let b_ref = &c.bending_case;
    let (sig_b_mean, sig_b_max, sig_b_min) = run_cyl(b_ref.t_inner_c, b_ref.t_outer_c, "bending");
    let t_bar_log = b_ref.t_inner_c
        + (b_ref.t_outer_c - b_ref.t_inner_c)
            * (re * re / (re * re - ri * ri) - 1.0 / (2.0 * (re / ri).ln()));
    let sig_b_mean_exact_mpa = -(e_pa * alpha * t_bar_log) * 1e-6;
    println!(
        "SimScale #95 bending (-0.5/+0.5 C): OMP max_princ={sig_b_max:.4} MPa, min_princ={sig_b_min:.4} MPa, \
         mean_zz={sig_b_mean:.5} MPa (exact log mean {sig_b_mean_exact_mpa:.5} MPa); \
         SimScale Tet10 ({:.4}, {:.4}) MPa, HPLA100 ({:.4}, {:.4}) MPa",
        b_ref.simscale_tet10_inner_mpa,
        b_ref.simscale_tet10_outer_mpa,
        b_ref.analytic_sigma_zz_inner_mpa,
        b_ref.analytic_sigma_zz_outer_mpa
    );
    measure("cyl95_bending_inner_vs_tet10", sig_b_max, b_ref.simscale_tet10_inner_mpa);
    measure("cyl95_bending_outer_vs_tet10", sig_b_min, b_ref.simscale_tet10_outer_mpa);
    measure("cyl95_bending_mean_zz_vs_log", sig_b_mean, sig_b_mean_exact_mpa);

    // 3 % band covers (a) element-centre sampling 0.96 % inset from the wall, (b) the 1.15 %
    // difference between sigma_tt(R_i) and sigma_zz(R_i) at the inner wall, and (c) the 0.25 %
    // difference between logarithmic radial conduction and HPLA100's linear-T reference.
    assert_rel_below(sig_b_max, b_ref.simscale_tet10_inner_mpa, 0.03, "HPLA100 bending inner vs SimScale Tet10");
    assert_rel_below(sig_b_min, b_ref.simscale_tet10_outer_mpa, 0.03, "HPLA100 bending outer vs SimScale Tet10");
    assert_rel_below(sig_b_max, b_ref.analytic_sigma_zz_inner_mpa, 0.03, "HPLA100 bending inner vs analytic");
    assert_rel_below(sig_b_min, b_ref.analytic_sigma_zz_outer_mpa, 0.03, "HPLA100 bending outer vs analytic");
    assert_rel_below(sig_b_mean, sig_b_mean_exact_mpa, 0.03, "HPLA100 bending mean axial stress vs log-T integral");
}
