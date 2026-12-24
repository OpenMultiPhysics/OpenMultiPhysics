//! Rotating steel disc centrifugal stress benchmark (Timoshenko & Goodier, *Theory of Elasticity*,
//! §31).
//!
//! Parameters: outer radius $R = 0.2\,\text{m}$, angular speed $\omega = 1000\,\text{rad/s}$,
//! $E = 200\,\text{GPa}$, $\nu = 0.3$, $\rho = 7850\,\text{kg/m}^3$.
//!
//! 1. **Solid disc ($r_i = 0$)**:
//!    $$\sigma_r(r) = \frac{3+\nu}{8}\rho\omega^2(R^2 - r^2), \qquad
//!      \sigma_\theta(r) = \frac{3+\nu}{8}\rho\omega^2\left(R^2 - \frac{1+3\nu}{3+\nu} r^2\right)$$
//!    Maximum stress at the centre ($r = 0$):
//!    $$\sigma_{\max} = \sigma_r(0) = \sigma_\theta(0) = \frac{3+\nu}{8}\rho\omega^2 R^2 = 129.525\,\text{MPa}.$$
//!    Verified in `rotating_solid_disc_centre_stress_129_525_mpa` with a Tri6 mesh and the
//!    `ShaftBoreBc::BorelessSolidDisc` bore condition (see that test for the mesh and tolerance).
//!
//! 2. **Rotating annular steel disc ($r_i = 0.04\,\text{m}, r_o = 0.20\,\text{m}$, same steel and
//!    $\omega = 1000\,\text{rad/s}$)**:
//!    Active verification of `omp::topopt::solve_rotor_centrifugal_stress` across 2D `Tri6` and
//!    3D `Hex8` at two mesh levels against the exact plane-stress Lamé centrifugal solution:
//!    $$\sigma_\theta(r_i) = \frac{3+\nu}{4}\rho\omega^2\left(r_o^2 + \frac{1-\nu}{3+\nu} r_i^2\right)
//!      = 261.248\,\text{MPa}, \qquad
//!      u_r(r_o) = \frac{\rho\omega^2 r_o}{4 E}\left((3+\nu) r_i^2 + (1-\nu) r_o^2\right)
//!      = 6.5312 \times 10^{-5}\,\text{m}.$$
//!    Arithmetic: $\rho\omega^2 r_o/(4E) = 7850 \cdot 10^6 \cdot 0.2 / (8 \cdot 10^{11}) = 1.9625 \times 10^{-3}$,
//!    and $(3.3)(0.04)^2 + (0.7)(0.2)^2 = 0.00528 + 0.028 = 0.03328$, so $u_r(r_o) = 6.5312 \times 10^{-5}$ m
//!    (equal to $r_o(\sigma_\theta - \nu\sigma_r)/E$ with $\sigma_r(r_o) = 0$, $\sigma_\theta(r_o) = 65.312$ MPa).

use crate::common::*;
use omp::fe::{ElemShape, Mesh};
use omp::pde::solid::cyclic::CyclicSymmetry;
use omp::pde::solid::mat::PlaneKind;
use omp::topopt::{
    MagnetLoadModel, MagnetMaterialSpec, RotorMaterialSpec, RotorStressConfig, ShaftBoreBc, SolidFemWorkspace,
    SolidSolverOptions, pair_sector_nodes, solve_rotor_centrifugal_stress,
};
use std::f64::consts::PI;

const E_MOD: f64 = 200.0e9;
const NU: f64 = 0.3;
const RHO: f64 = 7850.0;
const OMEGA: f64 = 1000.0;
const R_OUT: f64 = 0.2;

fn annular_exact(r: f64, ri: f64, ro: f64) -> (f64, f64, f64) {
    let c = (3.0 + NU) / 8.0 * RHO * OMEGA * OMEGA;
    let (r2, ri2, ro2) = (r * r, ri * ri, ro * ro);
    let sr = c * (ri2 + ro2 - (ri2 * ro2) / r2 - r2);
    let st = c * (ri2 + ro2 + (ri2 * ro2) / r2 - ((1.0 + 3.0 * NU) / (3.0 + NU)) * r2);
    let ur = (r / E_MOD) * (st - NU * sr);
    (sr, st, ur)
}

fn build_annular_tri6(ri: f64, ro: f64, n_sectors: usize, nr: usize, nt: usize) -> (Mesh, Vec<(usize, usize)>, usize) {
    let alpha = 2.0 * PI / n_sectors as f64;
    let mut nodes = Vec::new();
    let mut grid = vec![vec![0u32; nt + 1]; nr + 1];
    for ir in 0..=nr {
        let r = ri + (ro - ri) * ir as f64 / nr as f64;
        for it in 0..=nt {
            let th = alpha * it as f64 / nt as f64;
            grid[ir][it] = nodes.len() as u32;
            nodes.push([r * th.cos(), r * th.sin(), 0.0]);
        }
    }
    let mut elems = Vec::with_capacity(2 * nr * nt);
    for ir in 0..nr {
        for it in 0..nt {
            let (n00, n10, n11, n01) = (grid[ir][it], grid[ir + 1][it], grid[ir + 1][it + 1], grid[ir][it + 1]);
            elems.push(vec![n00, n10, n11]);
            elems.push(vec![n00, n11, n01]);
        }
    }
    let mut mesh =
        Mesh { nodes, elems, shape: ElemShape::Tri3, elem_region: vec![0; 2 * nr * nt], ..Default::default() };
    mesh.to_quadratic(ElemShape::Tri6, &|_| None);
    // Project mid-side nodes on constant-radius arcs back onto exact circular arcs.
    let mut seen = vec![false; mesh.nodes.len()];
    for el in &mesh.elems {
        for (mi, &[la, lb]) in ElemShape::Tri6.mid_edges().iter().enumerate() {
            let mid = el[3 + mi] as usize;
            if seen[mid] {
                continue;
            }
            seen[mid] = true;
            let (pa, pb) = (mesh.nodes[el[la] as usize], mesh.nodes[el[lb] as usize]);
            let (ra, rb) = (pa[0].hypot(pa[1]), pb[0].hypot(pb[1]));
            if (ra - rb).abs() < 1e-10 {
                let rm = 0.5 * (ra + rb);
                let thm = 0.5 * (pa[1].atan2(pa[0]) + pb[1].atan2(pb[0]));
                mesh.nodes[mid] = [rm * thm.cos(), rm * thm.sin(), 0.0];
            }
        }
    }
    mesh.finalize();
    let pairs = pair_sector_nodes(&mesh.nodes, n_sectors, 1e-9);
    (mesh, pairs, grid[0][0] as usize)
}

fn build_annular_hex8(
    ri: f64,
    ro: f64,
    lz: f64,
    n_sectors: usize,
    nr: usize,
    nt: usize,
    nz: usize,
) -> (Mesh, Vec<(usize, usize)>, usize) {
    let alpha = 2.0 * PI / n_sectors as f64;
    let mut nodes = Vec::new();
    let mut grid = vec![vec![vec![0u32; nz + 1]; nt + 1]; nr + 1];
    for ir in 0..=nr {
        let r = ri + (ro - ri) * ir as f64 / nr as f64;
        for it in 0..=nt {
            let th = alpha * it as f64 / nt as f64;
            for iz in 0..=nz {
                grid[ir][it][iz] = nodes.len() as u32;
                nodes.push([r * th.cos(), r * th.sin(), lz * iz as f64 / nz as f64]);
            }
        }
    }
    let mut elems = Vec::with_capacity(nr * nt * nz);
    for ir in 0..nr {
        for it in 0..nt {
            for iz in 0..nz {
                elems.push(vec![
                    grid[ir][it][iz],
                    grid[ir + 1][it][iz],
                    grid[ir + 1][it + 1][iz],
                    grid[ir][it + 1][iz],
                    grid[ir][it][iz + 1],
                    grid[ir + 1][it][iz + 1],
                    grid[ir + 1][it + 1][iz + 1],
                    grid[ir][it + 1][iz + 1],
                ]);
            }
        }
    }
    let mut pairs = Vec::new();
    for ir in 0..=nr {
        for iz in 0..=nz {
            pairs.push((grid[ir][0][iz] as usize, grid[ir][nt][iz] as usize));
        }
    }
    let mesh =
        Mesh { nodes, elems, shape: ElemShape::Hex8, elem_region: vec![0; nr * nt * nz], ..Default::default() };
    (mesh, pairs, grid[0][0][0] as usize)
}

#[test]
fn rotating_annular_steel_disc_tri6_and_hex8_convergence() {
    let ri = 0.04;
    let n_sec = 8;
    let thick = 0.01;
    let (_, st_bore_exact, _) = annular_exact(ri, ri, R_OUT);
    let (_, _, ur_out_exact) = annular_exact(R_OUT, ri, R_OUT);

    // 1. 2D quadratic Tri6 at 2 mesh levels: checks L2 stress profile + outer radial expansion.
    let mut tri6_l2 = Vec::new();
    for (nr, nt) in [(8, 4), (16, 8)] {
        let (mesh, pairs, low0) = build_annular_tri6(ri, R_OUT, n_sec, nr, nt);
        let cyc = CyclicSymmetry { n_sectors: n_sec, pairs, dofs_per_node: 2 };
        let res = solve_rotor_centrifugal_stress(
            &mesh,
            &RotorStressConfig {
                iron_regions: &[0],
                magnet_regions: &[],
                omega_rad_s: OMEGA,
                lamination: RotorMaterialSpec {
                    e_pa: E_MOD,
                    nu: NU,
                    rho_kg_m3: RHO,
                    yield_pa: 500.0e6,
                    thickness_m: thick,
                    plane: PlaneKind::Stress,
                },
                magnet: MagnetMaterialSpec { e_pa: E_MOD, nu: NU, rho_kg_m3: RHO },
                bore_bc: ShaftBoreBc::SuppressRigidRotation { low_boundary_node: low0 },
                cyclic: Some(&cyc),
                load_model: MagnetLoadModel::Bonded,
                ks_rho: 12.0,
                solver: SolidSolverOptions::default(),
            },
        )
        .expect("Tri6 centrifugal solve");
        let ws = SolidFemWorkspace::new(&mesh, NU, PlaneKind::Stress, thick, 0.0).unwrap();
        let mut err2 = 0.0;
        for ei in 0..mesh.elems.len() {
            let c = ws.elem_centroids[ei];
            let r = c[0].hypot(c[1]);
            let (ct, st) = (c[0] / r, c[1] / r);
            let s = res.elem_stress_voigt[ei];
            let sr = s[0] * ct * ct + s[1] * st * st + 2.0 * s[2] * ct * st;
            let stheta = s[0] * st * st + s[1] * ct * ct - 2.0 * s[2] * ct * st;
            let (sr_ex, st_ex, _) = annular_exact(r, ri, R_OUT);
            err2 += (sr - sr_ex).powi(2) + (stheta - st_ex).powi(2);
        }
        let l2_rel = (err2 / (2.0 * mesh.elems.len() as f64)).sqrt() / st_bore_exact;
        let ur_err = rel(res.radial_expansion_m, ur_out_exact);
        println!(
            "Rotating disc Tri6 {nr}x{nt}: L2_stress_rel = {:.3}%, u_r(R) = {:.4e} vs {:.4e} ({:.3}%)",
            l2_rel * 100.0,
            res.radial_expansion_m,
            ur_out_exact,
            ur_err * 100.0
        );
        assert!(ur_err < 0.01, "Tri6 {nr}x{nt}: u_r(R) = {} vs {ur_out_exact}", res.radial_expansion_m);
        tri6_l2.push(l2_rel);
    }
    assert!(tri6_l2[1] < tri6_l2[0], "Tri6 stress L2 error did not decrease: {tri6_l2:?}");
    assert!(tri6_l2[1] < 0.01, "Tri6 fine L2 stress error {:.4} >= 1 %", tri6_l2[1]);

    // 2. 3D Hex8 at 2 mesh levels: checks L2 stress profile + outer radial expansion within 2 %.
    let mut hex8_l2 = Vec::new();
    for (nr, nt, nz) in [(8, 4, 1), (16, 8, 2)] {
        let (mesh, pairs, low0) = build_annular_hex8(ri, R_OUT, thick, n_sec, nr, nt, nz);
        let cyc = CyclicSymmetry { n_sectors: n_sec, pairs, dofs_per_node: 3 };
        let res = solve_rotor_centrifugal_stress(
            &mesh,
            &RotorStressConfig {
                iron_regions: &[0],
                magnet_regions: &[],
                omega_rad_s: OMEGA,
                lamination: RotorMaterialSpec {
                    e_pa: E_MOD,
                    nu: NU,
                    rho_kg_m3: RHO,
                    yield_pa: 500.0e6,
                    thickness_m: thick,
                    plane: PlaneKind::Stress,
                },
                magnet: MagnetMaterialSpec { e_pa: E_MOD, nu: NU, rho_kg_m3: RHO },
                bore_bc: ShaftBoreBc::SuppressRigidRotation { low_boundary_node: low0 },
                cyclic: Some(&cyc),
                load_model: MagnetLoadModel::Bonded,
                ks_rho: 12.0,
                solver: SolidSolverOptions::default(),
            },
        )
        .expect("Hex8 centrifugal solve");
        let mut err2 = 0.0;
        for ei in 0..mesh.elems.len() {
            let mut cen = [0.0; 3];
            for &nd in &mesh.elems[ei] {
                for c in 0..3 {
                    cen[c] += mesh.nodes[nd as usize][c] / 8.0;
                }
            }
            let r = cen[0].hypot(cen[1]);
            let (ct, st) = (cen[0] / r, cen[1] / r);
            let s6 = res.elem_stress_voigt_3d[ei];
            let sr = s6[0] * ct * ct + s6[1] * st * st + 2.0 * s6[5] * ct * st;
            let stheta = s6[0] * st * st + s6[1] * ct * ct - 2.0 * s6[5] * ct * st;
            let (sr_ex, st_ex, _) = annular_exact(r, ri, R_OUT);
            err2 += (sr - sr_ex).powi(2) + (stheta - st_ex).powi(2);
        }
        let l2_rel = (err2 / (2.0 * mesh.elems.len() as f64)).sqrt() / st_bore_exact;
        let ur_err = rel(res.radial_expansion_m, ur_out_exact);
        println!(
            "Rotating disc Hex8 {nr}x{nt}x{nz}: L2_stress_rel = {:.3}%, u_r(R) = {:.4e} vs {:.4e} ({:.3}%)",
            l2_rel * 100.0,
            res.radial_expansion_m,
            ur_out_exact,
            ur_err * 100.0
        );
        assert!(ur_err < 0.02, "Hex8 {nr}x{nt}x{nz}: u_r(R) = {} vs {ur_out_exact}", res.radial_expansion_m);
        hex8_l2.push(l2_rel);
    }
    assert!(hex8_l2[1] < hex8_l2[0], "Hex8 stress L2 error did not decrease: {hex8_l2:?}");
    assert!(hex8_l2[1] < 0.02, "Hex8 fine L2 stress error {:.4} >= 2 %", hex8_l2[1]);
}

fn build_solid_disc_tri6(ro: f64, n_sectors: usize, nr: usize, nt: usize) -> (Mesh, Vec<(usize, usize)>, usize) {
    let alpha = 2.0 * PI / n_sectors as f64;
    let mut nodes: Vec<[f64; 3]> = vec![[0.0, 0.0, 0.0]];
    let mut grid = vec![vec![0u32; nt + 1]; nr + 1];
    for ir in 1..=nr {
        let r = ro * ir as f64 / nr as f64;
        for it in 0..=nt {
            let th = alpha * it as f64 / nt as f64;
            grid[ir][it] = nodes.len() as u32;
            nodes.push([r * th.cos(), r * th.sin(), 0.0]);
        }
    }
    let mut elems = Vec::with_capacity(nt + 2 * (nr - 1) * nt);
    for it in 0..nt {
        elems.push(vec![0, grid[1][it], grid[1][it + 1]]);
    }
    for ir in 1..nr {
        for it in 0..nt {
            let (n00, n10, n11, n01) = (grid[ir][it], grid[ir + 1][it], grid[ir + 1][it + 1], grid[ir][it + 1]);
            elems.push(vec![n00, n10, n11]);
            elems.push(vec![n00, n11, n01]);
        }
    }
    let n_el = elems.len();
    let mut mesh = Mesh { nodes, elems, shape: ElemShape::Tri3, elem_region: vec![0; n_el], ..Default::default() };
    mesh.to_quadratic(ElemShape::Tri6, &|_| None);
    // Project mid-side nodes on constant-radius arcs back onto exact circular arcs.
    let mut seen = vec![false; mesh.nodes.len()];
    for el in &mesh.elems {
        for (mi, &[la, lb]) in ElemShape::Tri6.mid_edges().iter().enumerate() {
            let mid = el[3 + mi] as usize;
            if seen[mid] {
                continue;
            }
            seen[mid] = true;
            let (pa, pb) = (mesh.nodes[el[la] as usize], mesh.nodes[el[lb] as usize]);
            let (ra, rb) = (pa[0].hypot(pa[1]), pb[0].hypot(pb[1]));
            if ra > 1e-12 && (ra - rb).abs() < 1e-10 {
                let rm = 0.5 * (ra + rb);
                let thm = 0.5 * (pa[1].atan2(pa[0]) + pb[1].atan2(pb[0]));
                mesh.nodes[mid] = [rm * thm.cos(), rm * thm.sin(), 0.0];
            }
        }
    }
    mesh.finalize();
    let pairs = pair_sector_nodes(&mesh.nodes, n_sectors, 1e-9);
    (mesh, pairs, grid[nr][0] as usize)
}

#[test]
fn rotating_solid_disc_centre_stress_129_525_mpa() {
    // Solid steel disc without central bore (r = 0.2 m, omega = 1000 rad/s, E = 200 GPa,
    // nu = 0.3, rho = 7850 kg/m^3):
    // sigma_max(r = 0) = (3 + nu) / 8 * rho * omega^2 * r^2 = 129.525 MPa (2 % tolerance).
    let sigma_max_exact = (3.0 + NU) / 8.0 * RHO * OMEGA * OMEGA * R_OUT * R_OUT;
    let ur_out_exact = (1.0 - NU) * RHO * OMEGA * OMEGA * R_OUT.powi(3) / (4.0 * E_MOD);
    assert_abs_below(sigma_max_exact, 129.525e6, 1.0, "sigma_max_exact");

    let n_sec = 8;
    let thick = 0.01;
    let mut errs = Vec::new();
    for (nr, nt) in [(8, 4), (16, 8)] {
        let (mesh, pairs, outer_tan_node) = build_solid_disc_tri6(R_OUT, n_sec, nr, nt);
        let cyc = CyclicSymmetry { n_sectors: n_sec, pairs, dofs_per_node: 2 };
        let res = solve_rotor_centrifugal_stress(
            &mesh,
            &RotorStressConfig {
                iron_regions: &[0],
                magnet_regions: &[],
                omega_rad_s: OMEGA,
                lamination: RotorMaterialSpec {
                    e_pa: E_MOD,
                    nu: NU,
                    rho_kg_m3: RHO,
                    yield_pa: 500.0e6,
                    thickness_m: thick,
                    plane: PlaneKind::Stress,
                },
                magnet: MagnetMaterialSpec { e_pa: E_MOD, nu: NU, rho_kg_m3: RHO },
                bore_bc: ShaftBoreBc::BorelessSolidDisc { axis_nodes: vec![0], outer_tan_node },
                cyclic: Some(&cyc),
                load_model: MagnetLoadModel::Bonded,
                ks_rho: 12.0,
                solver: SolidSolverOptions::default(),
            },
        )
        .expect("boreless solid disc Tri6 centrifugal solve");

        let s0 = res.nodal_stress_voigt_3d[0];
        let sxx_err = rel(s0[0], sigma_max_exact);
        let syy_err = rel(s0[1], sigma_max_exact);
        let ur_err = rel(res.radial_expansion_m, ur_out_exact);
        println!(
            "Solid disc Tri6 {nr}x{nt}: sxx(0) = {:.3} MPa ({:.3}%), syy(0) = {:.3} MPa ({:.3}%), u_r(R) = {:.4e} ({:.3}%)",
            s0[0] / 1e6,
            sxx_err * 100.0,
            s0[1] / 1e6,
            syy_err * 100.0,
            res.radial_expansion_m,
            ur_err * 100.0
        );
        assert!(sxx_err < 0.02, "solid disc {nr}x{nt}: sxx(0) = {:.3} MPa vs 129.525 MPa", s0[0] / 1e6);
        assert!(syy_err < 0.02, "solid disc {nr}x{nt}: syy(0) = {:.3} MPa vs 129.525 MPa", s0[1] / 1e6);
        assert!(ur_err < 0.01, "solid disc {nr}x{nt}: u_r(R) = {:.4e} vs {ur_out_exact:.4e}", res.radial_expansion_m);
        errs.push(sxx_err.max(syy_err));
    }
    assert!(errs[1] < 0.01, "solid disc fine centre stress error {:.4} >= 1%", errs[1]);
}
