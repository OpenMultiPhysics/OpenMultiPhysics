use std::f64::consts::PI;

use faer::linalg::solvers::Solve;

use crate::fe::{ElemShape, Mesh};
use crate::pde::solid::cyclic::CyclicSymmetry;
use crate::pde::solid::mat::PlaneKind;

use super::structural::qp_relax_factor;
use super::*;

fn build_annular_sector_mesh(
    ri: f64,
    ro: f64,
    n_sectors: usize,
    nr: usize,
    nt: usize,
    quadratic: bool,
) -> (Mesh, Vec<(usize, usize)>, usize) {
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
            let n00 = grid[ir][it];
            let n10 = grid[ir + 1][it];
            let n11 = grid[ir + 1][it + 1];
            let n01 = grid[ir][it + 1];
            elems.push(vec![n00, n10, n11]);
            elems.push(vec![n00, n11, n01]);
        }
    }
    let mut mesh =
        Mesh { nodes, elems, shape: ElemShape::Tri3, elem_region: vec![0; 2 * nr * nt], ..Default::default() };
    if quadratic {
        mesh.to_quadratic(ElemShape::Tri6, &|_| None);
        let mut seen = vec![false; mesh.nodes.len()];
        for el in &mesh.elems {
            for (mi, &[la, lb]) in ElemShape::Tri6.mid_edges().iter().enumerate() {
                let mid = el[3 + mi] as usize;
                if seen[mid] {
                    continue;
                }
                seen[mid] = true;
                let pa = mesh.nodes[el[la] as usize];
                let pb = mesh.nodes[el[lb] as usize];
                let ra = pa[0].hypot(pa[1]);
                let rb = pb[0].hypot(pb[1]);
                if (ra - rb).abs() < 1e-10 {
                    let rm = 0.5 * (ra + rb);
                    let tha = pa[1].atan2(pa[0]);
                    let thb = pb[1].atan2(pb[0]);
                    let thm = 0.5 * (tha + thb);
                    mesh.nodes[mid] = [rm * thm.cos(), rm * thm.sin(), 0.0];
                }
            }
        }
    }
    mesh.finalize();
    let pairs = pair_sector_nodes(&mesh.nodes, n_sectors, 1e-9);
    let inner_lo = grid[0][0] as usize;
    (mesh, pairs, inner_lo)
}

fn lame_rotating_disk_exact(r: f64, ri: f64, ro: f64, rho: f64, omega: f64, nu: f64, e_pa: f64) -> (f64, f64, f64) {
    let c = (3.0 + nu) / 8.0 * rho * omega * omega;
    let r2 = r * r;
    let ri2 = ri * ri;
    let ro2 = ro * ro;
    let sr = c * (ri2 + ro2 - (ri2 * ro2) / r2 - r2);
    let st = c * (ri2 + ro2 + (ri2 * ro2) / r2 - ((1.0 + 3.0 * nu) / (3.0 + nu)) * r2);
    let ur = (r / e_pa) * (st - nu * sr);
    (sr, st, ur)
}

#[test]
fn lame_rotating_annular_disk_45deg_cyclic_tri3_and_tri6() {
    let (ri, ro, n_sectors) = (0.04, 0.12, 8);
    let (e_pa, nu, rho, omega, thick) = (210e9, 0.3, 7800.0, 1000.0, 0.01);

    let (mesh3, pairs3, inner_lo3) = build_annular_sector_mesh(ri, ro, n_sectors, 16, 8, false);
    let cyc3 = CyclicSymmetry { n_sectors, pairs: pairs3, dofs_per_node: 2 };
    let res3 = solve_rotor_centrifugal_stress(
        &mesh3,
        &RotorStressConfig {
            iron_regions: &[0],
            magnet_regions: &[],
            omega_rad_s: omega,
            lamination: RotorMaterialSpec {
                e_pa,
                nu,
                rho_kg_m3: rho,
                yield_pa: 350e6,
                thickness_m: thick,
                plane: PlaneKind::Stress,
            },
            magnet: MagnetMaterialSpec { e_pa: 150e9, nu: 0.25, rho_kg_m3: 7500.0 },
            bore_bc: ShaftBoreBc::SuppressRigidRotation { low_boundary_node: inner_lo3 },
            cyclic: Some(&cyc3),
            load_model: MagnetLoadModel::Bonded,
            ks_rho: 12.0,
            solver: SolidSolverOptions::default(),
        },
    )
    .unwrap();

    let ws3 = SolidFemWorkspace::new(&mesh3, nu, PlaneKind::Stress, thick, 0.0).unwrap();
    let max_s_ex = lame_rotating_disk_exact(ri, ri, ro, rho, omega, nu, e_pa).1;
    let mut l2_sr_3 = 0.0;
    let mut l2_st_3 = 0.0;
    for ei in 0..mesh3.elems.len() {
        let c = ws3.elem_centroids[ei];
        let r = c[0].hypot(c[1]);
        let (ct, st) = (c[0] / r, c[1] / r);
        let s = res3.elem_stress_voigt[ei];
        let sr = s[0] * ct * ct + s[1] * st * st + 2.0 * s[2] * ct * st;
        let stheta = s[0] * st * st + s[1] * ct * ct - 2.0 * s[2] * ct * st;
        let (sr_ex, st_ex, _) = lame_rotating_disk_exact(r, ri, ro, rho, omega, nu, e_pa);
        l2_sr_3 += (sr - sr_ex).powi(2);
        l2_st_3 += (stheta - st_ex).powi(2);
    }
    let rel_sr_3 = (l2_sr_3 / mesh3.elems.len() as f64).sqrt() / max_s_ex;
    let rel_st_3 = (l2_st_3 / mesh3.elems.len() as f64).sqrt() / max_s_ex;
    assert!(rel_sr_3 < 0.02 && rel_st_3 < 0.03, "Tri3 Lame error: sr={rel_sr_3}, st={rel_st_3}");

    let (mesh6, pairs6, inner_lo6) = build_annular_sector_mesh(ri, ro, n_sectors, 16, 8, true);
    let cyc6 = CyclicSymmetry { n_sectors, pairs: pairs6, dofs_per_node: 2 };
    let res6 = solve_rotor_centrifugal_stress(
        &mesh6,
        &RotorStressConfig {
            iron_regions: &[0],
            magnet_regions: &[],
            omega_rad_s: omega,
            lamination: RotorMaterialSpec {
                e_pa,
                nu,
                rho_kg_m3: rho,
                yield_pa: 350e6,
                thickness_m: thick,
                plane: PlaneKind::Stress,
            },
            magnet: MagnetMaterialSpec { e_pa: 150e9, nu: 0.25, rho_kg_m3: 7500.0 },
            bore_bc: ShaftBoreBc::SuppressRigidRotation { low_boundary_node: inner_lo6 },
            cyclic: Some(&cyc6),
            load_model: MagnetLoadModel::Bonded,
            ks_rho: 12.0,
            solver: SolidSolverOptions::default(),
        },
    )
    .unwrap();

    let ws6 = SolidFemWorkspace::new(&mesh6, nu, PlaneKind::Stress, thick, 0.0).unwrap();
    let mut l2_sr_6 = 0.0;
    let mut l2_st_6 = 0.0;
    for ei in 0..mesh6.elems.len() {
        let c = ws6.elem_centroids[ei];
        let r = c[0].hypot(c[1]);
        let (ct, st) = (c[0] / r, c[1] / r);
        let s = res6.elem_stress_voigt[ei];
        let sr = s[0] * ct * ct + s[1] * st * st + 2.0 * s[2] * ct * st;
        let stheta = s[0] * st * st + s[1] * ct * ct - 2.0 * s[2] * ct * st;
        let (sr_ex, st_ex, _) = lame_rotating_disk_exact(r, ri, ro, rho, omega, nu, e_pa);
        l2_sr_6 += (sr - sr_ex).powi(2);
        l2_st_6 += (stheta - st_ex).powi(2);
    }
    let rel_sr_6 = (l2_sr_6 / mesh6.elems.len() as f64).sqrt() / max_s_ex;
    let rel_st_6 = (l2_st_6 / mesh6.elems.len() as f64).sqrt() / max_s_ex;
    assert!(rel_sr_6 < 1e-3 && rel_st_6 < 1e-3, "Tri6 Lame error: sr={rel_sr_6}, st={rel_st_6}");
}

#[test]
fn rotor_no_tension_vs_active_set_and_bonded() {
    let (ri, ro, n_sectors, nr, nt) = (0.03, 0.09, 8, 10, 10);
    let (mut mesh, pairs, _) = build_annular_sector_mesh(ri, ro, n_sectors, nr, nt, false);
    let alpha = 2.0 * PI / n_sectors as f64;
    for (ei, el) in mesh.elems.iter().enumerate() {
        let cx = (mesh.nodes[el[0] as usize][0] + mesh.nodes[el[1] as usize][0] + mesh.nodes[el[2] as usize][0]) / 3.0;
        let cy = (mesh.nodes[el[0] as usize][1] + mesh.nodes[el[1] as usize][1] + mesh.nodes[el[2] as usize][1]) / 3.0;
        let r = cx.hypot(cy);
        let th = cy.atan2(cx);
        mesh.elem_region[ei] = if r > 0.05 && r < 0.07 && th > 0.25 * alpha && th < 0.75 * alpha { 2 } else { 1 };
    }
    let bore_nodes: Vec<usize> =
        mesh.nodes.iter().enumerate().filter(|(_, p)| (p[0].hypot(p[1]) - ri).abs() < 1e-9).map(|(i, _)| i).collect();
    let cyc = CyclicSymmetry { n_sectors, pairs, dofs_per_node: 2 };
    let base_cfg = |model: MagnetLoadModel| RotorStressConfig {
        iron_regions: &[1],
        magnet_regions: &[2],
        omega_rad_s: 1500.0,
        lamination: RotorMaterialSpec {
            e_pa: 200e9,
            nu: 0.28,
            rho_kg_m3: 7650.0,
            yield_pa: 350e6,
            thickness_m: 0.05,
            plane: PlaneKind::Stress,
        },
        magnet: MagnetMaterialSpec { e_pa: 150e9, nu: 0.25, rho_kg_m3: 7500.0 },
        bore_bc: ShaftBoreBc::Fixed { nodes: bore_nodes.clone() },
        cyclic: Some(&cyc),
        load_model: model,
        ks_rho: 12.0,
        solver: SolidSolverOptions::default(),
    };

    let r_bond = solve_rotor_centrifugal_stress(&mesh, &base_cfg(MagnetLoadModel::Bonded)).unwrap();
    let r_nt = solve_rotor_centrifugal_stress(&mesh, &base_cfg(MagnetLoadModel::NoTensionRadialTransfer)).unwrap();
    let r_as = solve_rotor_centrifugal_stress(
        &mesh,
        &base_cfg(MagnetLoadModel::ActiveSetGapContact { penalty_factor: 100.0, max_iters: 5 }),
    )
    .unwrap();

    assert!(r_nt.max_von_mises_pa > 1.3 * r_bond.max_von_mises_pa);
    assert!(r_as.max_von_mises_pa > 1.3 * r_bond.max_von_mises_pa);
    // Active-set unilateral contact concentrates bearing pressure at the stiffer magnet
    // pocket corners as the outer iron bridge flexes (~17% higher peak on this coarse Tri3
    // mesh than uniform outward bearing traction, while both exceed Bonded by > 1.7x).
    let rel_diff = (r_nt.max_von_mises_pa - r_as.max_von_mises_pa).abs() / r_as.max_von_mises_pa;
    assert!(rel_diff < 0.22, "NoTension ({}) vs ActiveSet ({})", r_nt.max_von_mises_pa, r_as.max_von_mises_pa);
}

fn build_2d_cantilever_tri6() -> (Mesh, Vec<(usize, f64)>, Vec<f64>) {
    let pts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [2.0, 1.0, 0.0]];
    let tris = vec![vec![0, 1, 4], vec![0, 4, 3], vec![1, 2, 5], vec![1, 5, 4]];
    let mut mesh = Mesh {
        nodes: pts.to_vec(),
        elems: tris,
        shape: ElemShape::Tri3,
        elem_region: vec![0; 4],
        ..Default::default()
    };
    mesh.to_quadratic(ElemShape::Tri6, &|_| None);
    let mid_idx = mesh.elems[0][5] as usize;
    mesh.nodes[mid_idx][0] += 0.02;
    mesh.nodes[mid_idx][1] -= 0.015;
    mesh.finalize();

    let fixed = vec![(0, 0.0), (1, 0.0), (6, 0.0), (7, 0.0)];
    let mut loads = vec![0.0; 2 * mesh.nodes.len()];
    loads[2 * 2 + 1] = -1.0e4;
    loads[2 * 5] = 5.0e3;
    (mesh, fixed, loads)
}

fn build_3d_cube_tet10() -> (Mesh, Vec<(usize, f64)>, Vec<f64>) {
    let pts = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let mut tets = vec![
        vec![0, 1, 2, 6],
        vec![0, 2, 3, 6],
        vec![0, 3, 7, 6],
        vec![0, 7, 4, 6],
        vec![0, 4, 5, 6],
        vec![0, 5, 1, 6],
    ];
    for t in &mut tets {
        let p = |i: usize| pts[t[i] as usize];
        if crate::fe::tet_volume(p(0), p(1), p(2), p(3)) < 0.0 {
            t.swap(1, 2);
        }
    }
    let mut mesh =
        Mesh { nodes: pts, elems: tets, shape: ElemShape::Tet4, elem_region: vec![0; 6], ..Default::default() };
    mesh.to_quadratic(ElemShape::Tet10, &|_| None);
    mesh.finalize();
    let mut fixed = Vec::new();
    let mut loads = vec![0.0; 3 * mesh.nodes.len()];
    for (ni, p) in mesh.nodes.iter().enumerate() {
        if p[0] < 1e-10 {
            fixed.push((3 * ni, 0.0));
            fixed.push((3 * ni + 1, 0.0));
            fixed.push((3 * ni + 2, 0.0));
        }
        if p[0] > 1.0 - 1e-10 {
            loads[3 * ni + 2] = -2.0e4;
        }
    }
    (mesh, fixed, loads)
}

fn assert_fd_match(name: &str, rho: &[f64], eps: f64, mut f: impl FnMut(&[f64]) -> (f64, Vec<f64>)) {
    let (_, grad) = f(rho);
    let mut max_err = 0.0_f64;
    for i in 0..rho.len() {
        let mut rp = rho.to_vec();
        let mut rm = rho.to_vec();
        rp[i] += eps;
        rm[i] -= eps;
        let fd = (f(&rp).0 - f(&rm).0) / (2.0 * eps);
        let denom = grad[i].abs().max(fd.abs()).max(1e-12);
        max_err = max_err.max((grad[i] - fd).abs() / denom);
    }
    assert!(max_err < 1e-6, "FD check failed for {name}: max rel err = {max_err:.3e}");
}

#[test]
fn exact_discrete_adjoints_vs_centered_fd() {
    let (mesh, fixed, loads) = build_2d_cantilever_tri6();
    let ws = SolidFemWorkspace::new(&mesh, 0.3, PlaneKind::Stress, 0.05, 1.2e-5).unwrap();
    let rho = [0.85, 0.65, 0.55, 0.75];
    let interp = StiffnessInterpolation::Simp { p: 3.0, e0: 100e9, e_min: 1e8 };
    let opts = SolidSolverOptions::default();

    let mut loads2 = vec![0.0; ws.ndof()];
    loads2[2 * 2] = 8.0e3;
    assert_fd_match("2D Tri6 multi-load compliance", &rho, 1e-6, |r| {
        let mut cache = SolidSolverCache::default();
        let (res, dc) = eval_compliance_density(
            &ws,
            r,
            interp,
            &fixed,
            None,
            &[LoadCase { forces: &loads, weight: 1.0 }, LoadCase { forces: &loads2, weight: 0.5 }],
            &opts,
            &mut cache,
        )
        .unwrap();
        (res.compliance, dc)
    });

    assert_fd_match("2D Tri6 qp-KS von Mises", &rho, 1e-6, |r| {
        let mut cache = SolidSolverCache::default();
        let res = eval_ks_stress_unstructured(
            &ws,
            r,
            interp,
            0.5,
            StressAggregation::Ks { rho_ks: 10.0, sigma_ref: 100e6 },
            &fixed,
            None,
            &loads,
            &opts,
            &mut cache,
        )
        .unwrap();
        (res.aggregated_stress_pa, res.d_stress_d_rho)
    });

    let mut l_vec = vec![0.0; ws.ndof()];
    l_vec[2 * 2 + 1] = 1.0;
    let ports = [PortSpring { dof: 2 * 5, stiffness: 1.0e7 }, PortSpring { dof: 2 * 2 + 1, stiffness: 5.0e6 }];
    assert_fd_match("2D Tri6 compliant mechanism", &rho, 1e-6, |r| {
        let mut cache = SolidSolverCache::default();
        let mut moduli = Vec::with_capacity(ws.n_elems);
        let mut dmod = Vec::with_capacity(ws.n_elems);
        for &rv in r {
            let (e, de) = interp.eval(rv);
            moduli.push(e);
            dmod.push(de);
        }
        let res = eval_compliant_mechanism_unstructured(
            &ws, &moduli, &fixed, None, &loads, &l_vec, &ports, &opts, &mut cache,
        )
        .unwrap();
        let grad: Vec<f64> = res.d_u_out_d_e.iter().zip(&dmod).map(|(g, d)| g * d).collect();
        (res.u_out, grad)
    });

    let ramp = StiffnessInterpolation::Ramp { q: 5.0, e0: 100e9, e_min: 1e8 };
    let mass_law = MassInterpolation::Linear { rho0: 7800.0, rho_min: 0.78 };
    assert_fd_match("2D Tri6 modal RAMP+KS", &rho, 1e-6, |r| {
        let res =
            eval_modal_unstructured(&ws, r, ramp, mass_law, false, &[(2, 2.5)], &fixed, None, 3, 15.0, 1e-10, 300)
                .unwrap();
        (res.ks_omega2, res.d_ks_omega2_d_rho)
    });

    let cond_law = ConductivityInterpolation::Simp { p: 3.0, k0: 50.0, k_min: 0.05 };
    let mut q_nodal = vec![0.0; ws.n_nodes];
    q_nodal[2] = 200.0;
    q_nodal[5] = 150.0;
    let t_fixed = vec![(0, 300.0), (3, 300.0)];
    let robin_bf: Vec<RobinFace> = mesh
        .bfaces
        .iter()
        .filter(|bf| {
            let x0 = mesh.nodes[bf.nodes[0] as usize][0];
            let x1 = mesh.nodes[bf.nodes[1] as usize][0];
            x0 > 1.99 && x1 > 1.99
        })
        .cloned()
        .map(|face| RobinFace { face, h_w_m2_k: 250.0, t_inf_k: 295.0 })
        .collect();
    assert!(!robin_bf.is_empty());

    assert_fd_match("2D Tri6 thermal KS T_max", &rho, 1e-4, |r| {
        let mut cache = SolidSolverCache::default();
        let res = eval_thermal_conduction_unstructured(
            &ws, r, cond_law, &q_nodal, None, &robin_bf, &t_fixed, 10.0, 100.0, &opts, &mut cache,
        )
        .unwrap();
        (res.ks_max_temp_k, res.d_ks_temp_d_rho)
    });

    assert_fd_match("2D Tri6 thermal compliance with volumetric heat", &rho, 1e-4, |r| {
        let mut cache = SolidSolverCache::default();
        let hg: Vec<(f64, f64)> = r.iter().map(|&rv| (500.0 * rv * rv, 1000.0 * rv)).collect();
        let res = eval_thermal_conduction_unstructured(
            &ws,
            r,
            cond_law,
            &q_nodal,
            Some(&hg),
            &robin_bf,
            &t_fixed,
            10.0,
            100.0,
            &opts,
            &mut cache,
        )
        .unwrap();
        (res.thermal_compliance, res.d_compliance_d_rho)
    });

    assert_fd_match("2D Tri6 coupled thermo-elasticity", &rho, 1e-6, |r| {
        let mut tc = SolidSolverCache::default();
        let mut mc = SolidSolverCache::default();
        let res = eval_thermo_elastic_unstructured(
            &ws,
            r,
            interp,
            cond_law,
            293.15,
            &q_nodal,
            None,
            &robin_bf,
            &t_fixed,
            &loads,
            &fixed,
            None,
            ThermoElasticObjective::Stress(StressAggregation::Ks { rho_ks: 8.0, sigma_ref: 100e6 }, 0.5),
            &opts,
            &mut tc,
            &mut mc,
        )
        .unwrap();
        (res.objective, res.d_objective_d_rho)
    });

    let ws_pe = SolidFemWorkspace::new(&mesh, 0.3, PlaneKind::Strain, 0.05, 1.5e-5).unwrap();
    assert_fd_match("2D Tri6 plane-strain thermo-elastic KS stress", &rho, 1e-5, |r| {
        let mut tc = SolidSolverCache::default();
        let mut mc = SolidSolverCache::default();
        let res = eval_thermo_elastic_unstructured(
            &ws_pe,
            r,
            interp,
            cond_law,
            293.15,
            &q_nodal,
            None,
            &robin_bf,
            &t_fixed,
            &loads,
            &fixed,
            None,
            ThermoElasticObjective::Stress(StressAggregation::Ks { rho_ks: 8.0, sigma_ref: 100e6 }, 0.5),
            &opts,
            &mut tc,
            &mut mc,
        )
        .unwrap();
        (res.objective, res.d_objective_d_rho)
    });

    let (mesh3d, fixed3d, loads3d) = build_3d_cube_tet10();
    let ws3d = SolidFemWorkspace::new(&mesh3d, 0.33, PlaneKind::Stress, 1.0, 1.2e-5).unwrap();
    let rho3d = [0.8, 0.6, 0.9, 0.5, 0.7, 0.75];
    let interp3d = StiffnessInterpolation::Simp { p: 3.0, e0: 70e9, e_min: 70e6 };
    assert_fd_match("3D Tet10 qp P-norm stress", &rho3d, 1e-6, |r| {
        let mut cache = SolidSolverCache::default();
        let res = eval_ks_stress_unstructured(
            &ws3d,
            r,
            interp3d,
            0.5,
            StressAggregation::PNorm { p_norm: 8.0, volume_weighted: true },
            &fixed3d,
            None,
            &loads3d,
            &opts,
            &mut cache,
        )
        .unwrap();
        (res.aggregated_stress_pa, res.d_stress_d_rho)
    });

    let mut c_chol = SolidSolverCache::default();
    let mut c_amg = SolidSolverCache::default();
    let (r_chol, _) = eval_compliance_density(
        &ws3d,
        &rho3d,
        interp3d,
        &fixed3d,
        None,
        &[LoadCase { forces: &loads3d, weight: 1.0 }],
        &SolidSolverOptions { solver: SolidLinearSolver::SparseCholesky, ..Default::default() },
        &mut c_chol,
    )
    .unwrap();
    let (r_amg, _) = eval_compliance_density(
        &ws3d,
        &rho3d,
        interp3d,
        &fixed3d,
        None,
        &[LoadCase { forces: &loads3d, weight: 1.0 }],
        &SolidSolverOptions { solver: SolidLinearSolver::AmgCg, ..Default::default() },
        &mut c_amg,
    )
    .unwrap();
    assert!((r_chol.compliance - r_amg.compliance).abs() / r_chol.compliance < 1e-6);
}

#[test]
fn free_thermo_elastic_expansion_has_zero_stress() {
    let (mesh3d, _, _) = build_3d_cube_tet10();
    let (e0, nu, alpha) = (70e9, 0.3, 2.0e-5);
    let dt = 100.0;
    let ws = SolidFemWorkspace::new(&mesh3d, nu, PlaneKind::Stress, 1.0, alpha).unwrap();
    let rho = vec![1.0; ws.n_elems];
    let interp = StiffnessInterpolation::Simp { p: 3.0, e0, e_min: 1e-6 * e0 };
    let cond = ConductivityInterpolation::Simp { p: 3.0, k0: 100.0, k_min: 0.1 };
    let t_fixed: Vec<(usize, f64)> = (0..ws.n_nodes).map(|i| (i, 293.15 + dt)).collect();
    let q_zero = vec![0.0; ws.n_nodes];
    let f_zero = vec![0.0; ws.ndof()];

    let n0 = 0;
    let nx = mesh3d.nodes.iter().position(|p| p[0] > 0.99 && p[1] < 0.01 && p[2] < 0.01).unwrap();
    let ny = mesh3d.nodes.iter().position(|p| p[0] < 0.01 && p[1] > 0.99 && p[2] < 0.01).unwrap();
    let free_bc = vec![
        (3 * n0, 0.0),
        (3 * n0 + 1, 0.0),
        (3 * n0 + 2, 0.0),
        (3 * nx + 1, 0.0),
        (3 * nx + 2, 0.0),
        (3 * ny + 2, 0.0),
    ];
    let mut tc = SolidSolverCache::default();
    let mut mc = SolidSolverCache::default();
    let free_res = eval_thermo_elastic_unstructured(
        &ws,
        &rho,
        interp,
        cond,
        293.15,
        &q_zero,
        None,
        &[],
        &t_fixed,
        &f_zero,
        &free_bc,
        None,
        ThermoElasticObjective::Stress(StressAggregation::Ks { rho_ks: 10.0, sigma_ref: 1e6 }, 0.5),
        &SolidSolverOptions::default(),
        &mut tc,
        &mut mc,
    )
    .unwrap();
    assert!(free_res.max_stress_pa < 1.0, "got {}", free_res.max_stress_pa);
    assert!((free_res.displacements[3 * nx] - alpha * dt).abs() < 1e-12);
}

#[test]
fn nonzero_dirichlet_compliance_and_combined_stress_cache() {
    let (mesh, mut fixed, loads) = build_2d_cantilever_tri6();
    // Prescribe nonzero Dirichlet displacements on the clamped edge.
    fixed[0].1 = 1.5e-4;
    fixed[1].1 = -0.8e-4;
    fixed[2].1 = 0.9e-4;
    let ws = SolidFemWorkspace::new_elastic_only(&mesh, 0.3, PlaneKind::Stress, 0.05).unwrap();
    assert!(ws.me_unit[0].is_empty() && ws.kt_unit[0].is_empty() && ws.cth_unit[0].is_empty());
    let rho = [0.85, 0.65, 0.55, 0.75];
    let interp = StiffnessInterpolation::Simp { p: 3.0, e0: 100e9, e_min: 1e8 };
    let opts = SolidSolverOptions::default();

    let mut loads2 = vec![0.0; ws.ndof()];
    loads2[2 * 2] = 8.0e3;
    let mut shared_cache = SolidSolverCache::default();
    assert_fd_match("2D Tri6 nonzero Dirichlet multi-load compliance", &rho, 1e-6, |r| {
        let (res, dc) = eval_compliance_density(
            &ws,
            r,
            interp,
            &fixed,
            None,
            &[LoadCase { forces: &loads, weight: 1.0 }, LoadCase { forces: &loads2, weight: 0.5 }],
            &opts,
            &mut shared_cache,
        )
        .unwrap();
        (res.compliance, dc)
    });

    let agg = StressAggregation::Ks { rho_ks: 10.0, sigma_ref: 100e6 };
    let mut c_sep = SolidSolverCache::default();
    let (comp_sep, dc_sep) = eval_compliance_density(
        &ws,
        &rho,
        interp,
        &fixed,
        None,
        &[LoadCase { forces: &loads, weight: 1.0 }],
        &opts,
        &mut c_sep,
    )
    .unwrap();
    let stress_sep =
        eval_ks_stress_unstructured(&ws, &rho, interp, 0.5, agg, &fixed, None, &loads, &opts, &mut c_sep).unwrap();

    let mut c_comb = SolidSolverCache::default();
    let comb_no_grad = eval_compliance_and_ks_stress_unstructured(
        &ws,
        &rho,
        interp,
        0.5,
        agg,
        &fixed,
        None,
        &loads,
        false,
        &opts,
        &mut c_comb,
    )
    .unwrap();
    assert!(comb_no_grad.d_compliance_d_rho.is_empty());
    assert!(comb_no_grad.d_stress_d_rho.is_empty());
    assert!((comb_no_grad.compliance - comp_sep.compliance).abs() < 1e-10);
    assert!((comb_no_grad.aggregated_stress_pa - stress_sep.aggregated_stress_pa).abs() < 1e-6);

    let comb_grad = eval_compliance_and_ks_stress_unstructured(
        &ws,
        &rho,
        interp,
        0.5,
        agg,
        &fixed,
        None,
        &loads,
        true,
        &opts,
        &mut c_comb,
    )
    .unwrap();
    assert!((comb_grad.compliance - comp_sep.compliance).abs() < 1e-10);
    assert!((comb_grad.aggregated_stress_pa - stress_sep.aggregated_stress_pa).abs() < 1e-6);
    for ei in 0..ws.n_elems {
        assert!((comb_grad.d_compliance_d_rho[ei] - dc_sep[ei]).abs() < 1e-8);
        assert!((comb_grad.d_stress_d_rho[ei] - stress_sep.d_stress_d_rho[ei]).abs() < 1e-4);
    }

    // FixedCscPattern cache reuse under AmgCg vs fresh cache
    let (mesh3d, fixed3d, loads3d) = build_3d_cube_tet10();
    let ws3d = SolidFemWorkspace::new_elastic_only(&mesh3d, 0.33, PlaneKind::Stress, 1.0).unwrap();
    let rho3d_a = [0.8, 0.6, 0.9, 0.5, 0.7, 0.75];
    let rho3d_b = [0.7, 0.85, 0.4, 0.9, 0.6, 0.5];
    let interp3d = StiffnessInterpolation::Simp { p: 3.0, e0: 70e9, e_min: 70e6 };
    let amg_opts = SolidSolverOptions { solver: SolidLinearSolver::AmgCg, ..Default::default() };
    let mut amg_cache = SolidSolverCache::default();
    let _ = eval_compliance_density(
        &ws3d,
        &rho3d_a,
        interp3d,
        &fixed3d,
        None,
        &[LoadCase { forces: &loads3d, weight: 1.0 }],
        &amg_opts,
        &mut amg_cache,
    )
    .unwrap();
    let (r_cached, _) = eval_compliance_density(
        &ws3d,
        &rho3d_b,
        interp3d,
        &fixed3d,
        None,
        &[LoadCase { forces: &loads3d, weight: 1.0 }],
        &amg_opts,
        &mut amg_cache,
    )
    .unwrap();
    let mut fresh_cache = SolidSolverCache::default();
    let (r_fresh, _) = eval_compliance_density(
        &ws3d,
        &rho3d_b,
        interp3d,
        &fixed3d,
        None,
        &[LoadCase { forces: &loads3d, weight: 1.0 }],
        &amg_opts,
        &mut fresh_cache,
    )
    .unwrap();
    assert!((r_cached.compliance - r_fresh.compliance).abs() / r_fresh.compliance < 1e-10);
}

#[test]
fn qp_relax_smooth_and_scalar_cyclic_thermo_elastic() {
    let (v0, dv0) = qp_relax_factor(0.0, 0.5);
    assert_eq!(v0, 0.0);
    assert!(dv0.is_finite() && dv0 > 0.0 && dv0 < 200.0);
    let (v1, dv1) = qp_relax_factor(1.0, 0.5);
    assert!((v1 - 1.0).abs() < 1e-14 && dv1.is_finite());

    // Scalar cyclic reduction (dpn == 1) and thermo-elastic cyclic symmetry
    let (mesh, pairs, _) = build_annular_sector_mesh(0.04, 0.10, 8, 4, 4, true);
    let red1 = CyclicStaticReduction::new(
        mesh.nodes.len(),
        1,
        &[],
        Some(&CyclicSymmetry { n_sectors: 8, pairs: pairs.clone(), dofs_per_node: 1 }),
    )
    .unwrap();
    for &(lo, hi) in &pairs {
        let mut q = vec![0.0; red1.n_reduced];
        for (k, v) in q.iter_mut().enumerate() {
            *v = (k + 1) as f64;
        }
        let t = red1.scatter(&q);
        assert!((t[lo] - t[hi]).abs() < 1e-12);
    }

    let ws = SolidFemWorkspace::new(&mesh, 0.3, PlaneKind::Stress, 0.01, 1.2e-5).unwrap();
    let rho: Vec<f64> = (0..ws.n_elems).map(|e| 0.4 + 0.5 * ((e as f64 * 0.7).sin().abs())).collect();
    let interp = StiffnessInterpolation::Simp { p: 3.0, e0: 200e9, e_min: 200e6 };
    let cond = ConductivityInterpolation::Simp { p: 3.0, k0: 50.0, k_min: 0.05 };
    let mut fixed_t = Vec::new();
    let mut fixed_u = Vec::new();
    for (ni, p) in mesh.nodes.iter().enumerate() {
        let r = p[0].hypot(p[1]);
        if r < 0.0401 {
            fixed_t.push((ni, 350.0));
            fixed_u.push((2 * ni, 0.0));
            fixed_u.push((2 * ni + 1, 0.0));
        } else if r > 0.0999 {
            fixed_t.push((ni, 300.0));
        }
    }
    let q_zero = vec![0.0; ws.n_nodes];
    let f_zero = vec![0.0; ws.ndof()];
    let cyc = CyclicSymmetry { n_sectors: 8, pairs, dofs_per_node: 2 };
    let mut tc = SolidSolverCache::default();
    let mut mc = SolidSolverCache::default();
    let res = eval_thermo_elastic_unstructured(
        &ws,
        &rho,
        interp,
        cond,
        293.15,
        &q_zero,
        None,
        &[],
        &fixed_t,
        &f_zero,
        &fixed_u,
        Some(&cyc),
        ThermoElasticObjective::Stress(StressAggregation::Ks { rho_ks: 8.0, sigma_ref: 100e6 }, 0.5),
        &SolidSolverOptions::default(),
        &mut tc,
        &mut mc,
    )
    .unwrap();
    for &(lo, hi) in &cyc.pairs {
        assert!((res.temperatures[lo] - res.temperatures[hi]).abs() < 1e-10);
    }
    // Centered FD check on first 4 elements for coupled cyclic thermo-elasticity
    let h = 1e-6;
    for ei in 0..4 {
        let mut rp = rho.clone();
        let mut rm = rho.clone();
        rp[ei] += h;
        rm[ei] -= h;
        let fp = eval_thermo_elastic_unstructured(
            &ws,
            &rp,
            interp,
            cond,
            293.15,
            &q_zero,
            None,
            &[],
            &fixed_t,
            &f_zero,
            &fixed_u,
            Some(&cyc),
            ThermoElasticObjective::Stress(StressAggregation::Ks { rho_ks: 8.0, sigma_ref: 100e6 }, 0.5),
            &SolidSolverOptions::default(),
            &mut tc,
            &mut mc,
        )
        .unwrap()
        .objective;
        let fm = eval_thermo_elastic_unstructured(
            &ws,
            &rm,
            interp,
            cond,
            293.15,
            &q_zero,
            None,
            &[],
            &fixed_t,
            &f_zero,
            &fixed_u,
            Some(&cyc),
            ThermoElasticObjective::Stress(StressAggregation::Ks { rho_ks: 8.0, sigma_ref: 100e6 }, 0.5),
            &SolidSolverOptions::default(),
            &mut tc,
            &mut mc,
        )
        .unwrap()
        .objective;
        let fd = (fp - fm) / (2.0 * h);
        let adj = res.d_objective_d_rho[ei];
        let denom = adj.abs().max(fd.abs()).max(1e-6);
        assert!((adj - fd).abs() / denom < 1e-5, "cyclic TE FD mismatch at {ei}: adj={adj}, fd={fd}");
    }
}

fn make_hex8_box_mesh(nx: usize, ny: usize, nz: usize, lx: f64, ly: f64, lz: f64) -> Mesh {
    let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
    for ix in 0..=nx {
        for iy in 0..=ny {
            for iz in 0..=nz {
                nodes.push([ix as f64 * lx / nx as f64, iy as f64 * ly / ny as f64, iz as f64 * lz / nz as f64]);
            }
        }
    }
    let nid = |ix: usize, iy: usize, iz: usize| ((ix * (ny + 1) + iy) * (nz + 1) + iz) as u32;
    let mut elems = Vec::with_capacity(nx * ny * nz);
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                elems.push(vec![
                    nid(ix, iy, iz),
                    nid(ix + 1, iy, iz),
                    nid(ix + 1, iy + 1, iz),
                    nid(ix, iy + 1, iz),
                    nid(ix, iy, iz + 1),
                    nid(ix + 1, iy, iz + 1),
                    nid(ix + 1, iy + 1, iz + 1),
                    nid(ix, iy + 1, iz + 1),
                ]);
            }
        }
    }
    Mesh { nodes, elems, shape: ElemShape::Hex8, ..Default::default() }
}

#[test]
fn hex8_workspace_stress_modal_thermo_elastic_fd() {
    let mut mesh = make_hex8_box_mesh(4, 2, 2, 2.0, 0.5, 0.5);
    mesh.finalize();
    let ws = SolidFemWorkspace::new_with_needs(&mesh, 0.3, PlaneKind::Stress, 1.0, 1.2e-5, WorkspaceNeeds::ALL, None)
        .unwrap();
    let ne = ws.n_elems;
    let rho: Vec<f64> = (0..ne).map(|i| 0.35 + 0.55 * ((i * 7 % 11) as f64 / 10.0)).collect();
    let interp = StiffnessInterpolation::Simp { p: 3.0, e0: 210e9, e_min: 1e3 };
    let cond = ConductivityInterpolation::Simp { p: 3.0, k0: 50.0, k_min: 1e-3 };
    let mut fixed_t = Vec::new();
    let mut fixed_u = Vec::new();
    for (ni, p) in mesh.nodes.iter().enumerate() {
        if p[0] < 1e-12 {
            fixed_t.push((ni, 340.0));
            fixed_u.push((3 * ni, 0.0));
            fixed_u.push((3 * ni + 1, 0.0));
            fixed_u.push((3 * ni + 2, 0.0));
        } else if p[0] > 2.0 - 1e-12 {
            fixed_t.push((ni, 300.0));
        }
    }
    let q_src = vec![0.0; ws.n_nodes];
    let mut f_mech = vec![0.0; ws.ndof()];
    for (ni, p) in mesh.nodes.iter().enumerate() {
        if p[0] > 2.0 - 1e-12 {
            f_mech[3 * ni + 2] = -1000.0;
        }
    }
    let mut tc = SolidSolverCache::default();
    let mut mc = SolidSolverCache::default();
    let res = eval_thermo_elastic_unstructured(
        &ws,
        &rho,
        interp,
        cond,
        293.15,
        &q_src,
        None,
        &[],
        &fixed_t,
        &f_mech,
        &fixed_u,
        None,
        ThermoElasticObjective::Stress(StressAggregation::Ks { rho_ks: 8.0, sigma_ref: 50e6 }, 0.5),
        &SolidSolverOptions::default(),
        &mut tc,
        &mut mc,
    )
    .unwrap();
    let h = 1e-6;
    for ei in [0, ne / 2, ne - 1] {
        let mut rp = rho.clone();
        let mut rm = rho.clone();
        rp[ei] += h;
        rm[ei] -= h;
        let fp = eval_thermo_elastic_unstructured(
            &ws,
            &rp,
            interp,
            cond,
            293.15,
            &q_src,
            None,
            &[],
            &fixed_t,
            &f_mech,
            &fixed_u,
            None,
            ThermoElasticObjective::Stress(StressAggregation::Ks { rho_ks: 8.0, sigma_ref: 50e6 }, 0.5),
            &SolidSolverOptions::default(),
            &mut tc,
            &mut mc,
        )
        .unwrap()
        .objective;
        let fm = eval_thermo_elastic_unstructured(
            &ws,
            &rm,
            interp,
            cond,
            293.15,
            &q_src,
            None,
            &[],
            &fixed_t,
            &f_mech,
            &fixed_u,
            None,
            ThermoElasticObjective::Stress(StressAggregation::Ks { rho_ks: 8.0, sigma_ref: 50e6 }, 0.5),
            &SolidSolverOptions::default(),
            &mut tc,
            &mut mc,
        )
        .unwrap()
        .objective;
        let fd = (fp - fm) / (2.0 * h);
        let adj = res.d_objective_d_rho[ei];
        let rel = (adj - fd).abs() / fd.abs().max(1e-6);
        assert!(rel < 1e-4, "Hex8 TE stress FD mismatch at {ei}: adj={adj}, fd={fd}, rel={rel}");
    }

    // Modal test on Hex8
    let mod_res = eval_modal_unstructured(
        &ws,
        &rho,
        interp,
        MassInterpolation::Pedersen { p_low: 6.0, threshold: 0.1, rho0: 7850.0, rho_min: 1e-4 },
        false,
        &[],
        &fixed_u,
        None,
        2,
        10.0,
        1e-8,
        200,
    )
    .unwrap();
    assert!(mod_res.freqs_hz[0] > 0.0);
}

#[test]
fn buckling_euler_column_hex8_and_mixed_adjoint_fd() {
    let (lx, ly, lz) = (10.0, 1.0, 1.0);
    let mesh = make_hex8_box_mesh(16, 3, 3, lx, ly, lz);
    let ws =
        SolidFemWorkspace::new_with_needs(&mesh, 0.0, PlaneKind::Stress, 1.0, 0.0, WorkspaceNeeds::ELASTIC_ONLY, None)
            .unwrap();
    let e0 = 1.0e6;
    let p_ref = 1.0;
    let i_yy = ly * lz.powi(3) / 12.0;
    let p_euler = std::f64::consts::PI.powi(2) * e0 * i_yy / (4.0 * lx * lx);

    let mut fixed = Vec::new();
    let mut loads = vec![0.0; ws.ndof()];
    let mut tip_nodes = Vec::new();
    for (ni, p) in mesh.nodes.iter().enumerate() {
        if p[0] < 1e-12 {
            fixed.push((3 * ni, 0.0));
            fixed.push((3 * ni + 1, 0.0));
            fixed.push((3 * ni + 2, 0.0));
        } else if p[0] > lx - 1e-12 {
            tip_nodes.push(ni);
        }
    }
    let fx = -p_ref / tip_nodes.len() as f64;
    for &ni in &tip_nodes {
        loads[3 * ni] = fx;
    }
    let ones = vec![1.0; ws.n_elems];
    let interp = StiffnessInterpolation::Simp { p: 3.0, e0, e_min: 1e-9 };
    let mut cache = SolidSolverCache::default();
    let b_euler = eval_buckling_unstructured(
        &ws,
        &ones,
        interp,
        None,
        &loads,
        &fixed,
        None,
        2,
        BucklingAggregation::MinMode,
        &SolidSolverOptions::default(),
        &mut cache,
    )
    .unwrap();
    let rel_euler = (b_euler.load_factors[0] - p_euler).abs() / p_euler;
    assert!(
        rel_euler < 0.30,
        "Euler 3D column error too high: num={}, exact={}, rel={}",
        b_euler.load_factors[0],
        p_euler,
        rel_euler
    );
    // Symmetric square cross-section gives repeated double fundamental mode
    assert!(
        (b_euler.load_factors[1] / b_euler.load_factors[0] - 1.0).abs() < 1e-6,
        "expected double Euler mode: {:?}",
        b_euler.load_factors
    );

    // Mixed compression + bending with heterogeneous densities for exact KS adjoint FD test
    let mesh_fd = make_hex8_box_mesh(6, 2, 2, 6.0, 1.0, 1.0);
    let ws_fd = SolidFemWorkspace::new_with_needs(
        &mesh_fd,
        0.3,
        PlaneKind::Stress,
        1.0,
        0.0,
        WorkspaceNeeds::ELASTIC_ONLY,
        None,
    )
    .unwrap();
    let mut fix_fd = Vec::new();
    let mut f_fd = vec![0.0; ws_fd.ndof()];
    let mut tip_fd = Vec::new();
    for (ni, p) in mesh_fd.nodes.iter().enumerate() {
        if p[0] < 1e-12 {
            fix_fd.extend([(3 * ni, 0.0), (3 * ni + 1, 0.0), (3 * ni + 2, 0.0)]);
        } else if p[0] > 6.0 - 1e-12 {
            tip_fd.push(ni);
        }
    }
    for &ni in &tip_fd {
        f_fd[3 * ni] = -1.0 / tip_fd.len() as f64;
        f_fd[3 * ni + 2] = -0.25 / tip_fd.len() as f64;
    }
    let rho_fd: Vec<f64> = (0..ws_fd.n_elems).map(|i| 0.45 + 0.45 * ((i * 5 % 11) as f64 / 10.0)).collect();
    let agg = BucklingAggregation::Ks { rho_ks: 8.0, mu_ref: None };
    let res_fd = eval_buckling_unstructured(
        &ws_fd,
        &rho_fd,
        interp,
        None,
        &f_fd,
        &fix_fd,
        None,
        3,
        agg,
        &SolidSolverOptions::default(),
        &mut cache,
    )
    .unwrap();
    let h = 1e-6;
    for ei in [0, ws_fd.n_elems / 2, ws_fd.n_elems - 1] {
        let mut rp = rho_fd.clone();
        let mut rm = rho_fd.clone();
        rp[ei] += h;
        rm[ei] -= h;
        let fp = eval_buckling_unstructured(
            &ws_fd,
            &rp,
            interp,
            None,
            &f_fd,
            &fix_fd,
            None,
            3,
            agg,
            &SolidSolverOptions::default(),
            &mut cache,
        )
        .unwrap()
        .agg_load_factor;
        let fm = eval_buckling_unstructured(
            &ws_fd,
            &rm,
            interp,
            None,
            &f_fd,
            &fix_fd,
            None,
            3,
            agg,
            &SolidSolverOptions::default(),
            &mut cache,
        )
        .unwrap()
        .agg_load_factor;
        let fd = (fp - fm) / (2.0 * h);
        let adj = res_fd.d_agg_d_rho[ei];
        let rel = (adj - fd).abs() / fd.abs().max(1e-8);
        assert!(rel < 1e-4, "buckling KS adjoint FD mismatch at {ei}: adj={adj}, fd={fd}, rel={rel}");
    }
}

#[test]
fn rotor_centrifugal_3d_hex8_lame_and_tet4_contact() {
    let (ri, ro, n_sec) = (0.04, 0.10, 12usize);
    let (nr, nt, nz) = (6usize, 4usize, 2usize);
    let lz = 0.02;
    let alpha = 2.0 * PI / n_sec as f64;
    let mut nodes = Vec::new();
    let mut grid = vec![vec![vec![0u32; nz + 1]; nt + 1]; nr + 1];
    for ir in 0..=nr {
        let r = ri + (ro - ri) * ir as f64 / nr as f64;
        for it in 0..=nt {
            let th = alpha * it as f64 / nt as f64;
            for iz in 0..=nz {
                grid[ir][it][iz] = nodes.len() as u32;
                nodes.push([r * th.cos(), r * th.sin(), iz as f64 * lz / nz as f64]);
            }
        }
    }
    let mut elems = Vec::with_capacity(nr * nt * nz);
    let mut reg_map = Vec::with_capacity(nr * nt * nz);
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
                reg_map.push(1u32);
            }
        }
    }
    let mut pairs = Vec::new();
    for ir in 0..=nr {
        for iz in 0..=nz {
            pairs.push((grid[ir][0][iz] as usize, grid[ir][nt][iz] as usize));
        }
    }
    let mut mesh_hex = Mesh { nodes, elems, shape: ElemShape::Hex8, ..Default::default() };
    mesh_hex.elem_region = reg_map;
    let cyc = CyclicSymmetry { n_sectors: n_sec, pairs, dofs_per_node: 3 };
    let omega = 1000.0;
    let (e_lam, nu_lam, rho_lam) = (200e9, 0.3, 7800.0);
    let cfg = RotorStressConfig {
        iron_regions: &[1],
        magnet_regions: &[],
        omega_rad_s: omega,
        lamination: RotorMaterialSpec {
            e_pa: e_lam,
            nu: nu_lam,
            rho_kg_m3: rho_lam,
            yield_pa: 450e6,
            thickness_m: lz,
            plane: PlaneKind::Stress,
        },
        magnet: MagnetMaterialSpec { e_pa: 160e9, nu: 0.24, rho_kg_m3: 7500.0 },
        bore_bc: ShaftBoreBc::SuppressRigidRotation { low_boundary_node: grid[0][0][0] as usize },
        cyclic: Some(&cyc),
        load_model: MagnetLoadModel::Bonded,
        ks_rho: 20.0,
        solver: SolidSolverOptions::default(),
    };
    let res_hex = solve_rotor_centrifugal_stress(&mesh_hex, &cfg).unwrap();
    // Plane-stress Lame free rotating ring analytic solution (Timoshenko & Goodier)
    let r_mid = 0.5 * (ri + ro);
    let mut err2 = 0.0;
    let mut ref2 = 0.0;
    for ei in 0..mesh_hex.elems.len() {
        let mut cen = [0.0; 3];
        for &nd in &mesh_hex.elems[ei] {
            for c in 0..3 {
                cen[c] += mesh_hex.nodes[nd as usize][c] / 8.0;
            }
        }
        let r = cen[0].hypot(cen[1]);
        let th = cen[1].atan2(cen[0]);
        let sr_an = ((3.0 + nu_lam) / 8.0)
            * rho_lam
            * omega
            * omega
            * (ri * ri + ro * ro - (ri * ri * ro * ro) / (r * r) - r * r);
        let st_an = ((3.0 + nu_lam) / 8.0)
            * rho_lam
            * omega
            * omega
            * (ri * ri + ro * ro + (ri * ri * ro * ro) / (r * r) - ((1.0 + 3.0 * nu_lam) / (3.0 + nu_lam)) * r * r);
        let (ct, st) = (th.cos(), th.sin());
        let s6 = res_hex.elem_stress_voigt_3d[ei];
        let sr_num = s6[0] * ct * ct + s6[1] * st * st + 2.0 * s6[5] * st * ct;
        let st_num = s6[0] * st * st + s6[1] * ct * ct - 2.0 * s6[5] * st * ct;
        err2 += (sr_num - sr_an).powi(2) + (st_num - st_an).powi(2);
        ref2 += sr_an.powi(2) + st_an.powi(2);
    }
    let l2_rel = (err2 / ref2).sqrt();
    assert!(l2_rel < 0.05 && r_mid > 0.0, "3D Hex8 Lame stress error too high: {l2_rel}");

    // 3D Tet4 dual-region rotor test: inner magnet (ir < 2) surrounded by iron (ir >= 2)
    let mut tet_elems = Vec::new();
    let mut tet_regs = Vec::new();
    for ir in 0..nr {
        let reg = if ir < 2 { 2u32 } else { 1u32 };
        for it in 0..nt {
            for iz in 0..nz {
                let h = [
                    grid[ir][it][iz],
                    grid[ir + 1][it][iz],
                    grid[ir + 1][it + 1][iz],
                    grid[ir][it + 1][iz],
                    grid[ir][it][iz + 1],
                    grid[ir + 1][it][iz + 1],
                    grid[ir + 1][it + 1][iz + 1],
                    grid[ir][it + 1][iz + 1],
                ];
                // Alternate 5-tet checkerboard parity across adjacent hex cells so every
                // internal face diagonal matches across the magnet/iron interface.
                let tets = if (ir + it + iz) % 2 == 0 {
                    [
                        [h[0], h[1], h[3], h[4]],
                        [h[1], h[2], h[3], h[6]],
                        [h[1], h[4], h[5], h[6]],
                        [h[3], h[4], h[6], h[7]],
                        [h[1], h[3], h[4], h[6]],
                    ]
                } else {
                    [
                        [h[0], h[1], h[2], h[5]],
                        [h[0], h[2], h[3], h[7]],
                        [h[0], h[4], h[5], h[7]],
                        [h[2], h[5], h[6], h[7]],
                        [h[0], h[2], h[7], h[5]],
                    ]
                };
                for t in tets {
                    tet_elems.push(t.to_vec());
                    tet_regs.push(reg);
                }
            }
        }
    }
    let mut mesh_tet = Mesh { nodes: mesh_hex.nodes, elems: tet_elems, shape: ElemShape::Tet4, ..Default::default() };
    mesh_tet.elem_region = tet_regs;
    let grid_ref = &grid;
    let bore_ids: Vec<usize> = (0..=nt).flat_map(|it| (0..=nz).map(move |iz| grid_ref[nr][it][iz] as usize)).collect();
    let cfg_nt = RotorStressConfig {
        iron_regions: &[1],
        magnet_regions: &[2],
        omega_rad_s: omega,
        lamination: cfg.lamination,
        magnet: cfg.magnet,
        bore_bc: ShaftBoreBc::Fixed { nodes: bore_ids.clone() },
        cyclic: Some(&cyc),
        load_model: MagnetLoadModel::NoTensionRadialTransfer,
        ks_rho: 20.0,
        solver: SolidSolverOptions::default(),
    };
    let cfg_as = RotorStressConfig {
        load_model: MagnetLoadModel::ActiveSetGapContact { penalty_factor: 100.0, max_iters: 10 },
        bore_bc: ShaftBoreBc::Fixed { nodes: bore_ids },
        ..cfg_nt.clone()
    };
    let r_nt = solve_rotor_centrifugal_stress(&mesh_tet, &cfg_nt).unwrap();
    let r_as = solve_rotor_centrifugal_stress(&mesh_tet, &cfg_as).unwrap();
    assert!(r_nt.max_von_mises_pa > 0.0 && r_as.max_von_mises_pa > 0.0);
    assert!(
        (r_as.max_von_mises_pa - r_nt.max_von_mises_pa).abs() / r_nt.max_von_mises_pa < 0.35,
        "3D Tet4 NoTension ({}) vs ActiveSet ({}) diverged",
        r_nt.max_von_mises_pa,
        r_as.max_von_mises_pa
    );
}
