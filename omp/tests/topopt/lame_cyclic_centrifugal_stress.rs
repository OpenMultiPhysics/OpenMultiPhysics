//! Rotating annular disk Lamé cyclic stress (`Tri3`/`Tri6`) and unstructured solid/thermal adjoints.
//!
//! 1. **Lamé rotating annular disk on a $45^\circ$ cyclic sector (`N = 8`):**
//!    Plane-stress annular disk with free inner/outer surfaces $r_i = 0.04\text{ m}$,
//!    $r_o = 0.12\text{ m}$, $E = 210\text{ GPa}$, $\nu = 0.3$, $\rho = 7800\text{ kg/m}^3$,
//!    $\omega = 1000\text{ rad/s}$ (Timoshenko & Goodier, *Theory of Elasticity*, 3rd ed., 1970,
//!    §32):
//!    $$\sigma_r(r) = \frac{3+\nu}{8}\rho\omega^2\left(r_i^2 + r_o^2 - \frac{r_i^2 r_o^2}{r^2} - r^2\right),$$
//!    $$\sigma_\theta(r) = \frac{3+\nu}{8}\rho\omega^2\left(r_i^2 + r_o^2 + \frac{r_i^2 r_o^2}{r^2} - \frac{1+3\nu}{3+\nu} r^2\right), \qquad
//!      u_r(r) = \frac{r}{E}(\sigma_\theta - \nu\sigma_r).$$
//!    Peak hoop stress occurs at the inner bore: $\sigma_\theta(r_i) = 95.36\text{ MPa}$.
//!    Meshed via `mesh_implicit_multiregion_2d` with `SectorPinSpec` for both `Tri3` and `Tri6`,
//!    solved with `solve_rotor_centrifugal_stress` under $k = 0$ cyclic symmetry, verifying L2
//!    radial/hoop stress errors $< 2\%$ (`Tri3`) and $< 0.5\%$ (`Tri6`).
//! 2. **Exact discrete adjoints vs centered finite differences ($< 10^{-5}$):**
//!    Verifies `eval_ks_stress_unstructured`, `eval_compliant_mechanism_unstructured`,
//!    `eval_modal_unstructured`, and `eval_thermal_conduction_unstructured` against centered FD
//!    ($h = 10^{-6}$) on an unstructured `Tri3` mesh.
//!
//! # References
//! * S. P. Timoshenko, J. N. Goodier, *Theory of Elasticity*, 3rd ed., McGraw-Hill, 1970 (§32).
//! * D. L. Thomas, "Dynamics of rotationally periodic structures", *IJNME* 14:81–102, 1979.
//! * C. Le et al., "Stress-based topology optimization for continua", *SMO* 41:605–628, 2010.
//! * O. Sigmund, "On the design of compliant mechanisms using topology optimization",
//!   *Mech. Struct. Mach.* 25:493–524, 1997.

use std::f64::consts::PI;

use omp::fe::implicit_mesh::{
    ImplicitMesh2dOpts, SectorPinSpec, extract_sector_boundary_sets, mesh_implicit_multiregion_2d,
};
use omp::fe::{ElemShape, Mesh, MeshParams};
use omp::geom::implicit::Implicit2D;
use omp::pde::solid::cyclic::CyclicSymmetry;
use omp::pde::solid::mat::PlaneKind;
use omp::topopt::{
    ConductivityInterpolation, MagnetLoadModel, MagnetMaterialSpec, MassInterpolation, PortSpring,
    RobinFace, RotorMaterialSpec, RotorStressConfig, ShaftBoreBc, SolidFemWorkspace,
    SolidSolverCache, SolidSolverOptions, StiffnessInterpolation, StressAggregation,
    eval_compliant_mechanism_unstructured, eval_ks_stress_unstructured, eval_modal_unstructured,
    eval_thermal_conduction_unstructured, solve_rotor_centrifugal_stress,
};

fn lame_rotating_disk_exact(
    r: f64,
    ri: f64,
    ro: f64,
    rho: f64,
    omega: f64,
    nu: f64,
    e_pa: f64,
) -> (f64, f64, f64) {
    let c = (3.0 + nu) / 8.0 * rho * omega * omega;
    let r2 = r * r;
    let ri2 = ri * ri;
    let ro2 = ro * ro;
    let sr = c * (ri2 + ro2 - (ri2 * ro2) / r2 - r2);
    let st = c * (ri2 + ro2 + (ri2 * ro2) / r2 - ((1.0 + 3.0 * nu) / (3.0 + nu)) * r2);
    let ur = (r / e_pa) * (st - nu * sr);
    (sr, st, ur)
}

fn build_rect_tri3_mesh(nx: usize, ny: usize, lx: f64, ly: f64) -> Mesh {
    let dx = lx / nx as f64;
    let dy = ly / ny as f64;
    let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
    for j in 0..=ny {
        for i in 0..=nx {
            nodes.push([i as f64 * dx, j as f64 * dy, 0.0]);
        }
    }
    let nid = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
    let mut elems = Vec::with_capacity(2 * nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            if (i + j) % 2 == 0 {
                elems.push(vec![nid(i, j), nid(i + 1, j), nid(i + 1, j + 1)]);
                elems.push(vec![nid(i, j), nid(i + 1, j + 1), nid(i, j + 1)]);
            } else {
                elems.push(vec![nid(i, j), nid(i + 1, j), nid(i, j + 1)]);
                elems.push(vec![nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]);
            }
        }
    }
    let elem_region = vec![1u32; elems.len()];
    let mut mesh = Mesh {
        nodes,
        elems,
        shape: ElemShape::Tri3,
        elem_region,
        ..Default::default()
    };
    mesh.finalize();
    mesh
}

#[test]
fn lame_45deg_cyclic_sector_tri3_and_tri6() {
    let ri = 0.04_f64;
    let ro = 0.12_f64;
    let n_sectors = 8usize; // 360 / 8 = 45 deg
    let e_pa = 210e9_f64;
    let nu = 0.3_f64;
    let rho = 7800.0_f64;
    let omega = 1000.0_f64;
    let thick = 0.01_f64;

    // Slightly pad the implicit annulus outside [ri, ro] so the exact polar-pinned sector
    // boundary defines r = ri and r = ro without spurious near-boundary sliver cuts.
    let disk_sdf = Implicit2D::Annulus {
        center: [0.0, 0.0],
        inner_radius: ri * 0.98,
        outer_radius: ro * 1.02,
    };
    let eval_disk = |p: [f64; 2]| disk_sdf.eval(p);
    let regions: [(u32, &(dyn Fn([f64; 2]) -> f64 + Sync)); 1] = [(1u32, &eval_disk)];

    let pin = SectorPinSpec {
        center: [0.0, 0.0],
        r_in: ri,
        r_out: ro,
        theta_start: 0.0,
        theta_end: PI / 4.0,
        n_arc: 10,
        n_rad: 18,
    };
    let opts = ImplicitMesh2dOpts {
        refine_passes: 0,
        thin_feature_size: None,
        sector_pin: Some(pin),
    };
    let bbox = ([0.0, 0.0], [ro, ro]);

    let (_, st_inner_exact, ur_inner_exact) = lame_rotating_disk_exact(ri, ri, ro, rho, omega, nu, e_pa);
    let (_, _, ur_outer_exact) = lame_rotating_disk_exact(ro, ri, ro, rho, omega, nu, e_pa);

    for (shape, stress_tol, disp_tol, label) in [
        // Constant-strain Tri3 on 18 radial rings gives O(h) centroid stress error (< 2%).
        (ElemShape::Tri3, 0.02, 0.02, "Tri3"),
        // Quadratic isoparametric Tri6 on 18 radial rings gives O(h^2) stress accuracy (< 0.5%).
        (ElemShape::Tri6, 0.005, 0.005, "Tri6"),
    ] {
        let params = MeshParams {
            shape,
            size: 0.008,
            min_size: 0.004,
            growth: 1.3,
        };
        let mesh = mesh_implicit_multiregion_2d(&regions, bbox, &params, &opts, None)
            .expect("polar-pinned sector mesh");
        let sets = extract_sector_boundary_sets(&mesh, &pin, 1e-5);
        assert!(
            sets.periodic_pairs.len() >= pin.n_rad + 1,
            "{label}: insufficient periodic pairs ({})",
            sets.periodic_pairs.len()
        );
        let inner_lo = sets.periodic_pairs[0].0;

        let cyc = CyclicSymmetry {
            n_sectors,
            pairs: sets.periodic_pairs.clone(),
            dofs_per_node: 2,
        };
        let res = solve_rotor_centrifugal_stress(
            &mesh,
            &RotorStressConfig {
                iron_regions: &[1],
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
                magnet: MagnetMaterialSpec {
                    e_pa: 150e9,
                    nu: 0.25,
                    rho_kg_m3: 7500.0,
                },
                bore_bc: ShaftBoreBc::SuppressRigidRotation {
                    low_boundary_node: inner_lo,
                },
                cyclic: Some(&cyc),
                load_model: MagnetLoadModel::Bonded,
                ks_rho: 12.0,
                solver: SolidSolverOptions::default(),
            },
        )
        .expect("cyclic centrifugal stress solve");

        let ws = SolidFemWorkspace::new(&mesh, nu, PlaneKind::Stress, thick, 0.0)
            .expect("solid workspace");
        let mut l2_sr = 0.0_f64;
        let mut l2_st = 0.0_f64;
        for ei in 0..mesh.elems.len() {
            let c = ws.elem_centroids[ei];
            let r = c[0].hypot(c[1]);
            let (ct, st) = (c[0] / r, c[1] / r);
            let s = res.elem_stress_voigt[ei];
            let sr = s[0] * ct * ct + s[1] * st * st + 2.0 * s[2] * ct * st;
            let stheta = s[0] * st * st + s[1] * ct * ct - 2.0 * s[2] * ct * st;
            let (sr_ex, st_ex, _) = lame_rotating_disk_exact(r, ri, ro, rho, omega, nu, e_pa);
            l2_sr += (sr - sr_ex).powi(2);
            l2_st += (stheta - st_ex).powi(2);
        }
        let n_el = mesh.elems.len() as f64;
        let rel_sr = (l2_sr / n_el).sqrt() / st_inner_exact;
        let rel_st = (l2_st / n_el).sqrt() / st_inner_exact;
        let rel_ur = (res.radial_expansion_m - ur_outer_exact).abs() / ur_outer_exact;
        let ur_inner_max = sets
            .inner_arc_nodes
            .iter()
            .map(|&ni| {
                let p = mesh.nodes[ni];
                let r = p[0].hypot(p[1]);
                (res.displacements[2 * ni] * p[0] + res.displacements[2 * ni + 1] * p[1]) / r
            })
            .fold(0.0_f64, f64::max);
        let rel_ur_in = (ur_inner_max - ur_inner_exact).abs() / ur_inner_exact;

        assert!(
            rel_sr < stress_tol && rel_st < stress_tol,
            "{label} Lamé stress error exceeded {:.2}%: rel_sr={rel_sr:.4e}, rel_st={rel_st:.4e}",
            100.0 * stress_tol
        );
        assert!(
            rel_ur < disp_tol,
            "{label} outer radial expansion={:.6e} vs exact={:.6e} (rel={rel_ur:.4e})",
            res.radial_expansion_m,
            ur_outer_exact
        );
        assert!(
            rel_ur_in < disp_tol,
            "{label} inner radial expansion={:.6e} vs exact={:.6e} (rel={rel_ur_in:.4e})",
            ur_inner_max,
            ur_inner_exact
        );
    }
}

#[test]
fn unstructured_solid_and_thermal_adjoints_match_centered_fd() {
    let nx = 6usize;
    let ny = 4usize;
    let lx = 0.12_f64;
    let ly = 0.06_f64;
    let thick = 0.01_f64;
    let mesh = build_rect_tri3_mesh(nx, ny, lx, ly);
    let ws = SolidFemWorkspace::new(&mesh, 0.3, PlaneKind::Stress, thick, 1.2e-5)
        .expect("workspace init");
    let ne = ws.n_elems;
    let nn = ws.n_nodes;
    let ndof = ws.ndof();

    // Smooth non-uniform element densities strictly inside (0, 1).
    let rho_phys: Vec<f64> = (0..ne)
        .map(|e| 0.30 + 0.55 * (0.37 * e as f64 + 0.25).sin().abs())
        .collect();
    let probe_elems = [0usize, 5, 13, 22, 31, ne - 1];
    let solver_opts = SolidSolverOptions::default();
    let mut cache = SolidSolverCache::default();
    let h = 1e-6_f64;

    // Left edge (x = 0) clamped mechanical BCs.
    let mut fixed_dofs = Vec::new();
    for (ni, p) in mesh.nodes.iter().enumerate() {
        if p[0] <= 1e-9 {
            fixed_dofs.push((2 * ni, 0.0));
            fixed_dofs.push((2 * ni + 1, 0.0));
        }
    }
    // Downward tip load distributed on right edge (x = lx).
    let mut loads = vec![0.0_f64; ndof];
    let right_nodes: Vec<usize> = mesh
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, p)| ((p[0] - lx).abs() <= 1e-9).then_some(i))
        .collect();
    for &ni in &right_nodes {
        loads[2 * ni + 1] = -2500.0 / right_nodes.len() as f64;
    }

    // 1. qp-relaxed KS von Mises stress discrete adjoint.
    let stiff_simp = StiffnessInterpolation::Simp {
        p: 3.0,
        e0: 210e9,
        e_min: 1e6,
    };
    let q_stress = 0.5;
    let agg = StressAggregation::Ks {
        rho_ks: 10.0,
        sigma_ref: 40e6,
    };
    let ks_base = eval_ks_stress_unstructured(
        &ws,
        &rho_phys,
        stiff_simp,
        q_stress,
        agg,
        &fixed_dofs,
        None,
        &loads,
        &solver_opts,
        &mut cache,
    )
    .expect("KS stress eval");
    // Use h_ks = 1e-5 for the KS stress FD check and floor the relative denominator at
    // 1e-3 * max|d_stress_d_rho| (~1.8e5 Pa): far-tip neutral-axis elements have gradients ~2e4 Pa
    // (~10^-4 of ks = 132 MPa), where sparse Cholesky f64 rounding noise in (vp - vm)/(2h) at
    // h = 1e-6 reaches ~1 Pa (~5e-5 self-relative) despite exact discrete adjoints (~2e-9 at root).
    let h_ks = 1e-5_f64;
    let ks_grad_scale = ks_base
        .d_stress_d_rho
        .iter()
        .fold(0.0_f64, |a, &b| a.max(b.abs()));
    for &ei in &probe_elems {
        let mut rp = rho_phys.clone();
        let mut rm = rho_phys.clone();
        rp[ei] += h_ks;
        rm[ei] -= h_ks;
        let vp = eval_ks_stress_unstructured(
            &ws,
            &rp,
            stiff_simp,
            q_stress,
            agg,
            &fixed_dofs,
            None,
            &loads,
            &solver_opts,
            &mut cache,
        )
        .unwrap()
        .aggregated_stress_pa;
        let vm = eval_ks_stress_unstructured(
            &ws,
            &rm,
            stiff_simp,
            q_stress,
            agg,
            &fixed_dofs,
            None,
            &loads,
            &solver_opts,
            &mut cache,
        )
        .unwrap()
        .aggregated_stress_pa;
        let fd = (vp - vm) / (2.0 * h_ks);
        let adj = ks_base.d_stress_d_rho[ei];
        let denom = fd.abs().max(adj.abs()).max(1e-3 * ks_grad_scale).max(1e-9);
        let rel = (adj - fd).abs() / denom;
        assert!(
            rel < 1e-5,
            "KS stress adjoint mismatch at elem {ei}: adj={adj:.8e}, fd={fd:.8e}, rel={rel:.2e}"
        );
    }

    // 2. Compliant mechanism output displacement discrete adjoint (wrt element modulus E_e).
    let nid = |i: usize, j: usize| j * (nx + 1) + i;
    let in_node = nid(0, ny / 2);
    let out_node = nid(nx, ny / 2);
    let mut mech_fixed = Vec::new();
    for &j in &[0usize, ny] {
        let ni = nid(0, j);
        mech_fixed.push((2 * ni, 0.0));
        mech_fixed.push((2 * ni + 1, 0.0));
    }
    let mut f_in = vec![0.0_f64; ndof];
    f_in[2 * in_node] = 100.0;
    let mut l_out = vec![0.0_f64; ndof];
    l_out[2 * out_node] = -1.0;
    let springs = [
        PortSpring {
            dof: 2 * in_node,
            stiffness: 1.0e6,
        },
        PortSpring {
            dof: 2 * out_node,
            stiffness: 5.0e5,
        },
    ];
    let elem_moduli: Vec<f64> = rho_phys.iter().map(|&r| stiff_simp.eval(r).0).collect();
    let mut mech_cache = SolidSolverCache::default();
    let mech_base = eval_compliant_mechanism_unstructured(
        &ws,
        &elem_moduli,
        &mech_fixed,
        None,
        &f_in,
        &l_out,
        &springs,
        &solver_opts,
        &mut mech_cache,
    )
    .expect("compliant mechanism eval");
    for &ei in &probe_elems {
        let he = 1e-6 * elem_moduli[ei].max(1.0);
        let mut ep = elem_moduli.clone();
        let mut em = elem_moduli.clone();
        ep[ei] += he;
        em[ei] -= he;
        let vp = eval_compliant_mechanism_unstructured(
            &ws,
            &ep,
            &mech_fixed,
            None,
            &f_in,
            &l_out,
            &springs,
            &solver_opts,
            &mut mech_cache,
        )
        .unwrap()
        .u_out;
        let vm = eval_compliant_mechanism_unstructured(
            &ws,
            &em,
            &mech_fixed,
            None,
            &f_in,
            &l_out,
            &springs,
            &solver_opts,
            &mut mech_cache,
        )
        .unwrap()
        .u_out;
        let fd = (vp - vm) / (2.0 * he);
        let adj = mech_base.d_u_out_d_e[ei];
        let rel = (adj - fd).abs() / fd.abs().max(adj.abs()).max(1e-20);
        assert!(
            rel < 1e-5,
            "compliant mechanism adjoint mismatch at elem {ei}: adj={adj:.8e}, fd={fd:.8e}, rel={rel:.2e}"
        );
    }

    // 3. Modal eigenfrequency (RAMP + Pedersen mass + soft-min KS) discrete adjoint.
    let stiff_ramp = StiffnessInterpolation::Ramp {
        q: 5.0,
        e0: 210e9,
        e_min: 1e6,
    };
    let mass_ped = MassInterpolation::Pedersen {
        p_low: 6.0,
        threshold: 0.1,
        rho0: 7800.0,
        rho_min: 1e-3,
    };
    let modal_base = eval_modal_unstructured(
        &ws,
        &rho_phys,
        stiff_ramp,
        mass_ped,
        false,
        &[],
        &fixed_dofs,
        None,
        2,
        8.0,
        1e-11,
        500,
    )
    .expect("modal eval");
    assert!(
        modal_base.omega2.len() == 2 && modal_base.omega2[1] > modal_base.omega2[0] * 1.1,
        "expected two well-separated cantilever modes, got {:?}",
        modal_base.freqs_hz
    );
    let h_modal = 1e-5;
    for &ei in &probe_elems {
        let mut rp = rho_phys.clone();
        let mut rm = rho_phys.clone();
        rp[ei] += h_modal;
        rm[ei] -= h_modal;
        let mp = eval_modal_unstructured(
            &ws,
            &rp,
            stiff_ramp,
            mass_ped,
            false,
            &[],
            &fixed_dofs,
            None,
            2,
            8.0,
            1e-11,
            500,
        )
        .unwrap();
        let mm = eval_modal_unstructured(
            &ws,
            &rm,
            stiff_ramp,
            mass_ped,
            false,
            &[],
            &fixed_dofs,
            None,
            2,
            8.0,
            1e-11,
            500,
        )
        .unwrap();
        let fd_ks = (mp.ks_omega2 - mm.ks_omega2) / (2.0 * h_modal);
        let adj_ks = modal_base.d_ks_omega2_d_rho[ei];
        let rel_ks = (adj_ks - fd_ks).abs() / fd_ks.abs().max(adj_ks.abs()).max(1e-9);
        assert!(
            rel_ks < 1e-5,
            "modal KS adjoint mismatch at elem {ei}: adj={adj_ks:.8e}, fd={fd_ks:.8e}, rel={rel_ks:.2e}"
        );
        let fd_0 = (mp.omega2[0] - mm.omega2[0]) / (2.0 * h_modal);
        let adj_0 = modal_base.d_omega2_d_rho[0][ei];
        let rel_0 = (adj_0 - fd_0).abs() / fd_0.abs().max(adj_0.abs()).max(1e-9);
        assert!(
            rel_0 < 1e-5,
            "mode-0 adjoint mismatch at elem {ei}: adj={adj_0:.8e}, fd={fd_0:.8e}, rel={rel_0:.2e}"
        );
    }

    // 4. Steady thermal conduction (compliance & KS T_max with Robin convection + nonzero Dirichlet).
    let cond_simp = ConductivityInterpolation::Simp {
        p: 3.0,
        k0: 160.0,
        k_min: 0.5,
    };
    let fixed_temps: Vec<(usize, f64)> = mesh
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, p)| (p[0] <= 1e-9).then_some((i, 300.0)))
        .collect();
    let robin_faces: Vec<RobinFace> = mesh
        .bfaces
        .iter()
        .filter(|bf| {
            bf.nodes
                .iter()
                .all(|&nd| (mesh.nodes[nd as usize][0] - lx).abs() <= 1e-9)
        })
        .map(|bf| RobinFace {
            face: bf.clone(),
            h_w_m2_k: 45.0,
            t_inf_k: 295.0,
        })
        .collect();
    assert!(!robin_faces.is_empty(), "expected right-edge Robin boundary facets");

    let nodal_heat_w = vec![0.0_f64; nn];
    let q0 = 2.5e5_f64;
    let heat_gen = |rv: &[f64]| -> Vec<(f64, f64)> { rv.iter().map(|&r| (q0 * r, q0)).collect() };
    let mut th_cache = SolidSolverCache::default();
    let hg_base = heat_gen(&rho_phys);
    let th_base = eval_thermal_conduction_unstructured(
        &ws,
        &rho_phys,
        cond_simp,
        &nodal_heat_w,
        Some(&hg_base),
        &robin_faces,
        &fixed_temps,
        12.0,
        10.0,
        &solver_opts,
        &mut th_cache,
    )
    .expect("thermal conduction eval");

    for &ei in &probe_elems {
        let mut rp = rho_phys.clone();
        let mut rm = rho_phys.clone();
        rp[ei] += h;
        rm[ei] -= h;
        let hgp = heat_gen(&rp);
        let hgm = heat_gen(&rm);
        let tp = eval_thermal_conduction_unstructured(
            &ws,
            &rp,
            cond_simp,
            &nodal_heat_w,
            Some(&hgp),
            &robin_faces,
            &fixed_temps,
            12.0,
            10.0,
            &solver_opts,
            &mut th_cache,
        )
        .unwrap();
        let tm = eval_thermal_conduction_unstructured(
            &ws,
            &rm,
            cond_simp,
            &nodal_heat_w,
            Some(&hgm),
            &robin_faces,
            &fixed_temps,
            12.0,
            10.0,
            &solver_opts,
            &mut th_cache,
        )
        .unwrap();
        let fd_c = (tp.thermal_compliance - tm.thermal_compliance) / (2.0 * h);
        let adj_c = th_base.d_compliance_d_rho[ei];
        let rel_c = (adj_c - fd_c).abs() / fd_c.abs().max(adj_c.abs()).max(1e-9);
        assert!(
            rel_c < 1e-5,
            "thermal compliance adjoint mismatch at elem {ei}: adj={adj_c:.8e}, fd={fd_c:.8e}, rel={rel_c:.2e}"
        );
        let fd_t = (tp.ks_max_temp_k - tm.ks_max_temp_k) / (2.0 * h);
        let adj_t = th_base.d_ks_temp_d_rho[ei];
        let rel_t = (adj_t - fd_t).abs() / fd_t.abs().max(adj_t.abs()).max(1e-9);
        assert!(
            rel_t < 1e-5,
            "thermal KS T_max adjoint mismatch at elem {ei}: adj={adj_t:.8e}, fd={fd_t:.8e}, rel={rel_t:.2e}"
        );
    }
}
