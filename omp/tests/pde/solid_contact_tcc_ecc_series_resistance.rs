//! Thermal (TCC) and electrical (ECC) contact conductance across a non-matching mortar interface.
//!
//! Two blocks of height L1 = L2 = 0.5 m (5 × 3 and 7 × 4 bilinear elements, width 1 m, thickness
//! 0.01 m) with conductivities k1, k2, held at T = 0 at the bottom and T = T1 at the top, are coupled
//! by a contact conductance h. The 1D series-resistance solution (Incropera et al. 2007, §3.1.4) is
//!   q = T1 / (L1/k1 + 1/h + L2/k2),  ΔT_contact = q / h,
//! and is linear in each block, so the FE result must match it to round-off. The conductance is
//! pressure dependent (Cooper–Mikic–Yovanovich) and evaluated from the mortar contact pressure of the
//! mechanical patch problem (uniform p). The electrical case uses the same interface with σ1, σ2 and
//! an electrical contact conductance: the dissipated contact power must be I² R_c with R_c = 1/(h_e A).

use crate::common::assert_abs_below;
use omp::pde::solid::contact::{ContactMode, ContactOptions, LmBasis, Mortar2d, cmy_conductance, solve_contact};
use omp::pde::solid::mat::{PlaneKind, iso_plane};
use omp::pde::solid::mesh2d::{ElemKind, Mesh2d, uniform};
use omp::pde::solid::solid2d::{Conduction2d, Solid2d, fix_nodes, solve_dirichlet};

#[test]
fn solid_contact_tcc_ecc_series_resistance() {
    let t = 0.01f64;
    let lower = Mesh2d::tensor(&uniform(0.0, 1.0, 5), &uniform(0.0, 0.5, 3), ElemKind::Q4);
    let mut upper = Mesh2d::tensor(&uniform(0.0, 1.0, 7), &uniform(0.5, 1.0, 4), ElemKind::Q4);
    upper.mat = vec![1; upper.elems.len()];
    let nl = lower.elems.len();
    let mut mesh = lower;
    mesh.append(&upper);
    let at = |y: f64| move |q: [f64; 2]| (q[1] - y).abs() < 1e-12;
    let slave =
        mesh.edge_chain(&mesh.edges_where(at(0.5)).into_iter().filter(|e| e.elem >= nl).collect::<Vec<_>>()).unwrap();
    let master =
        mesh.edge_chain(&mesh.edges_where(at(0.5)).into_iter().filter(|e| e.elem < nl).collect::<Vec<_>>()).unwrap();
    let mortar = Mortar2d::new(&mesh.nodes, &slave, &master, LmBasis::Standard, t, 4, f64::INFINITY).unwrap();

    // mechanical contact pressure (uniform p) for the pressure-dependent conductance
    let p = 5.0e6f64;
    let d = iso_plane(70.0e9, 0.33, PlaneKind::Strain);
    let solid = Solid2d::new(mesh.clone(), vec![d, d], t);
    let f = solid.edge_load(&mesh.edges_where(at(1.0)), &|_, _| [0.0, -p]);
    let mut fixed = fix_nodes(&mesh.nodes_where(at(0.0)), Some(1), 0.0);
    fixed.push((2 * mesh.nodes_where(|q| q[0].abs() < 1e-12 && q[1].abs() < 1e-12)[0], 0.0));
    fixed.push((2 * mesh.nodes_where(|q| q[0].abs() < 1e-12 && (q[1] - 1.0).abs() < 1e-12)[0], 0.0));
    let st = solve_contact(
        solid.ndof(),
        &solid.stiffness(),
        &f,
        &fixed,
        &mortar,
        ContactMode::Frictionless,
        None,
        ContactOptions::default(),
    )
    .unwrap();

    // CMY parameters: k_s = 100 W/(m·K), slope 0.1, σ = 1 µm, H_c = 1 GPa, no gap conductance
    let hfun = |pr: f64, _x: [f64; 2]| cmy_conductance(100.0, 0.1, 1.0e-6, 1.0e9, 0.0, pr);
    let h_expect = cmy_conductance(100.0, 0.1, 1.0e-6, 1.0e9, 0.0, p);
    let (k1, k2, t1) = (20.0f64, 150.0f64, 80.0f64);
    let cond = Conduction2d::new(mesh.clone(), &[k1, k2], t);
    let mut a = cond.matrix();
    a.extend(mortar.conductance(&hfun, Some(&st.lambda_n)));
    let n = mesh.n_nodes();
    let mut fix: Vec<(usize, f64)> = mesh.nodes_where(at(0.0)).into_iter().map(|i| (i, 0.0)).collect();
    fix.extend(mesh.nodes_where(at(1.0)).into_iter().map(|i| (i, t1)));
    let temp = solve_dirichlet(n, &a, &vec![0.0; n], &fix, true).unwrap();
    let q = t1 / (0.5 / k1 + 1.0 / h_expect + 0.5 / k2);
    let (q_fe, _) = mortar.interface_flux(&hfun, Some(&st.lambda_n), &temp);
    let q_fe_area = q_fe / (1.0 * t);
    let jump: f64 = slave.iter().map(|&s| temp[s]).sum::<f64>() / slave.len() as f64
        - master.iter().map(|&m| temp[m]).sum::<f64>() / master.len() as f64;
    println!(
        "TCC: h = {h_expect:.4e} W/m²K, q = {q:.6e} W/m² (FE {q_fe_area:.6e}), ΔT = {:.6} K (FE {jump:.6})",
        q / h_expect
    );
    // heat flows from the hot upper (slave) block to the lower one
    assert!((q_fe_area - q).abs() < 1e-8 * q, "interface heat flux");
    assert_abs_below(jump, q / h_expect, 1e-8 * t1, "temperature jump");

    // ECC: σ1, σ2 (S/m), constant contact conductance h_e (S/m²), voltage V across the stack
    let (s1, s2, he, v) = (5.8e7f64, 3.5e7f64, 2.0e9f64, 1.0e-3f64);
    let hfe = |_p: f64, _x: [f64; 2]| he;
    let cond = Conduction2d::new(mesh.clone(), &[s1, s2], t);
    let mut a = cond.matrix();
    a.extend(mortar.conductance(&hfe, None));
    let mut fix: Vec<(usize, f64)> = mesh.nodes_where(at(0.0)).into_iter().map(|i| (i, 0.0)).collect();
    fix.extend(mesh.nodes_where(at(1.0)).into_iter().map(|i| (i, v)));
    let phi = solve_dirichlet(n, &a, &vec![0.0; n], &fix, true).unwrap();
    let area = 1.0 * t;
    let r_total = 0.5 / (s1 * area) + 1.0 / (he * area) + 0.5 / (s2 * area);
    let i_exact = v / r_total;
    let (i_fe, p_fe) = mortar.interface_flux(&hfe, None, &phi);
    let p_exact = i_exact * i_exact / (he * area);
    println!("ECC: I = {i_exact:.6e} A (FE {i_fe:.6e}), contact power = {p_exact:.6e} W (FE {p_fe:.6e})");
    assert!((i_fe - i_exact).abs() < 1e-8 * i_exact);
    assert!((p_fe - p_exact).abs() < 1e-8 * p_exact);
}
