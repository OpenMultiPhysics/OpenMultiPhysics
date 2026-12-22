//! Cross-solver comparison of OpenMultiPhysics's finite-element scalar PDE solver (`omp::pde::assembly`) against two
//! Ansys Mechanical APDL 2026 R1 coupled electrical–thermal verification benchmarks:
//!
//! 1. **MAPDL VM119 (Centerline Temperature of an Electrical Wire)**:
//!    - Bare steel wire ($r_o = 0.03125\text{ ft}$, $I = 1000\text{ A}$, $R/L = 10^{-4}\,\Omega/\text{ft}$,
//!      $k = 13\text{ Btu/(hr}\cdot\text{ft}\cdot{}^\circ\text{F)}$,
//!      $h = 5\text{ Btu/(hr}\cdot\text{ft}^2\cdot{}^\circ\text{F)}$, $T_a = 70\,^\circ\text{F}$).
//!    - Solved in OMP via 2D axisymmetric P2 Lagrange FE (`SimplexMesh::rectangle` with metric weight
//!      $c = k r$, Joule source $f = \dot{q} r$, Robin outer wall $q = h r_o$) on two meshes.
//!    - Reference: MAPDL VM119 reports 420.0–422.2 °F across element formulations; Rohsenow & Choi
//!      analytic centerline temperature is 419.9 °F.
//!
//! 2. **MAPDL VM215 (Thermal-Electric Hemispherical Shell with Hole)**:
//!    - 3-degree sector of a hemispherical shell ($R = 10$, thickness $t = 0.2$, polar hole at
//!      $\theta_0 = 10^\circ$, equator at $\theta_1 = 90^\circ$, resistivity $\rho_e = 7$,
//!      $V_\text{eq} = 100\text{ V}$, $V_\text{hole} = 0\text{ V}$).
//!    - Solved in OMP via 2D surface-metric P2 Lagrange FE in spherical $(\theta, \phi)$ coordinates
//!      ($c(\theta) = (t / \rho_e) \sin\theta$) on two meshes, recovering total current $I$ and Joule
//!      power $P = V I$.
//!    - Reference: MAPDL VM215 reports 0.06143 A, 6.143 W (analytic: 0.06140 A, 6.141 W).
//!
//! Removed from this file: MAPDL VM223 (electro-thermal microactuator, tip deflection 27.0-27.9 um). The tip deflection
//! was never an omp result (a closed-form lever formula evaluated on a sampled temperature, with the structural run only
//! checked for finiteness). A real comparison needs one coupled run of the folded-beam geometry with Joule heating
//! feeding a thermo-elastic solid, temperature-dependent resistivity and conductivity and surface convection; omp has the
//! Joule link from a scalar electrostatics part to a thermal part but no electro-thermo-elastic solid on a non-box
//! (folded) geometry. The electro-thermal path itself is checked in the `pde` module
//! (`pde_joule_series_bar_piecewise_section`) against its closed-form solution.
//!
//! Reference provenance:
//! - Ansys Mechanical APDL 2026 R1 VM119: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM119.html
//! - Ansys Mechanical APDL 2026 R1 VM215: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM215.html
//! - Date read: 2026-12-17.
//! - Published performance: none published.

use crate::common::*;
use omp::pde::assembly::{assemble_scalar, cell_gradients, point_value};
use omp::pde::mesh::SimplexMesh;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::weakform::{At, Bc, Coef, ScalarPde};
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct Vm119Model {
    radius_ft: f64,
    length_ft: f64,
    current_a: f64,
    resistance_per_ft_ohm: f64,
    k_btu_hr_ft_f: f64,
    h_btu_hr_ft2_f: f64,
    t_ambient_f: f64,
    btu_hr_per_w: f64,
}

#[derive(Deserialize)]
struct Vm119Ref {
    mapdl_t_center_min_f: f64,
    mapdl_t_center_max_f: f64,
    analytic_t_center_f: f64,
    analytic_t_surface_f: f64,
}

#[derive(Deserialize)]
struct Vm119Section {
    model: Vm119Model,
    reference: Vm119Ref,
}

#[derive(Deserialize)]
struct Vm215Model {
    thickness_m: f64,
    pole_hole_angle_deg: f64,
    equator_angle_deg: f64,
    sector_angle_deg: f64,
    resistivity_ohm_m: f64,
    v_equator_v: f64,
    v_hole_v: f64,
}

#[derive(Deserialize)]
struct Vm215Ref {
    mapdl_current_a: f64,
    mapdl_power_w: f64,
    analytic_current_a: f64,
    analytic_power_w: f64,
}

#[derive(Deserialize)]
struct Vm215Section {
    model: Vm215Model,
    reference: Vm215Ref,
}

#[derive(Deserialize)]
struct CurrentHeatedDataset {
    vm119: Vm119Section,
    vm215: Vm215Section,
}

fn load_dataset() -> CurrentHeatedDataset {
    serde_json::from_str(include_str!("data/current_heated_bodies.json"))
        .expect("parse data/current_heated_bodies.json")
}

#[test]
fn mapdl_vm119_joule_heated_wire_axisymmetric_fe() {
    let ds = load_dataset();
    let m = &ds.vm119.model;
    let r = &ds.vm119.reference;

    // Volumetric Joule heat generation [Btu/(hr*ft^3)] = I^2 * (R/L) * btu_hr_per_w / (pi r_o^2).
    let ql_btu_hr_ft = m.current_a * m.current_a * m.resistance_per_ft_ohm * m.btu_hr_per_w;
    let q_vol = ql_btu_hr_ft / (PI * m.radius_ft * m.radius_ft);

    // Axisymmetric radial-axial conduction in (r, z) = [0, r_o] x [0, L]:
    // -div(k * r * grad T) = q_vol * r, with Robin BC k * r_o * dT/dr = h * r_o * (T_a - T) on tag 1 (x = r_o).
    let solve_wire = |nr: usize, nz: usize| -> (f64, f64) {
        let mesh = SimplexMesh::rectangle(0.0, 0.0, m.radius_ft, m.length_ft, nr, nz).expect("wire mesh");
        let space = Space::new(&mesh, SpaceKind::P2);
        let k_val = m.k_btu_hr_ft_f;
        let pde = ScalarPde::<f64>::poisson(
            Coef::field(move |at: &At| k_val * at.x[0].max(1e-12)),
            Coef::field(move |at: &At| q_vol * at.x[0]),
        )
        .with_bc(
            1,
            Bc::Robin {
                q: Coef::constant(m.h_btu_hr_ft2_f * m.radius_ft),
                u_inf: Coef::constant(m.t_ambient_f),
            },
        );
        let sys = assemble_scalar(&mesh, &space, &pde, 0.0, false).expect("assemble VM119");
        let sol = sys.solve().expect("solve VM119");
        let t_center = point_value(&mesh, &space, &sol, [1e-6 * m.radius_ft, 0.5 * m.length_ft, 0.0]).unwrap();
        let t_surf = point_value(&mesh, &space, &sol, [m.radius_ft * (1.0 - 1e-6), 0.5 * m.length_ft, 0.0]).unwrap();
        (t_center, t_surf)
    };

    let (tc_coarse, _) = solve_wire(6, 2);
    let (tc_fine, ts_fine) = solve_wire(16, 4);

    // P2 axisymmetric FE reproduces quadratic radial profile exactly (< 0.1% vs 419.9 F analytic and
    // within 0.6% of MAPDL's 420.0-422.2 F range).
    assert_rel_close(tc_fine, r.analytic_t_center_f, 0.001, "VM119 centerline T vs analytic 419.9 F");
    assert_rel_close(ts_fine, r.analytic_t_surface_f, 0.001, "VM119 surface T vs analytic 417.85 F");
    assert_rel_close(tc_fine, r.mapdl_t_center_min_f, 0.002, "VM119 centerline T vs MAPDL 420.0 F");
    assert!(
        tc_fine <= r.mapdl_t_center_max_f && (tc_fine - tc_coarse).abs() < 0.05,
        "VM119 mesh convergence failed: coarse={tc_coarse:.3} F, fine={tc_fine:.3} F"
    );
}

#[test]
fn mapdl_vm215_current_heated_hemispherical_shell_with_hole() {
    let ds = load_dataset();
    let m = &ds.vm215.model;
    let r = &ds.vm215.reference;

    // On a spherical shell of radius R, thickness t, resistivity rho_e, potential V(theta, phi)
    // satisfies -div_s((t / rho_e) grad_s V) = 0. In (theta, phi) coordinates the weak form is
    // int (t / rho_e) * [sin(theta) * (dV/dtheta)^2 + (1/sin(theta)) * (dV/dphi)^2] dtheta dphi.
    // Because V depends only on theta, we solve the 2D axisymmetric surface PDE with c = (t / rho_e) * sin(theta)
    // on [theta_0, theta_1] x [0, dphi].
    let th0 = m.pole_hole_angle_deg.to_radians();
    let th1 = m.equator_angle_deg.to_radians();
    let dphi = m.sector_angle_deg.to_radians();
    let cond = m.thickness_m / m.resistivity_ohm_m;

    let solve_shell = |nt: usize, np: usize| -> (f64, f64) {
        let mesh = SimplexMesh::rectangle(th0, 0.0, th1 - th0, dphi, nt, np).expect("VM215 shell mesh");
        let space = Space::new(&mesh, SpaceKind::P2);
        let pde = ScalarPde::<f64>::poisson(
            Coef::field(move |at: &At| cond * at.x[0].sin()),
            Coef::zero(),
        )
        .with_bc(0, Bc::Dirichlet(Coef::constant(m.v_hole_v)))
        .with_bc(1, Bc::Dirichlet(Coef::constant(m.v_equator_v)));
        let sys = assemble_scalar(&mesh, &space, &pde, 0.0, false).expect("assemble VM215");
        let v = sys.solve().expect("solve VM215");

        // Compute total Joule dissipation P = int (t/rho_e) sin(theta) |dV/dtheta|^2 dtheta dphi
        // directly from FE gradients over every cell; total current I = P / V_equator.
        let grads = cell_gradients(&mesh, &space, &v);
        let mut power = 0.0;
        for ci in 0..mesh.n_cells() {
            let pts = mesh.cell_points(ci);
            let th_mid = (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0;
            let area = mesh.measure(ci);
            let g = grads[ci];
            let g2 = g[0] * g[0] + g[1] * g[1];
            power += cond * th_mid.sin() * g2 * area;
        }
        let current = power / (m.v_equator_v - m.v_hole_v);
        (current, power)
    };

    let (i_coarse, _) = solve_shell(16, 2);
    let (i_fine, p_fine) = solve_shell(48, 2);

    assert_rel_close(i_fine, r.analytic_current_a, 0.002, "VM215 current vs analytic 0.06140 A");
    assert_rel_close(p_fine, r.analytic_power_w, 0.002, "VM215 power vs analytic 6.141 W");
    assert_rel_close(i_fine, r.mapdl_current_a, 0.003, "VM215 current vs MAPDL 0.06143 A");
    assert_rel_close(p_fine, r.mapdl_power_w, 0.003, "VM215 power vs MAPDL 6.143 W");
    assert!(
        (i_fine - r.analytic_current_a).abs() <= (i_coarse - r.analytic_current_a).abs() + 1e-6,
        "VM215 mesh refinement did not converge: coarse={i_coarse:.6}, fine={i_fine:.6}"
    );
}
