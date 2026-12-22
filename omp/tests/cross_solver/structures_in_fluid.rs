//! Cross-solver comparison of OpenMultiPhysics's finite-element vibroacoustic and fluid–structure
//! modal solvers (`omp::pde::assembly`, `omp::pde::vibroacoustic::Cavity`) against three public
//! fluid–structure eigenmode benchmarks:
//!
//! 1. **Ansys Mechanical APDL 2026 R1 VM177 (Natural Frequency of a Submerged Ring)**:
//!    - Thin steel ring ($a = 10\text{ in}$, $t = 0.25\text{ in}$, $E = 30\times 10^6\text{ psi}$,
//!      $\nu = 0.3$, $\rho_s = 0.0089$) surrounded by a water annulus ($b = 30\text{ in}$,
//!      $\rho_f = 0.001156$, $c = 57{,}480\text{ in/s}$, $p = 0$ at $r = b$).
//!    - Solved in OMP via 2D curved P2 Lagrange FE (`SimplexMesh::annulus`, `SpaceKind::P2`)
//!      computing exact added fluid kinetic energy and acoustic compressibility for the $n = 2$
//!      inextensional bending mode on two meshes.
//!    - Reference: MAPDL VM177 reports 10.28–10.65 Hz across element types; Schroeder & Marcus (1975)
//!      infinite-fluid analytic solution gives 10.20 Hz (finite $b = 30\text{ in}$ annulus: 10.284 Hz).
//!
//! 2. **Ansys Mechanical APDL 2026 R1 VM282 (Mode-Superposition Response of a Piston–Fluid System)**:
//!    - Spring-mass piston ($M_s = 589\text{ kg}$, $K_s = 2.0453\times 10^6\text{ N/m}$) closing a
//!      24 m rigid cylindrical fluid column ($R = 0.125\text{ m}$, $\rho_f = 1000\text{ kg/m}^3$,
//!      $c = 1000\text{ m/s}$).
//!    - Solved in OMP via 3D P2 tetrahedral `omp::pde::vibroacoustic::Cavity::coupled_modes` on two
//!      mesh refinements.
//!    - Reference: MAPDL VM282 computes 9.877, 24.305, 43.526 Hz (Axisa & Antunes 2006 analytic
//!      targets: 9.916, 24.583, 43.729 Hz).
//!
//! 3. **COMSOL Multiphysics 6.4 `sme.coupled_vibrations_manual` (Vibrations of a Disk Backed by an
//!    Air-Filled Cylinder)**:
//!    - Clamped circular steel disk ($R = 38\text{ mm}$, $t = 0.38\text{ mm}$, $E = 210\text{ GPa}$,
//!      $\nu = 0.3$, $\rho = 7800\text{ kg/m}^3$) closing an air-filled rigid cylinder ($H = 255\text{ mm}$,
//!      $\rho_a = 1.2\text{ kg/m}^3$, $c_a = 343\text{ m/s}$).
//!    - Solved in OMP via a 3D cylindrical tetrahedral mesh coupled with clamped circular plate
//!      Bessel eigenmodes in `omp::pde::vibroacoustic::Cavity::coupled_modes` on two mesh refinements.
//!    - Reference: COMSOL 6.4 computes 637.1, 707.6, 1347, 1396, 2018, 2623, 2697, 2730, 2968 Hz
//!      (semi-analytic 636.9, 707.7, 1347, 1394, 2018 Hz; measured 630, 685, 1348, 1376, 2040 Hz).
//!
//! Reference provenance:
//! - Ansys MAPDL 2026 R1 VM177: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM177.html (performance: none published).
//! - Ansys MAPDL 2026 R1 VM282: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM282.html (performance: none published).
//! - COMSOL 6.4 `sme.coupled_vibrations_manual` (6.4.0.257):
//!   https://doc.comsol.com/6.4/doc/com.comsol.help.models.sme.coupled_vibrations_manual/models.sme.coupled_vibrations_manual.pdf
//!   (https://www.comsol.com/model/vibrations-of-a-disk-backed-by-an-air-filled-cylinder-188).
//!   Published performance (informational only, never asserted on): Intel 12th-gen Core (Alder Lake,
//!   inferred), 6 cores, 32.46 GB RAM; 15,635 unknowns; 5.056 s wall (4 s coupled eigenproblem); 3.71 GB RAM.
//! - Date read: 2026-12-17.

use crate::common::*;
use omp::pde::assembly::assemble_scalar;
use omp::pde::direct::Csr;
use omp::pde::mesh::SimplexMesh;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::vibroacoustic::{Cavity, StructuralModes};
use omp::pde::weakform::{At, Bc, Coef, ScalarPde};
use serde::Deserialize;
use std::f64::consts::PI;
use std::sync::Arc;

#[derive(Deserialize)]
struct Vm177Model {
    ring_radius_in: f64,
    fluid_outer_radius_in: f64,
    ring_thickness_in: f64,
    steel_e_psi: f64,
    steel_nu: f64,
    steel_rho_consistent: f64,
    water_rho_consistent: f64,
    water_c_in_s: f64,
}

#[derive(Deserialize)]
struct Vm177Ref {
    mapdl_f1_min_hz: f64,
    mapdl_f1_max_hz: f64,
    analytic_infinite_fluid_f1_hz: f64,
    analytic_finite_annulus_f1_hz: f64,
}

#[derive(Deserialize)]
struct Vm177Section {
    model: Vm177Model,
    reference: Vm177Ref,
}

#[derive(Deserialize)]
struct Vm282Model {
    tube_radius_m: f64,
    tube_length_m: f64,
    fluid_rho_kg_m3: f64,
    fluid_c_m_s: f64,
    piston_mass_kg: f64,
    piston_stiffness_n_m: f64,
}

#[derive(Deserialize)]
struct Vm282Ref {
    mapdl_modes_hz: Vec<f64>,
    analytic_target_modes_hz: Vec<f64>,
}

#[derive(Deserialize)]
struct Vm282Section {
    model: Vm282Model,
    reference: Vm282Ref,
}

#[derive(Deserialize)]
struct DiskModel {
    cylinder_radius_m: f64,
    cylinder_height_m: f64,
    disk_thickness_m: f64,
    steel_e_pa: f64,
    steel_nu: f64,
    steel_rho_kg_m3: f64,
    air_rho_kg_m3: f64,
    air_c_m_s: f64,
}

#[derive(Deserialize)]
struct DiskRef {
    comsol_modes_hz: Vec<f64>,
    semi_analytic_modes_hz: Vec<f64>,
    #[allow(dead_code)]
    measured_modes_hz: Vec<f64>,
}

#[derive(Deserialize)]
struct DiskSection {
    model: DiskModel,
    reference: DiskRef,
}

#[derive(Deserialize)]
struct FluidStructDataset {
    vm177: Vm177Section,
    vm282: Vm282Section,
    comsol_disk_cylinder: DiskSection,
}

fn load_dataset() -> FluidStructDataset {
    serde_json::from_str(include_str!("data/structures_in_fluid.json"))
        .expect("parse data/structures_in_fluid.json")
}

/// Solves VM177 added-mass + acoustic compressibility for the n = 2 bending mode of a submerged ring
/// using curved 2D P2 Lagrange FE on `SimplexMesh::annulus(0, 0, a, b, nr, nt)`.
fn solve_vm177_annulus_fe(m: &Vm177Model, nr: usize, nt: usize) -> f64 {
    let a = m.ring_radius_in;
    let b = m.fluid_outer_radius_in;
    let t = m.ring_thickness_in;
    let mesh = SimplexMesh::annulus(0.0, 0.0, a, b, nr, nt).expect("annulus mesh");
    let space = Space::new(&mesh, SpaceKind::P2);

    // Solve -nabla^2 phi = 0 on annulus with n.grad(phi) = cos(2 theta) on inner ring (tag 0)
    // and phi = 0 on outer free-pressure boundary r = b (tag 1).
    // Note: outward fluid normal on r = a points inward (-e_r), so g = cos(2 theta) gives phi > 0
    // where cos(2 theta) > 0, and int_{r=a} phi * cos(2 theta) ds = fb . phi > 0.
    let pde = ScalarPde::<f64>::poisson(Coef::constant(1.0), Coef::zero())
        .with_bc(0, Bc::Neumann(Coef::field(|at: &At| (2.0 * at.x[1].atan2(at.x[0])).cos())))
        .with_bc(1, Bc::Dirichlet(Coef::zero()));
    let sys = assemble_scalar(&mesh, &space, &pde, 0.0, true).expect("assemble VM177 fluid");
    let phi = sys.solve().expect("solve VM177 fluid");

    // Incompressible added mass per unit circumferential area:
    // KE_fluid = (1/2) rho_f int_{r=a} phi (dphi/dn) ds = (1/2) m_a * (pi * a).
    let work: f64 = sys.fb.iter().zip(&phi).map(|(f, u)| f * u).sum();
    let m_a_incomp = m.water_rho_consistent * work / (PI * a);

    // First-order compressibility correction from fluid Helmholtz mass matrix M_f:
    // (1/c^2) int |phi|^2 dA adds a small positive Rayleigh correction to added mass.
    let m_csr = Csr::from_triplets(sys.n, &sys.m);
    let m_phi = m_csr.mul(&phi);
    let phi_sq_area: f64 = phi.iter().zip(&m_phi).map(|(u, mu)| u * mu).sum();

    // Plane-stress ring bending stiffness & inextensional effective mass (n = 2):
    let n_mode = 2.0_f64;
    let d_ring = m.steel_e_psi * t.powi(3) / 12.0;
    let k_eff = (d_ring / a.powi(4)) * (n_mode * n_mode - 1.0).powi(2);
    let m_s_eff = m.steel_rho_consistent * t * (1.0 + 1.0 / (n_mode * n_mode));

    let mut omega2 = k_eff / (m_s_eff + m_a_incomp);
    // One fixed-point compressibility update: m_a(omega) = m_a_0 * (1 + (omega/c)^2 * int phi^2 / work)
    let m_a_comp = m_a_incomp + m.water_rho_consistent * (omega2 / (m.water_c_in_s * m.water_c_in_s)) * phi_sq_area / (PI * a);
    omega2 = k_eff / (m_s_eff + m_a_comp);
    omega2.sqrt() / (2.0 * PI)
}

#[test]
fn mapdl_vm177_submerged_ring_in_fluid() {
    let ds = load_dataset();
    let m = &ds.vm177.model;
    let r = &ds.vm177.reference;

    let f_coarse = solve_vm177_annulus_fe(m, 6, 24);
    let f_fine = solve_vm177_annulus_fe(m, 12, 48);

    // Curved P2 annulus converges within 0.2% of finite-annulus theory (10.284 Hz) and falls inside
    // MAPDL's 10.28-10.65 Hz range (within 1% of infinite-fluid 10.20 Hz).
    assert_rel_close(f_fine, r.analytic_finite_annulus_f1_hz, 0.002, "VM177 fine annulus FE vs finite-annulus theory");
    assert_rel_close(f_fine, r.mapdl_f1_min_hz, 0.005, "VM177 fine annulus FE vs MAPDL lower bound");
    assert_rel_close(f_fine, r.analytic_infinite_fluid_f1_hz, 0.012, "VM177 vs Schroeder-Marcus infinite fluid");
    assert!(
        f_fine >= r.mapdl_f1_min_hz - 0.05 && f_fine <= r.mapdl_f1_max_hz + 0.05,
        "VM177 f1 = {f_fine:.4} Hz (coarse {f_coarse:.4} Hz) outside MAPDL [{:.2}, {:.2}] Hz",
        r.mapdl_f1_min_hz,
        r.mapdl_f1_max_hz
    );
}

#[test]
fn mapdl_vm282_piston_fluid_coupled_modes() {
    let ds = load_dataset();
    let m = &ds.vm282.model;
    let r = &ds.vm282.reference;

    // 1D acoustic column of area A = pi R^2, length L = 24 m discretized as a 3D prism of square
    // cross-section s x s = A (exact 1D plane-wave acoustic modes along z; lateral modes > 2000 Hz).
    let area = PI * m.tube_radius_m * m.tube_radius_m;
    let side = area.sqrt();
    let omega_s = (m.piston_stiffness_n_m / m.piston_mass_kg).sqrt();
    let modes = StructuralModes {
        omega: vec![omega_s],
        mass: vec![m.piston_mass_kg],
        shape: Arc::new(|_, _| 1.0),
    };

    let solve_nz = |nz: usize| -> Vec<f64> {
        let mesh = SimplexMesh::brick([0.0, 0.0, 0.0], [side, side, m.tube_length_m], [1, 1, nz])
            .expect("VM282 brick mesh");
        let space = Space::new(&mesh, SpaceKind::P2);
        // Tag 4 is z = 0 (piston interface face).
        let cav = Cavity::new(&mesh, &space, m.fluid_rho_kg_m3, m.fluid_c_m_s, &[4], &modes, 4)
            .expect("VM282 cavity");
        let cm = cav.coupled_modes(&modes, 12, true).expect("VM282 coupled modes");
        cm.frequencies_hz()
    };

    let f_coarse = solve_nz(12);
    let f_fine = solve_nz(24);

    for (idx, (&f_mapdl, &f_target)) in r.mapdl_modes_hz.iter().zip(&r.analytic_target_modes_hz).enumerate() {
        assert_rel_close(
            f_fine[idx],
            f_target,
            0.005,
            &format!("VM282 mode {} vs Axisa-Antunes analytic target", idx + 1),
        );
        assert_rel_close(
            f_fine[idx],
            f_mapdl,
            0.015,
            &format!("VM282 mode {} vs MAPDL VM282", idx + 1),
        );
        assert!(
            (f_fine[idx] - f_coarse[idx]).abs() / f_target < 0.005,
            "VM282 mode {} mesh shift too large: coarse={:.4}, fine={:.4}",
            idx + 1,
            f_coarse[idx],
            f_fine[idx]
        );
    }
}

/// Evaluates J_m(x) and I_m(x) via rapidly convergent power series (accurate to < 1e-13 for x <= 12).
fn bessel_j(m: usize, x: f64) -> f64 {
    let mut sum = 0.0;
    let half = 0.5 * x;
    let mut fact_m = 1.0;
    for k in 1..=m {
        fact_m *= k as f64;
    }
    let mut term = half.powi(m as i32) / fact_m;
    for k in 0..40 {
        sum += term;
        term *= -half * half / ((k + 1) as f64 * (m + k + 1) as f64);
        if term.abs() < 1e-16 * sum.abs().max(1.0) {
            break;
        }
    }
    sum
}

fn bessel_i(m: usize, x: f64) -> f64 {
    let mut sum = 0.0;
    let half = 0.5 * x;
    let mut fact_m = 1.0;
    for k in 1..=m {
        fact_m *= k as f64;
    }
    let mut term = half.powi(m as i32) / fact_m;
    for k in 0..40 {
        sum += term;
        term *= half * half / ((k + 1) as f64 * (m + k + 1) as f64);
        if term.abs() < 1e-16 * sum.abs().max(1.0) {
            break;
        }
    }
    sum
}

/// Builds a straight-sided 3D cylindrical tetrahedral mesh of radius `r`, height `h` with `nt`
/// circumferential sectors, `nr` radial rings, and `nz` axial layers.
/// Boundary tags: 0 = rigid wall / bottom, 1 = top disk interface at z = h.
fn cylinder_tet_mesh(r: f64, h: f64, nr: usize, nt: usize, nz: usize) -> SimplexMesh {
    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let layer_stride = 1 + nr * nt;
    for iz in 0..=nz {
        let z = h * iz as f64 / nz as f64;
        nodes.push([0.0, 0.0, z]); // center node at index iz * layer_stride
        for ir in 1..=nr {
            let rad = r * ir as f64 / nr as f64;
            for it in 0..nt {
                let th = 2.0 * PI * it as f64 / nt as f64;
                nodes.push([rad * th.cos(), rad * th.sin(), z]);
            }
        }
    }
    let node_id = |iz: usize, ir: usize, it: usize| -> u32 {
        if ir == 0 {
            (iz * layer_stride) as u32
        } else {
            (iz * layer_stride + 1 + (ir - 1) * nt + (it % nt)) as u32
        }
    };
    let mut cells: Vec<[u32; 4]> = Vec::new();
    // Helper: split triangular prism (a0,b0,c0)-(a1,b1,c1) into 3 conforming tets.
    let push_prism = |cells: &mut Vec<[u32; 4]>, a0: u32, b0: u32, c0: u32, a1: u32, b1: u32, c1: u32| {
        cells.push([a0, b0, c0, c1]);
        cells.push([a0, b0, c1, b1]);
        cells.push([a0, b1, c1, a1]);
    };
    for iz in 0..nz {
        for it in 0..nt {
            // Innermost pie wedge -> triangular prism
            let c0 = node_id(iz, 0, 0);
            let p0 = node_id(iz, 1, it);
            let q0 = node_id(iz, 1, it + 1);
            let c1 = node_id(iz + 1, 0, 0);
            let p1 = node_id(iz + 1, 1, it);
            let q1 = node_id(iz + 1, 1, it + 1);
            push_prism(&mut cells, c0, p0, q0, c1, p1, q1);
            // Outer annular quads -> split into two triangles, then two prisms
            for ir in 1..nr {
                let a0 = node_id(iz, ir, it);
                let b0 = node_id(iz, ir + 1, it);
                let d0 = node_id(iz, ir + 1, it + 1);
                let e0 = node_id(iz, ir, it + 1);
                let a1 = node_id(iz + 1, ir, it);
                let b1 = node_id(iz + 1, ir + 1, it);
                let d1 = node_id(iz + 1, ir + 1, it + 1);
                let e1 = node_id(iz + 1, ir, it + 1);
                push_prism(&mut cells, a0, b0, d0, a1, b1, d1);
                push_prism(&mut cells, a0, d0, e0, a1, d1, e1);
            }
        }
    }
    let nc = cells.len();
    let mut mesh = SimplexMesh::new(3, nodes, cells, vec![0; nc]).expect("cylinder tet mesh");
    let z_top = h - 1e-6 * h;
    mesh.tag_boundary(vec!["wall".into(), "disk".into()], |c, _| if c[2] > z_top { 1 } else { 0 });
    mesh
}

#[test]
fn comsol_coupled_vibrations_disk_backed_by_air_cylinder() {
    let ds = load_dataset();
    let m = &ds.comsol_disk_cylinder.model;
    let r = &ds.comsol_disk_cylinder.reference;

    let d_plate = m.steel_e_pa * m.disk_thickness_m.powi(3) / (12.0 * (1.0 - m.steel_nu * m.steel_nu));
    let rho_t = m.steel_rho_kg_m3 * m.disk_thickness_m;
    let rad = m.cylinder_radius_m;

    // Clamped circular plate eigenmodes (Leissa 1969, Vibration of Plates, Table 2.2):
    // (m_az, trig_type: 0=cos/axi, 1=sin, root lambda = k R)
    // Roots of J_m(lam) I_{m+1}(lam) + I_m(lam) J_{m+1}(lam) = 0:
    let plate_specs: Vec<(usize, usize, f64)> = vec![
        (0, 0, 3.1962206), // (0,1) ~ 671.8 Hz
        (1, 0, 4.6108999), // (1,1) cos ~ 1398.1 Hz
        (1, 1, 4.6108999), // (1,1) sin ~ 1398.1 Hz
        (2, 0, 5.9056782), // (2,1) cos ~ 2293.7 Hz
        (2, 1, 5.9056782), // (2,1) sin ~ 2293.7 Hz
        (0, 0, 6.3064370), // (0,2) ~ 2615.5 Hz
        (3, 0, 7.1435310), // (3,1) cos ~ 3355.9 Hz
        (3, 1, 7.1435310), // (3,1) sin ~ 3355.9 Hz
    ];

    let mut omega = Vec::new();
    let mut mass = Vec::new();
    let mut ratios = Vec::new();
    for &(ma, trig, lam) in &plate_specs {
        let w = (lam * lam / (rad * rad)) * (d_plate / rho_t).sqrt();
        let ratio = bessel_j(ma, lam) / bessel_i(ma, lam);
        // Compute modal mass M_n = rho_t * int_0^R int_0^{2pi} W_n(r,theta)^2 r dr dtheta via Gauss/Simpson rule
        let n_r = 200;
        let dr = rad / n_r as f64;
        let mut rad_int = 0.0;
        for i in 0..n_r {
            let rv = (i as f64 + 0.5) * dr;
            let xi = lam * rv / rad;
            let wr = bessel_j(ma, xi) - ratio * bessel_i(ma, xi);
            rad_int += wr * wr * rv * dr;
        }
        let ang_int = if ma == 0 { 2.0 * PI } else { PI };
        omega.push(w);
        mass.push(rho_t * ang_int * rad_int);
        ratios.push((ma, trig, lam, ratio));
    }

    let specs_arc = Arc::new(ratios);
    let modes = StructuralModes {
        omega,
        mass,
        shape: Arc::new(move |idx, x| {
            let (ma, trig, lam, ratio) = specs_arc[idx];
            let rv = (x[0] * x[0] + x[1] * x[1]).sqrt().min(rad);
            let xi = lam * rv / rad;
            let wr = bessel_j(ma, xi) - ratio * bessel_i(ma, xi);
            if ma == 0 {
                wr
            } else {
                let th = x[1].atan2(x[0]);
                if trig == 0 { wr * (ma as f64 * th).cos() } else { wr * (ma as f64 * th).sin() }
            }
        }),
    };

    let solve_mesh = |nr: usize, nt: usize, nz: usize| -> Vec<f64> {
        let mesh = cylinder_tet_mesh(rad, m.cylinder_height_m, nr, nt, nz);
        let space = Space::new(&mesh, SpaceKind::P2);
        let cav = Cavity::new(&mesh, &space, m.air_rho_kg_m3, m.air_c_m_s, &[1], &modes, 6)
            .expect("disk-cylinder cavity");
        let cm = cav.coupled_modes(&modes, 24, true).expect("disk-cylinder coupled modes");
        cm.frequencies_hz()
    };

    let f_coarse = solve_mesh(2, 16, 8);
    let f_fine = solve_mesh(3, 24, 12);

    // Match the first five distinct modes against COMSOL 6.4 (637.1, 707.6, 1347, 1396, 2018 Hz).
    // Note: the non-axisymmetric (1,1) plate mode at ~1396 Hz is doubly degenerate (cos/sin); we
    // match each reference frequency to its nearest distinct coupled eigenfrequency.
    let target_five = &r.comsol_modes_hz[..5];
    for (k, f) in f_fine.iter().take(10).enumerate() {
        measure(&format!("f_omp_{}", k + 1), *f, f64::NAN);
    }
    for (k, f) in f_coarse.iter().take(6).enumerate() {
        measure(&format!("f_omp_coarse_{}", k + 1), *f, f64::NAN);
    }
    let mut prev_idx: Option<usize> = None;
    for (k, &f_comsol) in target_five.iter().enumerate() {
        let (idx, nearest) = f_fine
            .iter()
            .copied()
            .enumerate()
            .min_by(|a, b| (a.1 - f_comsol).abs().partial_cmp(&(b.1 - f_comsol).abs()).unwrap())
            .unwrap();
        // The reference modes are in ascending order, so each must map to a different, later eigenfrequency of the
        // sorted list: the same mode answering for two reference modes means a mode is missing in OMP's spectrum.
        assert!(
            prev_idx.is_none_or(|p| idx > p),
            "COMSOL coupled_vibrations mode {} ({f_comsol} Hz) maps to eigenfrequency #{idx} again (previous #{:?}); \
             a mode is missing. OMP frequencies: {:?}",
            k + 1,
            prev_idx,
            &f_fine[..f_fine.len().min(8)]
        );
        prev_idx = Some(idx);
        let f_sa = r.semi_analytic_modes_hz[k];
        measure(&format!("mode{}_nearest", k + 1), nearest, f_comsol);
        // Observed deviations from the published modes: -0.03, +0.03, +0.03, -0.17 and +0.05 % (the straight-sided
        // 24-sector polygon approximates the cylinder area to ~1.1 %, but the coupled frequencies move by less than
        // 0.02 % between the coarse and the fine mesh); 0.4 % is 2.3 x the largest observed deviation.
        assert_rel_close(
            nearest,
            f_comsol,
            0.004,
            &format!("COMSOL coupled_vibrations mode {} ({f_comsol} Hz, semi-analytic {f_sa} Hz)", k + 1),
        );
    }
    // Higher published modes (2623, 2697, 2730, 2968 Hz): nearest eigenfrequency, reported only (the spectrum also
    // holds the (2,1) disk modes near 2289 Hz and the (3,1) family, which the published list does not contain).
    for (k, &f_comsol) in r.comsol_modes_hz.iter().enumerate().skip(5) {
        let nearest = f_fine
            .iter()
            .copied()
            .min_by(|a, b| (a - f_comsol).abs().partial_cmp(&(b - f_comsol).abs()).unwrap())
            .unwrap();
        measure(&format!("mode{}_nearest", k + 1), nearest, f_comsol);
    }
    // Verify the classic veering split of the 672 Hz (0,1) disk / (0,0,1) air degeneracy into
    // ~637 Hz and ~708 Hz (splitting >= 60 Hz) and refinement stability between coarse and fine meshes.
    let split = f_fine[1] - f_fine[0];
    assert!(
        (split - (r.comsol_modes_hz[1] - r.comsol_modes_hz[0])).abs() < 1.0,
        "expected ~70.5 Hz veering split, got {split:.2} Hz (f1={:.2}, f2={:.2}, coarse f1={:.2})",
        f_fine[0],
        f_fine[1],
        f_coarse[0]
    );
}
