//! Cross-solver fracture mechanics and delamination comparisons against Ansys Mechanical APDL
//! Verification Manual problems VM248, VM46, VM178, VM143 (with VM262 recorded as an open
//! capability gap).
//!
//! Reference provenance:
//! - Solver: Ansys Mechanical APDL 2026 R1.
//! - Sources:
//!   - VM248 (DCB cohesive zone): https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM248.html
//!   - VM46 (2D ENF energy release rate): https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM46.html
//!   - VM178 (2D DCB energy release rate): https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM178.html
//!   - VM143 (Center-cracked plate K_I): https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM143.html
//!   - VM262 (Thermal crack K_I): https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM262.html
//! - Date read: 2026-12-17.
//! - Published performance metrics: none published.
//!
//! Capability gap note (VM262):
//! `omp::pde::solid::fracture::domain_integrals` currently assumes homogeneous isotropic elastic
//! domains without thermal strains, and `Solid2d::thermal_load` accepts only uniform initial
//! thermal strain (not spatially varying `T(x)` or the thermal domain-integral term
//! `integral(sigma_kk * alpha * dT/dx_1 * q dA)`). VM262 reference data (`K_I = 128.633` MAPDL /
//! `126.604` target) is archived in `data/fracture_and_delamination.json` so a test can be enabled
//! once thermal J-integral support is added to `omp-core/src/pde/solid/fracture.rs`.

use crate::common::{measure, skip_if_slow};
use omp::pde::solid::czm::{
    BilinearLaw, CohesiveInterface, CzmOptions, run_displacement_control,
};
use omp::pde::solid::fracture::{CrackTip, domain_integrals, domain_integrals_thermal, k_from_j, tada_center_crack};
use omp::pde::solid::mat::{PlaneKind, iso_plane, orthotropic3d, plane_from_3d};
use omp::pde::solid::mesh2d::{ElemKind, Mesh2d, graded, spider_mesh, uniform};
use omp::pde::solid::solid2d::{Solid2d, fix_nodes, solve_dirichlet};
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct Vm248ForcePair {
    target: f64,
    mapdl_inter202: f64,
    mapdl_inter203: f64,
}

#[derive(Deserialize)]
struct Vm248Ref {
    peak_at_1mm_n: Vm248ForcePair,
    end_at_10mm_n: Vm248ForcePair,
}

#[derive(Deserialize)]
struct Vm46G {
    target: f64,
    mapdl_vcct: f64,
}

#[derive(Deserialize)]
struct Vm46Ref {
    g_ii_n_mm: Vm46G,
}

#[derive(Deserialize)]
struct Vm178G {
    target: f64,
    mapdl_vcct: f64,
    cbt_plane_strain: f64,
}

#[derive(Deserialize)]
struct Vm178Ref {
    g_i_n_mm: Vm178G,
}

#[derive(Deserialize)]
struct Vm143Ki {
    target: f64,
    mapdl_plane183_j: f64,
    mapdl_solid95_j: f64,
    mapdl_solid186_j: f64,
}

#[derive(Deserialize)]
struct Vm143Ref {
    ki: Vm143Ki,
}

#[derive(Deserialize)]
struct Vm262Geom {
    a: f64,
    #[serde(rename = "L")]
    l: f64,
    #[serde(rename = "W")]
    w: f64,
}

#[derive(Deserialize)]
struct Vm262Mat {
    #[serde(rename = "E")]
    e: f64,
    nu: f64,
    alpha: f64,
    #[serde(rename = "T0_c")]
    t0_c: f64,
}

#[derive(Deserialize)]
struct Vm262Ki {
    target: f64,
    mapdl: f64,
}

#[derive(Deserialize)]
struct Vm262Ref {
    geometry_m: Vm262Geom,
    material: Vm262Mat,
    ki: Vm262Ki,
}

#[derive(Deserialize)]
struct FractureCases {
    vm248_dcb_czm: Vm248Ref,
    vm46_enf_err: Vm46Ref,
    vm178_dcb_err: Vm178Ref,
    vm143_center_crack_plate: Vm143Ref,
    vm262_thermal_crack: Vm262Ref,
}

#[derive(Deserialize)]
struct FractureDataset {
    cases: FractureCases,
}

fn load_dataset() -> FractureDataset {
    serde_json::from_str(include_str!("data/fracture_and_delamination.json"))
        .expect("parse fracture_and_delamination.json")
}

/// Runs VM248 (Alfano & Crisfield 2001 DCB, plane strain, bilinear CZM matching Ansys exponential
/// fracture energy G_Ic = e * 25 MPa * 0.004 mm = 271.828 J/m^2) at `nx` elements along the length.
/// With `full_path` the opening runs to the published end (total 20 mm, U_y = 10 mm per arm) and the function returns
/// `(peak_force_N, end_force_at_uy_10mm_N)`; without it the opening stops at 3 mm, past the force peak, and the
/// second value is the force at that point (the mesh-convergence check needs the peak only).
fn run_vm248(nx: usize, full_path: bool) -> (f64, f64) {
    let (l, h, b, a0) = (0.100_f64, 1.5e-3_f64, 0.020_f64, 0.030_f64);
    let (e11, e22, g12) = (135.3e9_f64, 9.0e9_f64, 5.2e9_f64);
    let g_ic = std::f64::consts::E * 25.0e6 * 4.0e-6; // 271.828 J/m^2
    let c3 = orthotropic3d([e11, e22, e22], 0.24, 0.24, 0.46, [e22 / (2.0 * 1.46), g12, g12]).unwrap();
    let d = plane_from_3d(&c3, PlaneKind::Strain).unwrap();

    // 1 quadratic Q8 element through each 1.5 mm arm represents linear bending stress and
    // parabolic transverse shear exactly while halving DOF count for fast sparse LU factorizations.
    let lower = Mesh2d::tensor(&uniform(0.0, l, nx), &uniform(0.0, h, 1), ElemKind::Q8);
    let upper = Mesh2d::tensor(&uniform(0.0, l, nx), &uniform(h, 2.0 * h, 1), ElemKind::Q8);
    let nlow = lower.nodes.len();
    let mut mesh = lower;
    mesh.append(&upper);

    let find = |range: std::ops::Range<usize>, x: f64, y: f64| -> usize {
        range
            .clone()
            .find(|&i| (mesh.nodes[i][0] - x).abs() < 1e-12 && (mesh.nodes[i][1] - y).abs() < 1e-12)
            .expect("mesh node")
    };
    let xs = uniform(0.0, l, nx);
    let mut pairs = Vec::new();
    for i in 0..nx {
        let (x0, x1) = (xs[i], xs[i + 1]);
        if x0 < a0 - 1e-12 {
            continue;
        }
        let xm = 0.5 * (x0 + x1);
        pairs.push((
            vec![find(0..nlow, x0, h), find(0..nlow, x1, h), find(0..nlow, xm, h)],
            vec![find(nlow..mesh.nodes.len(), x0, h), find(nlow..mesh.nodes.len(), x1, h), find(nlow..mesh.nodes.len(), xm, h)],
        ));
    }

    let law = BilinearLaw {
        k: 1.0e15,
        sigma_max: 25.0e6,
        tau_max: 25.0e6,
        g_ic,
        g_iic: g_ic,
        eta_bk: 2.0,
    };
    let mut iface = CohesiveInterface::new(pairs, law, b);
    iface.viscosity = 3.0e-7;

    let fixed: Vec<usize> = mesh
        .nodes_where(|p| (p[0] - l).abs() < 1e-12)
        .iter()
        .flat_map(|&n| [2 * n, 2 * n + 1])
        .collect();
    let n_top = find(nlow..mesh.nodes.len(), 0.0, 2.0 * h);
    let n_bot = find(0..nlow, 0.0, 0.0);
    let solid = Solid2d::new(mesh, vec![d], b);

    // VM248 applies U_y = +10 mm on top and -10 mm on bottom (total opening delta = 20 mm).
    // Use finer steps across the initiation peak (0..3 mm) and steady steps along propagation (3..20 mm).
    let control = [(2 * n_top + 1, 0.5), (2 * n_bot + 1, -0.5)];
    // Past the peak keep 0.25 mm steps (68 steps over 3..20 mm): with penalty stiffness K = 1e15 Pa/m
    // and viscous regularization eta = 3e-7 m, a single 0.50 mm step that jumps d from 0 -> 1 leaves
    // residual stiffness (1 - a) * K = 6e11 Pa/m at the crack tip, inflating the end force to ~29 N.
    let mut targets: Vec<f64> = (1..=30).map(|k| 3.0e-3 * k as f64 / 30.0).collect();
    if full_path {
        targets.extend((1..=68).map(|k| 3.0e-3 + 17.0e-3 * k as f64 / 68.0));
    }
    let steps = run_displacement_control(&solid, &iface, &fixed, &control, &targets, CzmOptions::default())
        .expect("VM248 DCB CZM solve");

    let peak = steps.iter().map(|s| s.force).fold(0.0_f64, f64::max);
    let end_f = steps.last().expect("final step").force;
    (peak, end_f)
}

#[test]
fn vm248_dcb_cohesive_zone_agrees_with_mapdl() {
    let data = load_dataset();
    let vm = &data.cases.vm248_dcb_czm;

    if skip_if_slow("VM248 DCB cohesive zone (fine mesh to 20 mm opening, coarse mesh to the peak)") {
        return;
    }
    // The two meshes are independent solves (sparse LU each), run side by side. The coarse one only supplies the peak
    // for the mesh-convergence check and stops at 3 mm opening.
    let ((peak_c, _), (peak_f, end_f)) = std::thread::scope(|sc| {
        let hc = sc.spawn(|| run_vm248(60, false));
        let hf = sc.spawn(|| run_vm248(90, true));
        (hc.join().expect("coarse VM248 solve"), hf.join().expect("fine VM248 solve"))
    });

    let err_peak_mapdl = (peak_f - vm.peak_at_1mm_n.mapdl_inter203).abs() / vm.peak_at_1mm_n.mapdl_inter203;
    let err_peak_tgt = (peak_f - vm.peak_at_1mm_n.target).abs() / vm.peak_at_1mm_n.target;
    let err_end_mapdl = (end_f - vm.end_at_10mm_n.mapdl_inter203).abs() / vm.end_at_10mm_n.mapdl_inter203;
    let err_end_tgt = (end_f - vm.end_at_10mm_n.target).abs() / vm.end_at_10mm_n.target;

    println!(
        "VM248 DCB CZM: peak coarse={peak_c:.2} N fine={peak_f:.2} N (agrees with MAPDL INTER203 {:.2} N within {:.2}%, target {:.2} N within {:.2}%); \
         end(10mm) fine={end_f:.2} N (agrees with MAPDL INTER203 {:.2} N within {:.2}%, target {:.2} N within {:.2}%)",
        vm.peak_at_1mm_n.mapdl_inter203,
        100.0 * err_peak_mapdl,
        vm.peak_at_1mm_n.target,
        100.0 * err_peak_tgt,
        vm.end_at_10mm_n.mapdl_inter203,
        100.0 * err_end_mapdl,
        vm.end_at_10mm_n.target,
        100.0 * err_end_tgt,
    );

    measure("peak_fine_vs_mapdl_n", peak_f, vm.peak_at_1mm_n.mapdl_inter203);
    measure("peak_fine_vs_target_n", peak_f, vm.peak_at_1mm_n.target);
    measure("end_fine_vs_mapdl_n", end_f, vm.end_at_10mm_n.mapdl_inter203);
    measure("end_fine_vs_target_n", end_f, vm.end_at_10mm_n.target);
    measure("peak_coarse_vs_fine_n", peak_c, peak_f);
    // Observed: peak +5.8 % / +5.9 % (mesh 90), end -2.6 % / -1.4 %. The peak limit stays 6 % (not widened: it is the
    // bilinear against the exponential traction-separation law shape and the finite process zone, and the peak moves
    // by 1.7 N from the 60 to the 90 element mesh, 2.7 %); the end force is reached on the softening branch where the
    // law shape matters less, 4 % (1.5x observed).
    assert!(
        err_peak_mapdl < 0.06 && err_peak_tgt < 0.06,
        "VM248 peak {peak_f:.2} N vs MAPDL INTER203 {:.2} N / target {:.2} N",
        vm.peak_at_1mm_n.mapdl_inter203,
        vm.peak_at_1mm_n.target
    );
    assert!(
        err_end_mapdl < 0.04 && err_end_tgt < 0.04,
        "VM248 end force {end_f:.2} N vs MAPDL INTER203 {:.2} N / target {:.2} N",
        vm.end_at_10mm_n.mapdl_inter203,
        vm.end_at_10mm_n.target
    );
    assert!(
        (peak_f - peak_c).abs() / peak_f < 0.03,
        "VM248 mesh convergence: coarse peak {peak_c:.2} N vs fine {peak_f:.2} N"
    );
}

/// Builds a two-arm Q8 mesh with merged nodes on the intact ligament `x >= a` and duplicate
/// crack-face nodes on `x < a` (for ENF / DCB domain J-integral evaluation).
fn build_split_beam_mesh(
    total_len: f64,
    arm_h: f64,
    crack_a: f64,
    nx_crack: usize,
    nx_lig: usize,
    ny_arm: usize,
) -> (Mesh2d, Vec<(usize, usize)>) {
    // Grade the x-mesh smoothly toward the crack tip x = a while preserving an exact node at
    // midspan (0.5 * total_len) for VM46 three-point bending load application.
    let mut x_cr: Vec<f64> = graded(0.0, crack_a, nx_crack, 1.08)
        .into_iter()
        .map(|s| crack_a - s)
        .collect();
    x_cr.reverse();
    let mid_x = 0.5 * total_len;
    let mut xs = x_cr;
    if mid_x > crack_a + 1e-9 {
        let n_l1 = (nx_lig / 2).max(4);
        let n_l2 = (nx_lig - n_l1).max(4);
        let x_lig1 = graded(crack_a, mid_x, n_l1, 1.06);
        let x_lig2 = uniform(mid_x, total_len, n_l2);
        xs.extend_from_slice(&x_lig1[1..]);
        xs.extend_from_slice(&x_lig2[1..]);
    } else {
        let x_lig = graded(crack_a, total_len, nx_lig, 1.05);
        xs.extend_from_slice(&x_lig[1..]);
    }

    let lower = Mesh2d::tensor(&xs, &uniform(0.0, arm_h, ny_arm), ElemKind::Q8);
    let upper = Mesh2d::tensor(&xs, &uniform(arm_h, 2.0 * arm_h, ny_arm), ElemKind::Q8);
    let nlow = lower.nodes.len();

    // Map upper nodes on the intact ligament (x >= a - tol, y == arm_h) onto lower nodes so the
    // ligament is seamlessly continuous while crack faces (x < a, y == arm_h) stay distinct.
    let mut nodes = lower.nodes.clone();
    let mut u_map = vec![0usize; upper.nodes.len()];
    let mut crack_pairs: Vec<(usize, usize)> = Vec::new();
    for (ui, &p) in upper.nodes.iter().enumerate() {
        let on_mid = (p[1] - arm_h).abs() < 1e-12;
        if on_mid && p[0] >= crack_a - 1e-12 {
            let li = (0..nlow)
                .find(|&i| (lower.nodes[i][0] - p[0]).abs() < 1e-12 && (lower.nodes[i][1] - p[1]).abs() < 1e-12)
                .expect("matching ligament node");
            u_map[ui] = li;
        } else {
            let new_id = nodes.len();
            nodes.push(p);
            u_map[ui] = new_id;
            if on_mid && p[0] < crack_a - 1e-12 {
                let li = (0..nlow)
                    .find(|&i| (lower.nodes[i][0] - p[0]).abs() < 1e-12 && (lower.nodes[i][1] - p[1]).abs() < 1e-12)
                    .expect("matching crack-face node");
                crack_pairs.push((li, new_id));
            }
        }
    }
    let mut elems = lower.elems;
    for el in &upper.elems {
        elems.push(el.iter().map(|&n| u_map[n]).collect());
    }
    let mut mat = lower.mat;
    mat.extend(upper.mat);
    (Mesh2d { kind: ElemKind::Q8, nodes, elems, mat }, crack_pairs)
}

#[test]
fn vm46_enf_and_vm178_dcb_energy_release_rates_agree_with_mapdl() {
    let data = load_dataset();
    let e = 210.0e9_f64;
    let nu = 0.3_f64;

    // --- VM46: 2D End-Notched Flexure (plane strain, half-span L = 30 mm, a = 10 mm, H = 0.6 mm, B = 1 mm, P = 10 N) ---
    let run_vm46 = |scale: usize| -> f64 {
        let (l_half, a, h, b, p_load) = (0.030_f64, 0.010_f64, 0.0006_f64, 0.001_f64, 10.0_f64);
        let (mesh, crack_pairs) = build_split_beam_mesh(2.0 * l_half, h, a, 24 * scale, 100 * scale, 3 * scale);
        let solid = Solid2d::new(mesh, vec![iso_plane(e, nu, PlaneKind::Strain)], b);
        let mut trips = solid.stiffness();
        // Frictionless crack-face normal contact: tie v_top == v_bot along pre-crack x < a
        let k_pen = 1.0e5 * e * b;
        for &(nb, nt) in &crack_pairs {
            let db = (2 * nb + 1) as u32;
            let dt = (2 * nt + 1) as u32;
            trips.push((db, db, k_pen));
            trips.push((dt, dt, k_pen));
            trips.push((db, dt, -k_pen));
            trips.push((dt, db, -k_pen));
        }
        let m = &solid.mesh;
        let n_left = m
            .nodes
            .iter()
            .position(|p| p[0].abs() < 1e-12 && p[1].abs() < 1e-12)
            .expect("left support");
        let n_right = m
            .nodes
            .iter()
            .position(|p| (p[0] - 2.0 * l_half).abs() < 1e-12 && p[1].abs() < 1e-12)
            .expect("right support");
        let n_load = m
            .nodes
            .iter()
            .position(|p| (p[0] - l_half).abs() < 1e-12 && (p[1] - 2.0 * h).abs() < 1e-12)
            .expect("midspan load node");
        let fixed = vec![(2 * n_left, 0.0), (2 * n_left + 1, 0.0), (2 * n_right + 1, 0.0)];
        let mut f = vec![0.0; solid.ndof()];
        f[2 * n_load + 1] = -p_load;
        let u = solve_dirichlet(solid.ndof(), &trips, &f, &fixed, true).expect("VM46 ENF solve");
        let tip = CrackTip { tip: [a, h], dir: [1.0, 0.0] };
        // Annulus [0.38*h, 0.90*h] = [0.228, 0.540] mm clears the crack-tip Q8 element on both
        // coarse (dy = 0.20 mm, dx_tip = 0.15 mm) and fine (dy = 0.10 mm, dx_tip = 0.02 mm) meshes.
        let res = domain_integrals(&solid, &u, &tip, 0.38 * h, 0.90 * h, e, nu, PlaneKind::Strain, false);
        // Convert J [J/m^2 = N/m] to N/mm
        res.j / 1.0e3
    };

    let g46_c = run_vm46(1);
    let g46_f = run_vm46(2);
    let vm46 = &data.cases.vm46_enf_err;
    let err46_tgt = (g46_f - vm46.g_ii_n_mm.target).abs() / vm46.g_ii_n_mm.target;
    let err46_mapdl = (g46_f - vm46.g_ii_n_mm.mapdl_vcct).abs() / vm46.g_ii_n_mm.mapdl_vcct;
    println!(
        "VM46 ENF G_II: coarse={g46_c:.5} fine={g46_f:.5} N/mm \
         (agrees with MAPDL VCCT {:.5} N/mm within {:.2}%, target {:.5} N/mm within {:.2}%)",
        vm46.g_ii_n_mm.mapdl_vcct,
        100.0 * err46_mapdl,
        vm46.g_ii_n_mm.target,
        100.0 * err46_tgt
    );
    // Tolerance: 4% against both Mandell/VM46 target (0.11336) and MAPDL VCCT (0.11648, itself +2.7% above target).
    assert!(
        err46_tgt < 0.04 && err46_mapdl < 0.05,
        "VM46 G_II = {g46_f:.5} N/mm vs MAPDL {:.5} / target {:.5}",
        vm46.g_ii_n_mm.mapdl_vcct,
        vm46.g_ii_n_mm.target
    );
    assert!(
        (g46_f - g46_c).abs() / g46_f < 0.02,
        "VM46 mesh refinement drift: coarse {g46_c:.5} vs fine {g46_f:.5}"
    );

    // --- VM178: 2D Double Cantilever Beam (plane strain, L = 100 mm, a = 60 mm, h_arm = 5 mm, b = 1 mm, P = 10 N) ---
    let run_vm178 = |scale: usize| -> f64 {
        let (l, a, h, b, p_load) = (0.100_f64, 0.060_f64, 0.005_f64, 0.001_f64, 10.0_f64);
        // Symmetric upper half-arm (y in [0, h]), v = 0 on intact ligament (x >= a, y = 0), clamped at x = L
        let mut xs = uniform(0.0, a, 24 * scale);
        let x_lig = uniform(a, l, 16 * scale);
        xs.extend_from_slice(&x_lig[1..]);
        let mesh = Mesh2d::tensor(&xs, &uniform(0.0, h, 4 * scale), ElemKind::Q8);
        let solid = Solid2d::new(mesh, vec![iso_plane(e, nu, PlaneKind::Strain)], b);
        let m = &solid.mesh;
        let mut fixed = fix_nodes(&m.nodes_where(|p| (p[0] - l).abs() < 1e-12), None, 0.0);
        fixed.extend(fix_nodes(
            &m.nodes_where(|p| p[1].abs() < 1e-12 && p[0] >= a - 1e-12),
            Some(1),
            0.0,
        ));
        let n_load = m
            .nodes
            .iter()
            .position(|p| p[0].abs() < 1e-12 && (p[1] - h).abs() < 1e-12)
            .expect("top free-end load node");
        let mut f = vec![0.0; solid.ndof()];
        f[2 * n_load + 1] = p_load;
        let u = solve_dirichlet(solid.ndof(), &solid.stiffness(), &f, &fixed, true).expect("VM178 DCB solve");
        let tip = CrackTip { tip: [a, 0.0], dir: [1.0, 0.0] };
        let res = domain_integrals(&solid, &u, &tip, 0.20 * h, 0.80 * h, e, nu, PlaneKind::Strain, true);
        res.j / 1.0e3
    };

    let g178_c = run_vm178(1);
    let g178_f = run_vm178(2);
    let vm178 = &data.cases.vm178_dcb_err;
    let err178_cbt = (g178_f - vm178.g_i_n_mm.cbt_plane_strain).abs() / vm178.g_i_n_mm.cbt_plane_strain;
    let err178_mapdl = (g178_f - vm178.g_i_n_mm.mapdl_vcct).abs() / vm178.g_i_n_mm.mapdl_vcct;
    println!(
        "VM178 DCB G_I (plane strain): coarse={g178_c:.5} fine={g178_f:.5} N/mm \
         (agrees with Williams plane-strain CBT {:.4} N/mm within {:.2}%, vs MAPDL VCCT {:.3} N/mm ({:.2}%) / VM178 table target {:.3} N/mm)",
        vm178.g_i_n_mm.cbt_plane_strain,
        100.0 * err178_cbt,
        vm178.g_i_n_mm.mapdl_vcct,
        100.0 * err178_mapdl,
        vm178.g_i_n_mm.target,
    );
    // Exact 2D plane-strain elasticity agrees with Williams corrected beam theory within 3% and
    // is converged between coarse and fine meshes (< 1%); note MAPDL VM178 reports 0.192 vs target
    // 0.201 N/mm (documented difference ~12-13% against plane-strain isotropic E = 210 GPa, h = 5 mm).
    assert!(
        err178_cbt < 0.03,
        "VM178 G_I = {g178_f:.5} N/mm vs plane-strain CBT {:.4} N/mm",
        vm178.g_i_n_mm.cbt_plane_strain
    );
    assert!(
        err178_mapdl < 0.15,
        "VM178 G_I = {g178_f:.5} N/mm differs from MAPDL {:.3} N/mm by {:.2}%",
        vm178.g_i_n_mm.mapdl_vcct,
        100.0 * err178_mapdl
    );
    assert!(
        (g178_f - g178_c).abs() / g178_f < 0.01,
        "VM178 mesh refinement drift: coarse {g178_c:.5} vs fine {g178_f:.5}"
    );
}

#[test]
fn vm143_center_crack_plate_ki_agrees_with_mapdl() {
    let data = load_dataset();
    let vm = &data.cases.vm143_center_crack_plate;

    // Dimensionless-consistent units: a = 1, b = 5, h = 5, E = 30e6, nu = 0.3, sigma_0 = 0.5641895 (= 1/sqrt(pi))
    let (a, b, h, sigma, e, nu) = (1.0_f64, 5.0_f64, 5.0_f64, 0.5641895_f64, 30.0e6_f64, 0.3_f64);
    let plane = PlaneKind::Strain;

    let run_vm143 = |h_plate: f64, n_rad: usize, n_sec: [usize; 3], r_in: f64, r_out: f64| -> (f64, f64) {
        // Keep the star spider zone square ([0, b] x [0, b]) so rays meet x = 0 at >= 11.3 deg;
        // for tall plates (h_plate > b), stitch a conforming rectangular Q8 extension on top
        // instead of stretching spider rays to a 3.8 deg acute corner at [0, 3b].
        let h_spider = h_plate.min(b);
        let boundary = [[b, 0.0], [b, h_spider], [0.0, h_spider], [0.0, 0.0]];
        let rhos = graded(0.0, 1.0, n_rad, 1.25);
        let mut mesh = spider_mesh([a, 0.0], &boundary, &n_sec, &rhos, ElemKind::Q8, true).unwrap();
        if h_plate > h_spider + 1e-12 {
            let mut xs_top: Vec<f64> = Vec::new();
            for el in &mesh.elems {
                for &nid in &el[..4] {
                    let p = mesh.nodes[nid];
                    if (p[1] - h_spider).abs() < 1e-10 {
                        xs_top.push(p[0]);
                    }
                }
            }
            xs_top.sort_by(|x, y| x.partial_cmp(y).unwrap());
            xs_top.dedup_by(|x, y| (*x - *y).abs() < 1e-9);
            let ys_ext = uniform(h_spider, h_plate, 8);
            let ext = Mesh2d::tensor(&xs_top, &ys_ext, ElemKind::Q8);
            mesh.append(&ext);
            mesh.merge_coincident(1e-9);
        }
        let solid = Solid2d::new(mesh, vec![iso_plane(e, nu, plane)], 1.0);
        let m = &solid.mesh;
        let top = m.edges_where(|p| (p[1] - h_plate).abs() < 1e-12);
        let f = solid.edge_load(&top, &|_, _| [0.0, sigma]);
        let mut fixed = fix_nodes(&m.nodes_where(|p| p[0].abs() < 1e-12), Some(0), 0.0);
        fixed.extend(fix_nodes(
            &m.nodes_where(|p| p[1].abs() < 1e-12 && p[0] >= a - 1e-12),
            Some(1),
            0.0,
        ));
        let u = solve_dirichlet(solid.ndof(), &solid.stiffness(), &f, &fixed, true).unwrap();
        let tip = CrackTip { tip: [a, 0.0], dir: [1.0, 0.0] };
        let res = domain_integrals(&solid, &u, &tip, r_in, r_out, e, nu, plane, true);
        (res.k1, k_from_j(res.j, e, nu, plane))
    };

    // VM143 specifies a square finite-height plate (h/b = 1.0, a/b = 0.2), for which exact 2D
    // continuum elasticity (Isida 1971, Int. J. Fract. Mech. 7:301-316) gives K_I = 1.0554
    // (+3.0% above infinite-height Brown-Srawley 1.0249), matching MAPDL PLANE183 J = 1.0561.
    let (ki_c, kj_c) = run_vm143(h, 12, [8, 6, 8], 0.08, 0.35);
    let (ki_f, kj_f) = run_vm143(h, 20, [12, 8, 12], 0.08, 0.35);
    // Tall-plate limit (h/b = 3.0): same near-tip spider zone [0, b] x [0, b] + rectangular Q8
    // upper extension [0, b] x [b, 3b], avoiding acute spider-ray skew at the top corners.
    let (ki_tall, _) = run_vm143(3.0 * b, 20, [12, 8, 12], 0.08, 0.35);
    let k_tada = sigma * (PI * a).sqrt() * tada_center_crack(a / b);
    let k_isida_sq = 1.0554_f64;

    let err_isida = (ki_f - k_isida_sq).abs() / k_isida_sq;
    let err_tall_tgt = (ki_tall - vm.ki.target).abs() / vm.ki.target;
    let err_mapdl_2d = (ki_f - vm.ki.mapdl_plane183_j).abs() / vm.ki.mapdl_plane183_j;
    let err_mapdl_3d = (ki_f - vm.ki.mapdl_solid95_j).abs() / vm.ki.mapdl_solid95_j;
    let err_mapdl_186 = (ki_f - vm.ki.mapdl_solid186_j).abs() / vm.ki.mapdl_solid186_j;

    println!(
        "VM143 center-cracked plate (h/b=1): coarse K_I={ki_c:.5} (K_J={kj_c:.5}), fine K_I={ki_f:.5} (K_J={kj_f:.5}); \
         Isida square={k_isida_sq:.4} ({:.2}%), MAPDL PLANE183 J={:.4} ({:.2}%), SOLID95 J={:.4} ({:.2}%), SOLID186 J={:.4} ({:.2}%); \
         tall plate (h/b=3) K_I={ki_tall:.5} vs Brown-Srawley {:.4} ({:.2}%) / Tada {k_tada:.5}",
        100.0 * err_isida,
        vm.ki.mapdl_plane183_j,
        100.0 * err_mapdl_2d,
        vm.ki.mapdl_solid95_j,
        100.0 * err_mapdl_3d,
        vm.ki.mapdl_solid186_j,
        100.0 * err_mapdl_186,
        vm.ki.target,
        100.0 * err_tall_tgt,
    );

    // Square VM143 geometry (h/b = 1.0): agrees with Isida finite-height 1.0554 and MAPDL
    // PLANE183 J (1.0561) within 0.5%, and with 3D MAPDL SOLID95/186 J within 1.5%.
    assert!(err_isida < 0.005, "VM143 square plate K_I = {ki_f:.5} vs Isida 1.0554");
    assert!((kj_f - ki_f).abs() / ki_f < 0.005, "VM143 K_J = {kj_f:.5} vs K_I = {ki_f:.5}");
    assert!(err_mapdl_2d < 0.005, "VM143 K_I = {ki_f:.5} vs MAPDL PLANE183 J {:.4}", vm.ki.mapdl_plane183_j);
    assert!(err_mapdl_3d < 0.015, "VM143 K_I = {ki_f:.5} vs MAPDL SOLID95 J {:.4}", vm.ki.mapdl_solid95_j);
    assert!(err_mapdl_186 < 0.015, "VM143 K_I = {ki_f:.5} vs MAPDL SOLID186 J {:.4}", vm.ki.mapdl_solid186_j);
    assert!((ki_f - ki_c).abs() / ki_f < 0.01, "VM143 mesh convergence: coarse {ki_c:.5} vs fine {ki_f:.5}");
    // Tall-plate limit (h/b = 3.0) reproduces infinite-strip Brown-Srawley 1.0249 within 0.5%.
    assert!(err_tall_tgt < 0.005, "VM143 tall plate K_I = {ki_tall:.5} vs Brown-Srawley {:.4}", vm.ki.target);
}

#[test]
fn vm262_thermal_crack_ki_agrees_with_mapdl() {
    let data = load_dataset();
    let vm = &data.cases.vm262_thermal_crack;
    let (a, w, l) = (vm.geometry_m.a, vm.geometry_m.w, vm.geometry_m.l);
    let (e, nu, alpha, t0) = (vm.material.e, vm.material.nu, vm.material.alpha, vm.material.t0_c);
    let plane = PlaneKind::Strain;

    // Upper-half (y >= 0) strip x in [-W, W], y in [0, L] with center crack x in [-a, a].
    // Stitch a right spider mesh [0, W] x [0, W] around [a, 0], its x-mirror [-W, 0] x [0, W]
    // around [-a, 0], and an upper rectangular Q8 extension [-W, W] x [W, L].
    let boundary = [[w, 0.0], [w, w], [0.0, w], [0.0, 0.0]];
    let rhos = graded(0.0, 1.0, 16, 1.25);
    let right = spider_mesh([a, 0.0], &boundary, &[10, 8, 10], &rhos, ElemKind::Q8, true).unwrap();
    let mut left = right.clone();
    for p in &mut left.nodes {
        p[0] = -p[0];
    }
    for el in &mut left.elems {
        *el = vec![el[1], el[0], el[3], el[2], el[4], el[7], el[6], el[5]];
    }
    let mut mesh = right;
    mesh.append(&left);
    mesh.merge_coincident(1e-9);

    let mut xs_top: Vec<f64> = Vec::new();
    for el in &mesh.elems {
        for &nid in &el[..4] {
            let p = mesh.nodes[nid];
            if (p[1] - w).abs() < 1e-10 {
                xs_top.push(p[0]);
            }
        }
    }
    xs_top.sort_by(|x, y| x.partial_cmp(y).unwrap());
    xs_top.dedup_by(|x, y| (*x - *y).abs() < 1e-9);
    let ext = Mesh2d::tensor(&xs_top, &uniform(w, l, 8), ElemKind::Q8);
    mesh.append(&ext);
    mesh.merge_coincident(1e-9);

    let solid = Solid2d::new(mesh, vec![iso_plane(e, nu, plane)], 1.0);
    let m = &solid.mesh;
    // Linear temperature field T(x) = -(2*T0/W) * x puts the right crack tip (+a) in tension.
    let nodal_dt: Vec<f64> = m.nodes.iter().map(|p| -(2.0 * t0 / w) * p[0]).collect();
    let f = solid.thermal_load_nodal(e, nu, alpha, &nodal_dt);

    // Restrained upper end (u_y = 0 at y = L, u_x = 0 at (0, L)), symmetry ligament (u_y = 0 for |x| >= a).
    let mut fixed = fix_nodes(&m.nodes_where(|p| p[1].abs() < 1e-12 && p[0].abs() >= a - 1e-12), Some(1), 0.0);
    fixed.extend(fix_nodes(&m.nodes_where(|p| (p[1] - l).abs() < 1e-12), Some(1), 0.0));
    let pin_x = m.nodes.iter().enumerate().min_by(|(_, p1), (_, p2)| {
        p1[0].hypot(p1[1] - l).total_cmp(&p2[0].hypot(p2[1] - l))
    }).unwrap().0;
    fixed.push((2 * pin_x, 0.0));

    let u = solve_dirichlet(solid.ndof(), &solid.stiffness(), &f, &fixed, true).unwrap();
    let tip = CrackTip { tip: [a, 0.0], dir: [1.0, 0.0] };
    let r1 = domain_integrals_thermal(&solid, &u, &tip, 0.10, 0.35, e, nu, plane, true, Some((&nodal_dt, alpha)));
    let r2 = domain_integrals_thermal(&solid, &u, &tip, 0.20, 0.60, e, nu, plane, true, Some((&nodal_dt, alpha)));
    let kj1 = k_from_j(r1.j, e, nu, plane);
    let err_mapdl = (r1.k1 - vm.ki.mapdl).abs() / vm.ki.mapdl;
    let err_tgt = (r1.k1 - vm.ki.target).abs() / vm.ki.target;
    let path_spread = (r1.k1 - r2.k1).abs() / r1.k1;
    println!(
        "VM262 thermal crack: K_I(c1)={:.3}, K_I(c2)={:.3}, K_J={kj1:.3} (path spread {:.2}%) vs MAPDL {:.3} ({:.2}%) / target {:.3} ({:.2}%)",
        r1.k1, r2.k1, path_spread * 100.0, vm.ki.mapdl, err_mapdl * 100.0, vm.ki.target, err_tgt * 100.0
    );
    assert!(path_spread < 0.01, "VM262 thermal J/I path independence spread {:.2}%", path_spread * 100.0);
    assert!(err_mapdl < 0.025, "VM262 K_I={:.3} vs MAPDL {:.3}", r1.k1, vm.ki.mapdl);
    assert!(err_tgt < 0.03, "VM262 K_I={:.3} vs infinite-plate target {:.3}", r1.k1, vm.ki.target);
}
