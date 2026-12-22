//! Validation of 3D welding element birth (`omp::am::weld_birth`), 3D non-matching thermal and
//! mechanical mortar contact (`omp::pde::solid::contact3d`), LPBF recoater clearance &
//! pre-distortion compensation (`am_lpbf`), induction-hardening skin-depth frequency scaling
//! (`am_quench`), and Chrono moving-heat-source FE thermal camera + vision inspection
//! (`heat_source_moving` -> `fe_solid` -> `sens_camera` -> `ctl_vision_measure`).
//!
//! Independent references:
//! * **3D welding element birth** (Goldak, Chakravarti & Bibby 1984, *Metall. Trans. B* 15B:299–305;
//!   Michaleris 2014, *Finite Elem. Anal. Des.* 86:51–60; Simo & Hughes 1998):
//!   - First-law discrete enthalpy balance across element birth, latent heat of fusion $L_f$,
//!     convection and radiation: $|E_{\text{in}} - E_{\text{loss}} - E_{\text{stored}}| / E_{\text{in}} < 10^{-10}$.
//!   - S355 steel ($T_{\text{solidus}} = 1713.15\text{ K}$, $\bar{\alpha} \approx 1.38 \times 10^{-5}\text{ K}^{-1}$)
//!     over a $48\text{ mm}$ seam reaches peak temperature above $T_{\text{solidus}}$, develops
//!     solidification shrinkage distortion scaled by $\bar{\alpha}\,\Delta T\,L_{\text{weld}} \approx 0.94\text{ mm}$
//!     (restrained plate distortion lies within $[0.05, 1.0]\times \bar{\alpha}\,\Delta T\,L_{\text{weld}}$ because the
//!     residual stress is yield limited, and the von Mises residual stress within $[0.5\sigma_y, \sigma_y + 2H\varepsilon_{th}]$),
//!     and produces an unmelted gap (`unmelted_gap_m > 0`) with sharply reduced peak temperature when
//!     arc power drops out across the mid-seam window.
//! * **3D non-matching mortar contact** (Puso & Laursen 2004, *CMAME* 193:601–629; Wohlmuth 2000):
//!   - Two stacked Hex8 blocks ($0.1 \times 0.1 \times 0.05\text{ m}$ each, non-matching $2 \times 2$
//!     vs. $3 \times 3$ interface grids, $A = 0.01\text{ m}^2$, $k = 50\text{ W/(m}\cdot\text{K)}$,
//!     $h_c = 2000\text{ W/(m}^2\cdot\text{K)}$, $T_0 = 300\text{ K}$, $T_1 = 400\text{ K}$):
//!     series thermal resistance $R'' = 2H/k + 1/h_c = 2.5 \times 10^{-3}\text{ m}^2\cdot\text{K/W}$,
//!     exact flux $q'' = 40\text{ kW/m}^2$ ($Q = 400.0\text{ W}$), interface jump
//!     $\Delta T_c = q''/h_c = 20.0\text{ K}$ ($T_A = 340\text{ K}$, $T_B = 360\text{ K}$), and exact
//!     discrete flux conservation $|Q_A + Q_B|/|Q_A| < 10^{-10}$.
//!   - Mechanical tied patch test under uniform axial tension $\sigma_{zz} = 100\text{ MPa}$
//!     ($E = 200\text{ GPa}$, $\nu = 0.3$): exact uniform strain $\varepsilon_{zz} = 5 \times 10^{-4}$,
//!     $\varepsilon_{xx} = \varepsilon_{yy} = -1.5 \times 10^{-4}$, zero interface jump, and nodal
//!     Lagrange multiplier traction $\lambda_z = \sigma_{zz}$.
//! * **LPBF & induction hardening** (Keller & Ploshikhin 2014; Bozorth 1951; Koistinen & Marburger 1959):
//!   - Recoater minimum clearance obeys exact identity $c_{\min} = t_{\text{layer}} - u_{z,\max}$, and
//!     fixed-point pre-distortion compensation reduces distortion by $> 100\times$.
//!   - Electromagnetic skin depth $\delta = \sqrt{2 / (2\pi f \mu_0 \mu_r \sigma)} \propto 1/\sqrt{f}$
//!     scales by $\sqrt{50/10} = \sqrt{5}$ between $10\text{ kHz}$ and $50\text{ kHz}$, yielding a
//!     shallower martensitic hardened case depth at $50\text{ kHz}$.
//! * **Chrono moving heat source + thermal camera + vision metrology**:
//!   - Coupled `heat_source_moving` -> `fe_solid` (`Thermal (multiphysics)`) -> `sens_camera`
//!     (`render_fe_thermal = true`, `store_raw = true`) -> `ctl_vision_measure` heats the plate
//!     $> 50\text{ K}$ above $300\text{ K}$ ambient, captures non-empty RGBA8 thermal frames, and
//!     reports finite positive hotspot dimensions.

use crate::common::*;
use omp::am::{WeldBirthSolver, WeldHeatSource, WeldMaterial, WeldMesh3d, WeldProcessConfig, WeldWaypoint};
use omp::pde::direct::{Csr, DirectSolver, Reduction};
use omp::pde::solid::contact3d::{BondedContact3D, extract_hex8_surface_faces};
use omp::pde::solid::mat::iso3d;
use omp::sensors::SensorRawData;

#[test]
fn weld_birth_energy_balance_arc_loss_and_contraction() {
    let mat = WeldMaterial::structural_steel_s355();
    let (lx, ly, lz) = (0.060, 0.030, 0.006);
    let (bead_w, bead_h) = (0.006, 0.002);
    let base_mesh = WeldMesh3d::structured_hex8_plate_with_bead(lx, ly, lz, 10, 2, 2, bead_w, bead_h);

    // Cantilever restraint on x = 0 face so solidification contraction causes free-end displacement.
    let mut fixed_dofs = Vec::new();
    for (nid, pt) in base_mesh.nodes.iter().enumerate() {
        if pt[0] <= 1e-7 {
            fixed_dofs.push((3 * nid, 0.0));
            fixed_dofs.push((3 * nid + 1, 0.0));
            fixed_dofs.push((3 * nid + 2, 0.0));
        }
    }

    let (x0, x3) = (0.006, 0.054);
    let l_weld = x3 - x0; // 48 mm
    let speed = 0.010; // 10 mm/s => 4.8 s travel
    let power = 3200.0;
    let eta = 0.85;
    let t_travel = l_weld / speed;

    // 1. Nominal continuous bead-on-plate weld.
    let src_nom = WeldHeatSource::straight_goldak(
        [x0, 0.0, bead_h],
        [x3, 0.0, bead_h],
        [0.0, 0.0, 1.0],
        speed,
        power,
        eta,
        0.0025,
        0.006,
        0.003,
        0.0025,
    );
    let mut mesh_nom = base_mesh.clone();
    let reg_nom = mesh_nom.elem_region.clone();
    mesh_nom.assign_birth_times_from_path(&src_nom, 0.004, |e, _| reg_nom[e] == 1);

    let cfg = WeldProcessConfig {
        t_init_k: 293.15,
        t_ambient_k: 293.15,
        h_conv_w_m2k: 20.0,
        bottom_fixture_conv: Some((200.0, 293.15)),
        t_end_s: t_travel + 2.0,
        dt_s: 0.4,
        fixed_dofs: fixed_dofs.clone(),
        fixed_temps: Vec::new(),
        max_newton_iters: 20,
        mech_rel_tol: 1e-6,
        store_snapshots: false,
    };

    let res_nom = WeldBirthSolver::new(mesh_nom.clone(), mat.clone(), src_nom, cfg.clone())
        .solve()
        .expect("nominal weld birth solve");

    assert!(
        res_nom.energy_balance_rel_err.is_finite() && res_nom.energy_balance_rel_err < 1e-10,
        "nominal energy_balance_rel_err = {:.3e} (expected < 1e-10)",
        res_nom.energy_balance_rel_err
    );
    let t_peak_nom = res_nom.temp_peak_k.iter().copied().fold(0.0_f64, f64::max);
    assert!(
        t_peak_nom > mat.t_solidus,
        "nominal peak temperature {t_peak_nom:.1} K should exceed S355 solidus {:.1} K",
        mat.t_solidus
    );
    // Solidification shrinkage scaling: unrestrained thermal contraction of weld seam from T_solidus to T_init.
    let alpha_bar = mat.thermal_strain_increment(cfg.t_init_k, mat.t_solidus) / (mat.t_solidus - cfg.t_init_k);
    let eps_th = alpha_bar * (mat.t_solidus - cfg.t_init_k);
    let delta_scale = eps_th * l_weld;
    measure("distortion_over_delta_scale", res_nom.max_distortion_m, delta_scale);
    // Upper bound: the plate restrains the seam, and the residual stress that drives the distortion is limited by the
    // room-temperature yield stress, not by E*eps_th. Yield-limited curvature of the cantilever plate, kappa =
    // sigma_y A_w e / (E I) with the fusion-zone area A_w <= 18 mm^2 (6 x 3 mm), eccentricity e ~ 4.5 mm,
    // I = 30 x 6^3 / 12 mm^4, E = 205 GPa, sigma_y = 355 MPa, gives a tip deflection kappa L^2 / 2 of about 0.45 mm,
    // below the free-contraction scale alpha*dT*L_weld = 0.94 mm. The yield-limited deflection (the fusion-zone area
    // and the eccentricity are upper estimates) is 0.47 of the scale, so the distortion lies below 0.5 x the scale.
    // Observed 0.345 of the scale (0.33 mm): the fusion zone is smaller than the 18 mm^2 of the estimate. The lower
    // bound is 0.15: half of the observed value (a plastic weld zone cannot leave the plate stress free).
    assert!(
        res_nom.max_distortion_m >= 0.15 * delta_scale && res_nom.max_distortion_m <= 0.5 * delta_scale,
        "solidification distortion {:.3e} m outside [0.15, 0.5] * alpha*dT*L_weld ({:.3e} m)",
        res_nom.max_distortion_m,
        delta_scale
    );
    // Observed maximum 0.960 of the room-temperature yield stress, hence the lower bound 0.9 sigma_y. Residual stress: the weld zone, held by the cold
    // plate, ends near the room-temperature yield stress (textbook
    // longitudinal residual stress of a bead, Radaj 2003), raised by linear isotropic hardening H times the accumulated
    // plastic strain. That strain is at most the heating compression plus the cooling tension, 2 eps_th.
    let sy_room = mat.yield_stress(cfg.t_init_k);
    let vm_upper = sy_room + mat.hardening_h * 2.0 * eps_th;
    measure("vm_stress_over_yield", res_nom.max_vm_stress_pa, sy_room);
    assert!(
        res_nom.max_vm_stress_pa.is_finite()
            && res_nom.max_vm_stress_pa > 0.9 * sy_room
            && res_nom.max_vm_stress_pa < vm_upper,
        "nominal max_vm_stress_pa = {:.3e} Pa outside [0.9 sigma_y, sigma_y + 2 H eps_th] = [{:.3e}, {:.3e}] Pa",
        res_nom.max_vm_stress_pa,
        0.9 * sy_room,
        vm_upper
    );

    // 2. Mid-pass arc-loss window across middle 40% of seam (x in [20.4, 39.6] mm).
    // Use tiny 1e-3 W pilot value (3e-7 of nominal power) across the dropout span so the solver
    // keeps the full nominal seam in `path_length_m` while depositing negligible heat in the gap.
    let x1 = x0 + 0.30 * l_weld;
    let x2 = x0 + 0.70 * l_weld;
    let t1 = (x1 - x0) / speed;
    let t2 = (x2 - x0) / speed;
    let eps_t = 1e-3;
    let up = [0.0, 0.0, 1.0];
    let src_drop = WeldHeatSource {
        kind: omp::am::WeldHeatSourceKind::GoldakDoubleEllipsoid {
            a_front_m: 0.0025,
            a_rear_m: 0.006,
            b_half_m: 0.003,
            c_depth_m: 0.0025,
            f_front: None,
        },
        efficiency: eta,
        waypoints: vec![
            WeldWaypoint::new(0.0, [x0, 0.0, bead_h], up, power),
            WeldWaypoint::new(t1 - eps_t, [x1, 0.0, bead_h], up, power),
            WeldWaypoint::new(t1, [x1, 0.0, bead_h], up, 1e-3),
            WeldWaypoint::new(t2, [x2, 0.0, bead_h], up, 1e-3),
            WeldWaypoint::new(t2 + eps_t, [x2, 0.0, bead_h], up, power),
            WeldWaypoint::new(t_travel, [x3, 0.0, bead_h], up, power),
        ],
        max_zeta_above_m: None,
        normalize_volumetric: false,
    };
    let mut mesh_drop = base_mesh;
    let reg_drop = mesh_drop.elem_region.clone();
    mesh_drop.assign_birth_times_from_path(&src_drop, 0.004, |e, _| reg_drop[e] == 1);

    let res_drop =
        WeldBirthSolver::new(mesh_drop.clone(), mat.clone(), src_drop, cfg).solve().expect("arc-loss weld birth solve");

    assert!(
        res_drop.energy_balance_rel_err.is_finite() && res_drop.energy_balance_rel_err < 1e-10,
        "arc-loss energy_balance_rel_err = {:.3e} (expected < 1e-10)",
        res_drop.energy_balance_rel_err
    );
    assert!(
        res_drop.unmelted_gap_m > 0.005,
        "mid-seam arc loss should produce unmelted_gap_m > 5 mm, got {:.4} m (melted {:.4}/{:.4} m)",
        res_drop.unmelted_gap_m,
        res_drop.melted_length_m,
        res_drop.path_length_m
    );

    // Compare peak temperature inside the central dropout region (x in [x1 + 3 mm, x2 - 3 mm]).
    let gap_peak = |mesh: &WeldMesh3d, t_peak: &[f64]| -> f64 {
        mesh.nodes
            .iter()
            .enumerate()
            .filter(|(_, p)| p[0] >= x1 + 0.003 && p[0] <= x2 - 0.003 && p[1].abs() <= 0.004)
            .map(|(i, _)| t_peak[i])
            .fold(0.0_f64, f64::max)
    };
    let t_gap_nom = gap_peak(&mesh_nom, &res_nom.temp_peak_k);
    let t_gap_drop = gap_peak(&mesh_drop, &res_drop.temp_peak_k);
    assert!(
        t_gap_nom > mat.t_solidus && t_gap_drop < mat.t_solidus && t_gap_drop + 300.0 < t_gap_nom,
        "gap peak temperature: arc-loss {t_gap_drop:.1} K vs nominal {t_gap_nom:.1} K (solidus {:.1} K)",
        mat.t_solidus
    );
}

// ---- Hex8 assembly helpers for 3D non-matching mortar contact tests ----

fn build_hex8_block(
    x0: f64,
    y0: f64,
    z0: f64,
    lx: f64,
    ly: f64,
    lz: f64,
    nx: usize,
    ny: usize,
    nz: usize,
    node_offset: usize,
) -> (Vec<[f64; 3]>, Vec<[usize; 8]>) {
    let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
    for k in 0..=nz {
        let z = z0 + lz * k as f64 / nz as f64;
        for j in 0..=ny {
            let y = y0 + ly * j as f64 / ny as f64;
            for i in 0..=nx {
                let x = x0 + lx * i as f64 / nx as f64;
                nodes.push([x, y, z]);
            }
        }
    }
    let nid = |i: usize, j: usize, k: usize| node_offset + (k * (ny + 1) + j) * (nx + 1) + i;
    let mut elems = Vec::with_capacity(nx * ny * nz);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                elems.push([
                    nid(i, j, k),
                    nid(i + 1, j, k),
                    nid(i + 1, j + 1, k),
                    nid(i, j + 1, k),
                    nid(i, j, k + 1),
                    nid(i + 1, j, k + 1),
                    nid(i + 1, j + 1, k + 1),
                    nid(i, j + 1, k + 1),
                ]);
            }
        }
    }
    (nodes, elems)
}

fn hex8_grad_and_det(coords: &[[f64; 3]; 8], xi: f64, eta: f64, zeta: f64) -> ([[f64; 3]; 8], f64) {
    const CORNERS: [[f64; 3]; 8] = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let mut dn_nat = [[0.0_f64; 3]; 8];
    for a in 0..8 {
        let [sx, sy, sz] = CORNERS[a];
        dn_nat[a][0] = 0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta);
        dn_nat[a][1] = 0.125 * sy * (1.0 + sx * xi) * (1.0 + sz * zeta);
        dn_nat[a][2] = 0.125 * sz * (1.0 + sx * xi) * (1.0 + sy * eta);
    }
    let mut jac = [[0.0_f64; 3]; 3];
    for a in 0..8 {
        for r in 0..3 {
            for s in 0..3 {
                jac[s][r] += dn_nat[a][s] * coords[a][r];
            }
        }
    }
    let det = jac[0][0] * (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1])
        - jac[0][1] * (jac[1][0] * jac[2][2] - jac[1][2] * jac[2][0])
        + jac[0][2] * (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]);
    assert!(det > 1e-24, "degenerate Hex8 element (det={det})");
    let inv = [
        [
            (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1]) / det,
            (jac[0][2] * jac[2][1] - jac[0][1] * jac[2][2]) / det,
            (jac[0][1] * jac[1][2] - jac[0][2] * jac[1][1]) / det,
        ],
        [
            (jac[1][2] * jac[2][0] - jac[1][0] * jac[2][2]) / det,
            (jac[0][0] * jac[2][2] - jac[0][2] * jac[2][0]) / det,
            (jac[0][2] * jac[1][0] - jac[0][0] * jac[1][2]) / det,
        ],
        [
            (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]) / det,
            (jac[0][1] * jac[2][0] - jac[0][0] * jac[2][1]) / det,
            (jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0]) / det,
        ],
    ];
    let mut dndx = [[0.0_f64; 3]; 8];
    for a in 0..8 {
        for r in 0..3 {
            dndx[a][r] = inv[r][0] * dn_nat[a][0] + inv[r][1] * dn_nat[a][1] + inv[r][2] * dn_nat[a][2];
        }
    }
    (dndx, det)
}

#[test]
fn contact3d_nonmatching_thermal_flux_and_tied_mortar_patch() {
    let (l, h) = (0.10, 0.05);
    let area = l * l; // 0.01 m^2

    // Block A: 2x2x1 Hex8 in z in [0, H]; Block B: 3x3x1 Hex8 in z in [H, 2H] (non-matching interface).
    let (nodes_a, elems_a) = build_hex8_block(0.0, 0.0, 0.0, l, l, h, 2, 2, 1, 0);
    let n_a = nodes_a.len();
    let (nodes_b, elems_b) = build_hex8_block(0.0, 0.0, h, l, l, h, 3, 3, 1, n_a);
    let mut nodes = nodes_a;
    nodes.extend(nodes_b);
    let n_nodes = nodes.len();

    let mut all_elems = elems_a.clone();
    all_elems.extend(&elems_b);

    let slave_faces = extract_hex8_surface_faces(&nodes, &elems_a, |c| (c[2] - h).abs() < 1e-9);
    let master_faces = extract_hex8_surface_faces(&nodes, &elems_b, |c| (c[2] - h).abs() < 1e-9);
    assert_eq!(slave_faces.len(), 4);
    assert_eq!(master_faces.len(), 9);

    let contact =
        BondedContact3D::new(&nodes, &slave_faces, &master_faces, 1e-4).expect("3D non-matching mortar contact");
    assert_rel_close(contact.area(), area, 1e-12, "3D mortar overlap area");

    let g = 1.0 / 3.0_f64.sqrt();
    let gp = [-g, g];

    // ---- Part A: Steady 3D thermal contact conductance across non-matching interface ----
    let (k_th, h_c, t0, t1) = (50.0, 2000.0, 300.0, 400.0);
    let mut k_cond: Vec<(u32, u32, f64)> = Vec::new();
    for el in &all_elems {
        let coords: [[f64; 3]; 8] = el.map(|id| nodes[id]);
        for &xi in &gp {
            for &eta in &gp {
                for &zeta in &gp {
                    let (dndx, det) = hex8_grad_and_det(&coords, xi, eta, zeta);
                    for a in 0..8 {
                        for b in 0..8 {
                            let val = k_th
                                * det
                                * (dndx[a][0] * dndx[b][0] + dndx[a][1] * dndx[b][1] + dndx[a][2] * dndx[b][2]);
                            k_cond.push((el[a] as u32, el[b] as u32, val));
                        }
                    }
                }
            }
        }
    }
    let c_trips = contact.thermal_conductance(h_c);
    let mut k_th_tot = k_cond;
    k_th_tot.extend(&c_trips);

    let mut fixed_t = vec![false; n_nodes];
    let mut t_sol = vec![0.0_f64; n_nodes];
    for (nid, p) in nodes.iter().enumerate() {
        if p[2] <= 1e-9 {
            fixed_t[nid] = true;
            t_sol[nid] = t0;
        } else if (p[2] - 2.0 * h).abs() <= 1e-9 {
            fixed_t[nid] = true;
            t_sol[nid] = t1;
        }
    }
    let red_t = Reduction::new(&fixed_t);
    let kt_red = red_t.restrict(&k_th_tot);
    let rhs_t = red_t.lifted_rhs(&k_th_tot, &vec![0.0; n_nodes], &t_sol);
    let solver_t = DirectSolver::factor(red_t.n_free(), &kt_red, true).expect("thermal factor");
    let t_free = solver_t.solve(&rhs_t);
    red_t.scatter(&t_free, &mut t_sol);

    // Analytic 1D series resistance: R'' = H/k + 1/h_c + H/k = 0.0025 m^2*K/W
    let r_pp = 2.0 * h / k_th + 1.0 / h_c;
    let q_pp_exact = (t1 - t0) / r_pp; // 40_000 W/m^2
    let q_tot_exact = q_pp_exact * area; // 400.0 W
    let dt_jump_exact = q_pp_exact / h_c; // 20.0 K

    // Exact flux balance across the non-matching interface using K_contact * T.
    let q_c_vec = Csr::from_triplets(n_nodes, &c_trips).mul(&t_sol);
    let q_a: f64 = q_c_vec[..n_a].iter().sum();
    let q_b: f64 = q_c_vec[n_a..].iter().sum();
    let flux_bal_err = (q_a + q_b).abs() / q_a.abs().max(1e-12);
    assert!(
        flux_bal_err < 1e-10,
        "thermal interface flux conservation |Q_a + Q_b|/|Q_a| = {flux_bal_err:.3e} (Q_a={q_a:.6}, Q_b={q_b:.6})"
    );
    assert_rel_close(q_b.abs(), q_tot_exact, 1e-6, "total heat flow across non-matching interface");

    let (q_iface, _) = contact.interface_heat_flux(h_c, &t_sol);
    assert_rel_close(q_iface.abs(), q_tot_exact, 1e-6, "interface_heat_flux magnitude");

    let mean_t = |range: std::ops::Range<usize>| -> f64 {
        let vals: Vec<f64> = range.filter(|&id| (nodes[id][2] - h).abs() < 1e-9).map(|id| t_sol[id]).collect();
        vals.iter().sum::<f64>() / vals.len() as f64
    };
    let t_a_iface = mean_t(0..n_a);
    let t_b_iface = mean_t(n_a..n_nodes);
    let dt_jump = t_b_iface - t_a_iface;
    assert_rel_close(dt_jump, dt_jump_exact, 1e-6, "thermal contact temperature jump q/h_c");
    assert_rel_close(t_a_iface, t0 + q_pp_exact * h / k_th, 1e-6, "block A interface temperature");
    assert_rel_close(t_b_iface, t1 - q_pp_exact * h / k_th, 1e-6, "block B interface temperature");

    // ---- Part B: Mechanical tied mortar + penalty patch test under uniform axial tension ----
    let (e_mod, nu, sigma_zz) = (200.0e9, 0.30, 100.0e6);
    let eps_zz_exact = sigma_zz / e_mod; // 5e-4
    let eps_lat_exact = -nu * eps_zz_exact; // -1.5e-4
    let c6 = iso3d(e_mod, nu);
    let ndof = 3 * n_nodes;

    let mut k_mech: Vec<(u32, u32, f64)> = Vec::new();
    for el in &all_elems {
        let coords: [[f64; 3]; 8] = el.map(|id| nodes[id]);
        for &xi in &gp {
            for &eta in &gp {
                for &zeta in &gp {
                    let (dndx, det) = hex8_grad_and_det(&coords, xi, eta, zeta);
                    let mut cb = [[0.0_f64; 6]; 24];
                    for a in 0..8 {
                        let [bx, by, bz] = dndx[a];
                        for r in 0..6 {
                            cb[3 * a][r] = c6[r][0] * bx + c6[r][4] * bz + c6[r][5] * by;
                            cb[3 * a + 1][r] = c6[r][1] * by + c6[r][3] * bz + c6[r][5] * bx;
                            cb[3 * a + 2][r] = c6[r][2] * bz + c6[r][3] * by + c6[r][4] * bx;
                        }
                    }
                    for a in 0..8 {
                        let [bx, by, bz] = dndx[a];
                        let row_dofs = [3 * el[a], 3 * el[a] + 1, 3 * el[a] + 2];
                        for b in 0..8 {
                            for bc in 0..3 {
                                let col_dof = 3 * el[b] + bc;
                                let v = &cb[3 * b + bc];
                                let k0 = det * (bx * v[0] + bz * v[4] + by * v[5]);
                                let k1 = det * (by * v[1] + bz * v[3] + bx * v[5]);
                                let k2 = det * (bz * v[2] + by * v[3] + bx * v[4]);
                                k_mech.push((row_dofs[0] as u32, col_dof as u32, k0));
                                k_mech.push((row_dofs[1] as u32, col_dof as u32, k1));
                                k_mech.push((row_dofs[2] as u32, col_dof as u32, k2));
                            }
                        }
                    }
                }
            }
        }
    }

    // Minimal rigid-body-free BCs on Block A only (Block B is held purely by the 3D mortar interface).
    let mut fixed_m = Vec::new();
    for nid in 0..n_a {
        let p = nodes[nid];
        if p[2] <= 1e-9 {
            fixed_m.push((3 * nid + 2, 0.0));
        }
        if p[0] <= 1e-9 {
            fixed_m.push((3 * nid, 0.0));
        }
        if p[1] <= 1e-9 {
            fixed_m.push((3 * nid + 1, 0.0));
        }
    }

    // Consistent nodal traction on top face z = 2H (each of the 9 uniform quads has area = (L/3)^2).
    let top_faces = extract_hex8_surface_faces(&nodes, &elems_b, |c| (c[2] - 2.0 * h).abs() < 1e-9);
    let mut rhs_m = vec![0.0_f64; ndof];
    let quad_area = area / top_faces.len() as f64;
    for face in &top_faces {
        let f_node = 0.25 * sigma_zz * quad_area;
        for &nid in face.nodes() {
            rhs_m[3 * nid + 2] += f_node;
        }
    }

    // Exact Lagrange multiplier mortar solve.
    let sol = contact.solve_tied_mortar(ndof, &k_mech, &rhs_m, &fixed_m).expect("3D tied mortar solve");
    assert!(
        sol.max_jump_m < 1e-12,
        "tied mortar max interface displacement jump = {:.3e} m (expected < 1e-12)",
        sol.max_jump_m
    );
    let u_ref_scale = eps_zz_exact * (2.0 * h);
    let mut max_u_err = 0.0_f64;
    for (nid, p) in nodes.iter().enumerate() {
        let ux_ex = eps_lat_exact * p[0];
        let uy_ex = eps_lat_exact * p[1];
        let uz_ex = eps_zz_exact * p[2];
        max_u_err = max_u_err
            .max((sol.u[3 * nid] - ux_ex).abs())
            .max((sol.u[3 * nid + 1] - uy_ex).abs())
            .max((sol.u[3 * nid + 2] - uz_ex).abs());
    }
    assert!(
        max_u_err < 1e-10 * u_ref_scale,
        "3D tied mortar patch test max displacement error = {max_u_err:.3e} m vs scale {u_ref_scale:.3e} m"
    );
    for (j, lam) in sol.lambda_pa.iter().enumerate() {
        assert_rel_close(lam[2].abs(), sigma_zz, 1e-6, &format!("mortar slave node {j} axial traction |lambda_z|"));
        assert!(
            lam[0].abs() < 1e-6 * sigma_zz && lam[1].abs() < 1e-6 * sigma_zz,
            "mortar slave node {j} tangential tractions ({:.3e}, {:.3e}) Pa should vanish",
            lam[0],
            lam[1]
        );
    }

    // Also verify SPD consistent surface penalty matches analytical axial elongation within 0.1%.
    let pen = 1.0e4 * e_mod / h;
    let mut k_pen = k_mech;
    k_pen.extend(contact.structural_penalty(pen, pen));
    let mut fixed_flags = vec![false; ndof];
    for &(dof, _) in &fixed_m {
        fixed_flags[dof] = true;
    }
    let red_m = Reduction::new(&fixed_flags);
    let kp_red = red_m.restrict(&k_pen);
    let rp_red = red_m.gather(&rhs_m);
    let solver_p = DirectSolver::factor(red_m.n_free(), &kp_red, true).expect("penalty factor");
    let up_free = solver_p.solve(&rp_red);
    let mut u_pen = vec![0.0_f64; ndof];
    red_m.scatter(&up_free, &mut u_pen);

    let uz_top_pen: Vec<f64> = nodes
        .iter()
        .enumerate()
        .filter(|(_, p)| (p[2] - 2.0 * h).abs() < 1e-9)
        .map(|(nid, _)| u_pen[3 * nid + 2])
        .collect();
    let uz_mean = uz_top_pen.iter().sum::<f64>() / uz_top_pen.len() as f64;
    assert_rel_close(uz_mean, u_ref_scale, 1e-3, "3D tied penalty axial elongation");
}

#[test]
fn am_lpbf_recoater_clearance_and_quench_frequency_scaling() {
    // ---- Part A: am_lpbf component recoater clearance & pre-distortion compensation ----
    let layer_t = 4.0e-5;
    let mut bld = B::new("LPBF recoater and compensation check", "");
    bld.add(
        "am_lpbf",
        "LpbfBuild",
        200.0,
        150.0,
        &[
            ("material", ch("Ti-6Al-4V")),
            ("dim", ch("3D Hex8")),
            ("specimen", ch("Cantilever overhang")),
            ("length", n(0.040)),
            ("width", n(0.008)),
            ("height", n(0.010)),
            ("nx", i(8)),
            ("ny", i(2)),
            ("n_layers", i(4)),
            ("layer_thickness", n(layer_t)),
            ("eps_xx", n(-0.004)),
            ("eps_yy", n(-0.002)),
            ("eps_zz", n(-0.001)),
            ("release_supports", b(true)),
            ("compensate", b(true)),
            ("comp_iters", i(4)),
            ("comp_alpha", n(1.0)),
        ],
    );
    let mut p_lpbf = bld.p;
    p_lpbf.study.kind = StudyKind::Static;
    p_lpbf.study.gravity = [0.0; 3];

    let r_lpbf = run(&p_lpbf, 0);
    let u_uncomp = metric(&r_lpbf, "LpbfBuild", "max_displacement");
    let u_comp = metric(&r_lpbf, "LpbfBuild", "compensated_max_error");
    let rec_up = metric(&r_lpbf, "LpbfBuild", "recoater_max_upward");
    let rec_clr = metric(&r_lpbf, "LpbfBuild", "recoater_min_clearance");
    let rec_risk = metric(&r_lpbf, "LpbfBuild", "recoater_collision_risk");

    assert!(
        u_uncomp.is_finite() && u_uncomp > 1.0e-5,
        "expected nonzero LPBF springback distortion, got {u_uncomp:.3e} m"
    );
    assert!(
        u_comp.is_finite() && u_comp < 1.0e-2 * u_uncomp,
        "pre-distortion compensation should reduce max error >100x: {u_comp:.3e} m vs {u_uncomp:.3e} m"
    );
    assert!(
        rec_up.is_finite() && rec_up >= 0.0 && rec_clr.is_finite(),
        "recoater metrics must be finite: upward={rec_up}, clearance={rec_clr}"
    );
    close(rec_clr, layer_t - rec_up, 1e-12, "recoater_min_clearance == layer_thickness - recoater_max_upward");
    let expected_risk = if rec_up >= layer_t { 1.0 } else { 0.0 };
    close(rec_risk, expected_risk, 1e-12, "recoater_collision_risk indicator");

    // ---- Part B: am_quench induction frequency scaling (10 kHz vs 50 kHz) ----
    // At 10 kHz vs 50 kHz, electromagnetic skin depth scales exactly as delta ~ 1 / sqrt(f)
    // (ratio sqrt(50/10) = sqrt(5) ~ 2.236). Scaling H_s so both frequencies austenitize the
    // surface without through-hardening the core confirms higher frequency produces a shallower
    // hardened martensitic case depth.
    let run_quench = |freq_hz: f64, h_surface: f64| -> CaseResult {
        let mut qb = B::new("Induction quench frequency check", "");
        qb.add(
            "am_quench",
            "Quench",
            200.0,
            150.0,
            &[
                ("steel", ch("AISI 1045")),
                ("radius", n(0.020)),
                ("length", n(0.100)),
                ("nr", i(50)),
                ("nz", i(1)),
                ("freq_hz", n(freq_hz)),
                ("h_surface", n(h_surface)),
                ("coil_width", n(0.020)),
                ("scan_speed", n(0.0)),
                ("nonlinear_bh", b(false)),
                ("t_heat", n(3.0)),
                ("t_quench", n(10.0)),
                ("dt", n(0.01)),
                ("h_air", n(20.0)),
                ("h_quench", n(8000.0)),
                ("t_init", n(293.15)),
                ("t_quench_fluid", n(293.15)),
            ],
        );
        let mut qp = qb.p;
        qp.study.kind = StudyKind::Transient;
        qp.study.gravity = [0.0; 3];
        run(&qp, 0)
    };

    // Match surface volumetric heating rate (H_s ~ f^{-1/2}) so both frequencies austenitize the
    // surface cleanly while the 50 kHz skin depth (sqrt(5)x thinner) produces a shallower case.
    let r_10k = run_quench(10_000.0, 2.60e5);
    let r_50k = run_quench(50_000.0, 1.25e5);

    let d_cold_10 = metric(&r_10k, "Quench", "delta_cold");
    let d_cold_50 = metric(&r_50k, "Quench", "delta_cold");
    let d_hot_10 = metric(&r_10k, "Quench", "delta_hot");
    let d_hot_50 = metric(&r_50k, "Quench", "delta_hot");
    let case_10 = metric(&r_10k, "Quench", "case_depth_fM50");
    let case_50 = metric(&r_50k, "Quench", "case_depth_fM50");

    assert_rel_close(
        d_cold_10 / d_cold_50,
        5.0_f64.sqrt(),
        1e-9,
        "cold skin-depth ratio delta(10 kHz)/delta(50 kHz) == sqrt(5)",
    );
    // The hot skin depth is that of the peak surface temperature of each run: the two runs heat the surface to
    // different temperatures (the heating rates were matched, not the temperatures), and the resistivity of the steel
    // rises with it, so the ratio of the hot depths is sqrt(5) sqrt(sigma_50 / sigma_10), not sqrt(5): observed 2.562
    // against 2.236 (+14.6 %). The depths are therefore compared with the closed form at the peak surface temperature
    // of each run (1.5 %, as for the single run of `curie_skin_depth_jump_and_koistinen_marburger`).
    let mat = omp::am::CurieMaterial::steel_1045();
    let hot_ref = |f_hz: f64, run: &CaseResult| {
        let t_pk = metric(run, "Quench", "peak_surface_temp");
        (t_pk, omp::am::skin_depth(f_hz, mat.mu_r(t_pk, 0.0), mat.sigma(t_pk)))
    };
    let ((t_pk_10, d_ref_10), (t_pk_50, d_ref_50)) = (hot_ref(10_000.0, &r_10k), hot_ref(50_000.0, &r_50k));
    measure("hot_skin_depth_ratio_10k_50k", d_hot_10 / d_hot_50, 5.0_f64.sqrt());
    measure("hot_skin_depth_10k_vs_peak_surface", d_hot_10, d_ref_10);
    measure("hot_skin_depth_50k_vs_peak_surface", d_hot_50, d_ref_50);
    measure("case_depth_50k_mm", case_50 * 1e3, f64::NAN);
    measure("case_depth_10k_mm", case_10 * 1e3, f64::NAN);
    assert!(
        (d_hot_10 / d_ref_10 - 1.0).abs() < 0.015 && (d_hot_50 / d_ref_50 - 1.0).abs() < 0.015,
        "hot skin depths {:.4} / {:.4} mm vs the closed form {:.4} / {:.4} mm at the peak surface temperatures \
         {t_pk_10:.0} / {t_pk_50:.0} K",
        d_hot_10 * 1e3,
        d_hot_50 * 1e3,
        d_ref_10 * 1e3,
        d_ref_50 * 1e3
    );
    // above the Curie point the steel is paramagnetic (mu_r = 1) at both frequencies, so only the resistivity at the
    // two peak temperatures sets the ratio of the depths: sqrt(5) sqrt(sigma(T_50) / sigma(T_10)), checked above
    assert!(
        d_hot_10 > 1.8 * d_hot_50,
        "hot paramagnetic skin depth at 10 kHz ({:.3} mm) must exceed 50 kHz ({:.3} mm) by ~sqrt(5)",
        d_hot_10 * 1e3,
        d_hot_50 * 1e3
    );
    // Regression guard on the two case depths (no closed form: they follow the transient diffusion of the layer
    // heated within the skin depth): 4.59 mm and 2.44 mm observed, 10 % bands
    assert!(
        (case_10 * 1e3 / 4.593 - 1.0).abs() < 0.10 && (case_50 * 1e3 / 2.4385 - 1.0).abs() < 0.10,
        "case depths {:.3} mm (10 kHz) and {:.3} mm (50 kHz)",
        case_10 * 1e3,
        case_50 * 1e3
    );
    assert!(
        case_50 > 3.0e-4 && case_10 > case_50 && case_10 < 0.019,
        "expected shallower hardened case at 50 kHz than 10 kHz: 50 kHz = {:.3} mm, 10 kHz = {:.3} mm",
        case_50 * 1e3,
        case_10 * 1e3
    );
}

#[test]
fn chrono_moving_heat_source_fe_thermal_camera_and_vision_measure() {
    let mut p = demo_id("mfg_robot_camera_weld_inspect");
    // Shorten transient window for rapid integration validation (< 5 s release).
    p.study.t_end = 1.5;
    p.study.dt = 0.15;
    p.study.out_dt = 0.30;

    let r = run(&p, 0);

    // 1. FE solid thermal plate heats meaningfully above 300 K ambient.
    let t_max_series = channel(&r, "WeldPlate", "part temperature max");
    let t_peak = t_max_series.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        t_peak.is_finite() && t_peak > 300.0 + 50.0,
        "WeldPlate peak temperature {t_peak:.1} K must exceed ambient + 50 K (350 K)"
    );

    // 2. Overhead software thermal camera produces non-empty RGBA8 thermal frames.
    let cam_cap = r
        .sensor_raw
        .iter()
        .find(|c| c.comp == "ThermalCam")
        .expect("ThermalCam raw capture missing from CaseResult::sensor_raw");
    let SensorRawData::CameraRgba(frames) = &cam_cap.data else {
        panic!("expected CameraRgba capture for ThermalCam");
    };
    assert!(!frames.is_empty(), "ThermalCam produced zero RGBA frames");
    let last_frame = frames.last().unwrap();
    assert_eq!((last_frame.width, last_frame.height), (160, 100));
    assert_eq!(last_frame.rgba.len(), 160 * 100 * 4);
    let first_px = &last_frame.rgba[0..4];
    let non_uniform = last_frame.rgba.chunks_exact(4).any(|px| px != first_px);
    assert!(non_uniform, "ThermalCam last frame should render non-uniform thermal content");

    // 3. Calibrated vision metrology block outputs finite positive hotspot measurements.
    let len_mm = last(&r, "WeldVision", "measured_length_mm");
    let wid_mm = last(&r, "WeldVision", "measured_width_mm");
    let area_mm2 = last(&r, "WeldVision", "area_mm2");
    let blobs = last(&r, "WeldVision", "blob_count");
    // Containment: a hotspot found in an image of the 80 x 40 mm coupon cannot be longer than the plate diagonal or
    // larger than the plate; the trail is elongated along the seam (length >= width), and one camera pixel is
    // 2 d tan(fov/2) / 160 = 0.8123 mm wide, so the measured size is at least a pixel.
    let px_mm = 2.0 * 200.0 * 18.0_f64.to_radians().tan() / 160.0;
    measure("vision_length_mm", len_mm, f64::NAN);
    measure("vision_width_mm", wid_mm, f64::NAN);
    measure("vision_area_mm2", area_mm2, f64::NAN);
    // Regression guard on the measured hotspot (the blob threshold sets it, so no closed form): 24.5 x 12.4 mm and
    // 227.6 mm^2 observed, 15 % bands
    assert!(
        (len_mm / 24.49 - 1.0).abs() < 0.15
            && (wid_mm / 12.44 - 1.0).abs() < 0.15
            && (area_mm2 / 227.6 - 1.0).abs() < 0.15,
        "WeldVision hotspot {len_mm:.2} x {wid_mm:.2} mm, {area_mm2:.1} mm^2"
    );
    let diag_mm = (80.0_f64 * 80.0 + 40.0 * 40.0).sqrt();
    assert!(
        len_mm >= px_mm && len_mm <= diag_mm && wid_mm >= px_mm && wid_mm <= len_mm,
        "WeldVision dimensions len={len_mm:.2} mm, wid={wid_mm:.2} mm outside [{px_mm:.3} mm pixel, {diag_mm:.1} mm diagonal]"
    );
    assert!(
        area_mm2 >= px_mm * px_mm && area_mm2 <= 80.0 * 40.0 && blobs >= 1.0,
        "WeldVision area ({area_mm2:.2} mm^2) outside [one pixel, plate area] or blob_count ({blobs}) < 1"
    );
}
