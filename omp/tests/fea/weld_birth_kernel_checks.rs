//! Direct kernel checks for `omp::am::weld_birth` (3D quiet element-birth thermo-elastoplastic
//! welding solver):
//!
//! 1. **Stress-free element birth on a pre-strained substrate (Michaleris 2014):**
//!    A base plate with a raised weld bead (`WeldMesh3d::structured_hex8_plate_with_bead`) is held
//!    isothermal at $T_0 = 293.15\text{ K}$ with zero heat input while the base plate is elastically
//!    stretched in $x$ ($\varepsilon_{xx} = 5 \times 10^{-4}$, giving $\sigma_{\text{vm}} \approx 100\text{ MPa}$
//!    in the substrate) BEFORE the bead elements activate at $t_{\text{birth}} = 0.5\text{ s}$.
//!    At activation, quiet element birth captures the current Gauss-point total strain as the
//!    reference birth strain $\boldsymbol{\varepsilon}_{\text{birth}}$ and zeroes thermal/plastic
//!    strains, so every newly born bead element has zero elastic strain
//!    $\boldsymbol{\varepsilon}_e = \boldsymbol{\varepsilon}_{\text{tot}} - \boldsymbol{\varepsilon}_{\text{birth}} = \mathbf{0}$
//!    and therefore zero residual von Mises stress ($< 1\text{ Pa}$ vs $> 80\text{ MPa}$ in the
//!    pre-strained base plate) and zero plastic strain. An elevated isothermal birth check at
//!    $T_{\text{birth}} = 500\text{ K}$ (no mechanical pre-strain) likewise verifies zero spurious
//!    thermal-expansion stress at birth temperature.
//!
//! 2. **Deposited energy per unit weld length ($E' = \eta P / v$) and first-law energy closure:**
//!    - First verifies by 3D midpoint quadrature that `WeldHeatSource::goldak_density` integrates
//!      over the lower half-space $\zeta \le 0$ to the exact effective arc power $\eta P$ (Goldak,
//!      Chakravarti & Bibby 1984).
//!    - Then runs `WeldBirthSolver` on an adiabatic plate-with-bead along a straight Goldak pass
//!      of length $L = 0.036\text{ m}$ at travel speed $v = 0.012\text{ m/s}$, power $P = 1800\text{ W}$,
//!      and absorption efficiency $\eta = 0.80$ with quadrature normalization enabled. Verifies:
//!      $$E' = \frac{E_{\text{in}}}{L} = \frac{\eta P}{v} = 1.20 \times 10^5\text{ J/m},$$
//!      zero convective/radiative loss under adiabatic BCs, and first-law enthalpy closure
//!      $|E_{\text{in}} - E_{\text{loss}} - E_{\text{stored}}| / E_{\text{in}} < 10^{-3}$.
//!
//! # References
//! * P. Michaleris, "Modeling metal deposition in heat transfer analyses of additive manufacturing
//!   processes", *Finite Elements in Analysis and Design* 86:51–60, 2014.
//! * J. Goldak, A. Chakravarti, M. Bibby, "A new finite element model for welding heat sources",
//!   *Metallurgical Transactions B* 15B:299–305, 1984.

use crate::common::{measure, rel};
use omp::am::weld_birth::{
    WeldBirthSolver, WeldHeatSource, WeldMaterial, WeldMesh3d, WeldProcessConfig,
};

#[test]
fn weld_birth_is_stress_free_on_prestrained_substrate_and_at_birth_temperature() {
    let lx = 0.04;
    let ly = 0.03;
    let lz = 0.008;
    let mut mesh = WeldMesh3d::structured_hex8_plate_with_bead(lx, ly, lz, 4, 1, 1, 0.006, 0.003);
    let ne = mesh.elems.len();

    let mut bead_elems = Vec::new();
    let mut base_elems = Vec::new();
    for e in 0..ne {
        if mesh.elem_region[e] == 1 {
            mesh.elem_birth_time[e] = 0.5;
            bead_elems.push(e);
        } else {
            mesh.elem_birth_time[e] = 0.0;
            base_elems.push(e);
        }
    }
    assert!(!bead_elems.is_empty() && !base_elems.is_empty());

    // Pre-strain the base plate by eps_0 = 5e-4 along x (below yield: E * eps_0 ~ 102.5 MPa < 355 MPa)
    // by prescribing displacements only on base-plate x = 0 and x = lx faces (z <= 0).
    let eps0 = 5.0e-4;
    let mut fixed_dofs = Vec::new();
    for (nid, pt) in mesh.nodes.iter().enumerate() {
        if pt[2] > 1e-6 {
            continue; // leave raised bead top nodes free
        }
        if pt[0] <= 1e-9 {
            fixed_dofs.push((3 * nid, 0.0));
            if pt[1].abs() < 1e-9 && pt[2] <= -lz + 1e-6 {
                fixed_dofs.push((3 * nid + 1, 0.0));
                fixed_dofs.push((3 * nid + 2, 0.0));
            } else if pt[2] <= -lz + 1e-6 {
                fixed_dofs.push((3 * nid + 2, 0.0));
            }
        } else if (pt[0] - lx).abs() <= 1e-9 {
            fixed_dofs.push((3 * nid, eps0 * lx));
            if pt[2] <= -lz + 1e-6 {
                fixed_dofs.push((3 * nid + 2, 0.0));
            }
        }
    }

    let mut mat = WeldMaterial::structural_steel_s355();
    mat.emissivity = 0.0;

    let zero_source = WeldHeatSource::straight_goldak(
        [0.0, 0.0, 0.0],
        [lx, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        0.04,
        0.0,
        1.0,
        0.004,
        0.008,
        0.004,
        0.004,
    );

    let cfg = WeldProcessConfig {
        t_init_k: 293.15,
        t_ambient_k: 293.15,
        h_conv_w_m2k: 0.0,
        bottom_fixture_conv: None,
        t_end_s: 1.0,
        dt_s: 0.25,
        fixed_dofs,
        fixed_temps: Vec::new(),
        max_newton_iters: 20,
        mech_rel_tol: 1.0e-8,
        store_snapshots: true,
    };

    let res = WeldBirthSolver::new(mesh.clone(), mat.clone(), zero_source.clone(), cfg)
        .solve()
        .expect("pre-strained stress-free birth solve");

    // Verify bead was inactive at step 1 (t = 0.25 s) and active at step 2+ (t >= 0.50 s).
    assert!(res.snapshots.len() >= 4, "expected >= 4 snapshots, got {}", res.snapshots.len());
    for &e in &bead_elems {
        assert!(!res.snapshots[0].active_elems[e], "bead elem {e} should be inactive at t = 0.25 s");
        assert!(res.snapshots[1].active_elems[e], "bead elem {e} should activate at t = 0.50 s");
    }

    // Base plate carries E * eps0 ~ 102.5 MPa elastic tensile stress. The end faces prescribe only u_x (lateral
    // contraction is free, bar a single pinned node), so the state is uniaxial stress, sigma_xx = E eps0 and
    // vm = sigma_xx, and the later birth of stress-free bead elements adds no load. The state is exact for
    // the linear elements (observed deviation +8e-11 relative), so 1e-6 leaves round-off and solver-tolerance
    // margin; it replaces the earlier +-20 % band.
    let base_mean_vm: f64 =
        base_elems.iter().map(|&e| res.vm_stress_elem_pa[e]).sum::<f64>() / base_elems.len() as f64;
    let e_room = mat.young(293.15);
    measure("base_prestress_vm", base_mean_vm, e_room * eps0);
    assert!(
        (base_mean_vm / (e_room * eps0) - 1.0).abs() < 1e-6,
        "expected base plate pre-stress near E*eps0 = {:.2} MPa, got {:.2} MPa",
        1e-6 * e_room * eps0,
        1e-6 * base_mean_vm
    );

    // Every newly born bead element must be stress-free (relative to 100 MPa base pre-stress) and have zero plastic strain.
    for &e in &bead_elems {
        assert!(
            res.vm_stress_elem_pa[e] < 1.0e-6 * base_mean_vm,
            "bead elem {e} was not stress-free at birth: vm = {:.3e} Pa (base mean = {:.3e} Pa)",
            res.vm_stress_elem_pa[e],
            base_mean_vm
        );
        assert!(
            res.pbar_elem[e] < 1.0e-12,
            "bead elem {e} accumulated spurious plastic strain at birth: pbar = {:.3e}",
            res.pbar_elem[e]
        );
    }

    // Elevated isothermal birth temperature (500 K, no mechanical pre-strain): zero residual
    // thermal strain/stress when born at uniform T_birth = T_init = 500 K.
    let mut fixed_iso = Vec::new();
    for (nid, pt) in mesh.nodes.iter().enumerate() {
        if pt[0] <= 1e-9 && pt[2] <= 1e-6 {
            fixed_iso.push((3 * nid, 0.0));
            fixed_iso.push((3 * nid + 1, 0.0));
            fixed_iso.push((3 * nid + 2, 0.0));
        }
    }
    let cfg_iso = WeldProcessConfig {
        t_init_k: 500.0,
        t_ambient_k: 500.0,
        h_conv_w_m2k: 0.0,
        bottom_fixture_conv: None,
        t_end_s: 1.0,
        dt_s: 0.25,
        fixed_dofs: fixed_iso,
        fixed_temps: Vec::new(),
        max_newton_iters: 20,
        mech_rel_tol: 1.0e-8,
        store_snapshots: false,
    };
    let res_iso = WeldBirthSolver::new(mesh, mat, zero_source, cfg_iso)
        .solve()
        .expect("isothermal elevated-temperature birth solve");
    assert!(
        res_iso.max_vm_stress_pa < 1.0,
        "expected zero stress for isothermal birth at 500 K, got {:.3e} Pa",
        res_iso.max_vm_stress_pa
    );
    assert!(
        res_iso.max_distortion_m < 1.0e-12,
        "expected zero distortion for isothermal birth at 500 K, got {:.3e} m",
        res_iso.max_distortion_m
    );
}

#[test]
fn weld_birth_deposited_energy_per_unit_length_matches_eta_p_over_v() {
    let power_w = 1800.0;
    let eta = 0.80;
    let speed_m_s = 0.012;
    let x0 = 0.012;
    let x1 = 0.048;
    let path_len = x1 - x0; // 0.036 m
    let t_weld = path_len / speed_m_s; // 3.0 s
    let expected_e_per_len = eta * power_w / speed_m_s; // 1.20e5 J/m

    let mut source = WeldHeatSource::straight_goldak(
        [x0, 0.0, 0.0],
        [x1, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        speed_m_s,
        power_w,
        eta,
        0.004,
        0.008,
        0.005,
        0.005,
    );

    // 1. Verify Goldak analytical double-ellipsoid volumetric normalization over the lower
    //    half-space (zeta <= 0): integral q_v dV = eta * P.
    let torch = source.evaluate_at(0.5 * t_weld);
    let (nx_q, ny_q, nz_q) = (40usize, 32usize, 20usize);
    let (lx_q, ly_q, lz_q) = (0.040, 0.032, 0.020);
    let (dx_q, dy_q, dz_q) = (lx_q / nx_q as f64, ly_q / ny_q as f64, lz_q / nz_q as f64);
    let mut q_int = 0.0;
    for ix in 0..nx_q {
        let xi = -0.024 + (ix as f64 + 0.5) * dx_q;
        for iy in 0..ny_q {
            let et = -0.5 * ly_q + (iy as f64 + 0.5) * dy_q;
            for iz in 0..nz_q {
                let ze = -lz_q + (iz as f64 + 0.5) * dz_q;
                let pt = [torch.pos_m[0] + xi, torch.pos_m[1] + et, torch.pos_m[2] + ze];
                q_int += source.goldak_density(&torch, pt) * dx_q * dy_q * dz_q;
            }
        }
    }
    let q_eff = eta * power_w;
    assert!(
        rel(q_int, q_eff) < 2.0e-3,
        "Goldak half-space integral {q_int:.3} W vs eta*P = {q_eff:.3} W (rel = {:.3e})",
        rel(q_int, q_eff)
    );

    // 2. Full staggered element-birth solve with adiabatic surfaces and volumetric quadrature
    //    normalization: total deposited energy per unit length equals eta * P / v and first-law
    //    enthalpy balance closes cleanly.
    let solve_pass = |source: WeldHeatSource| {
        let mut mesh = WeldMesh3d::structured_hex8_plate_with_bead(0.06, 0.04, 0.012, 10, 2, 1, 0.008, 0.002);
        let regions = mesh.elem_region.clone();
        mesh.assign_birth_times_from_path(&source, 0.008, |e, _| regions[e] == 1);

        let mut fixed_dofs = Vec::new();
        for (nid, pt) in mesh.nodes.iter().enumerate() {
            if pt[0] <= 1e-9 && pt[2] <= 1e-6 {
                fixed_dofs.push((3 * nid, 0.0));
                fixed_dofs.push((3 * nid + 1, 0.0));
                fixed_dofs.push((3 * nid + 2, 0.0));
            }
        }

        let mut mat = WeldMaterial::structural_steel_s355();
        mat.emissivity = 0.0; // adiabatic surface

        let cfg = WeldProcessConfig {
            t_init_k: 293.15,
            t_ambient_k: 293.15,
            h_conv_w_m2k: 0.0, // adiabatic surface
            bottom_fixture_conv: None,
            t_end_s: t_weld,
            dt_s: 0.20, // 15 steps covering [0, 3.0] s exactly
            fixed_dofs,
            fixed_temps: Vec::new(),
            max_newton_iters: 20,
            mech_rel_tol: 1.0e-6,
            store_snapshots: false,
        };

        WeldBirthSolver::new(mesh, mat, source, cfg).solve().expect("weld energy deposition solve")
    };

    // The pass is run with the quadrature normalisation on. Without it, the Gauss-point sampling of the density on this
    // mesh (elements 6 x 20 x 12 mm against Goldak axes of 4 to 8 mm and a standard deviation of about 2 mm in the
    // transverse directions) deposits 205.4 kJ/m instead of 120 kJ/m (+71 %, measured), which is why the
    // normalisation exists; the density itself is checked mesh-independently by the half-space quadrature above.
    source.normalize_volumetric = true;
    let res = solve_pass(source);

    assert!(
        rel(res.path_length_m, path_len) < 1e-12,
        "path_length_m = {:.6} vs expected {path_len:.6}",
        res.path_length_m
    );
    let e_per_len = res.energy_input_j / res.path_length_m;
    assert!(
        rel(e_per_len, expected_e_per_len) < 1e-6,
        "deposited energy per unit length = {e_per_len:.3} J/m vs eta*P/v = {expected_e_per_len:.3} J/m (rel = {:.3e})",
        rel(e_per_len, expected_e_per_len)
    );
    assert!(
        res.energy_loss_j.abs() < 1e-9,
        "expected zero heat loss under adiabatic BCs, got {:.3e} J",
        res.energy_loss_j
    );
    assert!(
        res.energy_balance_rel_err < 1e-3,
        "thermal first-law balance residual {:.3e} >= 1e-3 (E_in={:.2} J, E_stored={:.2} J)",
        res.energy_balance_rel_err,
        res.energy_input_j,
        res.energy_stored_j
    );
    assert!(
        rel(res.energy_stored_j, eta * power_w * t_weld) < 1e-3,
        "stored enthalpy {:.2} J vs eta*P*t = {:.2} J (rel = {:.3e})",
        res.energy_stored_j,
        eta * power_w * t_weld,
        rel(res.energy_stored_j, eta * power_w * t_weld)
    );
}
