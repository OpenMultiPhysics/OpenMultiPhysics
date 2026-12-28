//! Sharp-interface 2D two-phase Volume-of-Fluid (VOF) solver (`omp::pde::fvm::vof_two_phase`):
//! validation against Young–Laplace static capillary equilibrium, stratified hydrostatic balance,
//! and the rising-bubble benchmarks of Hysing et al. (2009, *Int. J. Numer. Methods Fluids*
//! 60(11):1259–1288, Tables III & IV).
//!
//! # Physics & Independent References
//!
//! 1. **Young–Laplace capillary jump & stratified hydrostatic balance:**
//!    A static circular 2D bubble of radius $R = 0.25\;\mathrm{m}$ in zero gravity with surface
//!    tension $\sigma = 24.5\;\mathrm{N/m}$ and constant curvature $\kappa = -1/R$ satisfies
//!    $\Delta p = p_{\text{in}} - p_{\text{out}} = \sigma / R = 98.0\;\mathrm{Pa}$ with zero
//!    spurious velocity (balanced-force CSF; François et al. 2006). A stratified heavy-over-light
//!    column under $g_y = -0.98\;\mathrm{m/s^2}$ satisfies $\partial p / \partial y = \rho(y) g_y$
//!    exactly across the density jump.
//!
//! 2. **Hysing et al. (2009) Case 1 (ellipsoidal bubble):**
//!    Domain $[0, 1] \times [0, 2]\;\mathrm{m}$, initial circular bubble centered at $(0.5, 0.5)$
//!    with $R = 0.25\;\mathrm{m}$ ($A_0 = \pi R^2 = 0.19635\;\mathrm{m^2}$), free-slip vertical
//!    walls, no-slip horizontal walls, $\rho_1 = 1000$, $\rho_2 = 100\;\mathrm{kg/m^3}$,
//!    $\mu_1 = 10$, $\mu_2 = 1\;\mathrm{Pa\cdot s}$, $\sigma = 24.5\;\mathrm{N/m}$,
//!    $g = (0, -0.98)\;\mathrm{m/s^2}$ ($\mathrm{Re} = 35$, $\mathrm{Eo} = 10$).
//!    Converged benchmark metrics over $t \in [0, 3]\;\mathrm{s}$ (Hysing et al. 2009, Table III):
//!    * Maximum rise velocity $V_{c,\max} \approx 0.2417\;\mathrm{m/s}$ at $t \approx 0.92\;\mathrm{s}$
//!    * Final centroid height $y_c(3) \approx 1.0813\;\mathrm{m}$
//!    * Minimum circularity $c_{\min} \approx 0.9013$ at $t \approx 1.90\;\mathrm{s}$
//!
//! 3. **Hysing et al. (2009) Case 2 (high density/viscosity ratio, skirted/dimpled bubble):**
//!    Same domain and initial bubble with $\rho_1/\rho_2 = 1000/1$, $\mu_1/\mu_2 = 10/0.1$,
//!    $\sigma = 1.96\;\mathrm{N/m}$ ($\mathrm{Re} = 35$, $\mathrm{Eo} = 125$).
//!    Converged benchmark metrics over $t \in [0, 3]\;\mathrm{s}$ (Hysing et al. 2009, Table IV,
//!    Groups 1–3):
//!    * First peak rise velocity $V_{c,\max,1} \approx 0.250\text{–}0.252\;\mathrm{m/s}$ near $t \approx 0.73\;\mathrm{s}$
//!    * Final centroid height $y_c(3) \approx 1.138\text{–}1.140\;\mathrm{m}$
//!    * Strong interface deformation: $c_{\min} \in [0.46, 0.69]$ on fine grids, strictly lower than Case 1.
//!
//! # Tolerances
//!
//! * Static balanced-force Young–Laplace jump and hydrostatic balance: `< 1e-9` (exact discrete balance).
//! * Bubble volume/mass conservation (conservative CICSAM + Zalesak FCT): `< 1e-10` relative,
//!   strict boundedness $\alpha \in [0, 1]$ to `1e-12`, and cell divergence `< 1e-7` s⁻¹.
//! * Benchmark rise velocity, centroid height, and circularity on the fast `32 × 64` grid
//!   ($D / \Delta x = 16$ cells across the bubble diameter, runtime < 5 s in release mode):
//!   10 % on Case 1 $V_{c,\max}$ and 8 % on $y_c(3)$; 15 % on Case 2 $V_{c,\max}$ and 10 % on
//!   $y_c(3)$ to account for coarse-grid CSF curvature smoothing and thin-skirt resolution at
//!   $\rho_1 / \rho_2 = 1000$.

use omp::pde::fvm::vof_two_phase::{TwoPhaseVofConfig, TwoPhaseVofSolver, VofWallBc};

#[test]
fn vof_young_laplace_and_hydrostatic_balance() {
    let r = 0.25;
    let sigma = 24.5;
    let mut cfg = TwoPhaseVofConfig::hysing_case1(32, 32);
    cfg.lx = 1.0;
    cfg.ly = 1.0;
    cfg.sigma = sigma;
    cfg.g = [0.0, 0.0];
    cfg.wall_bc = VofWallBc::NoSlip;

    let mut solver = TwoPhaseVofSolver::new(cfg).expect("TwoPhaseVofSolver::new");
    solver.init_circle(0.5, 0.5, r);
    solver
        .set_curvature_override(Some(vec![-1.0 / r; 32 * 32]))
        .expect("set_curvature_override");
    let max_res = solver.solve_static_pressure();
    assert!(
        max_res < 1e-9,
        "balanced-force CSF residual acceleration must vanish: got {max_res:.3e} m/s^2"
    );

    let (mut p_in, mut n_in, mut p_out, mut n_out) = (0.0, 0usize, 0.0, 0usize);
    for i in 0..32 {
        let x = (i as f64 + 0.5) / 32.0;
        for j in 0..32 {
            let y = (j as f64 + 0.5) / 32.0;
            let dist = (x - 0.5).hypot(y - 0.5);
            let p = solver.pressure()[i * 32 + j];
            if dist < 0.15 {
                p_in += p;
                n_in += 1;
            } else if dist > 0.35 {
                p_out += p;
                n_out += 1;
            }
        }
    }
    let dp = p_in / n_in as f64 - p_out / n_out as f64;
    let dp_exact = sigma / r;
    assert!(
        (dp - dp_exact).abs() / dp_exact < 1e-9,
        "Young-Laplace pressure jump mismatch: got {dp:.6} Pa vs exact {dp_exact:.6} Pa"
    );

    // Advance one small time step from static equilibrium and verify parasitic currents remain negligible.
    let step = solver.step(1e-4).expect("static equilibrium step");
    assert!(
        step.max_speed < 1e-9,
        "spurious parasitic velocity should vanish under exact curvature: max_speed = {:.3e} m/s",
        step.max_speed
    );

    // Stratified heavy-below-light column: exact hydrostatic pressure difference across y in [0, 1].
    let mut hcfg = TwoPhaseVofConfig::hysing_case1(16, 32);
    hcfg.lx = 1.0;
    hcfg.ly = 1.0;
    hcfg.sigma = 0.0;
    let mut hs = TwoPhaseVofSolver::new(hcfg).expect("hydrostatic solver");
    hs.init_alpha_fn(|_, y| if y < 0.5 { 1.0 } else { 0.0 });
    let hres = hs.solve_static_pressure();
    assert!(hres < 1e-9, "hydrostatic residual acceleration = {hres:.3e} m/s^2");
    // Bottom cell (j=0, y = 1/64) to top cell (j=31, y = 63/64):
    // dp = |g_y| * (rho1 * (0.5 - 1/64) + rho2 * (63/64 - 0.5)).
    let p_bot = hs.pressure()[0];
    let p_top = hs.pressure()[31];
    let dp_hydro_exact = 0.98 * (1000.0 * (0.5 - 1.0 / 64.0) + 100.0 * (63.0 / 64.0 - 0.5));
    assert!(
        ((p_bot - p_top) - dp_hydro_exact).abs() / dp_hydro_exact < 1e-9,
        "hydrostatic pressure head mismatch: got {:.6} Pa vs exact {dp_hydro_exact:.6} Pa",
        p_bot - p_top
    );
}

#[test]
fn vof_hysing_case1_ellipsoidal_rising_bubble() {
    let cfg = TwoPhaseVofConfig::hysing_case1(32, 64);
    let mut solver = TwoPhaseVofSolver::new(cfg).expect("Hysing Case 1 solver");
    let r0 = 0.25;
    solver.init_circle(0.5, 0.5, r0);

    let a_exact = std::f64::consts::PI * r0 * r0;
    let init_diag = solver.diagnostics(0.0);
    assert!(
        (init_diag.bubble_area - a_exact).abs() / a_exact < 0.005,
        "initial bubble area {:.6} vs pi R^2 = {a_exact:.6}",
        init_diag.bubble_area
    );

    // Advance to t = 3.0 s, sampling benchmark metrics every 0.1 s.
    let mut v_max = 0.0_f64;
    let mut t_vmax = 0.0_f64;
    let mut c_min = f64::INFINITY;
    let mut last = init_diag;
    for k in 1..=30 {
        let t_target = 0.1 * k as f64;
        last = solver.advance_to(t_target).expect("Case 1 advance_to");
        assert!(
            last.mass_error_rel < 1e-10,
            "t={t_target:.1}s: mass error {:.3e} exceeds conservative FCT bound",
            last.mass_error_rel
        );
        assert!(
            last.alpha_min >= -1e-12 && last.alpha_max <= 1.0 + 1e-12,
            "t={t_target:.1}s: alpha out of bounds [{:.3e}, {:.3e}]",
            last.alpha_min,
            last.alpha_max
        );
        assert!(
            last.max_divergence < 1e-7,
            "t={t_target:.1}s: velocity divergence {:.3e} 1/s too large",
            last.max_divergence
        );
        assert!(last.v_c > 0.0, "t={t_target:.1}s: bubble must rise (v_c = {:.4} m/s)", last.v_c);
        if last.v_c > v_max {
            v_max = last.v_c;
            t_vmax = last.time;
        }
        c_min = c_min.min(last.circularity);
    }

    // Horizontal symmetry preserved to numerical noise.
    assert!(
        (last.bubble_centroid[0] - 0.5).abs() < 2e-3,
        "Case 1 lateral drift: x_c = {:.5} m (expected 0.50000 m)",
        last.bubble_centroid[0]
    );

    // Hysing et al. (2009) Table III converged references:
    //   V_{c,max} = 0.2417 m/s (at t ~ 0.92 s), y_c(3.0) = 1.0813 m, c_min = 0.9013.
    // Tolerances (10% on V_{c,max}, 8% on y_c(3.0)) reflect 32x64 grid (16 cells across diameter).
    let v_ref = 0.2417;
    let yc_ref = 1.0813;
    assert!(
        (v_max - v_ref).abs() / v_ref < 0.10,
        "Case 1 peak rise velocity: got {v_max:.4} m/s (at t={t_vmax:.2}s) vs Hysing ref {v_ref:.4} m/s"
    );
    assert!(
        (0.55..=1.40).contains(&t_vmax),
        "Case 1 peak rise velocity time t={t_vmax:.2}s outside expected window [0.55, 1.40]s (ref 0.92s)"
    );
    assert!(
        (last.y_c - yc_ref).abs() / yc_ref < 0.08,
        "Case 1 final centroid height y_c(3.0) = {:.4} m vs Hysing ref {yc_ref:.4} m",
        last.y_c
    );
    assert!(
        c_min < 0.97 && c_min > 0.80,
        "Case 1 minimum circularity c_min = {c_min:.4} outside ellipsoidal range (0.80, 0.97) (ref 0.9013)"
    );
}

#[test]
fn vof_hysing_case2_high_density_ratio_bubble() {
    // High density/viscosity ratio: rho1/rho2 = 1000, mu1/mu2 = 100, Re = 35, Eo = 125.
    let cfg = TwoPhaseVofConfig::hysing_case2(32, 64);
    let mut solver = TwoPhaseVofSolver::new(cfg).expect("Hysing Case 2 solver");
    solver.init_circle(0.5, 0.5, 0.25);

    let mut v_max = 0.0_f64;
    let mut c_min = f64::INFINITY;
    let mut last = solver.diagnostics(0.0);
    for k in 1..=30 {
        let t_target = 0.1 * k as f64;
        last = solver.advance_to(t_target).expect("Case 2 advance_to");
        assert!(
            last.mass_error_rel < 1e-10,
            "Case 2 t={t_target:.1}s: mass error {:.3e} exceeds bound",
            last.mass_error_rel
        );
        assert!(
            last.alpha_min >= -1e-12 && last.alpha_max <= 1.0 + 1e-12,
            "Case 2 t={t_target:.1}s: alpha out of bounds [{:.3e}, {:.3e}]",
            last.alpha_min,
            last.alpha_max
        );
        assert!(
            last.max_divergence < 1e-7,
            "Case 2 t={t_target:.1}s: max divergence {:.3e} 1/s",
            last.max_divergence
        );
        assert!(last.v_c > 0.0, "Case 2 t={t_target:.1}s: bubble must rise (v_c = {:.4} m/s)", last.v_c);
        v_max = v_max.max(last.v_c);
        c_min = c_min.min(last.circularity);
    }

    // Hysing et al. (2009) Table IV converged references (Groups 1-3):
    //   V_{c,max,1} ~ 0.251 m/s, y_c(3.0) ~ 1.138 m, strong non-ellipsoidal deformation (c_min < 0.85).
    // Tolerances (15% on V_{c,max}, 10% on y_c(3.0)) reflect 32x64 grid resolution at Eo = 125, rho1/rho2 = 1000.
    let v_ref = 0.251;
    let yc_ref = 1.138;
    assert!(
        (v_max - v_ref).abs() / v_ref < 0.15,
        "Case 2 peak rise velocity: got {v_max:.4} m/s vs Hysing ref {v_ref:.4} m/s"
    );
    assert!(
        (last.y_c - yc_ref).abs() / yc_ref < 0.10,
        "Case 2 final centroid height y_c(3.0) = {:.4} m vs Hysing ref {yc_ref:.4} m",
        last.y_c
    );
    assert!(
        c_min < 0.85 && c_min > 0.25,
        "Case 2 minimum circularity c_min = {c_min:.4} must show strong deformation (< 0.85) without numerical breakdown"
    );
}
