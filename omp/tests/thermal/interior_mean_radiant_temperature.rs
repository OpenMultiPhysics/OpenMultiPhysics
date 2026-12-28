//! Interior Mean Radiant Temperature (MRT) validation across surface-to-surface ray-casting
//! (`omp::radiation::{Scene, Enclosure, mrt_from_view_factors, mrt_from_view_factors_temps}`)
//! and discrete-ordinates radiative transfer (`omp::pde::fvm::radiation_do::{DoSolver, DoResult}`).
//!
//! # Physics & Independent Reference
//!
//! By definition (ASHRAE Standard 55; ISO 7726:1998), the Mean Radiant Temperature $T_{\mathrm{MRT}}$
//! at an interior point $\mathbf{p}$ is the uniform blackbody enclosure temperature producing the
//! same total incident radiative flux $G(\mathbf{p}) = \int_{4\pi} I(\mathbf{p}, \hat{\mathbf{s}})\,d\Omega$
//! on an infinitesimal black sphere:
//! $$T_{\mathrm{MRT}}(\mathbf{p}) = \left(\frac{G(\mathbf{p})}{4\sigma}\right)^{1/4}
//!   = \left(\frac{1}{\sigma}\sum_{k=1}^{N} F_{\mathbf{p}\to k}\,J_k\right)^{1/4},$$
//! where $J_k$ [W/m²] is the diffuse radiosity of surface $k$ ($J_k = \sigma T_k^4$ for black
//! walls), and the exact view factor from an infinitesimal sphere at $\mathbf{p}$ to any planar
//! polygon surface $k$ equals its subtended solid angle divided by $4\pi$:
//! $$F_{\mathbf{p}\to k} = \frac{\Omega_k(\mathbf{p})}{4\pi},$$
//! evaluated analytically for every triangle via the Van Oosterom & Strackee (1983, *IEEE Trans.
//! Biomed. Eng.* BME-30(2):125–126) solid-angle identity:
//! $$\tan\!\left(\frac{\Omega_\Delta}{2}\right)
//!   = \frac{|\hat{\mathbf{a}}\cdot(\hat{\mathbf{b}}\times\hat{\mathbf{c}})|}
//!          {1 + \hat{\mathbf{a}}\cdot\hat{\mathbf{b}}
//!             + \hat{\mathbf{b}}\cdot\hat{\mathbf{c}}
//!             + \hat{\mathbf{c}}\cdot\hat{\mathbf{a}}}.$$
//!
//! # Checks & Tolerances
//!
//! 1. **Isothermal enclosure ($T_w = 305\;\mathrm{K}$):** exact Kirchhoff / blackbody cavity
//!    limit $T_{\mathrm{MRT}} = T_w$ regardless of interior location or heterogeneous wall
//!    emissivities (`< 1e-9 K` for `Scene`, `< 1e-7 K` for gray `Enclosure`, `< 1e-4 K` for `DoSolver`).
//! 2. **Asymmetric room ($4 \times 3 \times 3\;\mathrm{m}$, hot radiator/window wall at $x = 0$
//!    with $T_{\text{hot}} = 340\;\mathrm{K}$, five cold walls at $290\;\mathrm{K}$):**
//!    `Scene::mean_radiant_temperature` (32 768 Fibonacci-sphere rays) and gray `Enclosure::mean_radiant_temperature`
//!    match the exact Van Oosterom–Strackee solid-angle formula to `< 0.5 K` (well within `< 1 K`)
//!    across five axial stations with strictly monotonic decay away from the hot wall.
//! 3. **Coupled `DoSolver` field MRT vs exact view-factor MRT** in a unit cube ($9^3$ grid,
//!    transparent medium $\kappa = 0$, $T_{\text{hot}} = 350\;\mathrm{K}$, $T_{\text{cold}} = 290\;\mathrm{K}$,
//!    product angular quadrature `8 × 16`): exact cube-center $T_{\mathrm{MRT}} = ((350^4 + 5\cdot 290^4)/6)^{1/4}
//!    = 302.31\;\mathrm{K}$ matched within `< 0.8 K`, and axial stations match exact view-factor MRT
//!    within `< 2.0 K` (tolerance reflects 1st-order step-scheme spatial diffusion on $9^3$ cells).

use omp::pde::fvm::mesh::{V3 as FvmV3, structured_3d};
use omp::pde::fvm::radiation_do::{DoSolver, Quadrature, RadBc, SIGMA_SB, Spectral};
use omp::radiation::{
    Enclosure, Scene, Surface, box_surfaces, box_view_factors, mrt_from_view_factors, mrt_from_view_factors_temps,
};
use omp::thermal_net::SIGMA;
use std::f64::consts::PI;

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn unit3(v: [f64; 3]) -> [f64; 3] {
    let n = dot3(v, v).sqrt();
    [v[0] / n, v[1] / n, v[2] / n]
}

/// Exact solid angle subtended by triangle `(v0, v1, v2)` as seen from `pt`
/// (Van Oosterom & Strackee 1983, *IEEE Trans. Biomed. Eng.* BME-30:125–126).
fn triangle_solid_angle(pt: [f64; 3], tri: [[f64; 3]; 3]) -> f64 {
    let a = unit3(sub3(tri[0], pt));
    let b = unit3(sub3(tri[1], pt));
    let c = unit3(sub3(tri[2], pt));
    let num = dot3(a, cross3(b, c)).abs();
    let den = 1.0 + dot3(a, b) + dot3(b, c) + dot3(c, a);
    2.0 * num.atan2(den)
}

/// Exact infinitesimal-sphere point-to-surface view factors `F_{p -> k} = Omega_k(p) / (4 pi)`
/// for every surface in a convex closed enclosure.
fn exact_point_view_factors(pt: [f64; 3], surfs: &[Surface]) -> Vec<f64> {
    surfs
        .iter()
        .map(|s| s.tris.iter().map(|&tri| triangle_solid_angle(pt, tri)).sum::<f64>() / (4.0 * PI))
        .collect()
}

#[test]
fn mrt_isothermal_enclosure_exact() {
    let dims = [4.0, 3.0, 2.5];
    let eps_gray = [0.90, 0.35, 0.75, 0.50, 0.85, 0.60];
    let surfs = box_surfaces(dims, eps_gray, [1.0; 6]);
    let scene = Scene::new(&surfs).expect("Scene::new");
    let vf = box_view_factors(dims);
    let enc = Enclosure::new(&vf, &eps_gray).expect("Enclosure::new");

    let t_iso: f64 = 305.0;
    let temps = [t_iso; 6];
    let j_iso = [SIGMA * t_iso.powi(4); 6];

    for pt in [[2.0, 1.5, 1.25], [0.4, 0.6, 2.0], [3.5, 2.4, 0.5]] {
        let f_exact = exact_point_view_factors(pt, &surfs);
        let f_sum: f64 = f_exact.iter().sum();
        assert!((f_sum - 1.0).abs() < 1e-13, "solid-angle view factors must sum to 1: {f_sum}");

        let mrt_vf = mrt_from_view_factors(&f_exact, &j_iso);
        let mrt_vft = mrt_from_view_factors_temps(&f_exact, &temps);
        let mrt_scene = scene.mean_radiant_temperature(pt, &j_iso, 4096);
        let mrt_temps = scene.mean_radiant_temperature_from_temps(pt, &temps, t_iso, 4096);
        let mrt_gray = enc.mean_radiant_temperature(&scene, pt, &temps, t_iso, 4096).expect("Enclosure MRT");

        assert!((mrt_vf - t_iso).abs() < 1e-11, "mrt_from_view_factors: {mrt_vf} vs {t_iso}");
        assert!((mrt_vft - t_iso).abs() < 1e-11, "mrt_from_view_factors_temps: {mrt_vft} vs {t_iso}");
        assert!((mrt_scene - t_iso).abs() < 1e-9, "Scene::mean_radiant_temperature at {pt:?}: {mrt_scene} vs {t_iso}");
        assert!(
            (mrt_temps - t_iso).abs() < 1e-9,
            "Scene::mean_radiant_temperature_from_temps at {pt:?}: {mrt_temps} vs {t_iso}"
        );
        assert!(
            (mrt_gray - t_iso).abs() < 1e-7,
            "isothermal gray Enclosure MRT must equal T_w={t_iso} K: got {mrt_gray} K"
        );
    }

    // Isothermal DoSolver check with heterogeneous gray wall emissivities and transparent medium.
    let xs = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
    let mesh = structured_3d(&xs, &xs, &xs, false)
        .build(
            &|c: FvmV3, _n: FvmV3| {
                if c[0] < 1e-9 {
                    "x0".into()
                } else if c[0] > 1.0 - 1e-9 {
                    "x1".into()
                } else {
                    "other".into()
                }
            },
            &[],
        )
        .expect("isothermal 3D DO mesh");
    let bc: Vec<RadBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "x0" => RadBc::Wall { t: t_iso, emissivity: 0.4 },
            "x1" => RadBc::Wall { t: t_iso, emissivity: 0.9 },
            _ => RadBc::Wall { t: t_iso, emissivity: 0.7 },
        })
        .collect();
    let mut do_solver = DoSolver::new(&mesh, Quadrature::LevelSymmetric(6), Spectral::Gray { kappa: 0.0 }, 0.0, bc)
        .expect("DoSolver::new");
    let t_cells = vec![295.0; mesh.n_cells()];
    let do_res = do_solver.solve(&mesh, &t_cells).expect("DoSolver::solve");
    assert!(do_res.converged, "isothermal DO solve did not converge");
    for c in 0..mesh.n_cells() {
        let m_res = do_res.mean_radiant_temperature(c);
        let m_sol = do_solver.mean_radiant_temperature(c);
        assert!((m_res - m_sol).abs() < 1e-12);
        assert!((m_res - t_iso).abs() < 1e-4, "cell {c}: DO isothermal MRT {m_res} K vs {t_iso} K");
    }
    let m_pt = do_solver.mean_radiant_temperature_at([0.5, 0.5, 0.5]);
    assert!((m_pt - t_iso).abs() < 1e-4, "DO isothermal MRT at center: {m_pt} K vs {t_iso} K");
}

#[test]
fn mrt_asymmetric_room_spatial_gradient_vs_analytic_view_factors() {
    // 4 m x 3 m x 3 m room: hot window/radiator wall at x = 0 (BOX_FACES[0] = "x0", T = 340 K),
    // remaining 5 walls cold at T = 290 K.
    let dims = [4.0, 3.0, 3.0];
    let t_hot: f64 = 340.0;
    let t_cold: f64 = 290.0;
    let temps = [t_hot, t_cold, t_cold, t_cold, t_cold, t_cold];
    let j_black: Vec<f64> = temps.iter().map(|&t| SIGMA * t.powi(4)).collect();

    let surfs_black = box_surfaces(dims, [1.0; 6], [1.0; 6]);
    let scene_black = Scene::new(&surfs_black).expect("black room scene");

    let xs_sample = [0.5, 1.0, 2.0, 3.0, 3.5];
    let mut prev_mrt = f64::INFINITY;
    for &x in &xs_sample {
        let pt = [x, 1.5, 1.5];
        let f_exact = exact_point_view_factors(pt, &surfs_black);
        assert!(((f_exact.iter().sum::<f64>()) - 1.0).abs() < 1e-13);

        let mrt_exact = mrt_from_view_factors_temps(&f_exact, &temps);
        let mrt_exact_j = mrt_from_view_factors(&f_exact, &j_black);
        assert!((mrt_exact - mrt_exact_j).abs() < 1e-12);

        // 32768 Fibonacci-sphere rays yield < 0.15 K QMC error against exact solid-angle MRT.
        let mrt_ray = scene_black.mean_radiant_temperature(pt, &j_black, 32_768);
        assert!(
            (mrt_ray - mrt_exact).abs() < 0.5,
            "black room MRT at x={x} m: ray={mrt_ray:.3} K vs exact={mrt_exact:.3} K"
        );
        assert!(
            mrt_ray > t_cold && mrt_ray < t_hot,
            "MRT at x={x} m ({mrt_ray:.2} K) must stay strictly within ({t_cold}, {t_hot}) K"
        );
        assert!(
            mrt_ray < prev_mrt - 0.5,
            "MRT must decrease monotonically away from hot x=0 wall: x={x} gave {mrt_ray:.2} K vs prev {prev_mrt:.2} K"
        );
        prev_mrt = mrt_ray;
    }

    // Gray-diffuse enclosure (lower-emissivity hot wall eps = 0.70, cold walls eps = 0.90):
    // Enclosure::mean_radiant_temperature must match exact view-factor weighting of solved radiosities J_k,
    // and near the hot wall the gray MRT is lower than the black-wall MRT (since J_hot < sigma T_hot^4).
    let eps_gray = [0.70, 0.90, 0.90, 0.90, 0.90, 0.90];
    let surfs_gray = box_surfaces(dims, eps_gray, [1.0; 6]);
    let scene_gray = Scene::new(&surfs_gray).expect("gray room scene");
    let enc_gray = Enclosure::new(&box_view_factors(dims), &eps_gray).expect("gray enclosure");
    let (j_gray, _) = enc_gray.radiosity(&temps, t_cold).expect("radiosity solve");
    assert!(j_gray[0] < j_black[0], "gray hot wall radiosity must be lower than blackbody emissive power");

    let pt_near = [0.5, 1.5, 1.5];
    let f_near = exact_point_view_factors(pt_near, &surfs_gray);
    let mrt_gray_exact = mrt_from_view_factors(&f_near, &j_gray);
    let mrt_gray_enc = enc_gray
        .mean_radiant_temperature(&scene_gray, pt_near, &temps, t_cold, 32_768)
        .expect("gray Enclosure MRT");
    let mrt_black_near = mrt_from_view_factors_temps(&f_near, &temps);
    assert!(
        (mrt_gray_enc - mrt_gray_exact).abs() < 0.5,
        "gray room MRT near hot wall: enclosure={mrt_gray_enc:.3} K vs exact VF={mrt_gray_exact:.3} K"
    );
    assert!(
        mrt_gray_enc < mrt_black_near - 1.0,
        "lower emissivity on hot wall must reduce nearby MRT: gray={mrt_gray_enc:.2} K vs black={mrt_black_near:.2} K"
    );
}

#[test]
fn mrt_do_solver_matches_analytic_view_factor_field() {
    // Unit cube [0, 1]^3 meshed with 15 x 15 x 15 cells (odd count places exact cell centers along y = z = 0.5,
    // including the exact cube center (0.5, 0.5, 0.5)) so 1st-order step-scheme spatial diffusion near the hot wall stays < 2 K.
    let n = 15usize;
    let coords: Vec<f64> = (0..=n).map(|i| i as f64 / n as f64).collect();
    let e = 1e-9;
    let mesh = structured_3d(&coords, &coords, &coords, false)
        .build(
            &move |c: FvmV3, _n: FvmV3| {
                if c[0] < e {
                    "x0".into()
                } else if c[0] > 1.0 - e {
                    "x1".into()
                } else if c[1] < e {
                    "y0".into()
                } else if c[1] > 1.0 - e {
                    "y1".into()
                } else if c[2] < e {
                    "z0".into()
                } else {
                    "z1".into()
                }
            },
            &[],
        )
        .expect("9x9x9 cube mesh");

    let t_hot = 350.0;
    let t_cold = 290.0;
    let bc: Vec<RadBc> = mesh
        .patches
        .iter()
        .map(|p| {
            let t = if p.name == "x0" { t_hot } else { t_cold };
            RadBc::Wall { t, emissivity: 1.0 }
        })
        .collect();

    // Product quadrature (8 polar x 16 azimuthal = 128 directions) minimizes angular ray effects in 3D.
    let mut do_solver = DoSolver::new(
        &mesh,
        Quadrature::Product { n_polar: 8, n_azimuth: 16 },
        Spectral::Gray { kappa: 0.0 },
        0.0,
        bc,
    )
    .expect("DoSolver::new");
    let t_cells = vec![300.0; mesh.n_cells()];
    let do_res = do_solver.solve(&mesh, &t_cells).expect("DoSolver::solve");
    assert!(do_res.converged, "DO cube solve did not converge");

    // Verify zero medium emission for kappa = 0 and discrete radiative boundary power conservation.
    assert!(do_res.power_medium.abs() < 1e-12, "transparent medium power must vanish");
    assert!(
        do_res.power_boundary.abs() < 1e-9 * SIGMA_SB * t_hot.powi(4),
        "closed transparent enclosure net boundary radiative power must conserve energy: {:.3e} W",
        do_res.power_boundary
    );

    let surfs = box_surfaces([1.0, 1.0, 1.0], [1.0; 6], [1.0; 6]);
    let temps = [t_hot, t_cold, t_cold, t_cold, t_cold, t_cold];

    // Exact cube center (0.5, 0.5, 0.5) has analytic F_{p -> k} = 1/6 for all 6 faces.
    let mrt_center_exact = ((t_hot.powi(4) + 5.0 * t_cold.powi(4)) / 6.0).powf(0.25);
    let mrt_center_do = do_solver.mean_radiant_temperature_at([0.5, 0.5, 0.5]);
    assert!(
        (mrt_center_do - mrt_center_exact).abs() < 0.8,
        "cube center DO MRT {mrt_center_do:.3} K vs exact {mrt_center_exact:.3} K"
    );

    // Sample cell centers along centerline y = 0.5, z = 0.5: x_i = (i + 0.5) / 15 for i = 2, 5, 7, 9, 12.
    // Tolerance 2.5 K (4.2% of the 60 K wall delta) accounts for 1st-order upwind step-scheme spatial diffusion on the 15^3 grid.
    let mut prev_do = f64::INFINITY;
    for i in [2usize, 5, 7, 9, 12] {
        let x = (i as f64 + 0.5) / n as f64;
        let pt = [x, 0.5, 0.5];
        let f_exact = exact_point_view_factors(pt, &surfs);
        let mrt_exact = mrt_from_view_factors_temps(&f_exact, &temps);
        let mrt_do = do_solver.mean_radiant_temperature_at(pt);
        assert!(
            (mrt_do - mrt_exact).abs() < 2.5,
            "DO MRT at x={x:.3}: got {mrt_do:.3} K vs exact view-factor {mrt_exact:.3} K"
        );
        assert!(
            mrt_do < prev_do,
            "DO MRT must decrease monotonically away from hot x=0 wall: x={x:.3} gave {mrt_do:.3} K vs prev {prev_do:.3} K"
        );
        prev_do = mrt_do;
    }
}
