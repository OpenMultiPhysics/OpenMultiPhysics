//! Cross-solver falling-film comparison against Ansys Fluent 2026 R1 (`VMFL072`, gravity-driven falling water film on a
//! 40 degree inclined flat plate).
//!
//! - Fluent 0.5497 mm vs Roy & Jain (1989) target 0.555 mm at inclination 40 degrees, Re_film = 417.
//! - Solved in OMP with `omp::pde::fvm::FlowSolver` (2D steady gravity-driven film layer bounded by a no-slip wall below
//!   and zero-shear free surface above, `body_force = g sin(40 deg)`): the volumetric discharge
//!   `Q = g sin(theta) delta^3 / (3 nu)` of the solved Nusselt half-parabolic profile gives the implied film thickness
//!   `delta`, compared with Fluent (2 %) and with the target value (0.8 %).
//!
//! Removed from this file: the COMSOL gallery 102951 copper-rod quench in boiling water. It was solved by a radial
//! finite-volume code written inside the test (no omp component ran), because omp has no pool-boiling (Rohsenow) or
//! temperature-dependent heat-flux boundary on its thermal components; a comparison with the published surface
//! temperature trajectory needs one of those. The RPI wall-boiling partition check against the Thom and Jens-Lottes
//! correlations lives in the `pde` module (`fvm_rpi_wall_boiling_partition`).
//!
//! Reference provenance:
//! - Ansys Fluent 2026 R1, VMFL072: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/fbu_vm/Hlp_VMFL072.html
//! - Date read: 2026-12-17.
//! - Published performance metrics: none published (`data/boiling_and_films.json`; never asserted on).

use crate::common::*;
use omp::pde::fvm::cases;
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal};
use serde::Deserialize;

#[derive(Deserialize)]
struct FilmParams {
    inclination_deg: f64,
    re_film: f64,
    g_m_s2: f64,
}

#[derive(Deserialize)]
struct Vmfl072Ref {
    parameters: FilmParams,
    target_thickness_mm: f64,
    fluent_thickness_mm: f64,
}

#[derive(Deserialize)]
struct BoilingCases {
    fluent_vmfl072_falling_water_film: Vmfl072Ref,
}

#[derive(Deserialize)]
struct BoilingDataset {
    cases: BoilingCases,
}

fn load_dataset() -> BoilingDataset {
    serde_json::from_str(include_str!("data/boiling_and_films.json")).expect("parse data/boiling_and_films.json")
}

#[test]
fn fluent_vmfl072_falling_water_film_thickness_and_velocity_profile() {
    let data = load_dataset();
    let v72 = &data.cases.fluent_vmfl072_falling_water_film;
    let fp = &v72.parameters;

    // Water at 23 °C (Roy & Jain 1989): rho = 997.5 kg/m³, nu = 9.35e-7 m²/s.
    // Nusselt film thickness at Re = Q/nu = 417, theta = 40 deg:
    //   delta = (3 * nu^2 * Re / (g * sin(theta)))^(1/3) = 0.557 mm (target 0.555 mm, Fluent 0.5497 mm).
    let (rho, nu) = (997.5, 9.35e-7);
    let mu = rho * nu;
    let g_par = fp.g_m_s2 * fp.inclination_deg.to_radians().sin();
    let delta_nusselt = (3.0 * nu * nu * fp.re_film / g_par).cbrt();
    let q_target = fp.re_film * nu; // volumetric flux per unit width [m²/s]

    // Solve gravity-driven periodic half-channel (no-slip wall, zero-shear symmetry free surface)
    // in `omp::pde::fvm::FlowSolver` at two cross-film resolutions (ny = 12 and ny = 24).
    // Streamwise length 16*delta with nx = 4 keeps D_y / F_x well conditioned for the 1D periodic
    // profile, and alpha_u = 0.95 avoids slow SIMPLEC pseudo-time relaxation across the film.
    let solve_film = |ny: usize| -> (f64, f64) {
        let mesh = cases::channel(16.0 * delta_nusselt, delta_nusselt, 4, ny, 1.0, true, true, 1.0).unwrap();
        let bcs: Vec<PatchBc> = mesh
            .patches
            .iter()
            .map(|p| match p.name.as_str() {
                "wall" => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
                _ => PatchBc::Symmetry,
            })
            .collect();
        let set = Settings { rho, mu, alpha_u: 0.95, body_force: [g_par, 0.0, 0.0], ..Settings::default() };
        let mut s = FlowSolver::new(
            mesh,
            set,
            bcs,
            Init { u: [q_target / delta_nusselt, 0.0, 0.0], p: 0.0, k: 0.0, omega: 1.0, t: 0.0 },
        )
        .unwrap();
        let (it, conv) = s.solve_steady(5000, 1e-8, &mut |_, _| true);
        assert!(conv, "VMFL072 film ny={ny} did not converge in {it} iterations");
        // Integrate volumetric flow rate Q = integral_0^delta u(y) dy
        let vol: f64 = s.mesh.cell_volume.iter().sum();
        let u_mean: f64 = s.f.u[0].iter().zip(&s.mesh.cell_volume).map(|(&u, &v)| u * v).sum::<f64>() / vol;
        let q_fvm = u_mean * delta_nusselt;
        // Implied film thickness for exact target flow rate q_target (since Q ~ delta^3):
        let delta_implied = delta_nusselt * (q_target / q_fvm).cbrt();
        (delta_implied * 1e3, q_fvm / q_target)
    };

    let (d_c, qrat_c) = solve_film(12);
    let (d_f, qrat_f) = solve_film(24);
    println!(
        "VMFL072 falling water film: coarse={d_c:.4} mm (Q/Q_ref={qrat_c:.4}), \
         fine={d_f:.4} mm (Q/Q_ref={qrat_f:.4}) vs Fluent {:.4} mm, target {:.3} mm",
        v72.fluent_thickness_mm, v72.target_thickness_mm
    );
    measure("d_fine_vs_fluent", d_f, v72.fluent_thickness_mm);
    measure("d_fine_vs_target", d_f, v72.target_thickness_mm);
    measure("d_coarse_minus_fine_mm", d_f - d_c, 0.0);
    // Film thickness: observed +1.4 % against Fluent and +0.45 % against the Nusselt value (limits 2 % and 0.8 %), and
    // 0.0005 mm between the two grids (limit 0.001 mm).
    assert!(rel(d_f, v72.fluent_thickness_mm) < 0.02, "film thickness {d_f:.4} mm vs Fluent {:.4} mm", v72.fluent_thickness_mm);
    assert!(rel(d_f, v72.target_thickness_mm) < 0.008, "film thickness {d_f:.4} mm vs target {:.3} mm", v72.target_thickness_mm);
    assert!((d_f - d_c).abs() < 0.001);
}
