//! Cavitation behind a sharp-edged orifice (`omp::pde::fvm::cavitation`, one-way coupled on the
//! single-phase solution of `omp::pde::fvm::FlowSolver`): vapour appears once the cavitation number
//! σ = (p_out − p_v)/(½ ρ U_t²) drops below the inception value σ_i = −C_p,min (the pressure
//! minimum of the vena contracta reaches p_v), and the vapour volume grows as σ decreases.
//!
//! Half channel (symmetry at y = 0) of half-height 10 mm and length 100 mm, orifice plate 2 mm thick
//! at x = 30 mm leaving a 4 mm opening (area ratio 0.4), water (998 kg/m³, ν = 10⁻⁴ m²/s so that
//! Re = U 2H/ν = 100 with U = 0.5 m/s: steady laminar jet), throat velocity U_t = 1.25 m/s.
//! The vapour fraction is transported with the Schnerr–Sauer model (n_b = 10¹³ 1/m³, R = 1 μm, evaporation coefficient 1, condensation coefficient 0.2) on the frozen
//! flow until it is steady. One-way coupling holds while the vapour does not displace the flow;
//! the check is qualitative (the cavitation-number trend of orifice experiments, e.g. Nurick 1976,
//! J. Fluids Eng. 98:681): no vapour at σ = 1.2 σ_i, a monotonically growing vapour volume at
//! σ = 0.8, 0.6, 0.4 σ_i.

use omp::pde::fvm::cavitation::{CavFluid, CavModel, MixtureCavitation};
use omp::pde::fvm::mesh::{V3, structured_2d};
use omp::pde::fvm::ops::Bc;
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal};

#[test]
fn fvm_cavitation_orifice_trend() {
    let (l, h, ho, x0, t) = (0.1, 0.01, 0.004, 0.03, 0.002);
    let (nx, ny) = (100, 20);
    let xs: Vec<f64> = (0..=nx).map(|i| l * i as f64 / nx as f64).collect();
    let ys: Vec<f64> = (0..=ny).map(|j| h * j as f64 / ny as f64).collect();
    let e = 1e-9;
    let keep = |i: usize, j: usize| {
        let xc = 0.5 * (xs[i] + xs[i + 1]);
        let yc = 0.5 * (ys[j] + ys[j + 1]);
        !(xc > x0 && xc < x0 + t && yc > ho)
    };
    let mesh = structured_2d(&xs, &ys, 1.0, &keep)
        .build(
            &|c: V3, _n: V3| {
                if c[0] < e {
                    "inlet".into()
                } else if c[0] > l - e {
                    "outlet".into()
                } else if c[1] < e {
                    "symmetry".into()
                } else {
                    "wall".into()
                }
            },
            &[],
        )
        .unwrap();
    let u0 = 0.5;
    let rho = 998.0;
    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "inlet" => PatchBc::Inlet { u: vec![[u0, 0.0, 0.0]; p.size], k: 0.0, omega: 1.0, t: 0.0 },
            "outlet" => PatchBc::Outlet { p: 0.0 },
            "symmetry" => PatchBc::Symmetry,
            _ => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
        })
        .collect();
    let set = Settings { rho, mu: 1e-4 * rho, ..Settings::default() };
    let mut s =
        FlowSolver::new(mesh, set, bcs, Init { u: [u0, 0.0, 0.0], p: 0.0, k: 0.0, omega: 1.0, t: 0.0 }).unwrap();
    let (it, conv) = s.solve_steady(4000, 1e-6, &mut |_, _| true);
    assert!(conv, "flow not converged after {it} iterations");
    let p = s.pressure();
    let p_min = p.iter().copied().fold(f64::INFINITY, f64::min);
    let ut = u0 * h / ho;
    let q = 0.5 * rho * ut * ut;
    let sigma_i = -p_min / q;
    println!("{it} iterations; p_min = {p_min:.1} Pa (relative to the outlet), σ_i = {sigma_i:.3}");
    assert!(sigma_i > 0.0, "no pressure minimum below the outlet pressure");

    let fl = CavFluid { rho_l: rho, rho_v: 0.0173, p_v: 2339.0 };
    let mesh = &s.mesh;
    let pin = mesh.patch("inlet").unwrap();
    let bc: Vec<Bc> = (0..mesh.n_boundary())
        .map(|i| {
            if mesh.patches[pin].faces().contains(&(mesh.n_internal + i)) { Bc::Value(0.0) } else { Bc::Gradient(0.0) }
        })
        .collect();
    let mut vols = Vec::new();
    for f in [1.2, 0.8, 0.6, 0.4] {
        let p_out = fl.p_v + f * sigma_i * q;
        let pa: Vec<f64> = p.iter().map(|v| v + p_out).collect();
        let mut m = MixtureCavitation::new(mesh, CavModel::schnerr_sauer(), fl, 0.0).unwrap();
        for _ in 0..400 {
            m.step(mesh, &s.f.phi, &pa, &bc, 1e-3).unwrap();
        }
        let v = m.vapour_volume(mesh);
        let amax = m.alpha.iter().copied().fold(0.0, f64::max);
        println!("σ/σ_i = {f}: vapour volume {v:.4e} m³ (per m depth), max α {amax:.4}");
        vols.push(v);
    }
    assert_eq!(vols[0], 0.0, "vapour above the inception cavitation number");
    assert!(
        vols[1] > 0.0 && vols[2] > vols[1] && vols[3] > vols[2],
        "vapour volume must grow as σ decreases: {vols:?}"
    );
}
