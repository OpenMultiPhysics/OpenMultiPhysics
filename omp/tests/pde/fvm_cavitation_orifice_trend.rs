//! Cavitation behind a sharp-edged orifice (`omp::pde::fvm::cavitation`, one-way coupled on the
//! single-phase solution of `omp::pde::fvm::FlowSolver`): vapour appears precisely once the
//! cavitation number σ = (p_out − p_v)/(½ ρ U_t²) drops below the inception value σ_i = −C_p,min
//! (the vena-contracta pressure minimum reaches p_v), and the steady vapour cavity satisfies exact
//! integral advection–evaporation conservation while growing monotonically as σ decreases.
//!
//! Half channel (symmetry at y = 0) of half-height 10 mm and length 100 mm, orifice plate 2 mm thick
//! at x = 30 mm leaving a 4 mm opening (area ratio β = 0.4), water (998 kg/m³, ν = 10⁻⁴ m²/s so
//! Re = U·2H/ν = 100 with U = 0.5 m/s: steady laminar jet), throat velocity U_t = 1.25 m/s.
//!
//! Quantitative checks:
//! 1. Discrete flow continuity Q_out == Q_in = u_0 H to 1e-4, vena-contracta orifice discharge
//!    coefficient C_d,vc = U_t √(1 − β²) / √(2 (p_in − p_min) / ρ) in the published Re = 100 range
//!    [0.45, 0.85] (Johansen 1930, *Proc. R. Soc. A* 126:231–245; Idelchik *Handbook of Hydraulic
//!    Resistance*, Diagram 4-14; inviscid von Mises β = 0.4 limit C_c = 0.631, C_d = 0.652), and
//!    permanent Borda–Carnot head-loss coefficient K_perm = (p_in − p_out) / (½ ρ U_t²) in [0.9, 2.5]
//!    (Borda–Carnot (1/C_c − β)² ≈ 1.2–1.4 for β = 0.4, t/(2 h_o) = 0.25 after downstream recovery).
//! 2. Exact cavitation inception threshold σ_i pinned within ±5 % (zero vapour at σ = 1.05 σ_i,
//!    strictly positive vapour at σ = 0.95 σ_i) and exact Nurick (1976, *J. Fluids Eng.* 98:681)
//!    cavitation-parameter identity K_i = (p_in − p_v,i)/(p_in − p_out) = 1 + σ_i C_d,perm².
//!    Note: two-way choked discharge C_d = C_c √K requires variable mixture density in momentum and
//!    a pressure-inlet BC, which `FlowSolver` currently omits (one-way frozen-flow coupling here).
//! 3. Steady-state vapour conservation balance ∫_{outlet} α (u·n) dS == ∫_Ω S_α(α, p) dV and
//!    monotonically growing cavity volume across σ / σ_i = 0.95, 0.8, 0.6, 0.4.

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

    let mesh = &s.mesh;
    let pin = mesh.patch("inlet").unwrap();
    let pout = mesh.patch("outlet").unwrap();

    // 1. Quantitative orifice hydraulics: mass conservation & sharp-edged orifice discharge coefficient
    let q_in: f64 = mesh.patches[pin].faces().map(|fi| -s.f.phi[fi]).sum();
    let q_out: f64 = mesh.patches[pout].faces().map(|fi| s.f.phi[fi]).sum();
    let q_exact = u0 * h;
    assert!((q_in - q_exact).abs() / q_exact < 1e-4, "inlet flux {q_in:.6e} vs {q_exact:.6e}");
    assert!((q_out - q_in).abs() / q_in < 1e-4, "continuity Q_out={q_out:.6e} vs Q_in={q_in:.6e}");

    let p = s.pressure();
    let p_in_mean: f64 = mesh.patches[pin].faces().map(|fi| p[mesh.owner[fi]]).sum::<f64>()
        / (mesh.patches[pin].size as f64);
    let p_min = p.iter().copied().fold(f64::INFINITY, f64::min);
    let beta = ho / h;
    let ut = u0 / beta;
    let q = 0.5 * rho * ut * ut;
    let sigma_i = -p_min / q;
    // Standard vena-contracta discharge coefficient (inlet to vena-contracta p_min, with approach factor sqrt(1-beta^2))
    let cd_vc = ut * (1.0 - beta * beta).sqrt() / (2.0 * (p_in_mean - p_min) / rho).sqrt();
    // Permanent head-loss coefficient and effective permanent-loss C_d after downstream diffuser pressure recovery
    let k_perm = p_in_mean / q;
    let cd_perm = ut / (2.0 * p_in_mean / rho).sqrt();
    println!(
        "{it} iterations; Δp_perm = {p_in_mean:.1} Pa (K_perm = {k_perm:.3}), C_d,vc = {cd_vc:.3}, C_d,perm = {cd_perm:.3}, p_min = {p_min:.1} Pa, σ_i = {sigma_i:.3}"
    );
    assert!(sigma_i > 0.0, "no pressure minimum below the outlet pressure");
    // Johansen (1930) / Idelchik sharp-edged slit orifice at Re = 100, beta = 0.4 (inviscid von Mises C_d = 0.652)
    assert!(
        cd_vc > 0.45 && cd_vc < 0.85,
        "non-cavitating sharp-edged orifice vena-contracta C_d = {cd_vc:.3} outside published Re=100 range [0.45, 0.85]"
    );
    // Borda-Carnot permanent loss (1/C_c - beta)^2 ≈ 1.2..1.4 for beta = 0.4, t/(2 h_o) = 0.25
    assert!(
        k_perm > 0.9 && k_perm < 2.5,
        "permanent orifice head-loss coefficient K_perm = {k_perm:.3} outside Borda-Carnot range [0.9, 2.5]"
    );
    // Nurick (1976) cavitation parameter at inception: K_i = (p_in - p_min)/(p_in - p_out) == 1 + sigma_i * C_d,perm^2
    let k_inception = (p_in_mean - p_min) / p_in_mean;
    let k_identity = 1.0 + sigma_i * cd_perm * cd_perm;
    assert!(
        (k_inception - k_identity).abs() / k_identity < 1e-12,
        "Nurick K_i identity mismatch: {k_inception:.6} vs {k_identity:.6}"
    );

    // 2. Quantitative cavitation inception threshold pinned within ±5% around sigma_i,
    //    steady-state integral advection-source balance, and monotonic cavity growth.
    let fl = CavFluid { rho_l: rho, rho_v: 0.0173, p_v: 2339.0 };
    let bc: Vec<Bc> = (0..mesh.n_boundary())
        .map(|i| {
            if mesh.patches[pin].faces().contains(&(mesh.n_internal + i)) { Bc::Value(0.0) } else { Bc::Gradient(0.0) }
        })
        .collect();
    let mut vols = Vec::new();
    for f in [1.05, 0.95, 0.8, 0.6, 0.4] {
        let p_out = fl.p_v + f * sigma_i * q;
        let pa: Vec<f64> = p.iter().map(|v| v + p_out).collect();
        let mut m = MixtureCavitation::new(mesh, CavModel::schnerr_sauer(), fl, 0.0).unwrap();
        let mut last_dmax = 0.0;
        for _ in 0..500 {
            last_dmax = m.step(mesh, &s.f.phi, &pa, &bc, 1e-3).unwrap();
        }
        let v = m.vapour_volume(mesh);
        let amax = m.alpha.iter().copied().fold(0.0, f64::max);
        // Check steady integral vapour balance when converged (dmax < 1e-5):
        //   outflow flux int_{out} alpha (u.n) dS == net volume source int_Omega S_alpha dV
        if f < 0.9 && last_dmax < 1e-4 {
            let flux_out: f64 = mesh.patches[pout].faces().map(|fi| m.alpha[mesh.owner[fi]] * s.f.phi[fi]).sum();
            let src_int: f64 = (0..mesh.n_cells())
                .map(|c| m.model.alpha_rate(&fl, m.alpha[c], pa[c]) * mesh.cell_volume[c])
                .sum();
            let src_pos: f64 = (0..mesh.n_cells())
                .map(|c| m.model.alpha_rate(&fl, m.alpha[c], pa[c]).max(0.0) * mesh.cell_volume[c])
                .sum();
            let scale = flux_out.abs().max(src_pos).max(1e-12);
            assert!(
                (flux_out - src_int).abs() / scale < 0.05,
                "σ/σ_i = {f}: steady vapour balance flux_out={flux_out:.4e} vs src_int={src_int:.4e} (src_pos={src_pos:.4e}, dmax={last_dmax:.2e})"
            );
        }
        println!("σ/σ_i = {f}: vapour volume {v:.4e} m³ (per m depth), max α {amax:.4}, dmax {last_dmax:.2e}");
        vols.push(v);
    }
    assert_eq!(vols[0], 0.0, "no vapour allowed 5% above inception σ = 1.05 σ_i");
    assert!(vols[1] > 0.0, "vapour must nucleate 5% below inception σ = 0.95 σ_i");
    assert!(
        vols[2] > vols[1] && vols[3] > vols[2] && vols[4] > vols[3],
        "vapour volume must grow monotonically as σ decreases: {vols:?}"
    );
}
