//! Finite-volume solver (`omp::pde::fvm`) validation for:
//! 1. **Two-way coupled cavitating choked flow** in a 2D pressure-driven Venturi/orifice channel:
//!    sweeping downstream pressure $p_{\text{out}}$ downward across the saturation pressure $p_v$
//!    with `MixtureCavitation { two_way: true, barotropic: true, .. }` reproduces vapor nucleation in
//!    the throat, mixture-density reduction, and mass-flow choking/plateauing relative to the
//!    non-cavitating single-phase $\dot{m} \propto \sqrt{\Delta p}$ discharge law (Nurick 1976,
//!    *J. Fluids Eng.* 98(4):681–687; Brennen 1995, *Cavitation and Bubble Dynamics*).
//! 2. **Turbulent buoyancy production ($G_b$ in $k$–$\omega$ SST)**:
//!    * Differentially heated tall vertical cavity at $Ra_W \approx 0.86 \times 10^6$ (Betts &
//!      Bokhari 2000, *Int. J. Heat Fluid Flow* 21(6):675–683: $H = 2.18\;\mathrm{m}$,
//!      $W = 0.076\;\mathrm{m}$, $\Delta T = 19.6\;\mathrm{K}$, $Pr = 0.71$) checking hot/cold
//!      wall energy conservation, vertical core thermal stratification, upward/downward buoyant
//!      boundary layers, and turbulent heat-transfer enhancement ($Nu_W > 1$).
//!    * Direct SGDH buoyancy-sign verification in a turbulent shear channel comparing unstable
//!      bottom heating ($G_b > 0$), neutral ($\beta = 0$, $G_b = 0$), and stable top heating
//!      ($G_b < 0$), confirming $\bar{k}_{\text{unstable}} > \bar{k}_{\text{neutral}} >
//!      \bar{k}_{\text{stable}}$ and $\bar{\nu}_{t,\text{unstable}} > \bar{\nu}_{t,\text{neutral}} >
//!      \bar{\nu}_{t,\text{stable}}$ (Henkes, Van Der Vlugt & Hoogendoorn 1991, *Int. J. Heat
//!      Mass Transfer* 34(2):377–388).
//! 3. **Local Mean Age of Fluid ($S = 1$ passive scalar conservation law)**:
//!    For any steady incompressible ventilated domain of volume $V$ and throughput $Q$ with
//!    $\tau = 0$ at the inlet, volumetric source $S = 1\;\mathrm{s/s}$, and zero-gradient walls
//!    and outlet, integrating $\nabla\cdot(\mathbf{u}\tau) = \nabla\cdot(D_{\text{eff}}\nabla\tau) + 1$
//!    yields the exact residence-time identity (Spalding 1958, *Chem. Eng. Sci.* 9:74–77;
//!    Sandberg 1981, *Building and Environment* 16:123–135):
//!    $$\bar{\tau}_{\text{out}} = \frac{\int_{\text{out}} \tau (\mathbf{u}\cdot\mathbf{n})\,dS}{Q}
//!      = \frac{V}{Q} \left(1 - O(\mathrm{Pe}^{-1})\right).$$
//!    Checked to `< 1%` on both a 2D ventilated channel and a 2D turbulent offset-inlet ventilated
//!    room ($k$–$\omega$ SST, $Sc_t = 0.7$).

use omp::pde::fvm::cases::inlet_k_omega;
use omp::pde::fvm::cavitation::{CavFluid, CavModel, CavitationSettings};
use omp::pde::fvm::mesh::{Mesh, V3, graded_two_sided, structured_2d};
use omp::pde::fvm::solver::Boussinesq;
use omp::pde::fvm::{
    Algorithm, FlowSolver, Init, PassiveScalarSettings, PatchBc, Settings, Thermal, Turbulence, WallTreatment,
};

// =================================================================================================
// 1. Two-way coupled cavitating choked Venturi / orifice flow (pressure inlet & outlet BCs)
// =================================================================================================

/// Symmetric half converging-diverging Venturi/orifice channel:
/// length L = 0.06 m, inlet/outlet half-height H = 0.010 m, throat half-height H_t = 0.004 m
/// spanning x in [0.020, 0.028] m, symmetry at y = 0, no-slip top wall.
fn venturi_half_mesh() -> Mesh {
    let (l, h, ht) = (0.06, 0.010, 0.004);
    let (nx, ny) = (48, 10);
    let xs: Vec<f64> = (0..=nx).map(|i| l * i as f64 / nx as f64).collect();
    let ys: Vec<f64> = (0..=ny).map(|j| h * j as f64 / ny as f64).collect();
    let e = 1e-9;
    let keep = |i: usize, j: usize| {
        let xc = 0.5 * (xs[i] + xs[i + 1]);
        let yc = 0.5 * (ys[j] + ys[j + 1]);
        // Converging step -> throat [0.020, 0.028] -> diverging step
        let wall_y = if xc < 0.014 {
            h
        } else if xc < 0.020 {
            h - (h - ht) * ((xc - 0.014) / 0.006)
        } else if xc <= 0.028 {
            ht
        } else if xc < 0.038 {
            ht + (h - ht) * ((xc - 0.028) / 0.010)
        } else {
            h
        };
        yc <= wall_y + 1e-12
    };
    structured_2d(&xs, &ys, 1.0, &keep)
        .build(
            &move |c: V3, _n: V3| {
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
        .expect("venturi mesh")
}

struct VenturiRun {
    mdot_in: f64,
    v_vap: f64,
    max_alpha: f64,
    min_rho: f64,
}

fn run_pressure_driven_venturi(p_in: f64, p_out: f64, cavitating: bool) -> VenturiRun {
    let mesh = venturi_half_mesh();
    let rho_l = 998.0;
    let mu_l = 0.05; // Moderate viscosity keeps the laminar throat jet steady (Re_t ~ 400) while inertia dominates
    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "inlet" => PatchBc::Outlet { p: p_in },
            "outlet" => PatchBc::Outlet { p: p_out },
            "symmetry" => PatchBc::Symmetry,
            _ => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
        })
        .collect();
    let set = Settings {
        rho: rho_l,
        mu: mu_l,
        algorithm: Algorithm::Simple,
        alpha_u: 0.45,
        alpha_p: 0.25,
        ..Settings::default()
    };
    let p_init = 0.5 * (p_in + p_out);
    let mut s =
        FlowSolver::new(mesh, set, bcs, Init { u: [0.5, 0.0, 0.0], p: p_init, k: 0.0, omega: 1.0, t: 300.0 })
            .expect("venturi FlowSolver::new");

    if cavitating {
        let cav_set = CavitationSettings {
            model: CavModel::SchnerrSauer { n_b: 1e11, r_nuc: 5e-6, c_evap: 1.0, c_cond: 0.2 },
            fluid: CavFluid { rho_l, rho_v: 0.5, p_v: 2339.0 },
            mu_v: 9.7e-6,
            p_ref: 0.0,
            two_way: true,
            alpha_relax: 0.25,
            barotropic: true,
        };
        s.enable_cavitation_two_way(&cav_set).expect("enable_cavitation_two_way");
    }

    let (_, _conv) = s.solve_steady(1500, 1e-7, &mut |_, _| true);
    assert!(s.last.max().is_finite(), "venturi solver produced non-finite residuals at p_out={p_out}");

    let pin_id = s.mesh.patch("inlet").unwrap();
    let q_in = -s.patch_flow(pin_id);
    assert!(q_in > 0.0, "expected positive inflow from p_in={p_in} to p_out={p_out}, got q_in={q_in}");
    let mdot_in = rho_l * q_in;
    let (v_vap, max_alpha) = if let Some((cav, _)) = s.cavitation.as_ref() {
        (cav.vapour_volume(&s.mesh), cav.alpha.iter().copied().fold(0.0_f64, f64::max))
    } else {
        (0.0, 0.0)
    };
    let min_rho = s.cell_density().into_iter().fold(f64::INFINITY, f64::min);
    VenturiRun { mdot_in, v_vap, max_alpha, min_rho }
}

#[test]
fn fvm_two_way_cavitation_venturi_choking() {
    let p_in = 16_000.0; // Pa absolute
    // Sweep outlet pressure downward across p_sat = 2339 Pa:
    //   13 kPa (high back-pressure, pure liquid) -> 7 kPa -> 2.0 kPa (< p_sat) -> 0.5 kPa (deeply cavitating)
    let p_outs = [13_000.0, 7_000.0, 2_000.0, 500.0];

    let mut dry_runs = Vec::with_capacity(p_outs.len());
    let mut cav_runs = Vec::with_capacity(p_outs.len());
    for &po in &p_outs {
        dry_runs.push(run_pressure_driven_venturi(p_in, po, false));
        cav_runs.push(run_pressure_driven_venturi(p_in, po, true));
    }

    // 1. Non-cavitating baseline follows monotonic discharge growth with Delta p (u ~ sqrt(Delta p)).
    for w in dry_runs.windows(2) {
        assert!(
            w[1].mdot_in > w[0].mdot_in,
            "non-cavitating mass flow must grow as p_out drops: {:.4} -> {:.4}",
            w[0].mdot_in,
            w[1].mdot_in
        );
    }
    let ratio_dry = dry_runs[3].mdot_in / dry_runs[0].mdot_in;
    let sqrt_dp_ratio = ((p_in - p_outs[3]) / (p_in - p_outs[0])).sqrt();
    // Laminar viscous losses make the exponent slightly > 0.5 at small Delta p; verify within 35% of pure inviscid sqrt(Delta p).
    assert!(
        (ratio_dry - sqrt_dp_ratio).abs() / sqrt_dp_ratio < 0.35,
        "non-cavitating mass flow ratio {ratio_dry:.3} vs inviscid sqrt(dp_ratio) = {sqrt_dp_ratio:.3}"
    );

    // 2. Above cavitation inception (p_out = 13 kPa), two-way cavitation produces zero vapor and matches dry flow.
    assert!(
        cav_runs[0].v_vap < 1e-12 && cav_runs[0].max_alpha < 1e-12,
        "expected no vapor at high back-pressure p_out=13 kPa: V_vap={:.3e}, max_alpha={:.3e}",
        cav_runs[0].v_vap,
        cav_runs[0].max_alpha
    );
    // 0.5% tolerance covers the O(h^2) discrete Green-Gauss transpose viscous stress
    // div(nu * (grad u)^T) assembled by the variable-viscosity mixture momentum operator.
    assert!(
        (cav_runs[0].mdot_in - dry_runs[0].mdot_in).abs() / dry_runs[0].mdot_in < 5e-3,
        "non-cavitating regime must match single-phase mass flow: cav={:.4} vs dry={:.4}",
        cav_runs[0].mdot_in,
        dry_runs[0].mdot_in
    );

    // 3. Below p_sat (p_out = 2.0 kPa and 0.5 kPa), significant vapor forms in the throat and mixture density drops.
    assert!(
        cav_runs[2].v_vap > 0.0 && cav_runs[2].max_alpha > 0.05,
        "expected vapor formation when p_out < p_sat: V_vap={:.3e}, max_alpha={:.4}",
        cav_runs[2].v_vap,
        cav_runs[2].max_alpha
    );
    assert!(
        cav_runs[3].v_vap > 0.0 && cav_runs[3].max_alpha > 0.15 && cav_runs[3].min_rho < 0.90 * 998.0,
        "expected strong cavitation and density drop at p_out=0.5 kPa: V_vap={:.3e}, max_alpha={:.4}, min_rho={:.1}",
        cav_runs[3].v_vap,
        cav_runs[3].max_alpha,
        cav_runs[3].min_rho
    );

    // 4. Two-way choking: cavitating mass flow is strictly reduced below non-cavitating flow at deep cavitation,
    //    and its marginal growth across p_out = 2.0 -> 0.5 kPa plateaus compared to the non-cavitating curve.
    assert!(
        cav_runs[3].mdot_in < 0.98 * dry_runs[3].mdot_in,
        "two-way cavitation must choke mass flow below dry baseline at p_out=0.5 kPa: cav={:.4} vs dry={:.4}",
        cav_runs[3].mdot_in,
        dry_runs[3].mdot_in
    );
    let growth_dry_choke = (dry_runs[3].mdot_in - dry_runs[2].mdot_in) / dry_runs[2].mdot_in;
    let growth_cav_choke = (cav_runs[3].mdot_in - cav_runs[2].mdot_in) / cav_runs[2].mdot_in;
    assert!(
        growth_cav_choke < growth_dry_choke,
        "cavitating mass-flow sensitivity across p_out=2.0->0.5 kPa ({growth_cav_choke:.4}) must flatten below non-cavitating ({growth_dry_choke:.4})"
    );
}

// =================================================================================================
// 2. Turbulent buoyancy production (G_b in k-omega SST)
// =================================================================================================

#[test]
fn fvm_sst_turbulent_buoyancy_production() {
    // Part A: Tall differentially heated vertical air cavity (Betts & Bokhari 2000, Ra_W = 0.86e6):
    //   W = 0.076 m, H = 2.18 m, T_hot = 307.85 K, T_cold = 288.25 K (Delta T = 19.6 K, T_ref = 298.05 K),
    //   air properties: rho = 1.184 kg/m^3, mu = 1.849e-5 Pa*s, cp = 1007 J/(kg*K), k = 0.0262 W/(m*K),
    //   beta = 1 / T_ref = 3.355e-3 1/K, g = [0, -9.81, 0] m/s^2 => Ra_W = 0.86e6.
    let (w, h) = (0.076, 2.18);
    let (t_hot, t_cold) = (307.85, 288.25);
    let dt = t_hot - t_cold;
    let t_ref = 0.5 * (t_hot + t_cold);
    let (rho, mu, cp, k_th) = (1.184, 1.849e-5, 1007.0, 0.0262);
    let beta = 1.0 / t_ref;
    let g_mag = 9.81;

    let xs = graded_two_sided(24, w, 4.0);
    let ys = graded_two_sided(48, h, 3.0);
    let eps = 1e-9 * h;
    let mesh = structured_2d(&xs, &ys, 1.0, &|_, _| true)
        .build(
            &move |c: V3, _n: V3| {
                if c[0] < eps {
                    "hot".into()
                } else if c[0] > w - eps {
                    "cold".into()
                } else {
                    "adiabatic".into()
                }
            },
            &[],
        )
        .expect("tall cavity mesh");
    let bcs: Vec<PatchBc> = mesh
        .patches
        .iter()
        .map(|p| match p.name.as_str() {
            "hot" => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Temperature(t_hot) },
            "cold" => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Temperature(t_cold) },
            _ => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
        })
        .collect();

    let set = Settings {
        rho,
        mu,
        cp,
        conductivity: k_th,
        turbulence: Turbulence::KOmegaSst,
        wall: WallTreatment::Automatic,
        algorithm: Algorithm::Simple,
        alpha_u: 0.4,
        alpha_p: 0.2,
        alpha_turb: 0.5,
        alpha_t: 0.7,
        energy: true,
        boussinesq: Some(Boussinesq { beta, t_ref, g: [0.0, -g_mag, 0.0] }),
        ..Settings::default()
    };
    let mut cav = FlowSolver::new(
        mesh,
        set,
        bcs,
        Init { u: [0.0; 3], p: 0.0, k: 1e-4, omega: 5.0, t: t_ref },
    )
    .expect("tall cavity solver");
    for c in 0..cav.mesh.n_cells() {
        let x = cav.mesh.cell_center[c][0];
        cav.f.t[c] = t_hot - dt * (x / w);
    }
    let (iters, _conv) = cav.solve_steady(2500, 1e-5, &mut |_, _| true);
    assert!(cav.last.max().is_finite(), "tall cavity diverged after {iters} iters: {:?}", cav.last);

    // 1. Hot vs cold wall heat-flux energy conservation.
    let p_hot = cav.mesh.patch("hot").unwrap();
    let p_cold = cav.mesh.patch("cold").unwrap();
    let q_hot: f64 = cav.mesh.patches[p_hot].faces().map(|f| cav.wall_heat_flux(f) * cav.mesh.mag_sf[f]).sum();
    let q_cold: f64 = cav.mesh.patches[p_cold].faces().map(|f| -cav.wall_heat_flux(f) * cav.mesh.mag_sf[f]).sum();
    assert!(q_hot > 0.0 && q_cold > 0.0, "expected positive heat transfer: q_hot={q_hot}, q_cold={q_cold}");
    let q_bal_err = (q_hot - q_cold).abs() / q_hot.max(q_cold);
    assert!(
        q_bal_err < 0.05,
        "tall cavity wall energy balance mismatch: q_hot={q_hot:.3} W vs q_cold={q_cold:.3} W ({:.2}%)",
        100.0 * q_bal_err
    );

    // 2. Mean Nusselt number Nu_W > 1 (Betts & Bokhari 2000 measured Nu_W ~ 5.85 at Ra_W = 0.86e6).
    let nu_w = (0.5 * (q_hot + q_cold) / h) * w / (k_th * dt);
    assert!(
        nu_w > 2.5 && nu_w < 12.0,
        "tall cavity mean Nu_W = {nu_w:.3} outside physical turbulent natural-convection range [2.5, 12.0] (Betts & Bokhari ref ~5.85)"
    );

    // 3. Monotonic vertical thermal stratification along the centerline x = W/2 and buoyant plumes.
    let t_bot = cav.sample(6, [0.5 * w, 0.2 * h, 0.0]);
    let t_mid = cav.sample(6, [0.5 * w, 0.5 * h, 0.0]);
    let t_top = cav.sample(6, [0.5 * w, 0.8 * h, 0.0]);
    assert!(
        t_top > t_mid + 0.5 && t_mid > t_bot + 0.5,
        "expected vertical stratification along x=W/2: T(0.2H)={t_bot:.2} K, T(0.5H)={t_mid:.2} K, T(0.8H)={t_top:.2} K"
    );
    let v_near_hot = cav.sample(1, [0.15 * w, 0.5 * h, 0.0]);
    let v_near_cold = cav.sample(1, [0.85 * w, 0.5 * h, 0.0]);
    assert!(
        v_near_hot > 0.02 && v_near_cold < -0.02,
        "expected buoyant plumes (up at hot wall, down at cold wall): v_hot={v_near_hot:.4}, v_cold={v_near_cold:.4}"
    );
    let nut_max = cav.f.nut.iter().copied().fold(0.0_f64, f64::max);
    assert!(nut_max > 0.0, "expected positive turbulent eddy viscosity in tall cavity");

    // Part B: Direct SGDH buoyancy production sign check in a horizontal turbulent shear channel:
    //   Unstable (hot bottom, cold top: g . grad(T) > 0 => G_b > 0)
    //   Neutral  (beta = 0 => G_b = 0)
    //   Stable   (cold bottom, hot top: g . grad(T) < 0 => G_b < 0)
    let run_stratified_channel = |t_bot_w: f64, t_top_w: f64, beta_val: f64| -> (f64, f64) {
        let (lc, hc) = (2.0, 0.2);
        let xc = (0..=24).map(|i| lc * i as f64 / 24.0).collect::<Vec<_>>();
        let yc = graded_two_sided(16, hc, 2.5);
        let e = 1e-9 * lc;
        let m = structured_2d(&xc, &yc, 1.0, &|_, _| true)
            .build(
                &move |c: V3, _n: V3| {
                    if c[0] < e {
                        "inlet".into()
                    } else if c[0] > lc - e {
                        "outlet".into()
                    } else if c[1] < e {
                        "bottom".into()
                    } else {
                        "top".into()
                    }
                },
                &[],
            )
            .expect("stratified channel mesh");
        let u0 = 0.5;
        let (k0, w0) = inlet_k_omega(u0, 0.05, 0.02);
        let t0 = 0.5 * (t_bot_w + t_top_w);
        let bc: Vec<PatchBc> = m
            .patches
            .iter()
            .map(|p| match p.name.as_str() {
                "inlet" => PatchBc::Inlet { u: vec![[u0, 0.0, 0.0]; p.size], k: k0, omega: w0, t: t0 },
                "outlet" => PatchBc::Outlet { p: 0.0 },
                "bottom" => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Temperature(t_bot_w) },
                _ => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Temperature(t_top_w) },
            })
            .collect();
        let st = Settings {
            rho: 1.2,
            mu: 1.8e-5,
            cp: 1006.0,
            conductivity: 0.026,
            turbulence: Turbulence::KOmegaSst,
            wall: WallTreatment::Automatic,
            energy: true,
            boussinesq: if beta_val > 0.0 {
                Some(Boussinesq { beta: beta_val, t_ref: t0, g: [0.0, -9.81, 0.0] })
            } else {
                None
            },
            ..Settings::default()
        };
        let mut s = FlowSolver::new(m, st, bc, Init { u: [u0, 0.0, 0.0], p: 0.0, k: k0, omega: w0, t: t0 })
            .expect("stratified channel solver");
        let (_, conv) = s.solve_steady(1500, 1e-5, &mut |_, _| true);
        assert!(conv, "stratified channel did not converge: {:?}", s.last);
        let vtot: f64 = s.mesh.cell_volume.iter().sum();
        let k_mean: f64 = s.f.k.iter().zip(&s.mesh.cell_volume).map(|(k, v)| k * v).sum::<f64>() / vtot;
        let nut_mean: f64 = s.f.nut.iter().zip(&s.mesh.cell_volume).map(|(n, v)| n * v).sum::<f64>() / vtot;
        (k_mean, nut_mean)
    };

    let (k_unstab, nut_unstab) = run_stratified_channel(330.0, 290.0, 3.3e-3);
    let (k_neut, nut_neut) = run_stratified_channel(330.0, 290.0, 0.0);
    let (k_stab, nut_stab) = run_stratified_channel(290.0, 330.0, 3.3e-3);
    assert!(
        k_unstab > k_neut && k_neut > k_stab,
        "SST buoyancy production G_b must enhance k under unstable heating and damp k under stable stratification: \
         k_unstable={k_unstab:.5e}, k_neutral={k_neut:.5e}, k_stable={k_stab:.5e}"
    );
    assert!(
        nut_unstab > nut_neut && nut_neut > nut_stab,
        "SST eddy viscosity must follow buoyancy production sign: \
         nut_unstable={nut_unstab:.5e}, nut_neutral={nut_neut:.5e}, nut_stable={nut_stab:.5e}"
    );
}

// =================================================================================================
// 3. Local Mean Age of Fluid (S = 1 passive scalar conservation: tau_out = V / Q)
// =================================================================================================

#[test]
fn fvm_local_mean_age_of_fluid_conservation() {
    // Case A: 2D ventilated channel [0, 2.0] x [0, 0.2] m, U_in = 1.0 m/s, D = 2e-5 m^2/s (Pe = 1e5).
    // Exact residence-time conservation law: tau_out = V / Q = L / U_in = 2.0 s.
    {
        let (l, h, u_in) = (2.0, 0.2, 1.0);
        let xs: Vec<f64> = (0..=40).map(|i| l * i as f64 / 40.0).collect();
        let ys: Vec<f64> = (0..=12).map(|j| h * j as f64 / 12.0).collect();
        let e = 1e-9 * l;
        let mesh = structured_2d(&xs, &ys, 1.0, &|_, _| true)
            .build(
                &move |c: V3, _n: V3| {
                    if c[0] < e {
                        "inlet".into()
                    } else if c[0] > l - e {
                        "outlet".into()
                    } else {
                        "wall".into()
                    }
                },
                &[],
            )
            .expect("age channel mesh");
        let bcs: Vec<PatchBc> = mesh
            .patches
            .iter()
            .map(|p| match p.name.as_str() {
                "inlet" => PatchBc::Inlet { u: vec![[u_in, 0.0, 0.0]; p.size], k: 0.0, omega: 1.0, t: 300.0 },
                "outlet" => PatchBc::Outlet { p: 0.0 },
                _ => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
            })
            .collect();
        let set = Settings {
            rho: 1.2,
            mu: 1.2e-3, // Re_H = 200 laminar Poiseuille development
            passive_scalar: Some(PassiveScalarSettings {
                diffusivity: 2.0e-5,
                sc_t: 0.7,
                source: 1.0,
                inlet_value: 0.0,
            }),
            ..Settings::default()
        };
        let mut s = FlowSolver::new(mesh, set, bcs, Init { u: [u_in, 0.0, 0.0], p: 0.0, k: 0.0, omega: 1.0, t: 300.0 })
            .expect("age channel solver");
        let (_, conv) = s.solve_steady(1500, 1e-6, &mut |_, _| true);
        assert!(conv, "age channel flow not converged: {:?}", s.last);
        let (_, sconf) = s.solve_passive_scalar_steady(500, 1e-9);
        assert!(sconf, "age channel passive scalar did not converge: {:.3e}", s.last.scalar);

        let p_in = s.mesh.patch("inlet").unwrap();
        let p_out = s.mesh.patch("outlet").unwrap();
        let q = -s.patch_flow(p_in);
        let vol: f64 = s.mesh.cell_volume.iter().sum();
        let tau_exact = vol / q;
        let tau_out = s.scalar_outlet_mean(p_out);
        let rel_err = (tau_out - tau_exact).abs() / tau_exact;
        assert!(
            rel_err < 0.01,
            "channel outlet mean age {tau_out:.6} s vs exact V/Q = {tau_exact:.6} s (rel err {:.3}%)",
            100.0 * rel_err
        );
        // Volume-averaged mean age in a 2D channel is >= 0.5 * (V/Q) (exact 0.5 for plug flow, higher for Poiseuille).
        let tau_vol = s.scalar_volume_mean();
        assert!(
            tau_vol > 0.48 * tau_exact && tau_vol < tau_exact,
            "channel volume-mean age {tau_vol:.4} s outside expected range (0.48..1.0) * V/Q ({tau_exact:.4} s)"
        );
    }

    // Case B: 2D turbulent ventilated room [0, 1.0] x [0, 0.5] m with offset top-left inlet slot
    // (y in [0.4, 0.5]) and bottom-right outlet slot (y in [0.0, 0.1]), k-omega SST, Sc_t = 0.7.
    {
        let (l, h, u_in) = (1.0, 0.5, 1.0);
        let xs: Vec<f64> = (0..=30).map(|i| l * i as f64 / 30.0).collect();
        let ys: Vec<f64> = (0..=20).map(|j| h * j as f64 / 20.0).collect();
        let e = 1e-9 * l;
        let mesh = structured_2d(&xs, &ys, 1.0, &|_, _| true)
            .build(
                &move |c: V3, _n: V3| {
                    if c[0] < e && c[1] >= 0.4 - e {
                        "inlet".into()
                    } else if c[0] > l - e && c[1] <= 0.1 + e {
                        "outlet".into()
                    } else {
                        "wall".into()
                    }
                },
                &[],
            )
            .expect("ventilated room mesh");
        // Low inlet turbulence length scale keeps inlet Pe_eff >> 100 so diffusive back-flux at the inlet is < 0.5%.
        let (k0, w0) = inlet_k_omega(u_in, 0.02, 0.005);
        let bcs: Vec<PatchBc> = mesh
            .patches
            .iter()
            .map(|p| match p.name.as_str() {
                "inlet" => PatchBc::Inlet { u: vec![[u_in, 0.0, 0.0]; p.size], k: k0, omega: w0, t: 293.15 },
                "outlet" => PatchBc::Outlet { p: 0.0 },
                _ => PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic },
            })
            .collect();
        let set = Settings {
            rho: 1.2,
            mu: 1.8e-5,
            turbulence: Turbulence::KOmegaSst,
            wall: WallTreatment::Automatic,
            alpha_u: 0.5,
            alpha_turb: 0.5,
            passive_scalar: Some(PassiveScalarSettings {
                diffusivity: 2.0e-5,
                sc_t: 0.7,
                source: 1.0,
                inlet_value: 0.0,
            }),
            ..Settings::default()
        };
        let mut s = FlowSolver::new(mesh, set, bcs, Init { u: [0.2, 0.0, 0.0], p: 0.0, k: k0, omega: w0, t: 293.15 })
            .expect("ventilated room solver");
        let (_, conv) = s.solve_steady(2500, 1e-5, &mut |_, _| true);
        assert!(conv, "ventilated room flow not converged: {:?}", s.last);
        let (_, sconf) = s.solve_passive_scalar_steady(500, 1e-9);
        assert!(sconf, "ventilated room passive scalar did not converge: {:.3e}", s.last.scalar);

        let p_in = s.mesh.patch("inlet").unwrap();
        let p_out = s.mesh.patch("outlet").unwrap();
        let q = -s.patch_flow(p_in);
        let vol: f64 = s.mesh.cell_volume.iter().sum();
        let tau_exact = vol / q; // V = 0.5 m^3, Q = 0.1 m^3/s => exact V/Q = 5.0 s
        let tau_out = s.scalar_outlet_mean(p_out);
        let rel_err = (tau_out - tau_exact).abs() / tau_exact;
        assert!(
            rel_err < 0.01,
            "ventilated room outlet mean age {tau_out:.6} s vs exact V/Q = {tau_exact:.6} s (rel err {:.3}%)",
            100.0 * rel_err
        );

        // Stagnation/recirculation zone at bottom-left corner must be strictly older than fresh jet near top-left inlet.
        let tau_jet = s.sample(14, [0.15, 0.45, 0.0]);
        let tau_dead = s.sample(14, [0.15, 0.08, 0.0]);
        assert!(
            tau_dead > 5.0 * tau_jet.max(1.0) && tau_jet < 2.0,
            "recirculation zone age ({tau_dead:.3} s) must greatly exceed fresh inlet jet age ({tau_jet:.3} s)"
        );
    }
}
