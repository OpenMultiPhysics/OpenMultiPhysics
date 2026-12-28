use super::{HeatMode, polar, rotv};
use crate::cfd::defs::{
    PRECISIONS, compressibility_is_auto, compressibility_is_forced_comp, compressibility_is_forced_incomp,
};
use crate::cfd::geom::{V3, add, cross, dot, norm, qconj, qmul, qrot, scale, sub};
use std::f64::consts::PI;

/// Aerodynamic Mach-number regime classification for `cfd_domain`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MachRegime {
    /// Low-Mach weakly compressible / incompressible regime (`Ma < 0.30`).
    Incompressible,
    /// Transonic compressible regime (`0.30 <= Ma < 1.20`).
    Transonic,
    /// Supersonic compressible regime (`1.20 <= Ma < 5.00`).
    Supersonic,
    /// Hypersonic compressible regime (`Ma >= 5.00`; calorically perfect gas limits apply).
    Hypersonic,
}

impl MachRegime {
    pub(super) fn classify(ma: f64) -> Self {
        if ma >= 5.00 {
            Self::Hypersonic
        } else if ma >= 1.20 {
            Self::Supersonic
        } else if ma >= 0.30 {
            Self::Transonic
        } else {
            Self::Incompressible
        }
    }

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Incompressible => "incompressible (low Mach < 0.30)",
            Self::Transonic => "transonic (0.30 ≤ Ma < 1.20)",
            Self::Supersonic => "supersonic (1.20 ≤ Ma < 5.00)",
            Self::Hypersonic => "hypersonic (Ma ≥ 5.00)",
        }
    }
}

/// Thermodynamic and Mach-regime summary for a `cfd_domain` (SI units: `t0_k` [K], `cp` [J/(kg·K)],
/// `r_gas` [J/(kg·K)], `c0` [m/s], `u_ref` [m/s], `t0_stag_k` [K]).
///
/// Governing calorically perfect ideal-gas relations (Anderson, *Modern Compressible Flow*):
/// ```text
/// R           = c_p · (1 − 1/γ)
/// c₀          = √(γ · R · T₀)          (water preset: c₀ = 1482 m/s)
/// Ma_ref      = U_ref / c₀
/// θ_stag      = 1 + ½ (γ − 1) Ma_ref²
/// T₀,stag     = T₀ · θ_stag
/// ```
#[derive(Clone, Copy, Debug)]
pub(super) struct MachRegimeInfo {
    pub(super) regime: MachRegime,
    pub(super) is_water: bool,
    pub(super) t0_k: f64,
    pub(super) gamma: f64,
    pub(super) r_gas: f64,
    pub(super) c0: f64,
    pub(super) ma_ref: f64,
    pub(super) theta_stag: f64,
    pub(super) t0_stag_k: f64,
    pub(super) use_compressible: bool,
}

impl MachRegimeInfo {
    /// Evaluates gas sound speed, reference Mach number, stagnation temperature, and whether the
    /// compressible ideal-gas solver (`comp=1`) should be activated.
    ///
    /// Note: `t0_k` is in Kelvin (the unit of `cfd_domain.T0`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate(
        fluid_preset: &str,
        compressibility: &str,
        gamma_in: f64,
        t0_k_in: f64,
        cp: f64,
        u_ref: f64,
        free_surface: bool,
        non_newtonian: bool,
    ) -> Self {
        let is_water = fluid_preset == "Water (20 °C)";
        let t0_k = t0_k_in.max(1.0);
        let gamma = gamma_in.clamp(1.02, 1.67);
        let (r_gas, c0) = if is_water {
            (0.0, 1482.0)
        } else {
            let r = (cp.max(1.0) * (1.0 - 1.0 / gamma)).max(1.0);
            (r, (gamma * r * t0_k).sqrt())
        };
        let ma_ref = if c0 > 0.0 && u_ref.is_finite() { u_ref.abs() / c0 } else { 0.0 };
        let regime = MachRegime::classify(ma_ref);
        let theta_stag = if is_water { 1.0 } else { 1.0 + 0.5 * (gamma - 1.0) * ma_ref * ma_ref };
        let t0_stag_k = t0_k * theta_stag;
        let eligible = !is_water && !free_surface && !non_newtonian;
        let use_compressible = if compressibility_is_forced_comp(compressibility) {
            eligible
        } else if compressibility_is_forced_incomp(compressibility) {
            false
        } else {
            compressibility_is_auto(compressibility) && eligible && ma_ref >= 0.30
        };
        Self { regime, is_water, t0_k, gamma, r_gas, c0, ma_ref, theta_stag, t0_stag_k, use_compressible }
    }
}

/// Acoustic-CFL lattice scaling for compressible ideal-gas LBM (`comp=1`):
/// ```text
/// cfl_ac    = is_3d ? 0.26 : 0.30
/// θ_stag    = 1 + ½ (γ − 1) Ma_ref²
/// c₀,lat    = min(√(0.22 / γ),  cfl_ac / (Ma_ref + max(√θ_stag, 1)))
/// θ₀        = c₀,lat² / γ
/// u_ref,lat = Ma_ref · c₀,lat
/// Δt        = c₀,lat · Δx / c₀
/// ```
#[derive(Clone, Copy, Debug)]
pub(super) struct CompLatticeScale {
    pub(super) c0_lat: f64,
    pub(super) theta0: f64,
    pub(super) u_ref_lat: f64,
    pub(super) dt: f64,
}

pub(super) fn comp_lattice_scaling(gamma: f64, ma_ref: f64, is_3d: bool, dx: f64, c0: f64) -> CompLatticeScale {
    let g = gamma.clamp(1.02, 1.67);
    let ma = ma_ref.max(0.0);
    let cfl_ac = if is_3d { 0.26 } else { 0.30 };
    let theta_stag = 1.0 + 0.5 * (g - 1.0) * ma * ma;
    let c0_lat = (0.22 / g).sqrt().min(cfl_ac / (ma + theta_stag.sqrt().max(1.0)));
    let theta0 = c0_lat * c0_lat / g;
    let u_ref_lat = ma * c0_lat;
    let dt = c0_lat * dx / c0.max(1e-12);
    CompLatticeScale { c0_lat, theta0, u_ref_lat, dt }
}

/// Kinematic viscosity [lattice units] to send on `INIT` so that `omp-lbm` realizes the viscosity `nu_lat = ν·Δt/Δx²`
/// of the host's lattice scaling.
///
/// The helper takes the shear relaxation time at the reference state from the argument as `τ₀ = 3·ν_arg + ½` and, on the
/// compressible lattice, the reference dynamic viscosity as `μ₀ = (τ₀ − ½)·θ₀`, so its effective lattice viscosity is
/// `3·θ₀·ν_arg`. The host's relaxation time on that lattice is `τ = ν_lat/θ₀ + ½`; both agree for
/// ```text
/// ν_arg = ν_lat / (3·θ₀)        (compressible)
/// ν_arg = ν_lat                 (incompressible: c_s² = ⅓, τ = 3·ν_lat + ½)
/// ```
/// With `θ₀ = ⅓` the two conventions coincide.
pub(super) fn helper_init_viscosity(nu_lat: f64, theta0: f64, compressible: bool) -> f64 {
    if compressible { nu_lat / (3.0 * theta0.max(1e-12)) } else { nu_lat }
}

/// A flow speed [m/s] that selects the solver regime, with its source.
///
/// The reference Mach number `Ma_ref = U_ref/c₀` chooses between the incompressible lattice (`Ma < 0.30`) and the
/// compressible one. The largest speed among the objects that set the regime counts; objects that opt out
/// (`sets_regime` off) are recorded with their own speed so the run can warn when they would have crossed the threshold.
#[derive(Clone, Debug, Default)]
pub(super) struct RegimeSpeed {
    pub(super) speed: f64,
    pub(super) who: String,
    pub(super) excluded: Vec<(String, f64)>,
}

impl RegimeSpeed {
    /// Registers the speed `v` of `who`: it enters the regime speed when `sets` holds, else only the exclusion list.
    pub(super) fn add(&mut self, who: &str, v: f64, sets: bool) {
        let v = v.abs();
        if sets {
            if self.who.is_empty() || v > self.speed {
                self.speed = v;
                self.who = who.to_string();
            }
        } else {
            self.excluded.push((who.to_string(), v));
        }
    }
}

/// Mach numbers at which the solver changes: incompressible to compressible, transonic to supersonic.
pub(super) const REGIME_SWITCHES: [f64; 2] = [0.30, 1.20];
/// Distance in Mach number from a switch within which the run warns.
pub(super) const REGIME_WARN_MARGIN: f64 = 0.03;

/// The regime switch (one of [`REGIME_SWITCHES`]) nearest to `ma`, and the distance to it.
pub(super) fn nearest_regime_switch(ma: f64) -> (f64, f64) {
    let (mut best, mut dist) = (REGIME_SWITCHES[0], f64::INFINITY);
    for &e in &REGIME_SWITCHES {
        if (ma - e).abs() < dist {
            best = e;
            dist = (ma - e).abs();
        }
    }
    (best, dist)
}

/// The regime switch that `ma` lies within [`REGIME_WARN_MARGIN`] of, if any.
pub(super) fn regime_switch_close(ma: f64) -> Option<f64> {
    let (e, d) = nearest_regime_switch(ma);
    (d <= REGIME_WARN_MARGIN + 1e-12).then_some(e)
}

/// Names of the solvers on the two sides of a regime switch (below, above).
pub(super) fn regime_switch_sides(switch: f64) -> (&'static str, &'static str) {
    if switch < 0.5 {
        ("incompressible LBM", "compressible ideal-gas LBM (transonic)")
    } else {
        ("compressible transonic", "compressible supersonic (D3Q27 upgrade, supersonic outflow, no startup ramp)")
    }
}

/// Collision kernel the helper uses on the compressible lattice: the finite-volume MUSCL-HLLC mode for cold lattices
/// (`θ₀ ≤ 0.08`), else the hybrid LBM with regularized projection.
pub(super) fn compressible_kernel(theta0: f64) -> &'static str {
    if theta0 <= 0.08 { "MUSCL-HLLC finite volume" } else { "hybrid LBM with regularized projection" }
}

/// Relaxation-time floor `τ − ½` below which a 2D incompressible lattice gets the subgrid model as a stabilizer (the 3D
/// lattice always has it).
pub(super) const TAU_FLOOR_2D: f64 = 0.005;

/// Whether the 2D stability floor applies: 2D lattice, incompressible, `τ − ½ < 0.005`.
pub(super) fn needs_2d_stabilizer(dim3: bool, compressible: bool, tau: f64) -> bool {
    !dim3 && !compressible && tau - 0.5 < TAU_FLOOR_2D
}

/// Cell Reynolds number U_ref·Δx/ν (= 3·u_lat/(τ − ½)) up to which the 3D lattice runs without the subgrid model in
/// the automatic mode: the flow is resolved and the model only adds numerical viscosity.
pub(super) const CELL_RE_RESOLVED: f64 = 10.0;

/// Whether the lattice runs the subgrid (Smagorinsky–Lilly) model. `mode` is the domain's 'Subgrid model'. Automatic:
/// in 2D only as the stabilizer of the regime option (`τ − ½ < 0.005`, incompressible); in 3D unless the cell Reynolds
/// number is at most `CELL_RE_RESOLVED` on a lattice that is plain incompressible (`keep_on`: free surface, heat
/// transfer, compressible flow or a non-Newtonian fluid keep it on). `On` and `Off` force it.
pub(super) fn subgrid_model(
    mode: &str,
    dim3: bool,
    compressible: bool,
    keep_on: bool,
    regime_blend: bool,
    tau: f64,
    cell_re: f64,
) -> bool {
    use crate::cfd::defs::SUBGRID_MODES;
    if mode == SUBGRID_MODES[1] {
        true
    } else if mode == SUBGRID_MODES[2] {
        false
    } else if dim3 {
        keep_on || compressible || !(cell_re <= CELL_RE_RESOLVED)
    } else {
        regime_blend && needs_2d_stabilizer(dim3, compressible, tau)
    }
}

/// Selects `omp-lbm` `INIT fp=` precision from the component choice, dimension, and strictly
/// RT-gated fast mode. Explicit `FP32` locks always win; `rt_fast == false` preserves bit-identical
/// defaults (`FP32` in 2D, `FP16S` in 3D); `rt_fast == true` auto-selects `FP16S` whenever `FP32`
/// was not explicitly locked. Compressible ideal-gas mode (`comp=1`) always locks `FP32`.
#[inline]
pub(super) fn resolve_init_fp_with_comp(
    precision_choice: &str,
    dim3: bool,
    rt_fast: bool,
    compressible: bool,
) -> &'static str {
    if compressible || precision_choice == PRECISIONS[1] {
        "FP32"
    } else if precision_choice == PRECISIONS[2] {
        "FP16S"
    } else if dim3 || rt_fast {
        "FP16S"
    } else {
        "FP32"
    }
}

#[cfg(test)]
#[inline]
pub(super) fn resolve_init_fp(precision_choice: &str, dim3: bool, rt_fast: bool) -> &'static str {
    resolve_init_fp_with_comp(precision_choice, dim3, rt_fast, false)
}

/// Resolves automatic sub-rate CFD exchange batch cap (`OMP_CFD_BATCH_MAX` override wins;
/// default `6` in Regular/Opt/MC/V&V, `12` in RT fast mode when `fsi_iter <= 1`).
#[inline]
pub(super) fn effective_batch_max_for(env_override: Option<u64>, rt_fast: bool, fsi_iter: usize) -> u64 {
    if let Some(v) = env_override {
        return v.max(1);
    }
    if rt_fast && fsi_iter <= 1 { 12 } else { 6 }
}

/// Domain-level feature descriptor evaluated by [`CfdRt::can_pipeline_async`].
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct DomainAsyncEligibility {
    pub(super) free_surface: bool,
    pub(super) thermal: bool,
    pub(super) passive: bool,
    pub(super) has_species: bool,
    pub(super) has_reactions: bool,
    pub(super) has_inlets: bool,
    pub(super) has_gas_inlets: bool,
    pub(super) has_live_coupling: bool,
    pub(super) has_two_way_particles: bool,
    pub(super) has_flex: bool,
    pub(super) has_ext_thermal: bool,
    pub(super) max_applied_r0: f64,
}

impl DomainAsyncEligibility {
    /// Returns `None` when this domain is eligible for staggered async CPU-Chrono / GPU-LBM
    /// overlap, or `Some(reason)` explaining why it must stay synchronous.
    ///
    /// Wired lumped thermal-network walls (`has_ext_thermal`) are safely supported when the caller
    /// passes `thermal: Some(...)` to [`CfdRt::begin_async_step_with_thermal`], which applies an
    /// explicit 1-step zero-order wall-temperature hold and reconciles exact `heat_pending` flux
    /// debt. Strongly coupled FSI, flexible FE parts, gas-network inlets, and high added-mass
    /// bodies (`max_applied_r0 >= 0.8`) remain synchronous.
    #[inline]
    pub(super) fn rejection_reason(self, _allow_ext_thermal: bool) -> Option<&'static str> {
        let _ = (
            self.free_surface,
            self.thermal,
            self.passive,
            self.has_species,
            self.has_reactions,
            self.has_inlets,
            self.has_ext_thermal,
        );
        if self.has_gas_inlets {
            Some("has gas-network-coupled inlets (requires synchronous GasRt exchange)")
        } else if self.has_live_coupling {
            Some("has live liquid/MHD/DEP network coupling (requires synchronous Wave-A exchange)")
        } else if self.has_two_way_particles {
            Some("has two-way particle-cloud coupling (requires synchronous drag exchange)")
        } else if self.has_flex {
            Some("has flexible FE coupling (requires synchronous nodal FSI exchange)")
        } else if !(self.max_applied_r0 < 0.8) {
            Some("added-mass feedback ratio r0 >= 0.8 (requires synchronous coupling for stability)")
        } else {
            None
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn eligible(self, allow_ext_thermal: bool) -> bool {
        self.rejection_reason(allow_ext_thermal).is_none()
    }
}

#[cfg(test)]
#[inline]
pub(super) fn cfd_can_pipeline_async_rt(strong: bool, domains: &[DomainAsyncEligibility], rt_fast_mode: bool) -> bool {
    !domains.is_empty() && !strong && domains.iter().all(|d| d.eligible(rt_fast_mode))
}

/// Formats a single-line human-readable diagnostic explaining why staggered async CFD pipelining
/// is eligible (`Ok(msg)`) or blocked (`Err(msg)`).
pub(super) fn cfd_async_pipeline_diagnostic(
    strong: bool,
    domains: &[(&str, DomainAsyncEligibility)],
    rt_fast_mode: bool,
    shared_gpu_domains: bool,
) -> Result<String, String> {
    if domains.is_empty() {
        return Err("async CFD disabled: model has no CFD domains".to_string());
    }
    if strong {
        return Err(
            "async CFD disabled: strong fluid-structure coupling (fsi_iter > 1) requires synchronous sub-iterations"
                .to_string(),
        );
    }
    for &(name, elig) in domains {
        if let Some(reason) = elig.rejection_reason(rt_fast_mode) {
            return Err(format!("async CFD disabled: domain '{name}' {reason}"));
        }
    }
    let any_ext_th = domains.iter().any(|(_, d)| d.has_ext_thermal);
    let mut notes = Vec::new();
    if any_ext_th {
        notes.push("wired thermal-network 1-step hold with heat_pending conservation");
    }
    if shared_gpu_domains {
        notes.push("multi-domain shared GPU serialized via per-device permit");
    }
    if rt_fast_mode {
        notes.push("RT fast mode");
    }
    let suffix = if notes.is_empty() { String::new() } else { format!(" ({})", notes.join("; ")) };
    Ok(format!("async CFD eligible across {} domain(s){suffix}", domains.len()))
}

/// Archimedes buoyancy force `F_b = −ρ V_disp g` [N] and world-frame center of buoyancy
/// `p_b = c + R(q) c_buoy_local` [m] for a rigid body at pose `(c, q)` in a fluid of density
/// `rho` [kg/m³] under gravity `g` [m/s²].
pub(super) fn body_buoyancy_wrench(c: V3, q: [f64; 4], disp_vol: f64, c_buoy_local: V3, rho: f64, g: V3) -> (V3, V3) {
    (scale(g, -rho * disp_vol), add(c, qrot(q, c_buoy_local)))
}

/// Transfers world-frame hydrodynamic wrench `(f_flow [N], tq_flow_at_c [N·m])` about object
/// reference point `c` [m] and buoyancy force `f_buoy` [N] acting at `p_buoy` [m] to the rigid
/// body's reference point `body_pos` [m], and rotates the resultant wrench into the body-local
/// frame defined by quaternion `body_q`:
///
/// ```text
/// F_world        = F_flow + F_buoy
/// M_body         = M_flow + (c − x_body) × F_flow + (p_buoy − x_body) × F_buoy
/// (F_loc, M_loc) = (R(q_body)ᵀ F_world, R(q_body)ᵀ M_body)
/// ```
pub(super) fn rigid_body_local_wrench(
    f_flow: V3,
    tq_flow_at_c: V3,
    c: V3,
    f_buoy: V3,
    p_buoy: V3,
    body_pos: V3,
    body_q: [f64; 4],
) -> (V3, V3) {
    let f = add(f_flow, f_buoy);
    let tq_flow = add(tq_flow_at_c, cross(sub(c, body_pos), f_flow));
    let tq_ref = add(tq_flow, cross(sub(p_buoy, body_pos), f_buoy));
    (qrot(qconj(body_q), f), qrot(qconj(body_q), tq_ref))
}

/// SI conversion factors `(F_scale [N], M_scale [N·m])` from lattice force and torque units:
/// `depth = 1` (3D) or `span / Δx` (2D), `F_scale = ρ Δx⁴ / Δt_LBM² · depth`,
/// `M_scale = ρ Δx⁵ / Δt_LBM² · depth`.
pub(super) fn lattice_load_scales(rho: f64, dx: f64, dtl: f64, span: f64, dim3: bool) -> (f64, f64) {
    let depth = if dim3 { 1.0 } else { span / dx };
    let fs = rho * dx.powi(4) / (dtl * dtl) * depth;
    let ts = rho * dx.powi(5) / (dtl * dtl) * depth;
    (fs, ts)
}

/// Momentum-conserving impulse spread factor `nsteps · Δt_LBM / Δt` when `Δt ≥ Δt_LBM` (so
/// lattice impulses telescope across calls whose step count alternates between `n` and `n + 1`),
/// or `1.0` when `Δt < Δt_LBM`.
pub(super) fn impulse_scale_factor(nsteps: u64, dtl: f64, dt: f64) -> f64 {
    if dt >= dtl { nsteps as f64 * dtl / dt } else { 1.0 }
}

/// Converts a lattice wrench `[Fx, Fy, Fz, Mx, My, Mz]` to SI `(F [N], M [N·m])` using force
/// scale `fs`, torque scale `ts`, and impulse factor `km`, zeroing out-of-plane components in 2D.
pub(super) fn scale_lattice_wrench(raw: [f64; 6], fs: f64, ts: f64, km: f64, dim3: bool) -> (V3, V3) {
    let mut f = scale([raw[0], raw[1], raw[2]], fs * km);
    let mut tq = scale([raw[3], raw[4], raw[5]], ts * km);
    if !dim3 {
        f[2] = 0.0;
        tq = [0.0, 0.0, tq[2]];
    }
    (f, tq)
}

/// Converts one immersed-boundary marker force from lattice units (upload orientation) to SI [N]
/// rotated to the mid-step orientation `R(0.5 ω Δt)` during the coming Chrono step, masking `z` in 2D.
pub(super) fn ibm_marker_force_si(f_lat: V3, fs: f64, k_mom: f64, w: V3, dt: f64, dim3: bool) -> V3 {
    let mut fk = scale(f_lat, fs * k_mom);
    if !dim3 {
        fk[2] = 0.0;
    }
    rotv(scale(w, 0.5 * dt), fk)
}

/// Surface pressure [Pa] at an immersed-boundary marker from probe lattice pressures `(p+, p−)`:
/// `ps · (p+ − p−)` for two-sided shells, `ps · p+` for single-sided walls, or `NaN` when the
/// marker carries no normal.
pub(super) fn ibm_marker_pressure_pa(p_plus: f64, p_minus: f64, normal: V3, two_sided: bool, ps: f64) -> f64 {
    if norm(normal) > 0.0 {
        let pm = if two_sided { p_minus } else { 0.0 };
        ps * (p_plus - pm)
    } else {
        f64::NAN
    }
}

/// Rigid-motion momentum rate `(F_enc [N], M_enc [N·m])` of fluid of density `rho` [kg/m³]
/// enclosed by a closed immersed-boundary surface of volume `vol` [m³], local centroid `c_local`
/// [m], and unit-density inertia tensor `j_local` [m⁵] about `c_local`:
///
/// ```text
/// r     = R(q) c_local
/// a_c   = a + α × r + ω × (ω × r)
/// F_enc = ρ V a_c
/// J_w   = ρ R(q) J_local R(q)ᵀ
/// M_enc = r × F_enc + J_w α + ω × (J_w ω)
/// ```
///
/// Out-of-plane components are zeroed when `!dim3`.
pub(super) fn enclosed_fluid_rigid_wrench(
    vol: f64,
    c_local: V3,
    j_local: [[f64; 3]; 3],
    q: [f64; 4],
    a: V3,
    alpha: V3,
    w: V3,
    rho: f64,
    dim3: bool,
) -> (V3, V3) {
    let r = qrot(q, c_local);
    let ac = add(add(a, cross(alpha, r)), cross(w, cross(w, r)));
    let mut fc = scale(ac, rho * vol);
    let jw = |x: V3| -> V3 {
        let xl = qrot(qconj(q), x);
        let y = [0, 1, 2].map(|i| j_local[i][0] * xl[0] + j_local[i][1] * xl[1] + j_local[i][2] * xl[2]);
        scale(qrot(q, y), rho)
    };
    let mut tc = add(cross(r, fc), add(jw(alpha), cross(w, jw(w))));
    if !dim3 {
        fc[2] = 0.0;
        tc = [0.0, 0.0, tc[2]];
    }
    (fc, tc)
}

/// Blade-element theory loads `(thrust [N], f_tan [N])` on one rotor annulus of radius `ri` [m],
/// width `dr` [m], tip radius `rt` [m], chord `chord` [m], blade pitch `beta` [rad], and `blades`
/// blades in fluid density `rho` [kg/m³] spinning at `omega` [rad/s] with sampled mean axial flow
/// `ua` [m/s] (along thrust axis) and swirl `ut` [m/s] (along `spin × e_r`):
///
/// ```text
/// v_a   = −u_a,  v_t = ω r_i − u_t,  W² = v_a² + v_t²,  φ = atan2(v_a, v_t)
/// F_tip = (2/π) arccos(clamp(exp(−B (r_t − r_i) / (2 r_i max(|sin φ|, 0.02))), 0, 1))
/// q_d   = ½ ρ W² c Δr B F_tip
/// T_i   = q_d (C_L l_a + C_D w_a),   F_tan,i = q_d (C_L l_t + C_D w_t)
/// ```
///
/// Sign convention: `thrust > 0` pushes along `+axis`; `f_tan < 0` resists positive rotation `omega > 0`.
pub(super) fn actuator_annulus_loads(
    ri: f64,
    dr: f64,
    rt: f64,
    chord: f64,
    beta: f64,
    blades: usize,
    rho: f64,
    omega: f64,
    ua: f64,
    ut: f64,
) -> (f64, f64) {
    let v_a = -ua;
    let v_t = omega * ri - ut;
    let w2 = v_a * v_a + v_t * v_t;
    if w2 > 1e-12 {
        let wm = w2.sqrt();
        let phi = v_a.atan2(v_t);
        let (c_l, c_d) = polar(beta - phi);
        // relative wind and lift direction in (tangential, axial) components
        let (wt, wa) = (-v_t / wm, -v_a / wm);
        let (lt, la) = (wa, -wt);
        let ex = (-(blades as f64) * (rt - ri) / (2.0 * ri * phi.sin().abs().max(0.02))).exp();
        let f_tip = 2.0 / PI * ex.clamp(0.0, 1.0).acos();
        let qd = 0.5 * rho * w2 * chord * dr * blades as f64 * f_tip;
        (qd * (c_l * la + c_d * wa), qd * (c_l * lt + c_d * wt))
    } else {
        (0.0, 0.0)
    }
}

/// Decomposition of a rotor's world-frame aerodynamic wrench `(F, M)` about the hub into thrust,
/// shaft/drive torque, side force, and mount-body local reaction wrench.
#[derive(Clone, Copy, Debug)]
pub(super) struct RotorLoadSplit {
    /// aerodynamic thrust along `+axis` [N]
    pub(super) thrust: f64,
    /// aerodynamic drag torque that the drive must supply along `spin` [N·m] (`−τ_spin`)
    pub(super) drive_torque: f64,
    /// signed aerodynamic torque exerted by the fluid on the Chrono shaft along `spin` [N·m] (`τ_spin`)
    pub(super) shaft_torque: f64,
    /// magnitude of lateral force perpendicular to `axis` [N]
    pub(super) side_force: f64,
    /// force applied to the mount body in body-local coordinates [N]
    pub(super) mount_force_local: V3,
    /// torque applied to the mount body about `body_pos` in body-local coordinates [N·m]
    pub(super) mount_torque_local: V3,
}

/// Splits world-frame rotor aerodynamic wrench `(f_world [N], tq_world [N·m])` about hub `hub_pos`
/// [m] between the rotating shaft (when `has_shaft == true`) and the mount body at `(body_pos, body_q)`:
///
/// ```text
/// axis           = R(q_body · q_off) e_z,   spin = sense · axis
/// τ_spin         = M · spin,                T = F · axis,   Q_drive = −τ_spin
/// M_mount        = (has_shaft ? M − τ_spin · spin : M) + (x_hub − x_body) × F
/// (F_loc, M_loc) = (R(q_body)ᵀ F, R(q_body)ᵀ M_mount)
/// ```
///
/// With a shaft, the shaft receives `τ_spin` (its drive reacts on its own housing), while the
/// mount receives the perpendicular moment plus lever-arm moment; without a shaft (prescribed RPM),
/// the implicit drive sits on the mount so the mount takes the full aerodynamic yaw reaction.
pub(super) fn rotor_load_split(
    f_world: V3,
    tq_world: V3,
    hub_pos: V3,
    body_pos: V3,
    body_q: [f64; 4],
    q_off: [f64; 4],
    sense: f64,
    has_shaft: bool,
) -> RotorLoadSplit {
    let axis = qrot(qmul(body_q, q_off), [0.0, 0.0, 1.0]);
    let spin = scale(axis, sense);
    let tau_spin = dot(tq_world, spin);
    let thrust = dot(f_world, axis);
    let drive_torque = -tau_spin;
    let side_force = norm(sub(f_world, scale(axis, thrust)));
    let tq_perp = if has_shaft { sub(tq_world, scale(spin, tau_spin)) } else { tq_world };
    let tq_ref = add(tq_perp, cross(sub(hub_pos, body_pos), f_world));
    let (mount_force_local, mount_torque_local) = (qrot(qconj(body_q), f_world), qrot(qconj(body_q), tq_ref));
    RotorLoadSplit { thrust, drive_torque, shaft_torque: tau_spin, side_force, mount_force_local, mount_torque_local }
}

/// Rotor shaft power and dimensionless performance metrics.
#[derive(Clone, Copy, Debug)]
pub(super) struct RotorPerformance {
    /// aerodynamic drive power `P = Q_drive · ω` [W] (`> 0` driving, `< 0` windmilling)
    pub(super) power: f64,
    /// thrust coefficient `C_T = T / (ρ n² D⁴)` [-]
    pub(super) ct: f64,
    /// power coefficient `C_P = P / (ρ n³ D⁵)` [-]
    pub(super) cp: f64,
    /// advance ratio `J = V_ax / (n D)` [-]
    pub(super) j: f64,
    /// propulsive efficiency `η = clamp(T V_ax / P, 0, 1)` [-]
    pub(super) eta: f64,
    /// hover figure of merit `FM = T^(3/2) / (P √(2 ρ π R²))` [-]
    pub(super) fm: f64,
    /// power loading `T / P` [N/W]
    pub(super) power_loading: f64,
}

/// Evaluates rotor aerodynamic shaft power [W] and dimensionless coefficients from `thrust` [N],
/// `drive_torque` [N·m], signed angular velocity `omega` [rad/s], rotor `radius` [m], fluid
/// density `rho` [kg/m³], and axial flight speed `v_ax` [m/s].
pub(super) fn rotor_performance(
    thrust: f64,
    drive_torque: f64,
    omega: f64,
    radius: f64,
    rho: f64,
    v_ax: f64,
) -> RotorPerformance {
    let n = omega.abs() / (2.0 * PI);
    let dia = 2.0 * radius;
    let v_tip = omega.abs() * radius;
    // aerodynamic power taken from the drive: the drive torque about the spin axis of the rotor's sense
    // (`torque`) times the signed speed about the same axis (positive when the drive turns the rotor,
    // also when it runs backwards; negative when the flow drives it: windmilling)
    let power = drive_torque * omega;
    // Nondimensional rotor coefficients and propulsive efficiency are only defined once the
    // rotor is actually spinning (v_tip > 0.25 m/s) and taking non-trivial positive drive power
    // (guarding against 0/0 spikes as torque crosses zero during spin-up from rest).
    let p_ref = 0.5 * rho * v_tip.powi(3) * PI * radius * radius;
    let spinning = v_tip > 0.25 && n > 1e-6;
    let (ct, cp, j) = if spinning {
        (thrust / (rho * n * n * dia.powi(4)), power / (rho * n.powi(3) * dia.powi(5)), v_ax / (n * dia))
    } else {
        (0.0, 0.0, 0.0)
    };
    let eta = if spinning && power > 1e-4 * p_ref && thrust > 0.0 && v_ax > 0.0 {
        (thrust * v_ax / power).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let fm = if spinning && power > 1e-4 * p_ref && thrust > 0.0 {
        thrust.powf(1.5) / (power * (2.0 * rho * PI * radius * radius).sqrt())
    } else {
        0.0
    };
    let power_loading = if power > 1e-9 { thrust / power } else { 0.0 };
    RotorPerformance { power, ct, cp, j, eta, fm, power_loading }
}

/// Updates the fluid–thermal interface energy-in-transit balance `heat_pending` [J] after the
/// thermal network advances by `cpl_dt` [s] while delivering power `ext_heat` [W]:
///
/// - `HeatMode::Resolved`: `heat_pending += (Q_lattice − Q_node) · cpl_dt` (unpaid lattice heat debt).
/// - `HeatMode::Corr` (when fluid carries temperature): `heat_pending += Q_node · cpl_dt`
///   (energy delivered by the thermal node waiting to be deposited into the fluid).
/// - Otherwise: unchanged.
pub(super) fn heat_pending_after_thermal_step(
    mode: HeatMode,
    carry_t: bool,
    heat_pending: f64,
    cpl_q: f64,
    ext_heat: f64,
    cpl_dt: f64,
) -> f64 {
    match mode {
        HeatMode::Resolved => heat_pending + (cpl_q - ext_heat) * cpl_dt,
        HeatMode::Corr if carry_t => heat_pending + ext_heat * cpl_dt,
        _ => heat_pending,
    }
}

/// Computes correlation-mode energy `e` [J] to deposit into the fluid over a CFD exchange and the
/// updated `heat_pending` [J] balance:
///
/// - Coupled thermal node (`has_ext == true`):
///   `e = cpl_g · (T_wall − cpl_tf) · dt_study + heat_pending`, `heat_pending' = heat_pending − e`.
///   Exact energy conservation holds across staggered steps and `nsteps == 0` gaps:
///   `Σ E_fluid + heat_pending == Σ E_node`.
/// - Unwired prescribed wall (`has_ext == false`):
///   `e = cpl_g · (T_wall − cpl_tf) · dt_exch`, `heat_pending' = heat_pending`.
pub(super) fn correlation_heat_injection(
    has_ext: bool,
    cpl_g: f64,
    cpl_tf: f64,
    t_wall: f64,
    dt_study: f64,
    dt_exch: f64,
    heat_pending: f64,
) -> (f64, f64) {
    if has_ext {
        let e = cpl_g * (t_wall - cpl_tf) * dt_study + heat_pending;
        (e, heat_pending - e)
    } else {
        (cpl_g * (t_wall - cpl_tf) * dt_exch, heat_pending)
    }
}

/// Predicts the linear wall-temperature ramp `(T_w0, T_w1)` [K] sent to `TWALL` for a resolved
/// thermal wall coupled to a thermal node of capacity `cap` [J/K] and conductance `cpl_g` [W/K]:
///
/// ```text
/// a    = (cap > 0) ? cpl_g · step_dt / cap : 0
/// T_w1 = T_w0 + (T_w0 − T_prev) · (step_dt / cpl_dt) / (1 + a)
/// ```
///
/// Returns `(tw, tw)` when `hold_only` is true or no prior temperature history exists.
pub(super) fn resolved_wall_ramp(
    tw: f64,
    t_prev: f64,
    cpl_g: f64,
    cap: f64,
    step_dt: f64,
    cpl_dt: f64,
    hold_only: bool,
) -> (f64, f64) {
    if hold_only {
        return (tw, tw);
    }
    let a = if cap > 0.0 { cpl_g * step_dt / cap } else { 0.0 };
    let tp = if t_prev.is_finite() && step_dt > 0.0 && cpl_dt > 0.0 {
        tw + (tw - t_prev) * (step_dt / cpl_dt) / (1.0 + a)
    } else {
        tw
    };
    (tw, tp)
}

/// Robin boundary condition and diagnostics for a resolved-wall CFD–thermal coupling step.
#[derive(Clone, Copy, Debug)]
pub(super) struct ResolvedHeatCoupling {
    /// mean wall temperature over the ramp `0.5 (T_w0 + T_w1)` [K]
    pub(super) twm: f64,
    /// energy-conserving study-step heat rate `Q_lat · (nsteps · Δt_LBM / Δt)` [W]
    pub(super) q_study: f64,
    /// effective convective film coefficient `Q_lat / (A · (T_wm − T_f))` [W/(m²·K)]
    pub(super) h_eff: f64,
    /// Robin coupling conductance `g_c` [W/K] (`0` when `nsteps == 0`)
    pub(super) g_c: f64,
    /// Robin reference temperature `T_ref = T_wm − Q_study / g_c` [K] (`T_wm` when `g_c == 0`)
    pub(super) t_ref: f64,
    /// additive debt-settlement power `heat_pending / Δt` [W]
    pub(super) q_debt: f64,
}

/// Computes the Robin boundary condition `(g_c, T_ref, q_debt)` supplied to `thermal_net::Runtime::ext_set`
/// for a resolved thermal wall so that the thermal node loses
/// `Q_node(T) = g_c · (T − T_wm) + Q_study + heat_pending / Δt` [W]
/// and total energy exchanged across the port closes identically across study steps.
pub(super) fn resolved_heat_robin_bc(
    q_lat: f64,
    nsteps: u64,
    dtl: f64,
    dt: f64,
    tw_ramp: (f64, f64),
    t_f: f64,
    t_span: f64,
    h_corr: f64,
    area: f64,
    shell_cells: usize,
    dx: f64,
    depth: f64,
    rho: f64,
    cp: f64,
    alpha: f64,
    heat_pending: f64,
) -> ResolvedHeatCoupling {
    let twm = 0.5 * (tw_ramp.0 + tw_ramp.1);
    let q_study = q_lat * nsteps as f64 * dtl / dt;
    let h_eff = if (twm - t_f).abs() > 1e-9 && area > 0.0 { q_lat / (area * (twm - t_f)) } else { 0.0 };
    // coupling conductance (eq. 11): the step-mean conductance of the wall layer and of the transient
    // conduction into the fluid (eq. 10), at least the correlation's, and the observed heat per
    // temperature difference (at most 4 × the others)
    let dxs = if shell_cells > 0 && area > 0.0 { shell_cells as f64 * dx.powi(3) * depth / area } else { dx };
    let g_eff = rho * cp * area * (dxs + 2.0 * (alpha * dt / PI).sqrt()) / dt.max(1e-300);
    let base = (h_corr * area).max(g_eff);
    let g_obs = q_study.abs() / (twm - t_f).abs().max(1e-3 * t_span);
    let g_c = if nsteps > 0 { base.max(g_obs.min(4.0 * base)) } else { 0.0 };
    let t_ref = if g_c > 0.0 { twm - q_study / g_c } else { twm };
    let q_debt = heat_pending / dt;
    ResolvedHeatCoupling { twm, q_study, h_eff, g_c, t_ref, q_debt }
}

/// Extracts entering mass flow `mdot` [kg/s], total specific enthalpy `h0` [J/kg], and clipped
/// reverse-flow mass `backflow_kg` [kg] over study step `dt` [s] from a gas-network boundary
/// reservoir's step-mean rates `(mdot_mean [kg/s], hdot_mean [W])`:
///
/// ```text
/// backflow_kg = max(0, −mdot_mean) · dt
/// mdot        = max(0, mdot_mean)
/// h0          = (mdot_mean > 1e-15) ? hdot_mean / mdot_mean : h_ref()
/// ```
pub(super) fn gas_inlet_flow_and_enthalpy(
    mdot_mean: f64,
    hdot_mean: f64,
    h_ref: impl FnOnce() -> f64,
    dt: f64,
) -> (f64, f64, f64) {
    let backflow_kg = if mdot_mean < 0.0 { -mdot_mean * dt } else { 0.0 };
    let md = mdot_mean.max(0.0);
    let h0 = if mdot_mean > 1e-15 { hdot_mean / mdot_mean } else { h_ref() };
    (md, h0, backflow_kg)
}

/// Remaps species mass fractions `y_gas` from a gas-network mechanism into a CFD domain mechanism
/// vector of length `n_dst` according to index mapping `map`.
pub(super) fn remap_gas_species(y_gas: &[f64], map: &[Option<usize>], n_dst: usize) -> Vec<f64> {
    let mut y_full = vec![0.0; n_dst];
    for (&yk, &dst) in y_gas.iter().zip(map.iter()) {
        if let Some(j) = dst {
            y_full[j] += yk;
        }
    }
    y_full
}

/// Computes sensible enthalpy rate `q_raw` [W], reported `q_sens` [W] (`0` when `!carry_t`),
/// constant-`cp` equivalent temperature `t_eq` [K], and jet speed `u_jet` [m/s] for a CFD inlet:
///
/// ```text
/// q_raw  = mdot · (h0 − h(T0))
/// q_sens = carry_t ? q_raw : 0
/// T_eq   = (mdot > 0) ? T0 + q_raw / (mdot · cp) : T0
/// u_jet  = mdot / (ρ · max(A, 1e-30))
/// ```
pub(super) fn inlet_sensible_state(
    mdot: f64,
    h0: f64,
    h_t0: f64,
    t0d: f64,
    cp: f64,
    rho: f64,
    area: f64,
    carry_t: bool,
) -> (f64, f64, f64, f64) {
    let q = mdot * (h0 - h_t0);
    let q_sens = if carry_t { q } else { 0.0 };
    let t_eq = if mdot > 0.0 { t0d + q / (mdot * cp) } else { t0d };
    let u_jet = mdot / (rho * area.max(1e-30));
    (q, q_sens, t_eq, u_jet)
}

/// Lattice source parameters and updated carryover balance for one CFD inlet exchange step.
#[derive(Clone, Copy, Debug)]
pub(super) struct InletInjection {
    /// mass injected in this call [kg]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) m_kg: f64,
    /// sensible enthalpy injected in this call [J]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) e_j: f64,
    /// remaining uninjected `(mass [kg], sensible enthalpy [J])`
    pub(super) pending_after: (f64, f64),
    /// lattice mass source per LBM step [lattice mass / step]
    pub(super) m_lat: f64,
    /// lattice temperature of injected mass [-]
    pub(super) t_lat: f64,
    /// equivalent physical temperature [K] of injected mass (`Some` when `m_kg > 0 && carry_t`)
    pub(super) t_inj_k: Option<f64>,
    /// lattice jet momentum force per source cell along inward normal [lattice force]
    pub(super) f_jet_per_cell: f64,
}

/// Advances a CFD inlet's pending `(mass [kg], sensible enthalpy [J])` carryover by `(mdot·dt, q·dt)`
/// and computes the smoothed mass, enthalpy, and jet-momentum injection over `nsteps` LBM steps (`dtl` [s]):
///
/// ```text
/// pending'    = pending + (mdot · dt, q · dt)
/// want        = mdot · nsteps · dtl
/// frac        = clamp((want + 0.5 · (pending'_m − want)) / pending'_m, 0, 1)
/// (m_kg, e_j) = frac · pending',   pending_after = pending' − (m_kg, e_j)
/// m_lat       = m_kg / (nsteps · m_unit)
/// t_lat       = 1 + e_j / (m_kg · cp · t_span)   (when m_kg > 0 and carry_t, else 1)
/// f_jet       = (m_lat · (m_lat / per_layer)) / npts   (when momentum enabled, else 0)
/// ```
///
/// Because mass and sensible enthalpy share `frac`, `Σ m_kg + pending_m == Σ mdot·dt` and
/// `Σ e_j + pending_e == Σ q·dt` hold identically across non-integer `dt / dtl` ratios and `nsteps == 0` gaps.
pub(super) fn inlet_step_injection(
    pending: (f64, f64),
    mdot: f64,
    q_sens: f64,
    dt: f64,
    dtl: f64,
    nsteps: u64,
    m_unit: f64,
    cp: f64,
    t0d: f64,
    t_span: f64,
    carry_t: bool,
    per_layer: usize,
    npts: usize,
    momentum: bool,
) -> InletInjection {
    let pend_m = pending.0 + mdot * dt;
    let pend_e = pending.1 + q_sens * dt;
    if nsteps == 0 {
        return InletInjection {
            m_kg: 0.0,
            e_j: 0.0,
            pending_after: (pend_m, pend_e),
            m_lat: 0.0,
            t_lat: 1.0,
            t_inj_k: None,
            f_jet_per_cell: 0.0,
        };
    }
    // the amount of the lattice time of this call (nsteps LBM steps, e.g. 8 or 9 for a study step of 8.5): injected
    // at the steady rate, the difference to what the network delivered carried over (half of it per call). Spreading
    // the whole study step's amount over 8 or 9 steps would inject ±6 % from call to call, which the lattice-time
    // rates of the box (fluxes out of the box, reactions) then show as a bias of the sampled values
    let want = mdot * nsteps as f64 * dtl;
    let frac = if pend_m > 0.0 { ((want + 0.5 * (pend_m - want)) / pend_m).clamp(0.0, 1.0) } else { 1.0 };
    let (m_kg, e_j) = (pend_m * frac, pend_e * frac);
    let pending_after = (pend_m - m_kg, pend_e - e_j);
    let m_lat = m_kg / (nsteps as f64 * m_unit);
    // lattice temperature of the mass: its sensible enthalpy per unit of lattice heat
    let t_lat = if m_kg > 0.0 && carry_t { 1.0 + e_j / (m_kg * cp * t_span) } else { 1.0 };
    let t_inj_k = if m_kg > 0.0 && carry_t { Some(t0d + e_j / (m_kg * cp)) } else { None };
    // the jet momentum m·u along the inward normal, u = m / (lattice density 1 × area in cells²)
    let u_lat = m_lat / per_layer.max(1) as f64;
    let f_jet_per_cell = if momentum { m_lat * u_lat / npts.max(1) as f64 } else { 0.0 };
    InletInjection { m_kg, e_j, pending_after, m_lat, t_lat, t_inj_k, f_jet_per_cell }
}

/// Absolute reservoir back-pressure `p_abs = p_amb + p_gauge` [Pa] and boundary temperature [K]
/// fed back to the gas network from the CFD opening probe (`t_fluid` when `carry_t`, else `t0`).
pub(super) fn gas_inlet_boundary_state(p_amb: f64, p_gauge: f64, t_fluid: f64, t0: f64, carry_t: bool) -> (f64, f64) {
    (p_amb + p_gauge, if carry_t { t_fluid } else { t0 })
}

#[cfg(test)]
#[inline]
fn cfd_can_pipeline_async(strong: bool, domains: &[DomainAsyncEligibility]) -> bool {
    cfd_can_pipeline_async_rt(strong, domains, false)
}

/// Online Welford accumulator for running time-averaged mean velocity `<u>` and RMS fluctuation
/// speed `u_rms = sqrt(mean(|u - <u>|^2))` over `n` cells (`f32` per component, zero allocation
/// until opted in via `cfd_domain.record_stats`).
#[derive(Clone, Default)]
pub(super) struct FlowStatsAccum {
    pub(super) count: u64,
    pub(super) mean_x: Vec<f32>,
    pub(super) mean_y: Vec<f32>,
    pub(super) mean_z: Vec<f32>,
    pub(super) m2: Vec<f32>,
}

impl FlowStatsAccum {
    /// Updates running Welford mean and variance with instantaneous `(ux, uy, uz)` (`uz` may be
    /// empty in 2D) and returns `(u_mean_mag, u_rms, domain_mean_u_rms)` masked by `solid` (`> 127`).
    pub(super) fn update(
        &mut self,
        ux: &[f32],
        uy: &[f32],
        uz: &[f32],
        solid: &[u8],
    ) -> (Vec<f32>, Vec<f32>, f64) {
        let n = ux.len().min(uy.len());
        if self.mean_x.len() != n {
            self.count = 0;
            self.mean_x.assign_zero_or_resize(n);
            self.mean_y.assign_zero_or_resize(n);
            self.mean_z.assign_zero_or_resize(n);
            self.m2.assign_zero_or_resize(n);
        }
        self.count += 1;
        let inv_n = 1.0 / (self.count as f64);
        let has_z = uz.len() >= n;
        let mut u_mean = vec![0.0_f32; n];
        let mut u_rms = vec![0.0_f32; n];
        let mut rms_sum = 0.0_f64;
        let mut fluid_cnt = 0usize;
        for i in 0..n {
            if solid.get(i).copied().unwrap_or(0) > 127 {
                continue;
            }
            let vx = ux[i] as f64;
            let vy = uy[i] as f64;
            let vz = if has_z { uz[i] as f64 } else { 0.0 };
            let dx = vx - self.mean_x[i] as f64;
            let dy = vy - self.mean_y[i] as f64;
            let dz = vz - self.mean_z[i] as f64;
            let mx = self.mean_x[i] as f64 + dx * inv_n;
            let my = self.mean_y[i] as f64 + dy * inv_n;
            let mz = self.mean_z[i] as f64 + dz * inv_n;
            self.mean_x[i] = mx as f32;
            self.mean_y[i] = my as f32;
            self.mean_z[i] = mz as f32;
            let dx2 = vx - mx;
            let dy2 = vy - my;
            let dz2 = vz - mz;
            let m2 = (self.m2[i] as f64 + dx * dx2 + dy * dy2 + dz * dz2).max(0.0);
            self.m2[i] = m2 as f32;
            u_mean[i] = (mx * mx + my * my + mz * mz).sqrt() as f32;
            let rms = if self.count > 1 { (m2 * inv_n).sqrt() } else { 0.0 };
            u_rms[i] = rms as f32;
            rms_sum += rms;
            fluid_cnt += 1;
        }
        let mean_rms = if fluid_cnt > 0 { rms_sum / (fluid_cnt as f64) } else { 0.0 };
        (u_mean, u_rms, mean_rms)
    }
}

trait VecZeroExt {
    fn assign_zero_or_resize(&mut self, n: usize);
}
impl VecZeroExt for Vec<f32> {
    fn assign_zero_or_resize(&mut self, n: usize) {
        self.clear();
        self.resize(n, 0.0);
    }
}

/// Evaluates effective kinematic viscosity `ν_eff = ν_mol(γ̇) + ν_sgs` [m²/s] from local
/// strain-rate magnitude `|S| = sqrt(2 S_ij S_ij)` [1/s]:
/// - Newtonian: `ν_mol = nu_base`; Carreau–Yasuda: `ν_∞ + (ν_0 − ν_∞) [1 + (λ |S|)^a]^((n−1)/a)`.
/// - 3D LES Smagorinsky–Lilly (`C_s = 0.1`, filter width `Δ`): `ν_sgs = (C_s Δ)^2 |S|`.
#[inline]
fn eval_nu_eff_local(
    s_mag: f64,
    nu_base: f64,
    les_delta: f64,
    rheo_cy: bool,
    rheo: (f64, f64, f64, f64, f64),
) -> f64 {
    let nu_mol = if rheo_cy {
        let (nu0, nu_inf, lam, n_pow, a_exp) = rheo;
        let a_safe = a_exp.max(1e-12);
        let ld = lam * s_mag;
        let term = if ld > 1e-18 { ld.powf(a_safe) } else { 0.0 };
        let fac = (1.0 + term).powf((n_pow - 1.0) / a_safe);
        if n_pow > 1.0 && nu_inf > nu0 {
            (nu0 * fac).min(nu_inf)
        } else {
            nu_inf + (nu0 - nu_inf) * fac
        }
    } else {
        nu_base
    };
    let nu_sgs = if les_delta > 0.0 {
        const CS: f64 = 0.1;
        (CS * les_delta).powi(2) * s_mag
    } else {
        0.0
    };
    nu_mol + nu_sgs
}

/// Computes 2D in-plane vorticity magnitude `|ω_z| = |∂u_b/∂a − ∂u_a/∂b|` [1/s] and effective
/// viscosity `ν_eff` [m²/s] on a `w × h` slice grid with spacing `(da, db)` [m].
pub(super) fn compute_vort_and_nu_2d(
    ua: &[f32],
    ub: &[f32],
    solid: &[u8],
    w: usize,
    h: usize,
    da: f64,
    db: f64,
    nu_base: f64,
    les_delta: f64,
    rheo_cy: bool,
    rheo: (f64, f64, f64, f64, f64),
) -> (Vec<f32>, Vec<f32>, f64, f64) {
    let n = w * h;
    let mut vort = vec![0.0_f32; n];
    let mut nu_eff = vec![nu_base as f32; n];
    let (mut max_vort, mut max_nu) = (0.0_f64, nu_base);
    if w < 2 || h < 2 || da <= 0.0 || db <= 0.0 {
        return (vort, nu_eff, max_vort, max_nu);
    }
    for j in 0..h {
        let jm = j.saturating_sub(1);
        let jp = (j + 1).min(h - 1);
        let span_b = ((jp - jm) as f64) * db;
        for i in 0..w {
            let idx = j * w + i;
            if solid.get(idx).copied().unwrap_or(0) > 127 {
                nu_eff[idx] = 0.0;
                continue;
            }
            let im = i.saturating_sub(1);
            let ip = (i + 1).min(w - 1);
            let span_a = ((ip - im) as f64) * da;
            let dua_da = (ua[j * w + ip] as f64 - ua[j * w + im] as f64) / span_a;
            let dub_da = (ub[j * w + ip] as f64 - ub[j * w + im] as f64) / span_a;
            let dua_db = (ua[jp * w + i] as f64 - ua[jm * w + i] as f64) / span_b;
            let dub_db = (ub[jp * w + i] as f64 - ub[jm * w + i] as f64) / span_b;
            let om = (dub_da - dua_db).abs();
            vort[idx] = om as f32;
            max_vort = max_vort.max(om);
            let s_ab = 0.5 * (dua_db + dub_da);
            let s_mag = (2.0 * (dua_da * dua_da + dub_db * dub_db + 2.0 * s_ab * s_ab)).sqrt();
            let nu_val = eval_nu_eff_local(s_mag, nu_base, les_delta, rheo_cy, rheo);
            nu_eff[idx] = nu_val as f32;
            max_nu = max_nu.max(nu_val);
        }
    }
    (vort, nu_eff, max_vort, max_nu)
}

/// Computes 3D vorticity magnitude `|ω| = |∇ × u|` [1/s] and effective viscosity `ν_eff` [m²/s]
/// on an `nx × ny × nz` block volume `(ux, uy, uz)` with spacing `bs = [dx, dy, dz]` [m].
pub(super) fn compute_vort_and_nu_3d(
    ux: &[f32],
    uy: &[f32],
    uz: &[f32],
    solid: &[u8],
    n: [usize; 3],
    bs: [f64; 3],
    nu_base: f64,
    les_delta: f64,
    rheo_cy: bool,
    rheo: (f64, f64, f64, f64, f64),
) -> (Vec<f32>, Vec<f32>, f64, f64) {
    let [nx, ny, nz] = n;
    let nv = nx * ny * nz;
    let mut vort = vec![0.0_f32; nv];
    let mut nu_eff = vec![nu_base as f32; nv];
    let (mut max_vort, mut max_nu) = (0.0_f64, nu_base);
    if nx < 2 || ny < 2 || nz < 2 || bs[0] <= 0.0 || bs[1] <= 0.0 || bs[2] <= 0.0 {
        return (vort, nu_eff, max_vort, max_nu);
    }
    let at = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;
    for k in 0..nz {
        let km = k.saturating_sub(1);
        let kp = (k + 1).min(nz - 1);
        let dz = ((kp - km) as f64) * bs[2];
        for j in 0..ny {
            let jm = j.saturating_sub(1);
            let jp = (j + 1).min(ny - 1);
            let dy = ((jp - jm) as f64) * bs[1];
            for i in 0..nx {
                let idx = at(i, j, k);
                if solid.get(idx).copied().unwrap_or(0) > 127 {
                    nu_eff[idx] = 0.0;
                    continue;
                }
                let im = i.saturating_sub(1);
                let ip = (i + 1).min(nx - 1);
                let dx = ((ip - im) as f64) * bs[0];
                let (xm, xp) = (at(im, j, k), at(ip, j, k));
                let (ym, yp) = (at(i, jm, k), at(i, jp, k));
                let (zm, zp) = (at(i, j, km), at(i, j, kp));
                let dux_dx = (ux[xp] as f64 - ux[xm] as f64) / dx;
                let duy_dx = (uy[xp] as f64 - uy[xm] as f64) / dx;
                let duz_dx = (uz[xp] as f64 - uz[xm] as f64) / dx;
                let dux_dy = (ux[yp] as f64 - ux[ym] as f64) / dy;
                let duy_dy = (uy[yp] as f64 - uy[ym] as f64) / dy;
                let duz_dy = (uz[yp] as f64 - uz[ym] as f64) / dy;
                let dux_dz = (ux[zp] as f64 - ux[zm] as f64) / dz;
                let duy_dz = (uy[zp] as f64 - uy[zm] as f64) / dz;
                let duz_dz = (uz[zp] as f64 - uz[zm] as f64) / dz;
                let ox = duz_dy - duy_dz;
                let oy = dux_dz - duz_dx;
                let oz = duy_dx - dux_dy;
                let om = (ox * ox + oy * oy + oz * oz).sqrt();
                vort[idx] = om as f32;
                max_vort = max_vort.max(om);
                let sxy = 0.5 * (dux_dy + duy_dx);
                let sxz = 0.5 * (dux_dz + duz_dx);
                let syz = 0.5 * (duy_dz + duz_dy);
                let s_mag = (2.0
                    * (dux_dx * dux_dx
                        + duy_dy * duy_dy
                        + duz_dz * duz_dz
                        + 2.0 * (sxy * sxy + sxz * sxz + syz * syz)))
                .sqrt();
                let nu_val = eval_nu_eff_local(s_mag, nu_base, les_delta, rheo_cy, rheo);
                nu_eff[idx] = nu_val as f32;
                max_nu = max_nu.max(nu_val);
            }
        }
    }
    (vort, nu_eff, max_vort, max_nu)
}

/// Stabilizes explicit sloshing wall-reaction coupling (`FWALL`) applied onto a followed rigid body
/// against added-mass instability via Causin–Gerbeau–Nobile (2005) under-relaxation when the fluid
/// mass exceeds `0.4 × body_mass`: `ω_f = clamp(1.2 / (1 + m_fluid / m_body), 0.15, 1.0)`.
pub(super) fn stabilize_follow_wall_wrench(
    fw: V3,
    tw: V3,
    has_app: &mut bool,
    f_app: &mut V3,
    tq_app: &mut V3,
    m_fluid: f64,
    follow_mass: f64,
) -> (V3, V3) {
    let mu_a = if follow_mass > 1e-12 && m_fluid.is_finite() && m_fluid > 0.0 {
        m_fluid / follow_mass
    } else {
        0.0
    };
    let omega_f = if mu_a > 0.4 { (1.2 / (1.0 + mu_a)).clamp(0.15, 1.0) } else { 1.0 };
    let (f_stab, t_stab) = if !*has_app || omega_f >= 1.0 {
        *has_app = true;
        (fw, tw)
    } else {
        (
            add(scale(fw, omega_f), scale(*f_app, 1.0 - omega_f)),
            add(scale(tw, omega_f), scale(*tq_app, 1.0 - omega_f)),
        )
    };
    *f_app = f_stab;
    *tq_app = t_stab;
    (f_stab, t_stab)
}

/// Automatic startup ramp of the lattice [LBM steps]: the longest of
/// * one acoustic transit of the longest side of the box, `√3 · N_max` steps (the lattice sound speed is `1/√3` cell per
///   step), and
/// * for each axis with the channel boundary choice (velocity inlet at one face, pressure outlet at the other), two
///   periods of its lowest acoustic mode, eight transits of that axis, `8 · √3 · N_axis` steps: a channel that reflects
///   sound at both ends, closed at the inlet (velocity fixed) and open at the outlet (pressure fixed), is a quarter-wave
///   resonator whose lowest mode has the period `T = 4 L / c_s` (four transits). The quintic smooth step carries the
///   mode with the amplitude of the spectrum of its derivative `30 t² (1 − t)²` at the mode frequency, relative to an
///   impulsive start: 0.46 for a ramp of one period, 0.12 for 1.5, 0.029 for two, 0.006 for three. One period leaves
///   about half of the mode, two periods a few percent.
///
/// The result is limited to `cap` steps (a tenth of the run).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct AutoRamp {
    /// ramp length after the cap [steps]
    pub(super) steps: u64,
    /// ramp length of the rule, before the cap [steps]
    pub(super) uncapped: u64,
    /// the axis (0 = x) whose two periods (eight transits) give the ramp; `None`: one transit of the longest side
    pub(super) channel_axis: Option<usize>,
}

pub(super) fn auto_ramp(n: [usize; 3], channel: [bool; 3], cap: f64) -> AutoRamp {
    let transit = |cells: usize| 3.0_f64.sqrt() * cells as f64;
    let n_long = n[0].max(n[1]).max(n[2]);
    let mut best = (transit(n_long), None);
    for a in 0..3 {
        let two_periods = 8.0 * transit(n[a]);
        if channel[a] && two_periods >= best.0 {
            best = (two_periods, Some(a));
        }
    }
    let uncapped = best.0.round().max(0.0);
    AutoRamp { steps: uncapped.min(cap.max(0.0)) as u64, uncapped: uncapped as u64, channel_axis: best.1 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subgrid_model_follows_the_cell_reynolds_number_in_3d() {
        use crate::cfd::defs::SUBGRID_MODES as M;
        // u_lat = 0.1, tau = 0.53: cell Re = 3 * 0.1 / 0.03 = 10 (resolved), tau = 0.505: 60 (not)
        assert!(!subgrid_model(M[0], true, false, false, true, 0.53, 10.0));
        assert!(subgrid_model(M[0], true, false, false, true, 0.505, 60.0));
        // heat transfer, free surface, rheology or the compressible lattice keep it on
        assert!(subgrid_model(M[0], true, false, true, true, 0.53, 10.0));
        assert!(subgrid_model(M[0], true, true, false, true, 0.53, 10.0));
        // 2D: only the stabilizer, and only with the regime option
        assert!(!subgrid_model(M[0], false, false, false, true, 0.53, 10.0));
        assert!(subgrid_model(M[0], false, false, false, true, 0.502, 150.0));
        assert!(!subgrid_model(M[0], false, false, false, false, 0.502, 150.0));
        // forced
        assert!(subgrid_model(M[1], true, false, false, true, 0.53, 1.0));
        assert!(!subgrid_model(M[2], true, false, false, true, 0.505, 60.0));
        assert!(subgrid_model(M[1], false, false, false, true, 0.6, 1.0));
    }

    #[test]
    fn can_pipeline_async_eligibility_matrix() {
        let base = DomainAsyncEligibility { max_applied_r0: 0.25, ..Default::default() };

        // Empty or strongly coupled (Aitken / IQN-ILS) must stay synchronous
        assert!(!cfd_can_pipeline_async(false, &[]));
        assert!(!cfd_can_pipeline_async(true, &[base]));

        // Plain explicit domain with r0 < 0.8 is eligible
        assert!(cfd_can_pipeline_async(false, &[base]));

        // Explicit VOF, thermal, passive, species, reactions, and prescribed non-gas inlets with r0 < 0.8 are eligible
        assert!(cfd_can_pipeline_async(false, &[DomainAsyncEligibility { free_surface: true, ..base }]));
        assert!(cfd_can_pipeline_async(false, &[DomainAsyncEligibility { thermal: true, ..base }]));
        assert!(cfd_can_pipeline_async(
            false,
            &[DomainAsyncEligibility {
                passive: true,
                has_species: true,
                has_reactions: true,
                has_inlets: true,
                ..base
            }]
        ));
        assert!(cfd_can_pipeline_async(
            false,
            &[
                DomainAsyncEligibility { free_surface: true, max_applied_r0: 0.79, ..Default::default() },
                DomainAsyncEligibility { thermal: true, has_species: true, max_applied_r0: 0.0, ..Default::default() },
            ]
        ));

        // Flexible FE coupling must stay synchronous
        assert!(!cfd_can_pipeline_async(false, &[DomainAsyncEligibility { has_flex: true, ..base }]));

        // Gas-network coupled inlets must stay synchronous (require &mut GasRt)
        assert!(!cfd_can_pipeline_async(
            false,
            &[DomainAsyncEligibility { has_inlets: true, has_gas_inlets: true, ..base }]
        ));

        // Two-way particle-cloud coupling must stay synchronous for exact drag momentum conservation
        assert!(!cfd_can_pipeline_async(
            false,
            &[DomainAsyncEligibility { has_two_way_particles: true, ..base }]
        ));

        // External thermal-network coupled walls (`heat_ext`) are safely eligible via explicit
        // 1-step wall-temperature hold and exact `heat_pending` flux conservation when `thermal`
        // is supplied to `begin_async_step_with_thermal`.
        assert!(cfd_can_pipeline_async(
            false,
            &[DomainAsyncEligibility { thermal: true, has_ext_thermal: true, ..base }]
        ));

        // High added-mass ratio (`r0 >= 0.8`) must stay synchronous
        assert!(!cfd_can_pipeline_async(false, &[DomainAsyncEligibility { max_applied_r0: 0.8, ..base }]));
        assert!(!cfd_can_pipeline_async(false, &[DomainAsyncEligibility { max_applied_r0: 1.2, ..base }]));

        // Multi-domain: one ineligible domain blocks pipelining for the study
        assert!(!cfd_can_pipeline_async(
            false,
            &[
                DomainAsyncEligibility { free_surface: true, ..base },
                DomainAsyncEligibility { has_inlets: true, has_gas_inlets: true, ..base },
            ]
        ));

        // Diagnostic messages clearly state engagement/rejection reasons.
        let ok_msg = cfd_async_pipeline_diagnostic(
            false,
            &[("cfd_a", DomainAsyncEligibility { thermal: true, has_ext_thermal: true, ..base }), ("cfd_b", base)],
            false,
            true,
        )
        .expect("should be eligible");
        assert!(ok_msg.contains("async CFD eligible"));
        assert!(ok_msg.contains("wired thermal-network"));
        assert!(ok_msg.contains("shared GPU"));

        let err_strong = cfd_async_pipeline_diagnostic(true, &[("cfd_a", base)], false, false).unwrap_err();
        assert!(err_strong.contains("strong fluid-structure coupling"));
        let err_flex = cfd_async_pipeline_diagnostic(
            false,
            &[("wing", DomainAsyncEligibility { has_flex: true, ..base })],
            false,
            false,
        )
        .unwrap_err();
        assert!(err_flex.contains("wing") && err_flex.contains("flexible FE"));
        let err_r0 = cfd_async_pipeline_diagnostic(
            false,
            &[("buoy", DomainAsyncEligibility { max_applied_r0: 0.9, ..base })],
            false,
            false,
        )
        .unwrap_err();
        assert!(err_r0.contains("buoy") && err_r0.contains("r0 >= 0.8"));
        let err_part = cfd_async_pipeline_diagnostic(
            false,
            &[("bed", DomainAsyncEligibility { has_two_way_particles: true, ..base })],
            false,
            false,
        )
        .unwrap_err();
        assert!(err_part.contains("bed") && err_part.contains("two-way particle-cloud"));
    }

    #[test]
    fn rt_fast_mode_gating_precision_batch_max_and_async_thermal_hold() {
        // 1. Precision auto-selection: Regular mode keeps FP32 in 2D and FP16S in 3D;
        //    RT fast mode upgrades Automatic 2D to FP16S while respecting explicit FP32 lock.
        assert_eq!(resolve_init_fp(PRECISIONS[0], false, false), "FP32");
        assert_eq!(resolve_init_fp(PRECISIONS[0], true, false), "FP16S");
        assert_eq!(resolve_init_fp(PRECISIONS[1], false, false), "FP32");
        assert_eq!(resolve_init_fp(PRECISIONS[1], true, false), "FP32");
        assert_eq!(resolve_init_fp(PRECISIONS[2], false, false), "FP16S");

        assert_eq!(resolve_init_fp(PRECISIONS[0], false, true), "FP16S");
        assert_eq!(resolve_init_fp(PRECISIONS[0], true, true), "FP16S");
        assert_eq!(resolve_init_fp(PRECISIONS[1], false, true), "FP32");
        assert_eq!(resolve_init_fp(PRECISIONS[1], true, true), "FP32");
        assert_eq!(resolve_init_fp(PRECISIONS[2], false, true), "FP16S");

        // 2. Dynamic sub-rate batch_max: 6 in regular, 12 in RT fast when fsi_iter <= 1, env wins.
        assert_eq!(effective_batch_max_for(None, false, 1), 6);
        assert_eq!(effective_batch_max_for(None, true, 1), 12);
        assert_eq!(effective_batch_max_for(None, true, 4), 6);
        assert_eq!(effective_batch_max_for(Some(3), true, 1), 3);

        // 3. Async pipeline with wired thermal network (`heat_ext`) is eligible in both regular
        //    and RT fast mode (while strong, flex, gas inlets, and r0 >= 0.8 stay blocked).
        let ext_th =
            DomainAsyncEligibility { thermal: true, has_ext_thermal: true, max_applied_r0: 0.25, ..Default::default() };
        assert!(cfd_can_pipeline_async_rt(false, &[ext_th], false));
        assert!(cfd_can_pipeline_async_rt(false, &[ext_th], true));
        assert!(!cfd_can_pipeline_async_rt(true, &[ext_th], true));
        assert!(!cfd_can_pipeline_async_rt(false, &[DomainAsyncEligibility { has_flex: true, ..ext_th }], true));
        assert!(!cfd_can_pipeline_async_rt(false, &[DomainAsyncEligibility { has_gas_inlets: true, ..ext_th }], true));
        assert!(!cfd_can_pipeline_async_rt(false, &[DomainAsyncEligibility { max_applied_r0: 0.8, ..ext_th }], true));
    }

    #[test]
    fn mach_regime_and_compressible_scaling() {
        use crate::cfd::defs::COMPRESSIBILITY_MODES;
        let air = "Air (20 °C, 1 atm)";
        let lo = MachRegimeInfo::evaluate(air, COMPRESSIBILITY_MODES[0], 1.4, 293.15, 1005.0, 50.0, false, false);
        assert_eq!(lo.regime, MachRegime::Incompressible);
        assert!(!lo.use_compressible);
        assert!((lo.c0 - 343.287).abs() < 0.05);

        let tr = MachRegimeInfo::evaluate(air, COMPRESSIBILITY_MODES[0], 1.4, 293.15, 1005.0, 275.0, false, false);
        assert_eq!(tr.regime, MachRegime::Transonic);
        assert!(tr.use_compressible);

        let sup = MachRegimeInfo::evaluate(air, COMPRESSIBILITY_MODES[0], 1.4, 293.15, 1005.0, 700.0, false, false);
        assert_eq!(sup.regime, MachRegime::Supersonic);
        assert!(sup.use_compressible);

        let hyp = MachRegimeInfo::evaluate(air, COMPRESSIBILITY_MODES[0], 1.4, 293.15, 1005.0, 2000.0, false, false);
        assert_eq!(hyp.regime, MachRegime::Hypersonic);
        assert!(hyp.use_compressible);
        assert!(hyp.t0_stag_k > 2000.0);

        let forced_inc =
            MachRegimeInfo::evaluate(air, COMPRESSIBILITY_MODES[1], 1.4, 293.15, 1005.0, 700.0, false, false);
        assert!(!forced_inc.use_compressible);

        let water =
            MachRegimeInfo::evaluate("Water (20 °C)", COMPRESSIBILITY_MODES[0], 1.4, 293.15, 4182.0, 600.0, false, false);
        assert_eq!(water.c0, 1482.0);
        assert!(!water.use_compressible);

        let sc = comp_lattice_scaling(1.4, 2.0, true, 0.01, sup.c0);
        let theta_stag_2: f64 = 1.0 + 0.5 * (1.4 - 1.0) * 2.0 * 2.0;
        let cfl = (2.0 + theta_stag_2.sqrt().max(1.0)) * sc.c0_lat;
        assert!(cfl <= 0.26 + 1e-12);
        assert!((sc.theta0 - sc.c0_lat * sc.c0_lat / 1.4).abs() < 1e-15);
        assert!((sc.u_ref_lat - 2.0 * sc.c0_lat).abs() < 1e-15);
        assert!((sc.dt - sc.c0_lat * 0.01 / sup.c0).abs() < 1e-15);

        assert_eq!(resolve_init_fp_with_comp(PRECISIONS[2], true, true, true), "FP32");
        assert_eq!(resolve_init_fp_with_comp(PRECISIONS[0], true, false, true), "FP32");
    }
}

#[cfg(test)]
mod interface_arithmetic_tests {
    use super::super::Corr;
    use super::super::helpers::{nusselt, nusselt_natural, perp, probe_dp_hydro, ring_dirs, startup_ramp, yaw};
    use super::*;
    use crate::cfd::geom::{qaxis, unit};

    fn close(got: f64, want: f64, tol: f64, what: &str) {
        assert!((got - want).abs() <= tol * want.abs().max(1e-300), "{what}: got {got}, expected {want}");
    }

    #[test]
    fn forced_convection_correlations_match_their_published_forms() {
        // Ranz–Marshall sphere: Nu = 2 + 0.6 Re^(1/2) Pr^(1/3)
        close(nusselt(Corr::Sphere, 100.0, 0.7), 7.327_424_010, 1e-9, "sphere Re = 100, Pr = 0.7");
        // Churchill–Bernstein cylinder
        close(nusselt(Corr::Cylinder, 1000.0, 0.71), 16.018_791_874, 1e-9, "cylinder Re = 1e3, Pr = 0.71");
        close(nusselt(Corr::Cylinder, 1.0e5, 0.71), 215.346_093_02, 1e-9, "cylinder Re = 1e5, Pr = 0.71");
        // flat plate: laminar 0.664 Re^(1/2) Pr^(1/3), mixed 0.037 Re^(4/5) - 871 above Re = 5e5
        close(nusselt(Corr::Plate, 1.0e4, 1.0), 66.4, 1e-12, "plate laminar");
        close(nusselt(Corr::Plate, 1.0e6, 1.0), 1463.542_174_6, 1e-9, "plate mixed");
        // no flow: pure conduction limits of the sphere (Nu = 2) and of the cylinder's correlation (0.3)
        close(nusselt(Corr::Sphere, 0.0, 0.7), 2.0, 1e-12, "sphere at rest");
        close(nusselt(Corr::Cylinder, 0.0, 0.7), 0.3, 1e-12, "cylinder at rest");
        assert_eq!(nusselt(Corr::Plate, 0.0, 0.7), 0.0);
        // a negative Reynolds number (a sampled speed of the wrong sign) is clamped, not NaN
        assert!(nusselt(Corr::Cylinder, -5.0, 0.7).is_finite());
        // heat transfer grows with the flow
        for c in [Corr::Sphere, Corr::Cylinder, Corr::Plate] {
            let mut prev = 0.0;
            for re in [1.0, 10.0, 100.0, 1.0e3, 1.0e4] {
                let nu = nusselt(c, re, 0.71);
                assert!(nu > prev, "Nu must rise with Re (Re = {re})");
                prev = nu;
            }
        }
    }

    #[test]
    fn natural_convection_correlations_match_churchill_and_chu() {
        close(nusselt_natural(Corr::Cylinder, 1.0e6, 0.7), 14.510_190_847, 1e-9, "horizontal cylinder Ra = 1e6");
        close(nusselt_natural(Corr::Sphere, 1.0e6, 0.7), 16.349_707_339, 1e-9, "sphere Ra = 1e6");
        close(nusselt_natural(Corr::Plate, 1.0e9, 0.7), 122.615_057_66, 1e-9, "vertical plate Ra = 1e9");
        // conduction limits Ra -> 0: sphere 2, cylinder 0.6^2, plate 0.825^2
        close(nusselt_natural(Corr::Sphere, 0.0, 0.7), 2.0, 1e-12, "sphere conduction");
        close(nusselt_natural(Corr::Cylinder, 0.0, 0.7), 0.36, 1e-12, "cylinder conduction");
        close(nusselt_natural(Corr::Plate, 0.0, 0.7), 0.680_625, 1e-12, "plate conduction");
    }

    #[test]
    fn startup_ramp_is_a_smooth_step() {
        assert_eq!(startup_ramp(1.0, 0.0), 1.0, "no ramp: full value at once");
        assert_eq!(startup_ramp(-1.0, 2.0), 0.0);
        assert_eq!(startup_ramp(0.0, 2.0), 0.0);
        close(startup_ramp(1.0, 2.0), 0.5, 1e-15, "half way");
        assert_eq!(startup_ramp(2.0, 2.0), 1.0);
        assert_eq!(startup_ramp(5.0, 2.0), 1.0);
        // monotone, with zero slope at both ends (smootherstep 6x^5 - 15x^4 + 10x^3)
        let mut prev = 0.0;
        for k in 1..=100 {
            let v = startup_ramp(k as f64 * 0.02, 2.0);
            assert!(v >= prev, "ramp must not decrease");
            prev = v;
        }
        assert!(startup_ramp(0.002, 2.0) < 1e-8 && 1.0 - startup_ramp(1.998, 2.0) < 1e-8);
    }

    #[test]
    fn hydrostatic_pressure_difference_of_a_probe_pair() {
        // 2 m of water column below the reference probe: rho g dz
        close(
            probe_dp_hydro(1000.0, [0.0, 0.0, -9.81], [0.0, 0.0, 2.0], false),
            -19_620.0,
            1e-12,
            "probe 2 m above its reference",
        );
        // the lattice already carries the weight (free surface, closed particle boxes): nothing added
        assert_eq!(probe_dp_hydro(1000.0, [0.0, 0.0, -9.81], [0.0, 0.0, 2.0], true), 0.0);
        // horizontal separation: no hydrostatic part
        assert_eq!(probe_dp_hydro(1000.0, [0.0, 0.0, -9.81], [1.0, 0.5, 0.0], false), 0.0);
    }

    #[test]
    fn sample_directions_and_frames_are_orthonormal() {
        for a in [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], unit([1.0, 2.0, 3.0]), unit([-0.3, 0.1, 0.9])] {
            let (e1, e2) = perp(a);
            for v in [e1, e2] {
                close(norm(v), 1.0, 1e-12, "unit length");
            }
            assert!(
                dot(e1, a).abs() < 1e-12 && dot(e2, a).abs() < 1e-12 && dot(e1, e2).abs() < 1e-12,
                "not orthogonal for {a:?}"
            );
            // right-handed: a x e1 = e2
            assert!(norm(sub(cross(a, e1), e2)) < 1e-12, "not right-handed for {a:?}");
        }
        // approach-flow rings: unit vectors that balance (no preferred direction)
        for (dim3, n) in [(false, 8usize), (true, 14)] {
            let dirs = ring_dirs(dim3);
            assert_eq!(dirs.len(), n);
            let mut sum = [0.0; 3];
            for d in &dirs {
                close(norm(*d), 1.0, 1e-12, "ring direction");
                sum = add(sum, *d);
            }
            assert!(norm(sum) < 1e-12, "ring directions do not cancel: {sum:?}");
        }
        assert!(ring_dirs(false).iter().all(|d| d[2] == 0.0), "2D ring leaves the plane");
        // yaw of a rotation about z
        for a in [-2.5, -0.4, 0.0, 0.7, 3.0] {
            close(yaw(qaxis([0.0, 0.0, 1.0], a)), a, 1e-12, "yaw");
        }
    }

    fn close_v3(got: V3, want: V3, tol: f64, what: &str) {
        let scale_w = norm(want).max(1.0);
        assert!(norm(sub(got, want)) <= tol * scale_w, "{what}: got {got:?}, expected {want:?}");
    }

    /// Resultant rigid-body wrench `(F [N], M [N·m])` about `ref_point` from discrete marker forces.
    fn markers_wrench_about(positions: &[V3], forces: &[V3], ref_point: V3) -> (V3, V3) {
        let mut f_sum = [0.0; 3];
        let mut m_sum = [0.0; 3];
        for (&x, &f) in positions.iter().zip(forces.iter()) {
            f_sum = add(f_sum, f);
            m_sum = add(m_sum, cross(sub(x, ref_point), f));
        }
        (f_sum, m_sum)
    }

    #[test]
    fn rigid_body_wrench_transfer_and_buoyancy_in_offset_rotated_frame() {
        let body_pos = [1.5, -2.0, 0.7];
        let body_q = qaxis(unit([1.0, 2.0, -1.0]), 1.1);
        let off = [0.3, -0.4, 0.25];
        let q_off = qaxis([0.0, 1.0, 0.0], 0.4);
        let c = add(body_pos, qrot(body_q, off));
        let q = qmul(body_q, q_off);

        let rho = 1025.0;
        let v_disp = 0.08;
        let c_buoy_local = [0.1, 0.2, -0.05];
        let g = [0.0, 0.0, -9.81];
        let (f_buoy, p_buoy) = body_buoyancy_wrench(c, q, v_disp, c_buoy_local, rho, g);
        close_v3(f_buoy, [0.0, 0.0, rho * v_disp * 9.81], 1e-12, "Archimedes buoyancy force");
        close_v3(p_buoy, add(c, qrot(q, c_buoy_local)), 1e-12, "world center of buoyancy");

        // Discrete markers around offset center `c` -> resultant wrench about `c` vs `body_pos`
        let marker_local = [[0.2, 0.0, 0.0], [-0.2, 0.15, 0.1], [0.05, -0.25, 0.3], [-0.1, 0.05, -0.2]];
        let marker_pos: Vec<V3> = marker_local.iter().map(|&p| add(c, qrot(q, p))).collect();
        let marker_f = [[12.0, -4.0, 3.0], [-5.0, 8.0, 2.0], [3.5, 1.5, -7.0], [1.5, -2.5, 4.0]];
        let (f_flow, tq_flow_c) = markers_wrench_about(&marker_pos, &marker_f, c);
        let (f_flow_b, tq_flow_b) = markers_wrench_about(&marker_pos, &marker_f, body_pos);
        close_v3(f_flow, f_flow_b, 1e-12, "force invariant to reference point");
        close_v3(tq_flow_b, add(tq_flow_c, cross(sub(c, body_pos), f_flow)), 1e-12, "parallel-axis wrench shift");

        // Transfer combined flow + buoyancy wrench to body-local frame
        let (fl, tl) = rigid_body_local_wrench(f_flow, tq_flow_c, c, f_buoy, p_buoy, body_pos, body_q);
        let f_world_want = add(f_flow, f_buoy);
        let m_body_want = add(tq_flow_b, cross(sub(p_buoy, body_pos), f_buoy));
        close_v3(qrot(body_q, fl), f_world_want, 1e-12, "rotated local force matches world total");
        close_v3(qrot(body_q, tl), m_body_want, 1e-12, "rotated local torque matches world total about body_pos");
        close(norm(fl), norm(f_world_want), 1e-12, "force norm preserved by rotation");
        close(norm(tl), norm(m_body_want), 1e-12, "torque norm preserved by rotation");

        // Exact sign reversal when forces, torques, and gravity flip sign
        let (fb_neg, pb_neg) = body_buoyancy_wrench(c, q, v_disp, c_buoy_local, rho, scale(g, -1.0));
        let (fl_neg, tl_neg) =
            rigid_body_local_wrench(scale(f_flow, -1.0), scale(tq_flow_c, -1.0), c, fb_neg, pb_neg, body_pos, body_q);
        close_v3(fl_neg, scale(fl, -1.0), 1e-12, "force sign reversal");
        close_v3(tl_neg, scale(tl, -1.0), 1e-12, "torque sign reversal");
    }

    #[test]
    fn ibm_lattice_scaling_marker_rotation_pressure_and_enclosed_fluid() {
        // 3D and 2D lattice scales
        let (rho, dx, dtl, span) = (1.2, 0.01, 2e-4, 0.5);
        let (fs3, ts3) = lattice_load_scales(rho, dx, dtl, span, true);
        let (fs2, ts2) = lattice_load_scales(rho, dx, dtl, span, false);
        close(fs3, rho * dx.powi(4) / (dtl * dtl), 1e-12, "3D force scale");
        close(ts3, fs3 * dx, 1e-12, "3D torque scale");
        close(fs2, fs3 * (span / dx), 1e-12, "2D force scale includes span/dx");
        close(ts2, ts3 * (span / dx), 1e-12, "2D torque scale includes span/dx");

        // Momentum-conserving impulse spread across alternating 4- and 5-step calls (dt = 4.5 dtl)
        let dt = 4.5 * dtl;
        let k4 = impulse_scale_factor(4, dtl, dt);
        let k5 = impulse_scale_factor(5, dtl, dt);
        close((k4 + k5) * dt, 9.0 * dtl, 1e-12, "impulses telescope across alternating step counts");
        assert_eq!(impulse_scale_factor(0, dtl, 0.5 * dtl), 1.0, "sub-LBM step holds mean");

        // 2D planar wrench masking vs 3D full wrench
        let raw = [1.0, -2.0, 3.0, 4.0, -5.0, 6.0];
        let (f3, m3) = scale_lattice_wrench(raw, fs3, ts3, k4, true);
        let (f2, m2) = scale_lattice_wrench(raw, fs2, ts2, k4, false);
        close_v3(f3, [fs3 * k4, -2.0 * fs3 * k4, 3.0 * fs3 * k4], 1e-12, "3D wrench force");
        close_v3(m3, [4.0 * ts3 * k4, -5.0 * ts3 * k4, 6.0 * ts3 * k4], 1e-12, "3D wrench torque");
        close_v3(f2, [fs2 * k4, -2.0 * fs2 * k4, 0.0], 1e-12, "2D masks Fz");
        close_v3(m2, [0.0, 0.0, 6.0 * ts2 * k4], 1e-12, "2D masks Mx, My");

        // Marker force mid-step Rodrigues rotation: w = [0, 0, pi] over dt = 1.0 -> 90 deg rotation
        let fm_rot = ibm_marker_force_si([1.0, 0.0, 2.0], 10.0, 1.0, [0.0, 0.0, PI], 1.0, true);
        close_v3(fm_rot, [0.0, 10.0, 20.0], 1e-12, "3D marker force mid-step rotation");
        let fm_2d = ibm_marker_force_si([1.0, 0.0, 2.0], 10.0, 1.0, [0.0, 0.0, PI], 1.0, false);
        close_v3(fm_2d, [0.0, 10.0, 0.0], 1e-12, "2D marker force masks z before rotation");

        // Marker surface pressure: single-sided, two-sided shell, and normal-less marker
        close(ibm_marker_pressure_pa(1.2, 0.5, [0.0, 1.0, 0.0], false, 100.0), 120.0, 1e-12, "single-sided pressure");
        close(
            ibm_marker_pressure_pa(1.2, 0.5, [0.0, 1.0, 0.0], true, 100.0),
            70.0,
            1e-12,
            "two-sided shell pressure jump",
        );
        assert!(ibm_marker_pressure_pa(1.2, 0.5, [0.0, 0.0, 0.0], true, 100.0).is_nan());

        // Enclosed fluid rigid-motion wrench: rotated anisotropic inertia tensor + offset COM
        // Local principal inertia diag(1, 3, 5) rotated +90 deg about z -> world diag(3, 1, 5).
        let j_loc = [[1.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 5.0]];
        let q_z90 = qaxis([0.0, 0.0, 1.0], 0.5 * PI);
        let c_loc = [0.2, 0.0, 0.0]; // rotated -> r = [0, 0.2, 0]
        let vol = 0.05;
        let rho_f = 1000.0;
        let a = [2.0, 0.0, -1.0];
        let alpha = [0.5, -0.3, 1.2];
        let w = [1.0, 2.0, 0.0];
        let (fc, tc) = enclosed_fluid_rigid_wrench(vol, c_loc, j_loc, q_z90, a, alpha, w, rho_f, true);
        // r = [0, 0.2, 0], alpha x r = [-0.24, 0, 0.1], w x (w x r) = [2, -1, 0] * 0.2 = [0.4, -0.2, 0]
        let r = [0.0, 0.2, 0.0];
        let ac_want = [2.0 - 0.24 + 0.4, 0.0 - 0.2, -1.0 + 0.1];
        let fc_want = scale(ac_want, rho_f * vol);
        // J_w = rho * diag(3, 1, 5): J_w*alpha = rho*[1.5, -0.3, 6.0], J_w*w = rho*[3, 2, 0],
        // w x (J_w w) = rho * [0, 0, 1*2 - 2*3] = rho * [0, 0, -4]
        let tc_want = add(cross(r, fc_want), scale([1.5, -0.3, 6.0 - 4.0], rho_f));
        close_v3(fc, fc_want, 1e-12, "enclosed fluid rigid-motion force");
        close_v3(tc, tc_want, 1e-12, "enclosed fluid rigid-motion torque with gyroscopic coupling");

        let (fc2, tc2) = enclosed_fluid_rigid_wrench(vol, c_loc, j_loc, q_z90, a, alpha, w, rho_f, false);
        close_v3(fc2, [fc_want[0], fc_want[1], 0.0], 1e-12, "2D enclosed force masks z");
        close_v3(tc2, [0.0, 0.0, tc_want[2]], 1e-12, "2D enclosed torque keeps z only");
    }

    #[test]
    fn rotor_actuator_blade_element_torque_split_and_power() {
        // 1. Actuator-disk blade element theory: hover inflow, sign check, tip-loss limit, zero-speed guard
        let (ri, dr, rt, chord, beta, blades, rho, omega, ua, ut) =
            (0.18, 0.04, 0.25, 0.03, 10f64.to_radians(), 2usize, 1.225, 300.0, -2.0, 0.0);
        let (thr, ftan) = actuator_annulus_loads(ri, dr, rt, chord, beta, blades, rho, omega, ua, ut);
        assert!(thr > 0.0, "positive pitch + positive omega must produce positive thrust: {thr}");
        assert!(ftan < 0.0, "aerodynamic drag must oppose positive rotation: {ftan}");
        // Direct analytic verification of BET equation
        let (va, vt) = (-ua, omega * ri - ut);
        let w2 = va * va + vt * vt;
        let wm = w2.sqrt();
        let phi = va.atan2(vt);
        let (cl, cd) = polar(beta - phi);
        let f_tip = 2.0 / PI
            * (-(blades as f64) * (rt - ri) / (2.0 * ri * phi.sin().abs().max(0.02))).exp().clamp(0.0, 1.0).acos();
        let qd = 0.5 * rho * w2 * chord * dr * blades as f64 * f_tip;
        close(thr, qd * (cl * (vt / wm) + cd * (-va / wm)), 1e-12, "BET thrust analytic formula");
        close(ftan, qd * (cl * (-va / wm) + cd * (-vt / wm)), 1e-12, "BET tangential force analytic formula");
        // Tip limit ri == rt -> Prandtl tip loss F_tip = 0 -> zero loads
        assert_eq!(actuator_annulus_loads(rt, dr, rt, chord, beta, blades, rho, omega, ua, ut), (0.0, 0.0));
        // Zero relative speed -> zero loads
        assert_eq!(actuator_annulus_loads(ri, dr, rt, chord, beta, blades, rho, 0.0, 0.0, 0.0), (0.0, 0.0));

        // 2. Rotor load split to shaft vs mount housing in offset & tilted frame
        let body_pos = [0.5, -0.3, 1.0];
        let body_q = qaxis(unit([0.3, -0.5, 0.8]), 0.65);
        let q_off = qaxis([1.0, 0.0, 0.0], 0.25);
        let hub_pos = add(body_pos, qrot(body_q, [0.4, 0.2, 0.15]));
        let axis = qrot(qmul(body_q, q_off), [0.0, 0.0, 1.0]);
        let (e1, e2) = perp(axis);

        // Aerodynamic wrench: T = 18 N along axis, side force 3 N along e1, drag torque -0.45 N*m along axis,
        // pitching moment 0.22 N*m along e2
        let f_world = add(scale(axis, 18.0), scale(e1, 3.0));
        let tq_world = add(scale(axis, -0.45), scale(e2, 0.22));

        for &sense in &[1.0, -1.0] {
            let spin = scale(axis, sense);
            let with_shaft = rotor_load_split(f_world, tq_world, hub_pos, body_pos, body_q, q_off, sense, true);
            let no_shaft = rotor_load_split(f_world, tq_world, hub_pos, body_pos, body_q, q_off, sense, false);

            close(with_shaft.thrust, 18.0, 1e-12, "thrust along tilted axis");
            close(with_shaft.side_force, 3.0, 1e-12, "side force perpendicular to axis");
            close(with_shaft.shaft_torque, -0.45 * sense, 1e-12, "shaft torque flips with rotor sense");
            close(with_shaft.drive_torque, 0.45 * sense, 1e-12, "drive torque = -shaft_torque");

            // Exact world-frame force & torque conservation: shaft + mount == total wrench about body_pos
            let m_total_about_body = add(tq_world, cross(sub(hub_pos, body_pos), f_world));
            close_v3(
                qrot(body_q, with_shaft.mount_force_local),
                f_world,
                1e-12,
                "mount carries full force (with shaft)",
            );
            close_v3(
                add(qrot(body_q, with_shaft.mount_torque_local), scale(spin, with_shaft.shaft_torque)),
                m_total_about_body,
                1e-12,
                "shaft + mount torque closes angular momentum balance",
            );
            // Prescribed speed (no shaft): implicit motor on mount takes full yaw reaction torque
            close_v3(
                qrot(body_q, no_shaft.mount_force_local),
                f_world,
                1e-12,
                "mount carries full force (prescribed RPM)",
            );
            close_v3(
                qrot(body_q, no_shaft.mount_torque_local),
                m_total_about_body,
                1e-12,
                "mount takes full yaw reaction without shaft",
            );
        }

        // 3. Rotor power & dimensionless performance (forward flight, hover, reversed spin, windmilling, stopped)
        let (r_rad, rho_a, om, t_n, q_dr, v_ax) = (0.25, 1.225, 200.0, 12.0, 0.35, 4.0);
        let perf = rotor_performance(t_n, q_dr, om, r_rad, rho_a, v_ax);
        let n_rps = om / (2.0 * PI);
        let d_m = 2.0 * r_rad;
        let p_w = q_dr * om;
        close(perf.power, p_w, 1e-12, "shaft power P = Q * omega");
        close(perf.ct, t_n / (rho_a * n_rps.powi(2) * d_m.powi(4)), 1e-12, "C_T");
        close(perf.cp, p_w / (rho_a * n_rps.powi(3) * d_m.powi(5)), 1e-12, "C_P");
        close(perf.j, v_ax / (n_rps * d_m), 1e-12, "advance ratio J");
        close(perf.eta, t_n * v_ax / p_w, 1e-12, "propulsive efficiency T*V/P");
        close(
            perf.fm,
            t_n.powf(1.5) / (p_w * (2.0 * rho_a * PI * r_rad * r_rad).sqrt()),
            1e-12,
            "hover figure of merit",
        );
        close(perf.power_loading, t_n / p_w, 1e-12, "power loading T/P");

        // Reversed spin (negative omega & negative drive_torque) still draws positive drive power
        let perf_rev = rotor_performance(t_n, -q_dr, -om, r_rad, rho_a, 0.0);
        close(perf_rev.power, p_w, 1e-12, "reversed spin power positive");
        assert_eq!(perf_rev.eta, 0.0, "static thrust has zero propulsive efficiency");

        // Windmilling (flow drives shaft: omega > 0, drive_torque < 0) -> negative power, guarded metrics
        let perf_wm = rotor_performance(-2.0, -0.2, om, r_rad, rho_a, 10.0);
        close(perf_wm.power, -40.0, 1e-12, "windmilling power negative");
        assert_eq!((perf_wm.eta, perf_wm.fm, perf_wm.power_loading), (0.0, 0.0, 0.0));

        // Stopped / very slow rotor: dimensionless coefficients guarded against 0/0
        let perf_slow = rotor_performance(0.1, 0.01, 0.5, r_rad, rho_a, 1.0);
        assert_eq!((perf_slow.ct, perf_slow.cp, perf_slow.j, perf_slow.eta, perf_slow.fm), (0.0, 0.0, 0.0, 0.0, 0.0));
    }

    #[test]
    fn heat_bookkeeping_correlation_and_resolved_energy_conservation() {
        // 1. Correlation mode: exact cumulative energy conservation across varying T_w, g, sign reversal, and nsteps == 0
        let dt = 0.01;
        let mut heat_pending = 0.0;
        let mut sum_node_j = 0.0;
        let mut sum_fluid_j = 0.0;
        let mut cpl_g = 12.0;
        let mut cpl_tf = 300.0;
        let traj = [
            // (tw_node, g_next, tf_next, nsteps)
            (350.0, 15.0, 302.0, 5u64),
            (360.0, 18.0, 305.0, 4u64),
            (340.0, 18.0, 305.0, 0u64), // zero-LBM-step gap: node heat waits in heat_pending
            (320.0, 10.0, 310.0, 5u64),
            (280.0, 14.0, 310.0, 5u64), // sign reversal: cold wall cools fluid (negative energy)
            (275.0, 14.0, 308.0, 0u64),
            (290.0, 12.0, 305.0, 4u64),
            (330.0, 16.0, 300.0, 5u64),
        ];
        for &(tw, g_next, tf_next, nsteps) in &traj {
            // Thermal step delivers Q_node = cpl_g * (tw - cpl_tf) over dt
            let q_node = cpl_g * (tw - cpl_tf);
            sum_node_j += q_node * dt;
            heat_pending = heat_pending_after_thermal_step(HeatMode::Corr, true, heat_pending, 0.0, q_node, dt);
            if nsteps > 0 {
                let (e_inj, pend_after) = correlation_heat_injection(true, cpl_g, cpl_tf, tw, dt, dt, heat_pending);
                heat_pending = pend_after;
                sum_fluid_j += e_inj;
            }
            assert!(
                ((sum_fluid_j + heat_pending) - sum_node_j).abs() < 1e-11,
                "correlation energy conservation broken: fluid={sum_fluid_j}, pending={heat_pending}, node={sum_node_j}"
            );
            cpl_g = g_next;
            cpl_tf = tf_next;
        }
        // Unwired prescribed wall leaves heat_pending unchanged
        let (e_unwired, p_unwired) = correlation_heat_injection(false, 20.0, 300.0, 350.0, dt, 2.0 * dt, 1.25);
        close(e_unwired, 20.0 * 50.0 * 2.0 * dt, 1e-12, "unwired correlation heat");
        close(p_unwired, 1.25, 1e-12, "unwired heat_pending unchanged");
        // Without temperature field, correlation heat_pending does not accumulate
        close(
            heat_pending_after_thermal_step(HeatMode::Corr, false, 0.5, 0.0, 100.0, dt),
            0.5,
            1e-12,
            "carry_t == false",
        );

        // 2. Resolved wall ramp damping (first step, ZOH hold, damped extrapolation, infinite capacity)
        assert_eq!(resolved_wall_ramp(350.0, 340.0, 10.0, 100.0, 0.1, 0.1, true), (350.0, 350.0));
        assert_eq!(resolved_wall_ramp(350.0, f64::NAN, 10.0, 100.0, 0.1, 0.1, false), (350.0, 350.0));
        let (r0, r1) = resolved_wall_ramp(350.0, 340.0, 10.0, 1.0, 0.1, 0.1, false); // a = 1 -> damped by 1/2
        close(r0, 350.0, 1e-12, "ramp start");
        close(r1, 355.0, 1e-12, "ramp damped by 1/(1+a)");
        let (_, r1_inf) = resolved_wall_ramp(350.0, 340.0, 10.0, f64::INFINITY, 0.2, 0.1, false);
        close(r1_inf, 370.0, 1e-12, "infinite capacity linear extrapolation");

        // 3. Resolved mode Robin BC & exact multi-step energy conservation across alternating nsteps & nsteps == 0
        let (dtl, dt_s) = (2e-3, 9e-3);
        let (rho, cp, alpha, dx, area, t_span) = (1.2, 1005.0, 2.2e-5, 0.01, 0.05, 50.0);
        let mut pending = 0.0;
        let mut e_lattice_tot = 0.0;
        let mut e_node_tot = 0.0;
        let cases = [
            // (q_lat_power [W], nsteps, tw_ramp, t_node_actual [K])
            (120.0, 4u64, (350.0, 352.0), 349.0),
            (115.0, 5u64, (349.0, 348.0), 351.0),
            (0.0, 0u64, (351.0, 351.0), 351.0), // zero-LBM-step call: node pays debt only
            (-80.0, 5u64, (280.0, 279.0), 282.0), // cooling wall (negative heat flow)
            (-75.0, 4u64, (282.0, 281.0), 280.0),
            (60.0, 5u64, (330.0, 331.0), 330.5),
        ];
        for &(q_lat, nsteps, tw_ramp, t_node) in &cases {
            let rc = resolved_heat_robin_bc(
                q_lat, nsteps, dtl, dt_s, tw_ramp, 300.0, t_span, 25.0, area, 40, dx, 1.0, rho, cp, alpha, pending,
            );
            // Energy over LBM steps equals study-step energy
            close(rc.q_study * dt_s, q_lat * (nsteps as f64 * dtl), 1e-12, "resolved lattice->study energy match");
            // Robin heat drawn from thermal node at temperature t_node
            let q_node = rc.g_c * (t_node - rc.t_ref) + rc.q_debt;
            close(q_node, rc.g_c * (t_node - rc.twm) + rc.q_study + pending / dt_s, 1e-10, "Robin identity");
            if nsteps == 0 {
                assert_eq!(rc.g_c, 0.0);
                close(q_node * dt_s, pending, 1e-12, "zero-step pays exact debt");
            }
            e_lattice_tot += rc.q_study * dt_s;
            e_node_tot += q_node * dt_s;
            pending = heat_pending_after_thermal_step(HeatMode::Resolved, true, pending, rc.q_study, q_node, dt_s);
            assert!(
                ((e_node_tot + pending) - e_lattice_tot).abs() < 1e-11,
                "resolved energy conservation broken: node={e_node_tot}, pending={pending}, lattice={e_lattice_tot}"
            );
        }
    }

    #[test]
    fn gas_network_inlet_mass_enthalpy_momentum_and_backflow_conservation() {
        // 1. Gas-network reservoir flow extraction & backflow clipping
        let dt = 0.005;
        let (md, h0, bf) = gas_inlet_flow_and_enthalpy(0.2, 1.5e5, || -999.0, dt);
        close(md, 0.2, 1e-12, "forward mass flow");
        close(h0, 7.5e5, 1e-12, "forward specific enthalpy hdot/mdot");
        assert_eq!(bf, 0.0, "no backflow on forward flow");

        let (md_r, h0_r, bf_r) = gas_inlet_flow_and_enthalpy(-0.08, -6.0e4, || 3.0e5, dt);
        assert_eq!(md_r, 0.0, "backflow clipped to zero mass injection");
        close(h0_r, 3.0e5, 1e-12, "backflow falls back to reference enthalpy");
        close(bf_r, 0.08 * dt, 1e-12, "clipped backflow mass recorded");

        // 2. Species remapping from active gas mechanism to full CFD mechanism
        let y_gas = [0.21, 0.72, 0.07];
        let map = [Some(2), Some(0), Some(4)];
        let y_full = remap_gas_species(&y_gas, &map, 5);
        assert_eq!(y_full, vec![0.72, 0.0, 0.21, 0.0, 0.07]);
        close(y_full.iter().sum::<f64>(), 1.0, 1e-12, "species mass-fraction sum conserved");

        // 3. Sensible enthalpy, equivalent temperature, and jet speed
        let (t0d, cp, rho, area) = (300.0, 1005.0, 1.2, 0.01);
        let h_t0 = 3.0e5;
        let h_hot = h_t0 + cp * 200.0; // T_eq = 500 K
        let (q_raw, q_sens, t_eq, u_jet) = inlet_sensible_state(0.12, h_hot, h_t0, t0d, cp, rho, area, true);
        close(q_raw, 0.12 * cp * 200.0, 1e-12, "sensible enthalpy rate");
        close(q_sens, q_raw, 1e-12, "reported sensible enthalpy when carry_t");
        close(t_eq, 500.0, 1e-12, "equivalent inlet temperature");
        close(u_jet, 0.12 / (rho * area), 1e-12, "jet velocity");
        let (_, q_off, _, _) = inlet_sensible_state(0.12, h_hot, h_t0, t0d, cp, rho, area, false);
        assert_eq!(q_off, 0.0, "q_sens is 0 when domain has no temperature field");

        // 4. Multi-step carryover mass & enthalpy conservation + SI jet momentum flux identity
        let dx: f64 = 0.01;
        let dtl = 1e-4;
        let dt_s = 8.5 * dtl; // non-integer ratio -> alternating 8 and 9 LBM steps
        let m_unit = rho * dx.powi(3);
        let (fs, _) = lattice_load_scales(rho, dx, dtl, 1.0, true);
        let t_span = 100.0;
        let per_layer = 16usize;
        let npts = 32usize;
        let mut pending = (0.0, 0.0);
        let mut sum_m_in = 0.0;
        let mut sum_e_in = 0.0;
        let mut sum_m_inj = 0.0;
        let mut sum_e_inj = 0.0;
        let schedule = [
            (0.05, 8u64, 200.0),
            (0.05, 9u64, 200.0),
            (0.05, 0u64, 200.0), // zero-LBM-step gap: mass & enthalpy wait in pending
            (0.05, 9u64, 200.0),
            (0.08, 8u64, 200.0), // step change in mass flow at constant T_eq = 500 K
            (0.08, 9u64, 200.0),
            (0.04, 8u64, -50.0), // cold gas below T0 (negative sensible enthalpy)
            (0.04, 9u64, -50.0),
        ];
        for (idx, &(mdot_k, nsteps, dt_k)) in schedule.iter().enumerate() {
            let q_k = mdot_k * cp * dt_k;
            sum_m_in += mdot_k * dt_s;
            sum_e_in += q_k * dt_s;
            let inj = inlet_step_injection(
                pending, mdot_k, q_k, dt_s, dtl, nsteps, m_unit, cp, t0d, t_span, true, per_layer, npts, true,
            );
            pending = inj.pending_after;
            sum_m_inj += inj.m_kg;
            sum_e_inj += inj.e_j;
            assert!(((sum_m_inj + pending.0) - sum_m_in).abs() < 1e-12, "step {idx}: mass conservation mismatch");
            assert!(
                ((sum_e_inj + pending.1) - sum_e_in).abs() < 1e-10,
                "step {idx}: sensible enthalpy conservation mismatch"
            );
            if nsteps > 0 {
                // Constant-temperature segments preserve exact lattice & physical temperature
                if idx <= 5 {
                    close(inj.t_lat, 1.0 + 200.0 / t_span, 1e-12, "constant-T lattice temperature preserved");
                    close(inj.t_inj_k.unwrap(), t0d + 200.0, 1e-12, "constant-T physical temperature preserved");
                }
                // Analytic jet momentum flux identity: Σ F_SI == mdot_call * u_jet_call
                let mdot_call = inj.m_kg / (nsteps as f64 * dtl);
                let area_layer = per_layer as f64 * dx * dx;
                let u_jet_call = mdot_call / (rho * area_layer);
                let f_si_total = (npts as f64) * inj.f_jet_per_cell * fs;
                close(f_si_total, mdot_call * u_jet_call, 1e-12, "SI jet momentum equals mdot * u_jet");
            } else {
                assert_eq!((inj.m_kg, inj.e_j, inj.m_lat, inj.f_jet_per_cell), (0.0, 0.0, 0.0, 0.0));
                assert!(inj.t_inj_k.is_none());
            }
        }
        // Momentum disabled zeroes VFORCE jet thrust
        let inj_no_mom = inlet_step_injection(
            (0.0, 0.0),
            0.05,
            1000.0,
            dt_s,
            dtl,
            8,
            m_unit,
            cp,
            t0d,
            t_span,
            true,
            per_layer,
            npts,
            false,
        );
        assert_eq!(inj_no_mom.f_jet_per_cell, 0.0);

        // 5. Reservoir back-pressure and temperature feedback to gas network
        let (p_abs, t_fb) = gas_inlet_boundary_state(101_325.0, -420.0, 412.5, t0d, true);
        close(p_abs, 100_905.0, 1e-12, "absolute pressure includes negative gauge pressure");
        close(t_fb, 412.5, 1e-12, "temperature feedback carries fluid T when thermal/passive");
        let (p_abs2, t_fb2) = gas_inlet_boundary_state(101_325.0, 250.0, 412.5, t0d, false);
        close(p_abs2, 101_575.0, 1e-12, "positive gauge pressure");
        close(t_fb2, t0d, 1e-12, "isothermal domain feeds back T0");
    }

    #[test]
    fn flow_stats_vorticity_and_effective_viscosity() {
        // Solid-body rotation in 3D: u = (-Omega * y, Omega * x, 0) => |omega| = 2 * Omega
        let (nx, ny, nz) = (5, 5, 5);
        let bs = [0.1, 0.1, 0.1];
        let omega = 3.0_f64;
        let nv = nx * ny * nz;
        let mut ux = vec![0.0_f32; nv];
        let mut uy = vec![0.0_f32; nv];
        let uz = vec![0.0_f32; nv];
        let solid = vec![0_u8; nv];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = (k * ny + j) * nx + i;
                    let x = i as f64 * bs[0];
                    let y = j as f64 * bs[1];
                    ux[idx] = (-omega * y) as f32;
                    uy[idx] = (omega * x) as f32;
                }
            }
        }
        let (vort, nu_eff, max_vort, _max_nu) =
            compute_vort_and_nu_3d(&ux, &uy, &uz, &solid, [nx, ny, nz], bs, 1.5e-5, 0.1, false, (1.5e-5, 1.5e-5, 0.0, 1.0, 2.0));
        let center = (2 * ny + 2) * nx + 2;
        close(vort[center] as f64, 2.0 * omega, 1e-4, "3D solid-body rotation |omega| = 2*Omega");
        close(max_vort, 2.0 * omega, 1e-4, "max vorticity matches 2*Omega");
        // Pure solid-body rotation has zero strain rate => nu_eff == nu_mol
        close(nu_eff[center] as f64, 1.5e-5, 1e-6, "zero strain rate gives laminar viscosity");

        // Welford mean and RMS over alternating +-1 m/s velocity
        let mut acc = FlowStatsAccum::default();
        let _ = acc.update(&[1.0, 3.0], &[0.0, 0.0], &[], &[0, 0]);
        let (mean, rms, dom_rms) = acc.update(&[3.0, 1.0], &[0.0, 0.0], &[], &[0, 0]);
        close(mean[0] as f64, 2.0, 1e-6, "mean speed = 2 m/s");
        close(rms[0] as f64, 1.0, 1e-6, "RMS fluctuation = 1 m/s");
        close(dom_rms, 1.0, 1e-6, "domain mean RMS = 1 m/s");
    }

    #[test]
    fn follow_wall_wrench_added_mass_stabilization() {
        let mut has = false;
        let mut f_app = [0.0; 3];
        let mut tq_app = [0.0; 3];
        // Light fluid (mu_a <= 0.4) passes through unmodified
        let (f0, _) = stabilize_follow_wall_wrench([10.0, 0.0, 0.0], [0.0; 3], &mut has, &mut f_app, &mut tq_app, 0.1, 1.0);
        assert_eq!(f0, [10.0, 0.0, 0.0]);
        let (f1, _) = stabilize_follow_wall_wrench([20.0, 0.0, 0.0], [0.0; 3], &mut has, &mut f_app, &mut tq_app, 0.1, 1.0);
        assert_eq!(f1, [20.0, 0.0, 0.0]);
        // Heavy fluid (m_f = 1.866, m_b = 0.5 => mu_a = 3.732) under-relaxes smoothly after step 1
        has = false;
        let (fs0, _) = stabilize_follow_wall_wrench([1.0, 0.0, 0.0], [0.0; 3], &mut has, &mut f_app, &mut tq_app, 1.866, 0.5);
        assert_eq!(fs0, [1.0, 0.0, 0.0]);
        let (fs1, _) = stabilize_follow_wall_wrench([-3.0, 0.0, 0.0], [0.0; 3], &mut has, &mut f_app, &mut tq_app, 1.866, 0.5);
        assert!(fs1[0] > -3.0 && fs1[0] < 1.0);
    }

    #[test]
    fn helper_viscosity_round_trip_gives_the_physical_viscosity() {
        // the helper: τ₀ = 3·ν_arg + 1/2, μ₀ = (τ₀ − 1/2)·θ₀ (compressible), ν_eff = μ₀ (ρ₀ = 1)
        let helper_effective = |nu_arg: f64, theta0: f64, comp: bool| {
            let tau0 = 3.0 * nu_arg + 0.5;
            if comp { (tau0 - 0.5) * theta0 } else { (tau0 - 0.5) / 3.0 }
        };
        for &theta0 in &[1.0 / 3.0, 0.0376] {
            for &nu_lat in &[2e-4, 3.7e-3, 0.05, 0.2] {
                let sent = helper_init_viscosity(nu_lat, theta0, true);
                let eff = helper_effective(sent, theta0, true);
                assert!((eff - nu_lat).abs() <= 1e-12 * nu_lat.max(1.0), "θ₀ = {theta0}, ν = {nu_lat}: {eff}");
                // the host's own relaxation time ν_lat/θ₀ + 1/2 is the helper's τ₀
                let tau_host = nu_lat / theta0 + 0.5;
                assert!((3.0 * sent + 0.5 - tau_host).abs() < 1e-12 * tau_host);
            }
        }
        // the incompressible lattice is untouched
        assert_eq!(helper_init_viscosity(0.0123, 1.0 / 3.0, false), 0.0123);
        let eff = helper_effective(helper_init_viscosity(0.0123, 1.0 / 3.0, false), 1.0 / 3.0, false);
        assert!((eff - 0.0123).abs() < 1e-15);
        // θ₀ = 1/3: both conventions coincide
        assert!((helper_init_viscosity(0.0123, 1.0 / 3.0, true) - 0.0123).abs() < 1e-15);
        // the plane Poiseuille mismatch of the old value: 3·θ₀ too small for θ₀ = 0.0376
        let old = helper_effective(0.01, 0.0376, true);
        assert!((old / 0.01 - 3.0 * 0.0376).abs() < 1e-12);
    }

    #[test]
    fn regime_speed_takes_the_largest_setting_object_and_records_the_others() {
        let mut r = RegimeSpeed::default();
        r.add("free stream", 20.0, true);
        r.add("Rotor", 90.0, true);
        r.add("Jet", 250.0, false);
        r.add("Body", 40.0, true);
        assert_eq!(r.speed, 90.0);
        assert_eq!(r.who, "Rotor");
        assert_eq!(r.excluded, vec![("Jet".to_string(), 250.0)]);
        // nothing sets it: zero speed, no source
        let mut q = RegimeSpeed::default();
        q.add("Jet", 250.0, false);
        assert_eq!(q.speed, 0.0);
        assert!(q.who.is_empty());
    }

    #[test]
    fn regime_switch_margin_and_stabilizer_floor() {
        assert_eq!(regime_switch_close(0.31), Some(0.30));
        assert_eq!(regime_switch_close(0.27), Some(0.30));
        assert_eq!(regime_switch_close(0.20), None);
        assert_eq!(regime_switch_close(1.18), Some(1.20));
        assert_eq!(regime_switch_close(0.75), None);
        let (e, d) = nearest_regime_switch(0.25);
        assert!((e - 0.30).abs() < 1e-12 && (d - 0.05).abs() < 1e-12);
        assert_eq!(nearest_regime_switch(1.0).0, 1.20);
        // 2D, incompressible, τ − 1/2 < 0.005 only
        assert!(needs_2d_stabilizer(false, false, 0.5049));
        assert!(!needs_2d_stabilizer(false, false, 0.5051));
        assert!(!needs_2d_stabilizer(true, false, 0.5001));
        assert!(!needs_2d_stabilizer(false, true, 0.5001));
        assert_eq!(compressible_kernel(0.0376), "MUSCL-HLLC finite volume");
        assert_eq!(compressible_kernel(0.2), "hybrid LBM with regularized projection");
    }

    #[test]
    fn automatic_ramp_is_one_transit_of_the_box_or_two_periods_of_a_channel_axis() {
        // 100 x 40 cells without a channel: one transit of the longest side, sqrt(3) * 100 = 173.2 -> 173 steps
        let a = auto_ramp([100, 40, 1], [false; 3], 1.0e9);
        assert_eq!((a.steps, a.uncapped, a.channel_axis), (173, 173, None));
        // a channel along x: two periods = 8 transits, 8 * sqrt(3) * 100 = 1385.6 -> 1386 steps
        let b = auto_ramp([100, 40, 1], [true, false, false], 1.0e9);
        assert_eq!((b.steps, b.channel_axis), (1386, Some(0)));
        // a short channel axis (y, 8 * 1.732 * 40 = 554) is longer than one transit of x (173): y wins
        let c = auto_ramp([100, 40, 1], [false, true, false], 1.0e9);
        assert_eq!((c.steps, c.channel_axis), (554, Some(1)));
        // a very short channel axis (8 * 1.732 * 20 = 277) does not shorten the ramp below one transit of the longest side (693)
        let d = auto_ramp([400, 20, 1], [false, true, false], 1.0e9);
        assert_eq!((d.steps, d.channel_axis), (693, None));
        // two channel axes: the longest
        let e = auto_ramp([100, 40, 60], [true, true, true], 1.0e9);
        assert_eq!((e.steps, e.channel_axis), (1386, Some(0)));
    }

    #[test]
    fn automatic_ramp_is_capped_and_reports_the_uncapped_length() {
        // a tenth of a run of 5000 steps: 500 steps, the channel rule asks for 1386
        let a = auto_ramp([100, 40, 1], [true, false, false], 500.0);
        assert_eq!((a.steps, a.uncapped, a.channel_axis), (500, 1386, Some(0)));
        // a run too short for any ramp
        assert_eq!(auto_ramp([100, 40, 1], [true, false, false], 0.0).steps, 0);
    }
}
