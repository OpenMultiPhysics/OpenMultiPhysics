//! Lumped aerodynamic wind rotor (`wind_rotor`) definition, validation, physics kernel, and runtime.
//!
//! # Governing Equations (SI Units)
//!
//! Let $A = \pi R^2\;\mathrm{[m^2]}$ be the rotor swept area for radius $R > 0\;\mathrm{[m]}$,
//! air density $\rho > 0\;\mathrm{[kg/m^3]}$, unit wind/thrust axis $\hat{\mathbf{a}}$, and
//! nacelle translational and angular velocities $\mathbf{v}_{\mathrm{nac}}, \boldsymbol{\omega}_{\mathrm{nac}}$:
//!
//! $$v_{\mathrm{rel}} = v_w(t) - \mathbf{v}_{\mathrm{nac}} \cdot \hat{\mathbf{a}}\;\mathrm{[m/s]},\qquad
//!   \omega_{\mathrm{rel}} = \omega_{\mathrm{shaft}} - \boldsymbol{\omega}_{\mathrm{nac}} \cdot \hat{\mathbf{a}}\;\mathrm{[rad/s]}.$$
//!
//! The tip speed ratio is $\lambda = |\omega_{\mathrm{rel}}| R / \max(|v_{\mathrm{rel}}|, v_{\min})$.
//! With pitch angle $\beta\;\mathrm{[deg]}$:
//! - Default `"Heier / Slootweg (pitch β)"` mode uses the open 3-blade HAWT fit
//!   (Heier 1998; Slootweg et al. 2003):
//!   $$\frac{1}{\lambda_i} = \frac{1}{\max(\lambda + 0.08\,\beta,\, 10^{-4})} - \frac{0.035}{\beta^3 + 1},$$
//!   $$C_p(\lambda,\beta) = \operatorname{clamp}\!\left(0.5176\left(\frac{116}{\lambda_i} - 0.4\,\beta - 5\right)e^{-21/\lambda_i} + 0.0068\,\lambda,\; 0,\; \frac{16}{27}\right),$$
//!   paired with a smooth actuator-disk / Glauert thrust law $C_t(\lambda,\beta)$.
//! - Optional `"Lookup tables Cp(λ), Ct(λ)"` mode interpolates user-supplied `FnSpec` curves.
//!
//! Above cut-in ($v_{\mathrm{rel}} > v_{\mathrm{cut\_in}}$):
//! $$P = \frac{1}{2}\rho A C_p(\lambda,\beta)\, v_{\mathrm{rel}}^3,\qquad
//!   T_{\mathrm{aero}} = \frac{P\,\omega_{\mathrm{rel}}}{\max(\omega_{\mathrm{rel}}^2,\, \omega_{\min}^2)},\qquad
//!   F_T = \frac{1}{2}\rho A C_t(\lambda,\beta)\, v_{\mathrm{rel}} |v_{\mathrm{rel}}|.$$
//!
//! Aerodynamic thrust $\mathbf{F}_T = F_T \hat{\mathbf{a}}$ acts at `hub_offset` on `nacelle`,
//! giving exact aerodynamic translational damping $\partial F_T / \partial v_{\mathrm{nac}} = -\rho A C_t v_{\mathrm{rel}}$
//! (plus any $\partial C_t / \partial \lambda$ contribution). When both `shaft` and `nacelle`
//! are wired, `shaft_couple_add` applies $+T_{\mathrm{aero}}$ to `shaft` and equal-and-opposite
//! $-T_{\mathrm{aero}}\hat{\mathbf{a}}$ reaction torque to `nacelle` via a rigid body reaction shaft.

use crate::assemble::{Ctx, Probe};
use crate::chrono::{FrameRef, Sim};
use crate::comp_def::{Cat, CompDef, Dim, Domain, Side, interface};
use crate::define_params;
use crate::issue::Issue;
use crate::model::{FnSpec, Project};
use crate::params::P;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex};

/// Component kind identifier for the lumped aerodynamic rotor.
pub const KIND: &str = "wind_rotor";

/// Aerodynamic coefficient models available on `wind_rotor`.
pub const CP_MODELS: &[&str] = &["Heier / Slootweg (pitch β)", "Lookup tables Cp(λ), Ct(λ)"];
const ONLY_LUT: &[&str] = &[CP_MODELS[1]];

/// Result channels emitted by `wind_rotor`: `(name, unit)`.
pub const CHANNELS: &[(&str, &str)] = &[
    ("tip speed ratio", "-"),
    ("Cp", "-"),
    ("Ct", "-"),
    ("relative wind speed", "m/s"),
    ("aerodynamic power", "W"),
    ("aerodynamic torque", "N·m"),
    ("aerodynamic thrust", "N"),
];

define_params! {
    /// Typed parameter schema and runtime accessor for `wind_rotor`.
    pub struct WindRotorParams {
        radius: num("Rotor radius R", "Geometry", "m", 40.0)
            .help("Swept rotor disk radius R [m] (swept area A = π·R²)."),
        rho: num("Air density ρ", "Fluid", "kg/m³", 1.225)
            .help("Ambient air mass density ρ [kg/m³]."),
        wind_speed: func("Wind speed v_w(t)", "Flow", "t [s]", "m/s", FnSpec::Const { v: 10.0 })
            .help("Free-stream axial wind speed v_w(t) [m/s] along the unit axis vector."),
        axis: vec3("Rotor axis (unit vector)", "Geometry", "-", [1.0, 0.0, 0.0])
            .help("World unit direction vector of the rotor thrust and wind axis (automatically normalized)."),
        cp_model: choice("Aerodynamic model", "Performance", CP_MODELS, CP_MODELS[0])
            .help("Analytical Heier/Slootweg Cp(λ,β) and actuator-disk Ct(λ,β) fit, or user lookup tables Cp(λ) and Ct(λ)."),
        cp_table: func("Power coefficient Cp(λ)", "Performance", "λ [-]", "-", FnSpec::Table { pts: vec![[0.0, 0.0], [4.0, 0.28], [8.0, 0.48], [12.0, 0.25], [16.0, 0.0]] })
            .when("cp_model", ONLY_LUT)
            .help("Tabulated power coefficient Cp as a function of tip speed ratio λ."),
        ct_table: func("Thrust coefficient Ct(λ)", "Performance", "λ [-]", "-", FnSpec::Table { pts: vec![[0.0, 0.1], [4.0, 0.55], [8.0, 0.84], [12.0, 0.92], [16.0, 0.95]] })
            .when("cp_model", ONLY_LUT)
            .help("Tabulated thrust coefficient Ct as a function of tip speed ratio λ."),
        pitch: num("Pitch angle β", "Control", "deg", 0.0)
            .help("Blade collective pitch angle β [deg] (overridden at run time when the 'pitch' control signal is driven)."),
        omega0: num("Prescribed rotor speed ω₀ (unwired shaft)", "Drivetrain", "rad/s", 1.5)
            .help("Nominal rotor angular velocity ω₀ [rad/s] used when the 'shaft' interface is not connected."),
        v_cut_in: num("Cut-in wind speed", "Flow", "m/s", 0.0)
            .help("Minimum relative wind speed [m/s] above which positive aerodynamic power is generated (0 disables cut-in cutoff)."),
        omega_min: num("Low-speed torque guard ω_min", "Numerics", "rad/s", 0.1)
            .help("Minimum speed threshold ω_min [rad/s] preventing division by zero in T_aero = P / ω near standstill."),
        hub_offset: vec3("Hub offset in nacelle frame", "Geometry", "m", [0.0, 0.0, 0.0])
            .help("Rotor hub position relative to the nacelle body reference point [m] (generates overturning hub-arm moment r × F_T)."),
    }
}

/// Returns `true` if `kind` belongs to the `aero` module.
#[inline]
pub fn is_aero(kind: &str) -> bool {
    kind == KIND
}

/// Library definitions contributed by `aero`.
pub fn defs() -> Vec<CompDef> {
    vec![CompDef {
        kind: KIND,
        name: "Wind Rotor (lumped aero)",
        dim: Dim::D1,
        cat: Cat::Connection,
        also: &[Dim::D0],
        icon: "🌀",
        chrono: "Lumped aerodynamic wind rotor: Heier/Slootweg Cp(λ,β) and Ct(λ,β) or user tables, coupled to shaft torque, nacelle thrust + reaction torque, and blade pitch signal",
        description: "Lumped horizontal-axis aerodynamic rotor model computing tip speed ratio λ, power coefficient Cp(λ,β), thrust coefficient Ct(λ,β), aerodynamic power P = ½ρA·Cp·v_rel³, torque T = P/ω, and thrust F_T = ½ρA·Ct·v_rel² along 'axis' from the relative wind speed v_rel = v_w(t) − v_nac·â. Wire 'shaft' to a rotational shaft, optional 'nacelle' to a 3D rigid body for thrust, reaction torque, and true aerodynamic damping, and optional 'pitch' to a control block.",
        interfaces: vec![
            interface("nacelle", Domain::Mech, false, Side::Left),
            interface("shaft", Domain::Shaft, false, Side::Right),
            interface("pitch", Domain::Signal, false, Side::Top),
        ],
        params: WindRotorParams::param_defs(),
    }]
}

/// Per-attribute documentation overrides for `wind_rotor`.
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for `wind_rotor`.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    (kind == KIND).then_some(
        "Lumped aerodynamic wind rotor (`aero/wind_rotor.rs`).\n\n\
         Equations: v_rel = v_w(t) − v_nac·â, ω_rel = ω_shaft − ω_nac·â, λ = |ω_rel|·R / max(|v_rel|, v_min). \
         Above cut-in wind speed, P = ½·ρ·A·Cp(λ,β)·v_rel³, T_aero = P·ω_rel / max(ω_rel², ω_min²), \
         F_T = ½·ρ·A·Ct(λ,β)·v_rel·|v_rel|. \
         Aerodynamic thrust and hub lever-arm moment act on the wired 'nacelle' body, providing physical \
         aerodynamic damping ∂F_T/∂v_nac ≈ −ρ·A·Ct·v_rel. When 'shaft' is wired, equal-and-opposite reaction \
         torque acts on 'nacelle' via Chrono's shaft-body coupler.\n\n\
         Channels: tip speed ratio [-], Cp [-], Ct [-], relative wind speed [m/s], aerodynamic power [W], \
         aerodynamic torque [N·m], aerodynamic thrust [N].",
    )
}

/// Open peer-reviewed Heier (1998) / Slootweg et al. (2003) power coefficient $C_p(\lambda,\beta)$
/// paired with a smooth 1D actuator-disk / Glauert thrust coefficient $C_t(\lambda,\beta)$.
#[inline]
pub fn cp_ct_heier_slootweg(lam: f64, beta_deg: f64) -> (f64, f64) {
    let b = beta_deg.max(-5.0);
    let lam_eff = lam.max(1e-4);
    let denom = lam_eff + 0.08 * b;
    if denom <= 1e-6 {
        return (0.0, 0.0);
    }
    let inv_lam_i = 1.0 / denom - 0.035 / (b.powi(3) + 1.0);
    let cp_raw =
        0.5176 * (116.0 * inv_lam_i - 0.4 * b - 5.0) * (-21.0 * inv_lam_i).exp() + 0.0068 * lam_eff;
    let cp = cp_raw.clamp(0.0, 16.0 / 27.0);

    // Smooth actuator-disk / Glauert thrust law decreasing monotonically with positive pitch β
    let k_b = (-0.085 * b.max(0.0)).exp();
    let a_ind = 0.42 * (lam_eff / (lam_eff + 3.2)) * k_b;
    let ct_raw = if a_ind <= 0.4 {
        4.0 * a_ind * (1.0 - a_ind)
    } else {
        0.96 + 2.4 * (a_ind - 0.4)
    };
    let ct = ct_raw.clamp(0.0, 1.35);
    (cp, ct)
}

/// Evaluation outputs of one `wind_rotor` step.
#[derive(Clone, Copy, Debug, Default)]
pub struct AeroEval {
    pub lam: f64,
    pub cp: f64,
    pub ct: f64,
    pub v_rel: f64,
    pub power: f64,
    pub torque: f64,
    pub thrust: f64,
}

/// Pure function evaluating aerodynamic coefficients, power, torque, and thrust from current kinematics.
pub fn eval_wind_rotor(
    radius: f64,
    rho: f64,
    vw: f64,
    v_nac_ax: f64,
    omega_rel: f64,
    pitch_deg: f64,
    v_cut_in: f64,
    omega_min: f64,
    cp_lut: Option<&FnSpec>,
    ct_lut: Option<&FnSpec>,
) -> AeroEval {
    let area = PI * radius * radius;
    let v_rel = vw - v_nac_ax;
    let v_mag = v_rel.abs().max(1e-3);
    let lam = omega_rel.abs() * radius / v_mag;
    let (cp, ct) = match (cp_lut, ct_lut) {
        (Some(f_cp), Some(f_ct)) => (f_cp.eval(lam).max(0.0), f_ct.eval(lam).max(0.0)),
        _ => cp_ct_heier_slootweg(lam, pitch_deg),
    };
    let active_power = v_rel > v_cut_in.max(0.0) && v_rel > 0.0;
    let power = if active_power { 0.5 * rho * area * cp * v_rel.powi(3) } else { 0.0 };
    let w_denom = omega_rel * omega_rel;
    let w_guard = omega_min.max(1e-4);
    let torque = if active_power { power * omega_rel / w_denom.max(w_guard * w_guard) } else { 0.0 };
    let thrust = 0.5 * rho * area * ct * v_rel * v_rel.abs();
    AeroEval { lam, cp, ct, v_rel, power, torque, thrust }
}

/// Validates all `wind_rotor` components in the project.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    let wired = |id: u32, iface: &str| -> bool {
        p.connections
            .iter()
            .any(|c| (c.a.comp == id && c.a.interface == iface) || (c.b.comp == id && c.b.interface == iface))
    };
    for c in p.components.iter().filter(|c| c.kind == KIND) {
        let pp = P { comp: c, project: p, case: 0 };
        let id = Some(c.id);

        if let Ok(rp) = WindRotorParams::try_read(&pp) {
            if !(rp.radius > 0.0 && rp.radius.is_finite()) {
                out.push(Issue { error: true, comp: id, conn: None, msg: "rotor radius R must be positive".into() });
            }
            if !(rp.rho > 0.0 && rp.rho.is_finite()) {
                out.push(Issue { error: true, comp: id, conn: None, msg: "air density ρ must be positive".into() });
            }
            if !(rp.omega_min > 0.0 && rp.omega_min.is_finite()) {
                out.push(Issue {
                    error: true,
                    comp: id,
                    conn: None,
                    msg: "low-speed torque guard ω_min must be positive".into(),
                });
            }
            let a2 = rp.axis[0] * rp.axis[0] + rp.axis[1] * rp.axis[1] + rp.axis[2] * rp.axis[2];
            if !(a2 > 1e-24 && a2.is_finite()) {
                out.push(Issue { error: true, comp: id, conn: None, msg: "rotor axis must not be zero".into() });
            }
        }
        if !wired(c.id, "shaft") && !wired(c.id, "nacelle") {
            out.push(Issue {
                error: false,
                comp: id,
                conn: None,
                msg: "neither 'shaft' nor 'nacelle' is wired: aerodynamic loads act on nothing".into(),
            });
        }
    }
}

#[inline]
fn unit3(v: [f64; 3]) -> [f64; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    [v[0] / l, v[1] / l, v[2] / l]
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
fn qrot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let (w, u) = (q[0], [q[1], q[2], q[3]]);
    let t = cross3(u, v);
    let t2 = [2.0 * t[0], 2.0 * t[1], 2.0 * t[2]];
    let ut2 = cross3(u, t2);
    [v[0] + w * t2[0] + ut2[0], v[1] + w * t2[1] + ut2[1], v[2] + w * t2[2] + ut2[2]]
}

#[inline]
fn qconj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

#[derive(Clone, Debug)]
struct RotorItem {
    name: String,
    radius: f64,
    rho: f64,
    wind_speed: FnSpec,
    axis: [f64; 3],
    cp_lut: Option<FnSpec>,
    ct_lut: Option<FnSpec>,
    pitch_default: f64,
    pitch_override: Option<f64>,
    omega0: f64,
    v_cut_in: f64,
    omega_min: f64,
    hub_offset: [f64; 3],
    /// `(sid, housing_sid, torque_couple_item)` when `'shaft'` is wired.
    shaft: Option<(i32, Option<i32>, i32)>,
    /// `(body_id, fns_6dof)` when `'nacelle'` is wired.
    nacelle: Option<(i32, [i32; 6])>,
    /// Base slot in `out` / `buf`.
    out_base: usize,
}

/// Pure-Rust aerodynamic rotor runtime stored in `Built::domains` under `DomainId::Aero`.
pub struct AeroRt {
    rotors: Vec<RotorItem>,
    time: f64,
    out: Vec<f64>,
    pub buf: Arc<Mutex<Vec<f64>>>,
}

impl AeroRt {
    /// Evaluates aerodynamic loads at the current Chrono state and updates shaft torques,
    /// nacelle wrenches, and output channels.
    pub fn evaluate(&mut self, sim: &mut Sim, t: f64, push_loads: bool) -> Result<(), String> {
        self.time = t;
        for r in &mut self.rotors {
            let mut v_nac_ax = 0.0;
            let mut w_nac_ax = 0.0;
            let mut nac_quat = [1.0, 0.0, 0.0, 0.0];
            if let Some((bid, _)) = r.nacelle {
                let s = sim.body_get(bid);
                nac_quat = [s[3], s[4], s[5], s[6]];
                v_nac_ax = dot3([s[7], s[8], s[9]], r.axis);
                w_nac_ax = dot3([s[10], s[11], s[12]], r.axis);
            }
            let omega_rel = match r.shaft {
                Some((sid, Some(hsid), _)) => sim.shaft_get(sid)[1] - sim.shaft_get(hsid)[1],
                Some((sid, None, _)) => sim.shaft_get(sid)[1] - w_nac_ax,
                None => r.omega0,
            };
            let vw = r.wind_speed.eval(t);
            let beta = r.pitch_override.unwrap_or(r.pitch_default);
            let ev = eval_wind_rotor(
                r.radius,
                r.rho,
                vw,
                v_nac_ax,
                omega_rel,
                beta,
                r.v_cut_in,
                r.omega_min,
                r.cp_lut.as_ref(),
                r.ct_lut.as_ref(),
            );
            let b = r.out_base;
            self.out[b] = ev.lam;
            self.out[b + 1] = ev.cp;
            self.out[b + 2] = ev.ct;
            self.out[b + 3] = ev.v_rel;
            self.out[b + 4] = ev.power;
            self.out[b + 5] = ev.torque;
            self.out[b + 6] = ev.thrust;

            if push_loads {
                if let Some((_, _, item)) = r.shaft {
                    sim.shaft_torque_set(item, if ev.torque.is_finite() { ev.torque } else { 0.0 });
                }
                if let Some((_, fns)) = r.nacelle {
                    let f_world = [r.axis[0] * ev.thrust, r.axis[1] * ev.thrust, r.axis[2] * ev.thrust];
                    let hub_w = qrot(nac_quat, r.hub_offset);
                    let mut t_world = cross3(hub_w, f_world);
                    // When no external shaft is wired, the nacelle carrier takes the aerodynamic reaction torque.
                    if r.shaft.is_none() {
                        t_world[0] += r.axis[0] * ev.torque;
                        t_world[1] += r.axis[1] * ev.torque;
                        t_world[2] += r.axis[2] * ev.torque;
                    }
                    let q_inv = qconj(nac_quat);
                    let f_loc = qrot(q_inv, f_world);
                    let t_loc = qrot(q_inv, t_world);
                    for k in 0..3 {
                        sim.function_set_const(fns[k], if f_loc[k].is_finite() { f_loc[k] } else { 0.0 });
                        sim.function_set_const(fns[3 + k], if t_loc[k].is_finite() { t_loc[k] } else { 0.0 });
                    }
                }
            }
        }
        if let Ok(mut guard) = self.buf.lock() {
            guard.copy_from_slice(&self.out);
        }
        Ok(())
    }

    /// Drives a control-block input (`"pitch"` [deg]) on a named `wind_rotor`.
    pub fn set_input(&mut self, comp: &str, key: &str, val: f64) -> bool {
        if key != "pitch" {
            return false;
        }
        let v = if val.is_finite() { val } else { 0.0 };
        let mut matched = false;
        for r in &mut self.rotors {
            if r.name == comp {
                r.pitch_override = Some(v);
                matched = true;
            }
        }
        matched
    }

    /// Called before every Chrono substep (or coupled CFD step).
    pub fn pre_step(&mut self, sim: &mut Sim, dt: f64) -> Result<(), String> {
        let t_eval = sim.time() + 0.5 * dt;
        self.evaluate(sim, t_eval, true)
    }

    /// Refreshes channels at the end of a Chrono macro step.
    pub fn post_step(&mut self, sim: &mut Sim) -> Result<(), String> {
        let t_now = sim.time();
        self.evaluate(sim, t_now, false)
    }

    /// Resets transient signal state for in-place sweeps/resets.
    pub fn reset_state(&mut self) {
        self.time = 0.0;
        for r in &mut self.rotors {
            r.pitch_override = None;
        }
    }
}

/// Assembles `AeroRt` from all `wind_rotor` components in `project`.
pub fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    shaft_interfaces: &HashMap<(u32, String), i32>,
    mech_interfaces: &HashMap<(u32, String), FrameRef>,
) -> Result<Option<AeroRt>, String> {
    let comps: Vec<_> = project.components.iter().filter(|c| c.kind == KIND).collect();
    if comps.is_empty() {
        return Ok(None);
    }
    let gs = cx.ground_shaft_id();
    let mut rotors = Vec::with_capacity(comps.len());
    let mut out = Vec::with_capacity(comps.len() * CHANNELS.len());
    let mut reg_channels = Vec::with_capacity(comps.len());

    for c in comps {
        let p = P { comp: c, project, case };
        let ctx = |e: String| if e.starts_with(&c.name) { e } else { format!("{}: {e}", c.name) };
        let wp = WindRotorParams::try_read(&p).map_err(ctx)?;
        if !(wp.radius > 0.0) || !(wp.rho > 0.0) || !(wp.omega_min > 0.0) {
            return Err(ctx("radius, air density, and omega_min must be positive".into()));
        }
        let axis = unit3(wp.axis);
        let use_lut = wp.cp_model == CP_MODELS[1];
        let (cp_lut, ct_lut) = if use_lut { (Some(wp.cp_table), Some(wp.ct_table)) } else { (None, None) };

        let nacelle = match mech_interfaces.get(&(c.id, "nacelle".to_string())).and_then(|f| f.body_id()) {
            Some(bid) if bid >= 0 => {
                let mut fns = [-1i32; 6];
                for (k, slot) in fns.iter_mut().enumerate() {
                    let fid = cx.sim.function(0, &[0.0]).map_err(ctx)?;
                    let mut e = [0.0; 3];
                    e[k % 3] = 1.0;
                    cx.sim.body_load(bid, k >= 3, [0.0; 3], e, true, fid).map_err(ctx)?;
                    *slot = fid;
                }
                Some((bid, fns))
            }
            _ => None,
        };

        let shaft = if let Some(&sid) = shaft_interfaces.get(&(c.id, "shaft".to_string()))
            && Some(sid) != gs
        {
            let (g, hsid) = if let Some((bid, _)) = nacelle {
                let s = cx.sim.body_get(bid);
                let axis_body = qrot(qconj([s[3], s[4], s[5], s[6]]), axis);
                let rsid = cx.reaction_shaft(c.id, "nacelle", axis_body).map_err(ctx)?;
                let is_ground = Some(rsid) == cx.ground_shaft_id();
                (rsid, (!is_ground).then_some(rsid))
            } else {
                (cx.ground_shaft().map_err(ctx)?, None)
            };
            let item = cx.sim.shaft_couple_add(12, sid, g, -1, &[], -1, -1).map_err(ctx)?;
            Some((sid, hsid, item))
        } else {
            None
        };

        let out_base = out.len();
        out.extend(std::iter::repeat_n(0.0, CHANNELS.len()));
        let ch_list: Vec<(String, &'static str, usize)> =
            CHANNELS.iter().enumerate().map(|(i, &(nm, u))| (nm.to_string(), u, out_base + i)).collect();
        reg_channels.push((c.name.clone(), ch_list));

        rotors.push(RotorItem {
            name: c.name.clone(),
            radius: wp.radius,
            rho: wp.rho,
            wind_speed: wp.wind_speed,
            axis,
            cp_lut,
            ct_lut,
            pitch_default: wp.pitch,
            pitch_override: None,
            omega0: wp.omega0,
            v_cut_in: wp.v_cut_in,
            omega_min: wp.omega_min,
            hub_offset: wp.hub_offset,
            shaft,
            nacelle,
            out_base,
        });
    }

    let buf = Arc::new(Mutex::new(out.clone()));
    for (name, ch_list) in reg_channels {
        for (cname, unit, slot) in ch_list {
            cx.ch(&name, &cname, unit, Probe::Vt(buf.clone(), slot));
        }
    }

    let mut rt = AeroRt { rotors, time: 0.0, out, buf };
    rt.evaluate(&mut cx.sim, 0.0, true)?;
    Ok(Some(rt))
}
