//! Pure-Rust spatial routed tendon (`spatial_tendon`) and kinematic joint mimic coupler (`mimic_joint`).
//!
//! # Spatial tendon governing equations (SI units)
//!
//! A massless, unilateral elastic tendon is routed through an ordered sequence of $N \ge 2$
//! waypoints $W_0, W_1, \dots, W_{N-1}$ attached to rigid bodies (or ground). Each waypoint is one
//! of three kinds:
//!
//! 1. **`anchor`**: terminal attachment fixed to its host body at local position $\mathbf{r}_i$ [m].
//! 2. **`pinhole`**: body-fixed eyelet guide at local position $\mathbf{r}_i$ [m] with optional
//!    Coulomb sliding friction coefficient $\mu_i \ge 0$ [-]. The wrap (deflection) angle is
//!    $$\theta_i = \arccos\!\big(\operatorname{clamp}(\hat{\mathbf{t}}_{i-1}\cdot\hat{\mathbf{t}}_i,\,-1,\,1)\big) \in [0,\pi]\;\;[\mathrm{rad}].$$
//! 3. **`roller`**: circular cylinder / pulley attached to its host body at local center
//!    $\mathbf{r}_i$ [m], local unit axis $\hat{\mathbf{a}}_{\mathrm{loc},i}$ [-], radius $R_i > 0$ [m],
//!    and optional Coulomb friction coefficient $\mu_i \ge 0$ [-]. For incoming point $\mathbf{A}$
//!    and outgoing point $\mathbf{B}$, projecting $\mathbf{u}_A = (\mathbf{A}-\mathbf{c}_i)_\perp$
//!    and $\mathbf{u}_B = (\mathbf{B}-\mathbf{c}_i)_\perp$ into the plane perpendicular to world
//!    axis $\hat{\mathbf{a}}_i$, with wrap sense $\sigma_i \in \{+1,-1\}$ about $+\hat{\mathbf{a}}_i$,
//!    the exact tangent radial unit vectors are:
//!    $$\hat{\mathbf{n}}_{\mathrm{in}} = \frac{R_i}{d_A}\hat{\mathbf{e}}_A + \sigma_i\frac{\sqrt{d_A^2 - R_i^2}}{d_A}(\hat{\mathbf{a}}_i \times \hat{\mathbf{e}}_A), \qquad
//!      \hat{\mathbf{n}}_{\mathrm{out}} = \frac{R_i}{d_B}\hat{\mathbf{e}}_B - \sigma_i\frac{\sqrt{d_B^2 - R_i^2}}{d_B}(\hat{\mathbf{a}}_i \times \hat{\mathbf{e}}_B),$$
//!    giving entry/exit tangent points $\mathbf{P}^{\mathrm{in}}_i = \mathbf{c}_i + R_i\hat{\mathbf{n}}_{\mathrm{in}}$,
//!    $\mathbf{P}^{\mathrm{out}}_i = \mathbf{c}_i + R_i\hat{\mathbf{n}}_{\mathrm{out}}$, arc wrap angle
//!    $\theta_i \ge 0$ [rad], and circular arc length $s_{\mathrm{arc},i} = R_i\theta_i$ [m].
//!    Adjacent rollers are converged by fixed-point tangent iteration.
//!
//! ## Total path length and exact kinematic length rate
//!
//! $$L = \sum_{e=0}^{M-1} \|\mathbf{P}^{\mathrm{in}}_{e+1} - \mathbf{P}^{\mathrm{out}}_e\| + \sum_{i \in \mathrm{rollers}} R_i \theta_i \quad [\mathrm{m}].$$
//!
//! By the envelope theorem (tangent points are stationary with respect to arc coordinate, and pure
//! spin about a roller's symmetry axis leaves its cylindrical surface invariant), the exact time
//! derivative of $L$ is:
//! $$\dot{L} = \sum_{e=0}^{M-1} \hat{\mathbf{t}}_e \cdot \Big(\mathbf{v}_{\mathrm{geom}}(e+1,\mathbf{P}^{\mathrm{in}}_{e+1}) - \mathbf{v}_{\mathrm{geom}}(e,\mathbf{P}^{\mathrm{out}}_e)\Big) \quad [\mathrm{m/s}],$$
//! where $\mathbf{v}_{\mathrm{geom}}(i,\mathbf{x}) = \mathbf{v}_{b_i} + \boldsymbol{\omega}_{\mathrm{geom},i} \times (\mathbf{x}-\mathbf{p}_{b_i})$
//! uses $\boldsymbol{\omega}_{\mathrm{geom},i} = \boldsymbol{\omega}_{b_i} - (\boldsymbol{\omega}_{b_i}\cdot\hat{\mathbf{a}}_i)\hat{\mathbf{a}}_i$
//! for rollers and $\boldsymbol{\omega}_{b_i}$ for anchors and pinholes.
//!
//! ## Constitutive tension and winch coupling
//!
//! With active winch reel-in $\Delta L_{\mathrm{winch}} = r_{\mathrm{winch}}(\theta_{\mathrm{shaft}}-\theta_{\mathrm{shaft},0}) + p_{\mathrm{cmd}}(t)$
//! (positive $\Delta L_{\mathrm{winch}}$ shortens effective rest length $L_{\mathrm{rest,eff}} = L_{\mathrm{rest},0} - \Delta L_{\mathrm{winch}}$
//! and increases tension):
//! $$T_{\mathrm{base}} = \max\!\Big(0,\; k\,(L - L_{\mathrm{rest,eff}}) + c\,(\dot{L} + \dot{p}_{\mathrm{winch}})\Big) \quad [\mathrm{N}],$$
//! where $k$ [N/m] is axial stiffness and $c$ [N·s/m] is axial damping. If `rest_length <= 0`,
//! $L_{\mathrm{rest},0}$ is automatically initialized to the assembled $t = 0$ path length.
//! The winch shaft receives reaction torque $\tau_{\mathrm{on\ shaft}} = -r_{\mathrm{winch}} T_0$ [N·m]
//! (energy-conserving virtual work), while `winch_torque` reports the positive load torque $r_{\mathrm{winch}} T_0$ [N·m].
//!
//! ## Euler–Eytelwein capstan friction (Euler 1762; Eytelwein 1832)
//!
//! At each interior waypoint $i$, the relative slip speed of the tendon over the guide surface in
//! the start-to-end direction is:
//! $$v_{\mathrm{slip},i} = (\xi_i - 1)\dot{p}_{\mathrm{winch}} + \xi_i \dot{L} - \dot{S}_i - v_{\mathrm{surf},i} \quad [\mathrm{m/s}],$$
//! where $\xi_i = S_i / L \in [0,1]$ is the fractional path coordinate, $S_i$ is the cumulative
//! geometric path length from start to waypoint $i$, and $v_{\mathrm{surf},i} = \sigma_i R_i (\boldsymbol{\omega}_{b_i}\cdot\hat{\mathbf{a}}_i)$
//! for rollers ($0$ for pinholes). Smooth $\tanh$ regularization about zero slip with threshold
//! $v_\varepsilon > 0$ gives the capstan progression:
//! $$s_i = \tanh\!\left(\frac{v_{\mathrm{slip},i}}{v_\varepsilon}\right), \qquad
//!   g_0 = 1, \qquad g_i = g_{i-1}\exp(s_i \mu_i \theta_i), \qquad
//!   T_e = \frac{g_e}{\bar{g}}\,T_{\mathrm{base}},$$
//! where $\bar{g}$ is the exact length-weighted average multiplier (including roller arcs via
//! $(e^\alpha - 1)/\alpha$), so series axial compliance $\int_0^L (T(s)/EA)\,ds = L - L_{\mathrm{rest,eff}}$
//! and exact Euler–Eytelwein tension ratios $T_i / T_{i-1} = \exp(s_i \mu_i \theta_i)$ hold
//! simultaneously and symmetrically under path reversal.
//!
//! ## Exact action–reaction wrenches
//!
//! Each active straight segment $e$ from $\mathbf{P}^{\mathrm{out}}_e$ (body $b_e$) to
//! $\mathbf{P}^{\mathrm{in}}_{e+1}$ (body $b_{e+1}$) with unit vector $\hat{\mathbf{t}}_e$ and tension
//! $T_e$ applies $+T_e\hat{\mathbf{t}}_e$ at $\mathbf{P}^{\mathrm{out}}_e$ on $b_e$ and
//! $-T_e\hat{\mathbf{t}}_e$ at $\mathbf{P}^{\mathrm{in}}_{e+1}$ on $b_{e+1}$. Summing over all
//! segments automatically yields exact roller resultant force $T_i\hat{\mathbf{t}}_i - T_{i-1}\hat{\mathbf{t}}_{i-1}$
//! and roller spin friction torque $R_i(T_i - T_{i-1})\sigma_i\hat{\mathbf{a}}_i$, while conserving
//! global linear momentum ($\sum\mathbf{F} = \mathbf{0}$) and angular momentum
//! ($\sum\mathbf{P}\times\mathbf{F} = \mathbf{0}$) identically to machine precision.

pub mod link;
pub mod mimic;

use crate::issue::Issue;
use crate::library::{Cat, CompDef, Dim, Domain, InterfaceDef, Side, interface};
use crate::model::{Component, FnSpec, Project, StudyKind};
use crate::params::P;
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};

/// Component kind identifier for the spatial routed tendon.
pub const TENDON: &str = "spatial_tendon";
/// Component kind identifier for the kinematic mimic joint coupler.
pub const MIMIC: &str = "mimic_joint";

/// Result channels emitted by `spatial_tendon`: `(name, unit)`.
pub const TENDON_CHANNELS: &[(&str, &str)] = &[
    ("length", "m"),
    ("length_rate", "m/s"),
    ("tension_start", "N"),
    ("tension_end", "N"),
    ("capstan_ratio", "-"),
    ("wrap_angle", "rad"),
    ("winch_torque", "N·m"),
];

/// Result channels emitted by `mimic_joint`: `(name, unit)`.
/// At runtime each channel receives the exact SI unit of its coupled joint (`m` / `m/s` / `N`
/// for prismatic joints, `rad` / `rad/s` / `N·m` for revolute joints), alongside explicit typed
/// aliases (`master_displacement`/`master_angle`, `slave_displacement`/`slave_angle`,
/// `position_error`/`angle_error`).
pub const MIMIC_CHANNELS: &[(&str, &str)] = &[
    ("master_coord", "rad"),
    ("slave_coord", "rad"),
    ("error", "rad"),
    ("error_rate", "rad/s"),
    ("effort", "N·m"),
    ("master_reaction", "N·m"),
];

/// Control-signal outputs of `spatial_tendon`: `(interface_name, result_channel_name)`.
pub const TENDON_SIGNALS: &[(&str, &str)] = &[("tension", "tension_start"), ("length", "length")];

/// Control-signal outputs of `mimic_joint`: `(interface_name, result_channel_name)`.
pub const MIMIC_SIGNALS: &[(&str, &str)] = &[("error", "error"), ("effort", "effort")];

/// Default example routing JSON for a newly dropped `spatial_tendon`.
pub const DEFAULT_PATH_JSON: &str =
    r#"[{"kind":"anchor","body":"ground","pos":[0,0,0]},{"kind":"anchor","body":"BodyA","pos":[0,0,1]}]"#;

/// Maximum magnitude of the cumulative Euler–Eytelwein exponent $\sum s_i \mu_i \theta_i$ to guard against overflow.
const MAX_CAPSTAN_EXP: f64 = 30.0;

/// Returns `true` if `kind` belongs to the `tendon` module (`spatial_tendon` or `mimic_joint`).
pub fn is_tendon(kind: &str) -> bool {
    matches!(kind, TENDON | MIMIC)
}

/// Result channels `(name, unit)` for a component kind in this module.
pub fn channel_names(kind: &str) -> &'static [(&'static str, &'static str)] {
    match kind {
        TENDON => TENDON_CHANNELS,
        MIMIC => MIMIC_CHANNELS,
        _ => &[],
    }
}

/// Control-signal output mappings `(interface_name, result_channel_name)` for a kind in this module.
pub fn signal_outputs(kind: &str) -> &'static [(&'static str, &'static str)] {
    match kind {
        TENDON => TENDON_SIGNALS,
        MIMIC => MIMIC_SIGNALS,
        _ => &[],
    }
}

/// Resolves a `Domain::Signal` output interface on `spatial_tendon` or `mimic_joint` to its result channel name.
pub fn signal_channel(kind: &str, iface: &str) -> Option<&'static str> {
    signal_outputs(kind).iter().find(|(i, _)| *i == iface).map(|(_, c)| *c)
}

// ------------------------------------------------------------------ waypoint JSON schema

/// Waypoint type in a `spatial_tendon` routing path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WaypointKind {
    Anchor,
    Pinhole,
    Roller,
}

fn default_axis() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}

/// One waypoint entry parsed from `spatial_tendon`'s `path_json` attribute.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WaypointSpec {
    pub kind: WaypointKind,
    /// Host rigid body component name (`"ground"`, `"Ground"`, or `""` attaches to world ground).
    #[serde(default)]
    pub body: String,
    /// Attachment or roller-center position in the host body's local reference frame [m].
    pub pos: [f64; 3],
    /// Roller cylinder axis in the host body's local frame (normalized; rollers only).
    #[serde(default = "default_axis")]
    pub axis: [f64; 3],
    /// Roller cylinder radius [m] (`> 0`, rollers only).
    #[serde(default)]
    pub radius: f64,
    /// Coulomb sliding friction coefficient $\mu \ge 0$ [-] (pinholes and rollers).
    #[serde(default)]
    pub mu: f64,
    /// Optional explicit wrap sense about `+axis`: `0` = auto unilateral pulley (initialized from
    /// initial convex bend and locked against tunneling, allows lift-off), `+1` = CCW, `-1` = CW.
    #[serde(default)]
    pub side: i32,
    /// Optional full extra turns wound around a capstan roller (`>= 0`, adds $2\pi\cdot\text{turns}$ to wrap angle).
    #[serde(default)]
    pub turns: f64,
    /// When `true` (or when `turns > 0`), forces continuous capstan wrap in `(0, 2π) + 2π·turns` without lift-off.
    #[serde(default)]
    pub capstan: bool,
}

/// Parses and structurally checks the JSON waypoint list of a `spatial_tendon`.
pub fn parse_path_json(raw: &str) -> Result<Vec<WaypointSpec>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("path_json is empty (expected a JSON array of at least 2 waypoints)".into());
    }
    let wps: Vec<WaypointSpec> = serde_json::from_str(trimmed).map_err(|e| format!("invalid path_json: {e}"))?;
    if wps.len() < 2 {
        return Err(format!("path_json needs at least 2 waypoints (got {})", wps.len()));
    }
    for (i, w) in wps.iter().enumerate() {
        if !w.pos.iter().all(|x| x.is_finite()) {
            return Err(format!("waypoint {i}: pos contains non-finite value"));
        }
        if !w.mu.is_finite() || w.mu < 0.0 {
            return Err(format!("waypoint {i}: friction coefficient mu must be finite and >= 0"));
        }
        if w.kind == WaypointKind::Roller {
            if !w.radius.is_finite() || w.radius <= 0.0 {
                return Err(format!("waypoint {i}: roller radius must be > 0 m"));
            }
            if !w.axis.iter().all(|x| x.is_finite()) || norm3(w.axis) < 1e-12 {
                return Err(format!("waypoint {i}: roller axis must be a finite non-zero vector"));
            }
            if !(-1..=1).contains(&w.side) {
                return Err(format!("waypoint {i}: roller side must be -1, 0 (auto), or +1"));
            }
            if !w.turns.is_finite() || w.turns < 0.0 {
                return Err(format!("waypoint {i}: roller turns must be finite and >= 0"));
            }
        }
    }
    if wps.first().is_some_and(|w| w.kind != WaypointKind::Anchor) {
        return Err("waypoint 0 (start) must have kind \"anchor\"".into());
    }
    if wps.last().is_some_and(|w| w.kind != WaypointKind::Anchor) {
        return Err(format!("waypoint {} (end) must have kind \"anchor\"", wps.len() - 1));
    }
    Ok(wps)
}

/// Returns `true` when `name` refers to world ground.
pub fn is_ground_name(name: &str) -> bool {
    let t = name.trim();
    t.is_empty() || t.eq_ignore_ascii_case("ground")
}

// ------------------------------------------------------------------ typed parameter schemas

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `spatial_tendon`.
    pub struct SpatialTendonParams {
        path_json: text("Routing path (JSON)", "Routing", DEFAULT_PATH_JSON)
            .help("Ordered JSON array of waypoints: {\"kind\":\"anchor\"|\"pinhole\"|\"roller\", \"body\":\"Name\"|\"ground\", \"pos\":[x,y,z], \"axis\":[ax,ay,az], \"radius\":R, \"mu\":mu, \"side\":0|+1|-1, \"turns\":0}. First and last waypoints must be anchors."),
        stiffness: num("Axial stiffness k", "Tendon", "N/m", 1.0e4)
            .help("Unilateral tensile stiffness k [N/m] in T = max(0, k·(L − L_rest) + c·dL/dt)."),
        damping: num("Axial damping c", "Tendon", "N·s/m", 50.0)
            .help("Viscous axial damping c [N·s/m] while taut (clamped so total tension stays >= 0)."),
        rest_length: num("Rest length (<= 0 = auto)", "Tendon", "m", 0.0)
            .help("Unstretched tendon length L_rest [m]. Values <= 0 automatically adopt the assembled t = 0 routed path length."),
        v_eps: num("Friction slip regularization v_eps", "Friction", "m/s", 1.0e-3)
            .help("Velocity scale v_eps > 0 [m/s] of the smooth tanh(v_slip / v_eps) transition in Euler–Eytelwein capstan friction."),
        winch_radius: num("Winch drum radius", "Winch", "m", 0.02)
            .help("Drum radius r_winch [m] when the optional 'shaft' interface is wired: positive shaft rotation reels in by r_winch·Δθ and feels −r_winch·T_0 torque."),
        payout: func("Active reel-in payout", "Winch", "t [s]", "m", FnSpec::Const { v: 0.0 })
            .help("Time-varying reel-in length p(t) [m] subtracted from L_rest (positive reels in and increases tension). Can also be driven by a ctl_actuator or ctl_pid targeting 'Tendon | payout'."),
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `mimic_joint`.
    pub struct MimicJointParams {
        master: text("Master joint name", "Coupling", "")
            .help("Exact component name of the master revolute, prismatic, motor_rot, or motor_lin joint."),
        slave: text("Slave joint name", "Coupling", "")
            .help("Exact component name of the slave revolute, prismatic, motor_rot, or motor_lin joint."),
        ratio: num("Mimic ratio k", "Coupling", "-", 1.0)
            .help("Transmission multiplier k in q_slave = k·q_master + offset (e.g. -1 for symmetric opposing parallel-jaw grippers)."),
        offset: num("Coordinate offset b", "Coupling", "-", 0.0)
            .help("Constant offset b in q_slave = k·q_master + b (measured from initial assembly configuration q(0) = 0; m for prismatic slave, rad for revolute slave)."),
        kp: num("Coupling stiffness k_p", "Compliance", "N/m or N·m/rad", 1.0e4)
            .help("Proportional stiffness k_p of the mimic constraint Q = −(k_p·e + k_d·ė)."),
        kd: num("Coupling damping k_d", "Compliance", "N·s/m or N·m·s/rad", 1.0e2)
            .help("Derivative damping k_d of the mimic constraint Q = −(k_p·e + k_d·ė)."),
        max_effort: num("Max effort (0 = unlimited)", "Compliance", "N or N·m", 0.0)
            .help("Optional symmetric saturation clamp on |Q| [N for prismatic slave, N·m for revolute slave]. 0 disables clamping."),
        bilateral: boolean("Bilateral reaction on master", "Compliance", true)
            .help("When enabled, applies the exact virtual-work reaction −k·Q to the master joint (passive, energy-conserving coupling). Disable for a one-way active follower."),
    }
}

// ------------------------------------------------------------------ library definitions & docs

/// Library definitions for `spatial_tendon` and `mimic_joint`.
pub fn defs() -> Vec<CompDef> {
    vec![tendon_def(), mimic_def()]
}

/// Per-attribute help overrides for the tendon domain (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for `spatial_tendon` and `mimic_joint`.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    match kind {
        TENDON => Some(
            "Massless, unilateral elastic tendon routed through an ordered JSON list of 3D waypoints ('path_json') attached to rigid bodies or ground: terminal 'anchor' points, sliding 'pinhole' eyelets with wrap-angle friction, and circular 'roller' pulleys with exact tangent entry/exit geometry, arc wrap angle, and smooth tanh-regularized Euler–Eytelwein capstan friction T_out = T_in·exp(±μθ). Applies exact equal-and-opposite world forces and roller friction torques to every touched body.\n\n\
- Winch & control: wire the optional 'shaft' interface for electric-motor winch payout (rest length shrinks by r_winch·Δθ with exact −r_winch·T_0 shaft reaction torque), or drive 'payout' via a time function or ctl_actuator / ctl_pid block. Exposes 'tension' and 'length' as Domain::Signal outputs.\n\
- Channels: length [m], length_rate [m/s], tension_start [N], tension_end [N], capstan_ratio [-], wrap_angle [rad], winch_torque [N·m].",
        ),
        MIMIC => Some(
            "Couples two existing 1-DOF joints ('master' and 'slave' — any combination of revolute, prismatic, motor_rot, or motor_lin) so q_slave = ratio·q_master + offset via a compliant PD law Q = −(k_p·e + k_d·ė) without adding redundant kinematic constraints.\n\n\
- Bilateral coupling: when 'bilateral' is true (default), applies exact virtual-work reaction −ratio·Q back onto the master joint so energy and momentum balances close identically. Set 'max_effort' > 0 to clamp |Q|.\n\
- Control signals & channels: exposes 'error' and 'effort' as Domain::Signal outputs; records master_coord, slave_coord, error, error_rate, effort, and master_reaction.",
        ),
        _ => None,
    }
}

fn tendon_def() -> CompDef {
    let mut interfaces: Vec<InterfaceDef> = vec![interface("shaft", Domain::Shaft, false, Side::Left)];
    for (sig, _) in TENDON_SIGNALS {
        interfaces.push(interface(sig, Domain::Signal, true, Side::Right));
    }
    CompDef {
        kind: TENDON,
        name: "Spatial Tendon",
        dim: Dim::D3,
        cat: Cat::Connection,
        also: &[],
        icon: "➰",
        chrono: "Pure-Rust Euler–Eytelwein routed tendon (Chrono body accumulators + shaft torque)",
        description: "Massless, unilateral elastic tendon routed through an ordered JSON list of 3D waypoints ('path_json') attached to rigid bodies or ground: terminal 'anchor' points, sliding 'pinhole' eyelets with wrap-angle friction, and circular 'roller' pulleys with exact tangent entry/exit geometry, arc wrap angle, Euler–Eytelwein capstan friction T_out = T_in·exp(±μθ) (tanh-regularized around zero slip), and exact action–reaction forces and friction torques on every touched body. Wire the optional 'shaft' interface for active electric-motor winch payout (rest length shrinks by r_winch·θ_shaft with exact −r_winch·T_0 reaction torque on the shaft), or drive 'payout' via a time function or ctl_actuator / ctl_pid block. Exposes 'tension' and 'length' as control-signal outputs.",
        interfaces,
        params: SpatialTendonParams::param_defs(),
    }
}

fn mimic_def() -> CompDef {
    let mut interfaces: Vec<InterfaceDef> = Vec::new();
    for (sig, _) in MIMIC_SIGNALS {
        interfaces.push(interface(sig, Domain::Signal, true, Side::Right));
    }
    CompDef {
        kind: MIMIC,
        name: "Mimic Joint",
        dim: Dim::D3,
        cat: Cat::Connection,
        also: &[],
        icon: "⇄",
        chrono: "Pure-Rust bilateral PD mimic joint coupler (Chrono body accumulators)",
        description: "Couples two existing 1-DOF joints ('master' and 'slave' — any combination of revolute, prismatic, motor_rot, or motor_lin) so the slave coordinate tracks q_slave = ratio·q_master + offset via a compliant PD law Q = −(k_p·e + k_d·ė). Supports revolute–revolute (linked fingers), prismatic–prismatic (parallel-jaw grippers with ratio = −1), and cross-domain revolute–prismatic transmissions without adding redundant kinematic constraints. When 'bilateral' is enabled, applies the exact virtual-work reaction −ratio·Q onto the master joint so mechanical energy and momentum balances close identically. Exposes 'error' and 'effort' as control-signal outputs.",
        interfaces,
        params: MimicJointParams::param_defs(),
    }
}

// ------------------------------------------------------------------ validation

/// Supported joint kinds for `mimic_joint`.
pub fn is_mimic_joint_kind(kind: &str) -> bool {
    matches!(kind, "revolute" | "prismatic" | "motor_rot" | "motor_lin")
}

/// Validates all `spatial_tendon` and `mimic_joint` components in `p`.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    for c in p.components.iter().filter(|c| is_tendon(&c.kind)) {
        let pp = P { comp: c, project: p, case: 0 };
        let err =
            |out: &mut Vec<Issue>, msg: String| out.push(Issue { error: true, comp: Some(c.id), conn: None, msg });
        let warn =
            |out: &mut Vec<Issue>, msg: String| out.push(Issue { error: false, comp: Some(c.id), conn: None, msg });

        if p.study.kind != StudyKind::Transient {
            warn(out, format!("{}: only active in Transient studies (ignored in {:?})", c.name, p.study.kind));
        }

        if c.kind == TENDON {
            validate_tendon(c, p, &pp, out, &err, &warn);
        } else if c.kind == MIMIC {
            validate_mimic(c, p, &pp, out, &err, &warn);
        }
    }
}

fn validate_tendon(
    c: &Component,
    p: &Project,
    pp: &P<'_>,
    out: &mut Vec<Issue>,
    err: &impl Fn(&mut Vec<Issue>, String),
    warn: &impl Fn(&mut Vec<Issue>, String),
) {
    if let Ok(k) = pp.num("stiffness")
        && k < 0.0
    {
        err(out, "stiffness must be >= 0 N/m".into());
    }
    if let Ok(d) = pp.num("damping")
        && d < 0.0
    {
        err(out, "damping must be >= 0 N·s/m".into());
    }
    if let Ok(ve) = pp.num("v_eps")
        && ve <= 0.0
    {
        err(out, "v_eps must be > 0 m/s".into());
    }
    let shaft_wired = p
        .connections
        .iter()
        .any(|k| (k.a.comp == c.id && k.a.interface == "shaft") || (k.b.comp == c.id && k.b.interface == "shaft"));
    if let Ok(rw) = pp.num("winch_radius") {
        if rw < 0.0 {
            err(out, "winch_radius must be >= 0 m".into());
        } else if shaft_wired && rw <= 0.0 {
            err(out, "winch_radius must be > 0 m when the 'shaft' interface is wired".into());
        }
    }

    let raw = pp.text("path_json");
    match parse_path_json(&raw) {
        Err(msg) => err(out, msg),
        Ok(wps) => {
            for (i, w) in wps.iter().enumerate() {
                if !is_ground_name(&w.body) {
                    let found = p.components.iter().any(|o| o.name == w.body.trim());
                    if !found {
                        err(out, format!("waypoint {i}: body '{}' was not found in the model", w.body.trim()));
                    }
                }
            }
            if wps.iter().all(|w| is_ground_name(&w.body)) {
                warn(
                    out,
                    "all tendon waypoints are attached to ground: the tendon exerts no load on any moving body".into(),
                );
            }
        }
    }
}

fn validate_mimic(
    _c: &Component,
    p: &Project,
    pp: &P<'_>,
    out: &mut Vec<Issue>,
    err: &impl Fn(&mut Vec<Issue>, String),
    warn: &impl Fn(&mut Vec<Issue>, String),
) {
    let m_raw = pp.text("master");
    let s_raw = pp.text("slave");
    let m_name = m_raw.trim();
    let s_name = s_raw.trim();

    if m_name.is_empty() {
        err(out, "master joint name must be set".into());
    } else if let Some(mc) = p.components.iter().find(|o| o.name == m_name) {
        if !is_mimic_joint_kind(&mc.kind) {
            err(
                out,
                format!(
                    "master '{m_name}' has kind '{}' (expected revolute, prismatic, motor_rot, or motor_lin)",
                    mc.kind
                ),
            );
        }
    } else {
        err(out, format!("master joint '{m_name}' was not found in the model"));
    }

    if s_name.is_empty() {
        err(out, "slave joint name must be set".into());
    } else if let Some(sc) = p.components.iter().find(|o| o.name == s_name) {
        if !is_mimic_joint_kind(&sc.kind) {
            err(
                out,
                format!(
                    "slave '{s_name}' has kind '{}' (expected revolute, prismatic, motor_rot, or motor_lin)",
                    sc.kind
                ),
            );
        }
    } else {
        err(out, format!("slave joint '{s_name}' was not found in the model"));
    }

    if !m_name.is_empty() && m_name == s_name {
        err(out, format!("master and slave cannot be the same joint '{m_name}'"));
    }

    if let Ok(kp) = pp.num("kp")
        && kp < 0.0
    {
        err(out, "coupling stiffness kp must be >= 0".into());
    }
    if let Ok(kd) = pp.num("kd")
        && kd < 0.0
    {
        err(out, "coupling damping kd must be >= 0".into());
    }
    if let Ok(me) = pp.num("max_effort")
        && me < 0.0
    {
        err(out, "max_effort must be >= 0 (0 = unlimited)".into());
    }
    if let Ok(r) = pp.num("ratio")
        && r.abs() < 1e-15
    {
        warn(out, "mimic ratio is 0: slave is simply held at 'offset' independent of master".into());
    }
}

// ------------------------------------------------------------------ 3D vector & quaternion math

#[inline]
pub fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
pub fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
pub fn unit3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    if n > 1e-15 { scale3(a, 1.0 / n) } else { [0.0, 0.0, 1.0] }
}

#[inline]
pub fn qconj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

#[inline]
pub fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

#[inline]
pub fn qrot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [q[1], q[2], q[3]];
    let t = scale3(cross3(u, v), 2.0);
    add3(add3(v, scale3(t, q[0])), cross3(u, t))
}

/// Builds a unit quaternion whose local Z-axis aligns with `axis` (normalized).
pub fn quat_from_z(axis: [f64; 3]) -> [f64; 4] {
    let z = unit3(axis);
    let ref_v = if z[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let x = unit3(cross3(ref_v, z));
    let y = cross3(z, x);
    // Rotation matrix columns [x, y, z] -> quaternion (w, qx, qy, qz)
    let tr = x[0] + y[1] + z[2];
    let q = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [0.25 * s, (y[2] - z[1]) / s, (z[0] - x[2]) / s, (x[1] - y[0]) / s]
    } else if x[0] > y[1] && x[0] > z[2] {
        let s = (1.0 + x[0] - y[1] - z[2]).sqrt() * 2.0;
        [(y[2] - z[1]) / s, 0.25 * s, (y[0] + x[1]) / s, (z[0] + x[2]) / s]
    } else if y[1] > z[2] {
        let s = (1.0 + y[1] - x[0] - z[2]).sqrt() * 2.0;
        [(z[0] - x[2]) / s, (y[0] + x[1]) / s, 0.25 * s, (z[1] + y[2]) / s]
    } else {
        let s = (1.0 + z[2] - x[0] - y[1]).sqrt() * 2.0;
        [(x[1] - y[0]) / s, (z[0] + x[2]) / s, (z[1] + y[2]) / s, 0.25 * s]
    };
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n > 1e-15 { [q[0] / n, q[1] / n, q[2] / n, q[3] / n] } else { [1.0, 0.0, 0.0, 0.0] }
}

/// Wraps an angle into $(-\pi, \pi]$.
#[inline]
pub fn wrap_pi(a: f64) -> f64 {
    let mut x = (a + PI).rem_euclid(TAU) - PI;
    if x <= -PI {
        x += TAU;
    }
    x
}

// ------------------------------------------------------------------ pure-Rust tendon physics kernel

/// World-frame rigid-body kinematic state at its reference origin.
#[derive(Clone, Copy, Debug)]
pub struct BodyKin {
    /// Reference-frame origin in world coordinates [m].
    pub pos: [f64; 3],
    /// Reference-frame orientation quaternion `(w, x, y, z)`.
    pub quat: [f64; 4],
    /// Reference-frame linear velocity in world coordinates [m/s].
    pub vel: [f64; 3],
    /// Angular velocity in world coordinates [rad/s].
    pub angvel: [f64; 3],
}

impl Default for BodyKin {
    fn default() -> Self {
        Self { pos: [0.0; 3], quat: [1.0, 0.0, 0.0, 0.0], vel: [0.0; 3], angvel: [0.0; 3] }
    }
}

impl BodyKin {
    /// Transforms a local point into world coordinates.
    #[inline]
    pub fn world_point(&self, local: [f64; 3]) -> [f64; 3] {
        add3(self.pos, qrot(self.quat, local))
    }

    /// Transforms a local direction into world coordinates.
    #[inline]
    pub fn world_dir(&self, local: [f64; 3]) -> [f64; 3] {
        qrot(self.quat, local)
    }

    /// World velocity of a material point fixed to this body at world position `p_world`.
    #[inline]
    pub fn point_vel(&self, p_world: [f64; 3]) -> [f64; 3] {
        add3(self.vel, cross3(self.angvel, sub3(p_world, self.pos)))
    }
}

/// Resolved waypoint definition ready for evaluation.
#[derive(Clone, Debug)]
pub struct WaypointDef {
    pub kind: WaypointKind,
    /// Chrono body id (`-1` = world ground).
    pub body: i32,
    /// Attachment or roller center in host body local reference frame [m].
    pub local_pos: [f64; 3],
    /// Normalized cylinder axis in host body local frame (rollers only).
    pub local_axis: [f64; 3],
    /// Roller radius [m].
    pub radius: f64,
    /// Coulomb sliding friction coefficient $\mu \ge 0$ [-].
    pub mu: f64,
    /// Explicit wrap sense (`-1`, `0` = auto locked from initial bend, `+1`).
    pub side: i32,
    /// Extra full turns on a capstan roller.
    pub turns: f64,
    /// Forces continuous capstan wrap without lift-off (also implied when `turns > 0`).
    pub capstan: bool,
}

/// Constitutive parameters of a `spatial_tendon`.
#[derive(Clone, Copy, Debug)]
pub struct TendonParams {
    pub stiffness: f64,
    pub damping: f64,
    pub rest_length: f64,
    pub v_eps: f64,
    pub winch_radius: f64,
}

/// One point force applied by the tendon to a host body.
#[derive(Clone, Copy, Debug)]
pub struct BodyPointForce {
    /// Chrono body id (`-1` = ground).
    pub body: i32,
    /// World application point [m].
    pub point: [f64; 3],
    /// World force vector [N].
    pub force: [f64; 3],
}

/// Evaluation result of one `spatial_tendon` at a given instant.
#[derive(Clone, Debug)]
pub struct TendonEval {
    /// Total geometric routed path length $L$ [m].
    pub length: f64,
    /// Exact analytical time derivative $\dot{L}$ [m/s].
    pub length_rate: f64,
    /// Tension at the start segment $T_0$ [N].
    pub tension_start: f64,
    /// Tension at the end segment $T_{M-1}$ [N].
    pub tension_end: f64,
    /// Overall Euler–Eytelwein capstan ratio $T_{\mathrm{end}} / T_{\mathrm{start}}$ [-].
    pub capstan_ratio: f64,
    /// Total summed wrap angle across all active interior pinholes and rollers [rad].
    pub wrap_angle: f64,
    /// Winch load torque $r_{\mathrm{winch}} T_0$ [N·m] (shaft receives $-r_{\mathrm{winch}} T_0$).
    pub winch_torque: f64,
    /// Point forces acting on all touched bodies (ground entries included for balance verification).
    pub forces: Vec<BodyPointForce>,
    /// Per-segment tensions [N] (for diagnostics and tests).
    pub segment_tensions: Vec<f64>,
    /// Updated roller wrap senses (for continuity across collinear configurations).
    pub roller_senses: Vec<f64>,
}

/// Computes exact tangent entry/exit points and wrap angle for a circular roller.
///
/// Returns `(p_in, p_out, wrap_angle, sense, active)`.
/// * If `side` is `+1` or `-1`, wrap sense $\sigma = \text{side}$.
/// * If `side == 0` and `prev_sense != 0.0`, keeps `prev_sense` so a unilateral pulley lifts off
///   cleanly instead of tunneling through the cylinder when the chord moves past the tangent line.
/// * If `side == 0` and `prev_sense == 0.0` (first engagement), chooses $\sigma$ from the bend.
/// * When `!capstan && turns <= 0.0`, tests distance to the finite segment `[ua, ub]`, returns
///   `active = false` (lift-off) on clear chords, and keeps `sense = 0.0` while `side == 0 && !active`.
/// * When `capstan || turns > 0.0` and `prev_theta` is `Some(th_p)`, continuously unwraps
///   `theta_raw` against `th_p` to eliminate $2\pi$ jumps across $0 / 2\pi$.
pub fn solve_roller_tangents_with_prev(
    center: [f64; 3],
    axis_unit: [f64; 3],
    radius: f64,
    a: [f64; 3],
    b: [f64; 3],
    side: i32,
    turns: f64,
    capstan: bool,
    prev_sense: f64,
    prev_theta: Option<f64>,
) -> ([f64; 3], [f64; 3], f64, f64, bool) {
    let ra = sub3(a, center);
    let rb = sub3(b, center);
    let ua = sub3(ra, scale3(axis_unit, dot3(ra, axis_unit)));
    let ub = sub3(rb, scale3(axis_unit, dot3(rb, axis_unit)));
    let da = norm3(ua);
    let db = norm3(ub);
    if da < 1e-12 || db < 1e-12 {
        let out_sense = if side == 0 && !capstan && turns <= 0.0 { 0.0 } else { prev_sense };
        return (center, center, 0.0, out_sense, false);
    }

    let ab = sub3(ub, ua);
    let ab2 = dot3(ab, ab);
    let (t_seg, d_seg) = if ab2 > 1e-24 {
        let t = (-dot3(ua, ab) / ab2).clamp(0.0, 1.0);
        let q = add3(ua, scale3(ab, t));
        (t, norm3(q))
    } else {
        (0.0, da.min(db))
    };

    // Wrap sense sigma in {+1 (CCW about +axis), -1 (CW about +axis)}
    let sigma = if side > 0 {
        1.0
    } else if side < 0 {
        -1.0
    } else if prev_sense.abs() > 0.5 {
        if prev_sense > 0.0 { 1.0 } else { -1.0 }
    } else {
        let cz = dot3(axis_unit, cross3(ua, ub));
        if d_seg < radius - 1e-12 {
            // Segment intersects roller disk: choose minor-angle wrap around the obstacle
            if cz < -1e-12 * da * db { -1.0 } else { 1.0 }
        } else if cz > 1e-12 * da * db {
            -1.0 // minor angle ua -> ub is CCW, so convex outside wrap is CW
        } else {
            1.0
        }
    };

    if !capstan && turns <= 0.0 && ab2 > 1e-24 && d_seg >= radius - 1e-12 {
        // Unilateral pulley: test clearance of the finite chord segment [ua, ub] against radius
        let side_cross = sigma * dot3(axis_unit, cross3(ua, ub));
        let interior = t_seg > 1e-12 && t_seg < 1.0 - 1e-12;
        let lift_off = if interior {
            side_cross >= 0.0
        } else {
            let h_line = side_cross / ab2.sqrt();
            h_line > -radius + 1e-12 || (side == 0 && prev_sense.abs() <= 0.5)
        };
        if lift_off {
            let out_sense = if side == 0 { 0.0 } else { sigma };
            return (center, center, 0.0, out_sense, false);
        }
    }

    let r_a = radius.min(0.999 * da);
    let r_b = radius.min(0.999 * db);
    let ea = scale3(ua, 1.0 / da);
    let eb = scale3(ub, 1.0 / db);
    let pa = cross3(axis_unit, ea);
    let pb = cross3(axis_unit, eb);

    let cos_a = (r_a / da).clamp(-1.0, 1.0);
    let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();
    let cos_b = (r_b / db).clamp(-1.0, 1.0);
    let sin_b = (1.0 - cos_b * cos_b).max(0.0).sqrt();

    let n_in = add3(scale3(ea, cos_a), scale3(pa, sigma * sin_a));
    let n_out = add3(scale3(eb, cos_b), scale3(pb, -sigma * sin_b));

    let cos_d = dot3(n_in, n_out).clamp(-1.0, 1.0);
    let sin_d = sigma * dot3(axis_unit, cross3(n_in, n_out));
    let theta_raw = sin_d.atan2(cos_d); // in (-pi, pi]

    let p_in = add3(center, scale3(n_in, radius));
    let p_out = add3(center, scale3(n_out, radius));

    if !capstan && turns <= 0.0 {
        let wrap = if theta_raw >= -1e-12 { theta_raw.max(0.0) } else { theta_raw + TAU };
        if wrap <= 1e-12 {
            let out_sense = if side == 0 { 0.0 } else { sigma };
            return (center, center, 0.0, out_sense, false);
        }
        (p_in, p_out, wrap, sigma, true)
    } else {
        // Guided / capstan roller: wrap continuously against previous step's wrap angle
        let wrap = if let Some(th_prev) = prev_theta {
            (th_prev + wrap_pi(theta_raw - th_prev)).max(0.0)
        } else {
            let base_wrap = if theta_raw >= -1e-12 { theta_raw.max(0.0) } else { theta_raw + TAU };
            base_wrap + TAU * turns.max(0.0)
        };
        (p_in, p_out, wrap, sigma, true)
    }
}

/// Computes exact tangent entry/exit points and wrap angle for a circular roller.
pub fn solve_roller_tangents(
    center: [f64; 3],
    axis_unit: [f64; 3],
    radius: f64,
    a: [f64; 3],
    b: [f64; 3],
    side: i32,
    turns: f64,
    capstan: bool,
    prev_sense: f64,
) -> ([f64; 3], [f64; 3], f64, f64, bool) {
    solve_roller_tangents_with_prev(center, axis_unit, radius, a, b, side, turns, capstan, prev_sense, None)
}

/// Evaluates `(exp(alpha) - 1) / alpha` smoothly for all finite `alpha` (equals `1.0` at `alpha = 0`).
#[inline]
fn expm1_over_x(alpha: f64) -> f64 {
    if alpha.abs() < 1e-6 {
        1.0 + 0.5 * alpha + (alpha * alpha) / 6.0 + (alpha * alpha * alpha) / 24.0
    } else {
        alpha.exp_m1() / alpha
    }
}

/// Number of interior arc samples emitted along each `WaypointKind::Roller` wrap arc
/// (total polyline vertices per roller = `ROLLER_ARC_SAMPLES + 2` including entry/exit tangents).
pub const ROLLER_ARC_SAMPLES: usize = 12;

/// Fixed vertex count emitted by [`eval_tendon_polyline`] for a tendon waypoint list.
///
/// Keeping this count invariant across frames (even when a unilateral roller lifts off)
/// ensures the `Visual::Mesh` `lines` topology stays constant across every animation snapshot.
pub fn tendon_polyline_len(waypoints: &[WaypointDef]) -> usize {
    waypoints.iter().map(|w| if w.kind == WaypointKind::Roller { ROLLER_ARC_SAMPLES + 2 } else { 1 }).sum()
}

/// Converged world-frame waypoint routing geometry (shared by force evaluation and 3D polyline visualization).
#[derive(Clone, Debug, Default)]
pub struct RoutedGeometry {
    pub kins: Vec<BodyKin>,
    pub centers: Vec<[f64; 3]>,
    pub axes: Vec<[f64; 3]>,
    pub p_in: Vec<[f64; 3]>,
    pub p_out: Vec<[f64; 3]>,
    pub theta_wp: Vec<f64>,
    pub active: Vec<bool>,
    pub senses: Vec<f64>,
}

/// Pre-allocated scratch buffers for zero-allocation `spatial_tendon` evaluation.
#[derive(Clone, Debug, Default)]
pub struct TendonScratch {
    pub geom: RoutedGeometry,
    pub active_idx: Vec<usize>,
    pub seg_len: Vec<f64>,
    pub seg_dir: Vec<[f64; 3]>,
    pub seg_rate: Vec<f64>,
    pub arc_len: Vec<f64>,
    pub in_arc_rate: Vec<f64>,
    pub out_arc_rate: Vec<f64>,
    pub slide_before: Vec<f64>,
    pub slide_after: Vec<f64>,
    pub wrap_active: Vec<f64>,
    pub g: Vec<f64>,
    pub arc_g_avg: Vec<f64>,
    pub segment_tensions: Vec<f64>,
    pub forces: Vec<BodyPointForce>,
    /// Waypoint index `(ia or ib)` corresponding to each entry in `forces` for O(1) body accumulation.
    pub force_wp: Vec<usize>,
}

/// Scalar output summary returned by [`eval_tendon_with_scratch`].
#[derive(Clone, Copy, Debug, Default)]
pub struct TendonStepOut {
    pub length: f64,
    pub length_rate: f64,
    pub tension_start: f64,
    pub tension_end: f64,
    pub capstan_ratio: f64,
    pub wrap_angle: f64,
    pub winch_torque: f64,
}

pub(crate) fn solve_tendon_routing_into(
    waypoints: &[WaypointDef],
    mut bodies: impl FnMut(usize, i32) -> BodyKin,
    prev_roller_senses: &[f64],
    prev_roller_thetas: Option<&[f64]>,
    geom: &mut RoutedGeometry,
) {
    let n = waypoints.len();
    geom.kins.clear();
    geom.centers.clear();
    geom.axes.clear();
    geom.p_in.clear();
    geom.p_out.clear();
    geom.theta_wp.clear();
    geom.active.clear();
    geom.senses.clear();

    // 1. Gather world kinematics for each waypoint
    for (i, w) in waypoints.iter().enumerate() {
        let bk = bodies(i, w.body);
        let c = bk.world_point(w.local_pos);
        let a = if w.kind == WaypointKind::Roller { unit3(bk.world_dir(w.local_axis)) } else { [0.0, 0.0, 1.0] };
        geom.kins.push(bk);
        geom.centers.push(c);
        geom.axes.push(a);
        geom.p_in.push(c);
        geom.p_out.push(c);
        geom.theta_wp.push(prev_roller_thetas.and_then(|v| v.get(i).copied()).unwrap_or(0.0));
        geom.active.push(true);
        geom.senses.push(prev_roller_senses.get(i).copied().unwrap_or(0.0));
    }

    // 2. Converge roller entry/exit tangent points via fixed-point iteration
    let has_roller = waypoints.iter().any(|w| w.kind == WaypointKind::Roller);
    if has_roller && n >= 3 {
        for iter in 0..12 {
            let mut max_delta = 0.0_f64;
            for i in 1..(n - 1) {
                if waypoints[i].kind != WaypointKind::Roller {
                    continue;
                }
                // Nearest active predecessor and successor
                let prev_idx = (0..i).rev().find(|&j| geom.active[j]).unwrap_or(0);
                let next_idx = ((i + 1)..n).find(|&j| geom.active[j]).unwrap_or(n - 1);
                let prev_th = if iter == 0 {
                    prev_roller_thetas.and_then(|v| v.get(i).copied())
                } else if geom.active[i] {
                    Some(geom.theta_wp[i])
                } else {
                    prev_roller_thetas.and_then(|v| v.get(i).copied())
                };
                let (new_in, new_out, th, sgn, act) = solve_roller_tangents_with_prev(
                    geom.centers[i],
                    geom.axes[i],
                    waypoints[i].radius,
                    geom.p_out[prev_idx],
                    geom.p_in[next_idx],
                    waypoints[i].side,
                    waypoints[i].turns,
                    waypoints[i].capstan,
                    geom.senses[i],
                    prev_th,
                );
                max_delta = max_delta.max(norm3(sub3(new_in, geom.p_in[i]))).max(norm3(sub3(new_out, geom.p_out[i])));
                geom.p_in[i] = new_in;
                geom.p_out[i] = new_out;
                geom.theta_wp[i] = th;
                geom.senses[i] = sgn;
                geom.active[i] = act;
            }
            if max_delta < 1e-13 {
                break;
            }
        }
    }
}

#[inline]
fn pt4(p: [f64; 3], tension: f64) -> [f32; 4] {
    let t = if tension.is_finite() { tension.max(0.0) } else { 0.0 };
    [p[0] as f32, p[1] as f32, p[2] as f32, t as f32]
}

/// Builds the routed 3D cable polyline directly from an already-converged [`RoutedGeometry`].
pub fn eval_tendon_polyline_from_geom(
    waypoints: &[WaypointDef],
    geom: &RoutedGeometry,
    active_idx: &[usize],
    segment_tensions: &[f64],
) -> Vec<[f32; 4]> {
    let n = waypoints.len();
    let expected = tendon_polyline_len(waypoints);
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        let t0 = segment_tensions.first().copied().unwrap_or(0.0);
        return vec![pt4(geom.centers[0], t0); expected];
    }

    let na = active_idx.len();
    let m = na - 1;

    let seg_t = |e: usize| -> f64 {
        if segment_tensions.is_empty() {
            0.0
        } else {
            let v = segment_tensions[e.min(segment_tensions.len() - 1)];
            if v.is_finite() { v.max(0.0) } else { 0.0 }
        }
    };

    let mut pts = Vec::with_capacity(expected);

    // Start waypoint (always anchor in valid models; handle roller count defensively)
    let start_count = if waypoints[0].kind == WaypointKind::Roller { ROLLER_ARC_SAMPLES + 2 } else { 1 };
    for _ in 0..start_count {
        pts.push(pt4(geom.centers[0], seg_t(0)));
    }

    for e in 0..m {
        let ia = active_idx[e];
        let ib = active_idx[e + 1];
        let t_e = seg_t(e);

        // Emit linearly interpolated points along the active straight chord for any lifted-off rollers
        let gap_verts: usize = ((ia + 1)..ib)
            .map(|j| if waypoints[j].kind == WaypointKind::Roller { ROLLER_ARC_SAMPLES + 2 } else { 1 })
            .sum();
        if gap_verts > 0 {
            let pa = geom.p_out[ia];
            let pb = geom.p_in[ib];
            let denom = (gap_verts + 1) as f64;
            for g in 1..=gap_verts {
                let s = (g as f64) / denom;
                let p = add3(scale3(pa, 1.0 - s), scale3(pb, s));
                pts.push(pt4(p, t_e));
            }
        }

        if e + 1 == m {
            // End waypoint (always anchor in valid models; handle roller count defensively)
            let end_count = if waypoints[ib].kind == WaypointKind::Roller { ROLLER_ARC_SAMPLES + 2 } else { 1 };
            for _ in 0..end_count {
                pts.push(pt4(geom.centers[ib], t_e));
            }
        } else {
            let t_in = t_e;
            let t_out = seg_t(e + 1);
            if waypoints[ib].kind == WaypointKind::Roller {
                let c = geom.centers[ib];
                let ax = geom.axes[ib];
                let r = waypoints[ib].radius;
                let sigma = geom.senses[ib];
                let theta = geom.theta_wp[ib];
                let n_in = unit3(sub3(geom.p_in[ib], c));
                let e2 = scale3(cross3(ax, n_in), sigma);
                let n_steps = ROLLER_ARC_SAMPLES + 1;
                for k in 0..=n_steps {
                    let u = (k as f64) / (n_steps as f64);
                    let p = if k == 0 {
                        geom.p_in[ib]
                    } else if k == n_steps {
                        geom.p_out[ib]
                    } else {
                        let phi = u * theta;
                        let (sp, cp) = phi.sin_cos();
                        let nr = add3(scale3(n_in, cp), scale3(e2, sp));
                        add3(c, scale3(nr, r))
                    };
                    let t_loc = if t_in > 0.0 && t_out > 0.0 {
                        t_in * (t_out / t_in).powf(u)
                    } else {
                        (1.0 - u) * t_in + u * t_out
                    };
                    pts.push(pt4(p, t_loc));
                }
            } else {
                pts.push(pt4(geom.centers[ib], 0.5 * (t_in + t_out)));
            }
        }
    }

    debug_assert_eq!(pts.len(), expected);
    pts
}

/// Computes the exact routed 3D cable polyline `[[x, y, z, tension_N], ...]` for live visualization.
pub fn eval_tendon_polyline(
    waypoints: &[WaypointDef],
    bodies: impl Fn(i32) -> BodyKin,
    prev_roller_senses: &[f64],
    segment_tensions: &[f64],
) -> Vec<[f32; 4]> {
    let n = waypoints.len();
    if n == 0 {
        return Vec::new();
    }
    let mut geom = RoutedGeometry::default();
    solve_tendon_routing_into(waypoints, |_, id| bodies(id), prev_roller_senses, None, &mut geom);
    let active_idx: Vec<usize> = (0..n).filter(|&i| i == 0 || i == n - 1 || geom.active[i]).collect();
    eval_tendon_polyline_from_geom(waypoints, &geom, &active_idx, segment_tensions)
}

/// Zero-allocation tendon evaluation writing intermediate routing geometry, segment tensions,
/// and action–reaction forces into `scratch`.
pub fn eval_tendon_with_scratch(
    waypoints: &[WaypointDef],
    params: TendonParams,
    bodies_by_wp: impl Fn(usize, i32) -> BodyKin,
    winch_payout: f64,
    winch_payout_rate: f64,
    prev_roller_senses: &[f64],
    prev_roller_thetas: Option<&[f64]>,
    scratch: &mut TendonScratch,
) -> TendonStepOut {
    let n = waypoints.len();
    debug_assert!(n >= 2);

    solve_tendon_routing_into(waypoints, bodies_by_wp, prev_roller_senses, prev_roller_thetas, &mut scratch.geom);
    let geom = &scratch.geom;

    scratch.active_idx.clear();
    for i in 0..n {
        if i == 0 || i == n - 1 || geom.active[i] {
            scratch.active_idx.push(i);
        }
    }
    let active_idx = &scratch.active_idx;
    let na = active_idx.len();
    let m = na - 1;

    // 3. Straight segments: lengths, unit tangents, and exact kinematic rates
    let geom_vel = |idx: usize, pt: [f64; 3]| -> [f64; 3] {
        let bk = geom.kins[idx];
        if waypoints[idx].kind == WaypointKind::Roller {
            let ax = geom.axes[idx];
            let w_tilt = sub3(bk.angvel, scale3(ax, dot3(bk.angvel, ax)));
            let v_center = add3(bk.vel, cross3(bk.angvel, sub3(geom.centers[idx], bk.pos)));
            add3(v_center, cross3(w_tilt, sub3(pt, geom.centers[idx])))
        } else {
            add3(bk.vel, cross3(bk.angvel, sub3(pt, bk.pos)))
        }
    };

    scratch.seg_len.clear();
    scratch.seg_dir.clear();
    scratch.seg_rate.clear();
    for e in 0..m {
        let ia = active_idx[e];
        let ib = active_idx[e + 1];
        let diff = sub3(geom.p_in[ib], geom.p_out[ia]);
        let le = norm3(diff);
        let dir = if le > 1e-15 { scale3(diff, 1.0 / le) } else { [0.0, 0.0, 0.0] };
        let va = geom_vel(ia, geom.p_out[ia]);
        let vb = geom_vel(ib, geom.p_in[ib]);
        let rate = dot3(dir, sub3(vb, va));
        scratch.seg_len.push(le);
        scratch.seg_dir.push(dir);
        scratch.seg_rate.push(rate);
    }

    // Wrap angles and arc lengths for active interior waypoints
    scratch.arc_len.clear();
    scratch.arc_len.resize(na, 0.0);
    scratch.in_arc_rate.clear();
    scratch.in_arc_rate.resize(na, 0.0);
    scratch.out_arc_rate.clear();
    scratch.out_arc_rate.resize(na, 0.0);
    scratch.slide_before.clear();
    scratch.slide_before.resize(na, 0.0);
    scratch.slide_after.clear();
    scratch.slide_after.resize(na, 0.0);
    scratch.wrap_active.clear();
    scratch.wrap_active.resize(na, 0.0);

    let mut total_wrap = 0.0_f64;
    for k in 1..(na - 1) {
        let idx = active_idx[k];
        let th = match waypoints[idx].kind {
            WaypointKind::Roller => {
                scratch.arc_len[k] = waypoints[idx].radius * geom.theta_wp[idx];
                geom.theta_wp[idx]
            }
            WaypointKind::Pinhole => {
                let d_in = scratch.seg_dir[k - 1];
                let d_out = scratch.seg_dir[k];
                if norm3(d_in) > 0.5 && norm3(d_out) > 0.5 { dot3(d_in, d_out).clamp(-1.0, 1.0).acos() } else { 0.0 }
            }
            WaypointKind::Anchor => 0.0,
        };
        scratch.wrap_active[k] = th;
        total_wrap += th;
    }

    // Total path length L, exact dL/dt, and per-roller arc & tangent-slide rates
    let total_len: f64 = scratch.seg_len.iter().sum::<f64>() + scratch.arc_len.iter().sum::<f64>();
    let mut length_rate: f64 = scratch.seg_rate.iter().sum();
    for k in 1..(na - 1) {
        let idx = active_idx[k];
        if waypoints[idx].kind != WaypointKind::Roller {
            continue;
        }
        let r = waypoints[idx].radius;
        if r <= 1e-12 {
            continue;
        }
        let c = geom.centers[idx];
        let ax = geom.axes[idx];
        let sigma = geom.senses[idx];
        let bk = geom.kins[idx];
        let w_tilt = sub3(bk.angvel, scale3(ax, dot3(bk.angvel, ax)));
        let v_center = add3(bk.vel, cross3(bk.angvel, sub3(c, bk.pos)));

        // Entry tangent angular velocity phi_in_dot and segment-length slide rate
        let ia = active_idx[k - 1];
        let a = geom.p_out[ia];
        let ra = sub3(a, c);
        let ua = sub3(ra, scale3(ax, dot3(ra, ax)));
        let l_par_a = (dot3(ua, ua) - r * r).max(0.0).sqrt();
        let mut phi_in_dot = 0.0;
        if l_par_a > 1e-12 {
            let n_in = scale3(sub3(geom.p_in[idx], c), 1.0 / r);
            let t_in = scale3(cross3(ax, n_in), sigma);
            let va = geom_vel(ia, a);
            let va_rel = sub3(va, add3(v_center, cross3(w_tilt, ra)));
            phi_in_dot = dot3(n_in, va_rel) / l_par_a;
            scratch.slide_before[k] = dot3(scratch.seg_dir[k - 1], t_in) * r * phi_in_dot;
        }

        // Exit tangent angular velocity phi_out_dot and segment-length slide rate
        let ib = active_idx[k + 1];
        let b = geom.p_in[ib];
        let rb = sub3(b, c);
        let ub = sub3(rb, scale3(ax, dot3(rb, ax)));
        let l_par_b = (dot3(ub, ub) - r * r).max(0.0).sqrt();
        let mut phi_out_dot = 0.0;
        if l_par_b > 1e-12 {
            let n_out = scale3(sub3(geom.p_out[idx], c), 1.0 / r);
            let t_out = scale3(cross3(ax, n_out), sigma);
            let vb = geom_vel(ib, b);
            let vb_rel = sub3(vb, add3(v_center, cross3(w_tilt, rb)));
            phi_out_dot = -dot3(n_out, vb_rel) / l_par_b;
            scratch.slide_after[k] = -dot3(scratch.seg_dir[k], t_out) * r * phi_out_dot;
        }

        scratch.in_arc_rate[k] = r * phi_in_dot;
        scratch.out_arc_rate[k] = r * phi_out_dot;
        // Sum == (d_in.t_in - 1)*R*phi_in_dot + (1 - d_out.t_out)*R*phi_out_dot
        length_rate +=
            scratch.slide_before[k] + (scratch.out_arc_rate[k] - scratch.in_arc_rate[k]) + scratch.slide_after[k];
    }

    // 4. Constitutive unilateral tension T_base
    let l_rest_eff = params.rest_length - winch_payout;
    let stretch = total_len - l_rest_eff;
    let stretch_rate = length_rate + winch_payout_rate;
    let t_base = (params.stiffness * stretch + params.damping * stretch_rate).max(0.0);

    // 5. Euler–Eytelwein capstan multipliers along active interior waypoints
    let v_eps = params.v_eps.max(1e-9);
    scratch.g.clear();
    scratch.g.resize(m, 1.0);
    scratch.arc_g_avg.clear();
    scratch.arc_g_avg.resize(na, 1.0);
    let mut cum_exp = 0.0_f64;
    let mut s_before = 0.0_f64;
    let mut s_rate_before = 0.0_f64;

    for k in 1..(na - 1) {
        s_before += scratch.seg_len[k - 1] + 0.5 * scratch.arc_len[k];
        // Material path coordinate up to a body-fixed point Q on roller k:
        // dS_Q/dt = d(seg_len[k-1])/dt - d(arc(P_in -> Q))/dt = seg_rate + slide_before - R*phi_in_dot
        s_rate_before += scratch.seg_rate[k - 1] + scratch.slide_before[k] - scratch.in_arc_rate[k];
        let idx = active_idx[k];
        let xi = if total_len > 1e-12 { (s_before / total_len).clamp(0.0, 1.0) } else { 0.5 };
        // Cable material speed relative to body-fixed roller surface frame in start -> end direction
        let v_cable = (xi - 1.0) * winch_payout_rate + xi * length_rate - s_rate_before;
        // Roller tangential surface speed in start -> end direction
        let v_surf = if waypoints[idx].kind == WaypointKind::Roller {
            geom.senses[idx] * waypoints[idx].radius * dot3(geom.kins[idx].angvel, geom.axes[idx])
        } else {
            0.0
        };
        let v_slip = v_cable - v_surf;
        let slip_sgn = (v_slip / v_eps).tanh();
        let alpha_raw = slip_sgn * waypoints[idx].mu * scratch.wrap_active[k];
        let next_exp = (cum_exp + alpha_raw).clamp(-MAX_CAPSTAN_EXP, MAX_CAPSTAN_EXP);
        let alpha = next_exp - cum_exp;
        let g_prev = scratch.g[k - 1];
        scratch.arc_g_avg[k] = g_prev * expm1_over_x(alpha);
        cum_exp = next_exp;
        scratch.g[k] = cum_exp.exp();
        s_before += 0.5 * scratch.arc_len[k];
        s_rate_before += scratch.out_arc_rate[k] + scratch.slide_after[k];
    }

    // Length-weighted average multiplier g_bar so series Hooke compliance and reversal symmetry hold
    let mut weighted_g = 0.0_f64;
    for e in 0..m {
        weighted_g += scratch.seg_len[e] * scratch.g[e];
    }
    for k in 1..(na - 1) {
        weighted_g += scratch.arc_len[k] * scratch.arc_g_avg[k];
    }
    let g_bar = if total_len > 1e-12 && weighted_g > 1e-30 { weighted_g / total_len } else { 1.0 };

    let t0 = if t_base > 0.0 { t_base / g_bar } else { 0.0 };
    scratch.segment_tensions.clear();
    for &ge in &scratch.g {
        scratch.segment_tensions.push(t0 * ge);
    }
    let tension_start = scratch.segment_tensions.first().copied().unwrap_or(0.0);
    let tension_end = scratch.segment_tensions.last().copied().unwrap_or(0.0);
    let capstan_ratio = if t_base > 0.0 { scratch.g[m - 1] } else { 1.0 };
    let winch_torque = params.winch_radius * tension_start;

    // 6. Exact action–reaction point forces for every straight segment
    scratch.forces.clear();
    scratch.force_wp.clear();
    if t_base > 0.0 {
        for e in 0..m {
            let te = scratch.segment_tensions[e];
            if te <= 0.0 {
                continue;
            }
            let ia = active_idx[e];
            let ib = active_idx[e + 1];
            let f_vec = scale3(scratch.seg_dir[e], te);
            scratch.forces.push(BodyPointForce { body: waypoints[ia].body, point: geom.p_out[ia], force: f_vec });
            scratch.force_wp.push(ia);
            scratch.forces.push(BodyPointForce {
                body: waypoints[ib].body,
                point: geom.p_in[ib],
                force: scale3(f_vec, -1.0),
            });
            scratch.force_wp.push(ib);
        }
    }

    TendonStepOut {
        length: total_len,
        length_rate,
        tension_start,
        tension_end,
        capstan_ratio,
        wrap_angle: total_wrap,
        winch_torque,
    }
}

/// Evaluates geometry, kinematics, Euler–Eytelwein tensions, and exact action–reaction forces
/// for a spatial routed tendon given current host-body kinematics.
///
/// * `bodies`: closure mapping Chrono body id (`-1` = ground) to [`BodyKin`].
/// * `winch_payout`: total active reel-in $\Delta L_{\mathrm{winch}}$ [m] (shortens `rest_length`).
/// * `winch_payout_rate`: time derivative $\dot{p}_{\mathrm{winch}}$ [m/s].
/// * `prev_roller_senses`: previous-step wrap senses (length = `waypoints.len()`), for continuity.
pub fn eval_tendon(
    waypoints: &[WaypointDef],
    params: TendonParams,
    bodies: impl Fn(i32) -> BodyKin,
    winch_payout: f64,
    winch_payout_rate: f64,
    prev_roller_senses: &[f64],
) -> TendonEval {
    let mut scratch = TendonScratch::default();
    let res = eval_tendon_with_scratch(
        waypoints,
        params,
        |_, id| bodies(id),
        winch_payout,
        winch_payout_rate,
        prev_roller_senses,
        None,
        &mut scratch,
    );
    TendonEval {
        length: res.length,
        length_rate: res.length_rate,
        tension_start: res.tension_start,
        tension_end: res.tension_end,
        capstan_ratio: res.capstan_ratio,
        wrap_angle: res.wrap_angle,
        winch_torque: res.winch_torque,
        forces: scratch.forces,
        segment_tensions: scratch.segment_tensions,
        roller_senses: scratch.geom.senses,
    }
}

// ------------------------------------------------------------------ unit tests

#[cfg(test)]
mod tests {
    use super::*;

    fn anchor(body: i32, pos: [f64; 3]) -> WaypointDef {
        WaypointDef {
            kind: WaypointKind::Anchor,
            body,
            local_pos: pos,
            local_axis: [0.0, 0.0, 1.0],
            radius: 0.0,
            mu: 0.0,
            side: 0,
            turns: 0.0,
            capstan: false,
        }
    }

    fn pinhole(body: i32, pos: [f64; 3], mu: f64) -> WaypointDef {
        WaypointDef {
            kind: WaypointKind::Pinhole,
            body,
            local_pos: pos,
            local_axis: [0.0, 0.0, 1.0],
            radius: 0.0,
            mu,
            side: 0,
            turns: 0.0,
            capstan: false,
        }
    }

    fn roller(body: i32, pos: [f64; 3], axis: [f64; 3], radius: f64, mu: f64, side: i32) -> WaypointDef {
        WaypointDef {
            kind: WaypointKind::Roller,
            body,
            local_pos: pos,
            local_axis: unit3(axis),
            radius,
            mu,
            side,
            turns: 0.0,
            capstan: false,
        }
    }

    #[test]
    fn parse_path_json_valid_and_invalid() {
        let ok = r#"[
            {"kind":"anchor","body":"BodyA","pos":[0,0,0]},
            {"kind":"pinhole","body":"Frame","pos":[0,0,1],"mu":0.15},
            {"kind":"roller","body":"Pulley","pos":[0,0.5,1],"axis":[0,1,0],"radius":0.05,"mu":0.25},
            {"kind":"anchor","body":"BodyB","pos":[0,1,0]}
        ]"#;
        let wps = parse_path_json(ok).expect("valid json");
        assert_eq!(wps.len(), 4);
        assert_eq!(wps[0].kind, WaypointKind::Anchor);
        assert_eq!(wps[1].kind, WaypointKind::Pinhole);
        assert_eq!(wps[2].kind, WaypointKind::Roller);
        assert!((wps[2].radius - 0.05).abs() < 1e-12);
        assert!((wps[2].mu - 0.25).abs() < 1e-12);

        // Must reject roller with non-positive radius or non-anchor endpoints
        assert!(parse_path_json(r#"[{"kind":"anchor","body":"A","pos":[0,0,0]}]"#).is_err());
        assert!(
            parse_path_json(
                r#"[{"kind":"pinhole","body":"A","pos":[0,0,0]},{"kind":"anchor","body":"B","pos":[1,0,0]}]"#
            )
            .is_err()
        );
        assert!(parse_path_json(r#"[{"kind":"anchor","body":"A","pos":[0,0,0]},{"kind":"roller","body":"R","pos":[0.5,0,0],"radius":0.0},{"kind":"anchor","body":"B","pos":[1,0,0]}]"#).is_err());
    }

    #[test]
    fn roller_180_capstan_exact_euler_eytelwein_and_torque() {
        // 180-degree U-turn over a stationary roller of radius R = 0.1 m centered at origin (axis Z):
        // Anchor 0 at (-1.0, +0.1, 0), Roller at (0, 0, 0), Anchor 2 at (-1.0, -0.1, 0)
        // Exact tangent points: (0, +0.1, 0) and (0, -0.1, 0), wrap angle = pi, path length = 2.0 + 0.1*pi.
        let r = 0.1;
        let mu = 0.3;
        let wps = vec![
            anchor(0, [-1.0, r, 0.0]),
            roller(1, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], r, mu, -1),
            anchor(2, [-1.0, -r, 0.0]),
        ];
        let params = TendonParams {
            stiffness: 1000.0,
            damping: 0.0,
            rest_length: 2.0, // stretched by 0.1*pi
            v_eps: 1e-4,
            winch_radius: 0.05,
        };
        // Body 0 moves right at +0.1 m/s, Body 2 moves left at -0.1 m/s -> pure slip forward at +0.1 m/s, dL/dt = 0
        let bodies = |id: i32| match id {
            0 => BodyKin { vel: [0.1, 0.0, 0.0], ..Default::default() },
            2 => BodyKin { vel: [-0.1, 0.0, 0.0], ..Default::default() },
            _ => BodyKin::default(),
        };
        let ev = eval_tendon(&wps, params, bodies, 0.0, 0.0, &[1.0; 3]);

        let expected_len = 2.0 + PI * r;
        assert!((ev.length - expected_len).abs() < 1e-12, "len={} expected={}", ev.length, expected_len);
        assert!(ev.length_rate.abs() < 1e-12, "dL/dt={}", ev.length_rate);
        assert!((ev.wrap_angle - PI).abs() < 1e-12, "wrap={}", ev.wrap_angle);

        let expected_ratio = (mu * PI).exp();
        assert!(
            (ev.capstan_ratio - expected_ratio).abs() < 1e-9,
            "capstan_ratio={} expected={}",
            ev.capstan_ratio,
            expected_ratio
        );
        assert!((ev.tension_end / ev.tension_start - expected_ratio).abs() < 1e-9);

        // Verify exact global linear and angular momentum balance (sum F = 0, sum P x F = 0)
        let mut f_sum = [0.0; 3];
        let mut m_sum = [0.0; 3];
        let mut f_roller = [0.0; 3];
        let mut m_roller = [0.0; 3];
        for pf in &ev.forces {
            f_sum = add3(f_sum, pf.force);
            m_sum = add3(m_sum, cross3(pf.point, pf.force));
            if pf.body == 1 {
                f_roller = add3(f_roller, pf.force);
                m_roller = add3(m_roller, cross3(pf.point, pf.force));
            }
        }
        assert!(norm3(f_sum) < 1e-12, "force balance residual = {:?}", f_sum);
        assert!(norm3(m_sum) < 1e-12, "torque balance residual = {:?}", m_sum);

        // Resultant radial force on roller pulls in -x direction: -(T_start + T_end)
        assert!((f_roller[0] + (ev.tension_start + ev.tension_end)).abs() < 1e-11);
        assert!(f_roller[1].abs() < 1e-11);
        // Resultant friction torque on roller about Z: sigma * R * (T_end - T_start) with sigma = -1 (CW)
        let expected_tz = -r * (ev.tension_end - ev.tension_start);
        assert!((m_roller[2] - expected_tz).abs() < 1e-11, "tz={} expected={}", m_roller[2], expected_tz);
    }

    #[test]
    fn roller_matches_spinning_surface_zero_slip() {
        // Same 180-degree U-turn, now roller spins CW at omega_z = -v / R so surface matches cable speed -> zero slip!
        let r = 0.1;
        let v = 0.2;
        let wps = vec![
            anchor(0, [-1.0, r, 0.0]),
            roller(1, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], r, 0.5, -1),
            anchor(2, [-1.0, -r, 0.0]),
        ];
        let params =
            TendonParams { stiffness: 1000.0, damping: 0.0, rest_length: 2.0, v_eps: 1e-3, winch_radius: 0.02 };
        let bodies = |id: i32| match id {
            0 => BodyKin { vel: [v, 0.0, 0.0], ..Default::default() },
            1 => BodyKin { angvel: [0.0, 0.0, -v / r], ..Default::default() },
            2 => BodyKin { vel: [-v, 0.0, 0.0], ..Default::default() },
            _ => BodyKin::default(),
        };
        let ev = eval_tendon(&wps, params, bodies, 0.0, 0.0, &[-1.0; 3]);
        assert!((ev.capstan_ratio - 1.0).abs() < 1e-12);
        assert!((ev.tension_start - ev.tension_end).abs() < 1e-12);
    }

    #[test]
    fn analytical_length_rate_matches_finite_difference_in_3d_with_rollers() {
        // General 3D moving anchor + tilting/translating/spinning roller + moving anchor + pinhole
        let wps = vec![
            anchor(0, [0.1, -0.2, 0.05]),
            pinhole(1, [0.0, 0.0, 0.0], 0.1),
            roller(2, [0.05, 0.02, -0.01], [0.2, 0.9, 0.3], 0.08, 0.2, 0),
            anchor(3, [-0.1, 0.15, 0.2]),
        ];
        let base_bodies = [
            BodyKin {
                pos: [-0.8, 0.3, 0.1],
                quat: [1.0, 0.0, 0.0, 0.0],
                vel: [0.3, -0.4, 0.2],
                angvel: [0.5, -0.2, 0.7],
            },
            BodyKin {
                pos: [-0.2, 0.1, 0.4],
                quat: [1.0, 0.0, 0.0, 0.0],
                vel: [-0.1, 0.2, -0.3],
                angvel: [0.1, 0.4, -0.2],
            },
            BodyKin {
                pos: [0.4, 0.2, 0.0],
                quat: [1.0, 0.0, 0.0, 0.0],
                vel: [0.25, 0.15, -0.1],
                angvel: [0.6, 1.8, -0.4],
            },
            BodyKin {
                pos: [0.9, -0.5, 0.3],
                quat: [1.0, 0.0, 0.0, 0.0],
                vel: [-0.2, 0.5, 0.1],
                angvel: [-0.3, 0.2, 0.4],
            },
        ];
        let advance = |dt: f64| -> [BodyKin; 4] {
            let mut out = base_bodies;
            for b in &mut out {
                b.pos = add3(b.pos, scale3(b.vel, dt));
                let w = norm3(b.angvel);
                if w > 1e-15 {
                    let ax = scale3(b.angvel, 1.0 / w);
                    let half = 0.5 * w * dt;
                    let dq = [half.cos(), ax[0] * half.sin(), ax[1] * half.sin(), ax[2] * half.sin()];
                    b.quat = qmul(dq, b.quat);
                }
            }
            out
        };
        let params = TendonParams { stiffness: 100.0, damping: 1.0, rest_length: 1.0, v_eps: 1e-3, winch_radius: 0.02 };
        let ev0 = eval_tendon(&wps, params, |i| base_bodies[i as usize], 0.0, 0.0, &[0.0; 4]);
        let eps = 1e-7;
        let bp = advance(eps);
        let bm = advance(-eps);
        let evp = eval_tendon(&wps, params, |i| bp[i as usize], 0.0, 0.0, &ev0.roller_senses);
        let evm = eval_tendon(&wps, params, |i| bm[i as usize], 0.0, 0.0, &ev0.roller_senses);
        let fd_rate = (evp.length - evm.length) / (2.0 * eps);
        assert!((ev0.length_rate - fd_rate).abs() < 1e-6, "analytic dL/dt = {} vs FD = {}", ev0.length_rate, fd_rate);
    }

    #[test]
    fn roller_unilateral_liftoff_without_tunneling() {
        // Starts draped over the top of a pulley at origin (y = -0.5 -> auto locks sigma = -1, CW over top),
        // then anchors rise to y = +0.5 -> must lift off cleanly (zero roller load) without tunneling below!
        let wps = vec![
            anchor(0, [-1.0, 0.0, 0.0]),
            roller(1, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.1, 0.3, 0),
            anchor(2, [1.0, 0.0, 0.0]),
        ];
        let params = TendonParams { stiffness: 500.0, damping: 0.0, rest_length: 1.5, v_eps: 1e-3, winch_radius: 0.02 };
        let ev_engaged = eval_tendon(
            &wps,
            params,
            |id| match id {
                0 | 2 => BodyKin { pos: [0.0, -0.5, 0.0], ..Default::default() },
                _ => BodyKin::default(),
            },
            0.0,
            0.0,
            &[0.0; 3],
        );
        assert!(ev_engaged.wrap_angle > 0.5, "engaged wrap={}", ev_engaged.wrap_angle);
        assert_eq!(ev_engaged.roller_senses[1], -1.0);

        let ev_lifted = eval_tendon(
            &wps,
            params,
            |id| match id {
                0 | 2 => BodyKin { pos: [0.0, 0.5, 0.0], ..Default::default() },
                _ => BodyKin::default(),
            },
            0.0,
            0.0,
            &ev_engaged.roller_senses,
        );
        assert!((ev_lifted.length - 2.0).abs() < 1e-12);
        assert!(ev_lifted.wrap_angle.abs() < 1e-12);
        assert!(ev_lifted.forces.iter().all(|f| f.body != 1));
    }

    #[test]
    fn multiturn_capstan_exact_3pi_wrap() {
        let r = 0.05;
        let mu = 0.2;
        let mut r_wp = roller(1, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], r, mu, -1);
        r_wp.turns = 1.0; // 180 deg + 1 full turn = 3*pi
        let wps = vec![anchor(0, [-1.0, r, 0.0]), r_wp, anchor(2, [-1.0, -r, 0.0])];
        let params = TendonParams { stiffness: 1000.0, damping: 0.0, rest_length: 2.0, v_eps: 1e-4, winch_radius: 0.0 };
        let ev = eval_tendon(
            &wps,
            params,
            |id| match id {
                0 => BodyKin { vel: [0.1, 0.0, 0.0], ..Default::default() },
                2 => BodyKin { vel: [-0.1, 0.0, 0.0], ..Default::default() },
                _ => BodyKin::default(),
            },
            0.0,
            0.0,
            &[0.0; 3],
        );
        assert!((ev.wrap_angle - 3.0 * PI).abs() < 1e-12);
        assert!((ev.length - (2.0 + 3.0 * PI * r)).abs() < 1e-12);
        assert!((ev.capstan_ratio - (3.0 * PI * mu).exp()).abs() < 1e-8);
    }

    #[test]
    fn path_reversal_symmetry_with_pinhole_friction() {
        let wps_fwd = vec![anchor(0, [-1.0, 0.0, 0.0]), pinhole(1, [0.0, 0.0, 0.0], 0.4), anchor(2, [0.0, -1.0, 0.0])];
        let wps_rev = vec![anchor(2, [0.0, -1.0, 0.0]), pinhole(1, [0.0, 0.0, 0.0], 0.4), anchor(0, [-1.0, 0.0, 0.0])];
        let params = TendonParams { stiffness: 2000.0, damping: 0.0, rest_length: 1.8, v_eps: 1e-4, winch_radius: 0.0 };
        let bodies = |id: i32| match id {
            0 => BodyKin { vel: [0.05, 0.0, 0.0], ..Default::default() },
            2 => BodyKin { vel: [0.0, -0.05, 0.0], ..Default::default() },
            _ => BodyKin::default(),
        };
        let ef = eval_tendon(&wps_fwd, params, bodies, 0.0, 0.0, &[1.0; 3]);
        let er = eval_tendon(&wps_rev, params, bodies, 0.0, 0.0, &[1.0; 3]);

        assert!((ef.length - er.length).abs() < 1e-12);
        assert!((ef.wrap_angle - 0.5 * PI).abs() < 1e-12);
        assert!((ef.tension_start - er.tension_end).abs() < 1e-9);
        assert!((ef.tension_end - er.tension_start).abs() < 1e-9);
        assert!((ef.capstan_ratio * er.capstan_ratio - 1.0).abs() < 1e-9);
    }

    #[test]
    fn unilateral_slack_tendon_zero_force() {
        let wps = vec![anchor(0, [0.0, 0.0, 0.0]), anchor(1, [0.5, 0.0, 0.0])];
        let params =
            TendonParams { stiffness: 1000.0, damping: 10.0, rest_length: 1.0, v_eps: 1e-3, winch_radius: 0.02 };
        let ev = eval_tendon(&wps, params, |_| BodyKin::default(), 0.0, 0.0, &[1.0; 2]);
        assert_eq!(ev.tension_start, 0.0);
        assert_eq!(ev.tension_end, 0.0);
        assert_eq!(ev.capstan_ratio, 1.0);
        assert!(ev.forces.is_empty());
    }

    #[test]
    fn polyline_exact_roller_arc_tension_and_constant_count_on_liftoff() {
        // 180-degree wrap around Z-axis roller at origin, radius R = 0.1 m
        let r = 0.1;
        let wps = vec![
            anchor(0, [-1.0, r, 0.0]),
            roller(1, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], r, 0.3, -1),
            anchor(2, [-1.0, -r, 0.0]),
        ];
        let params = TendonParams { stiffness: 1000.0, damping: 0.0, rest_length: 2.0, v_eps: 1e-4, winch_radius: 0.0 };
        let bodies = |id: i32| match id {
            0 => BodyKin { vel: [0.1, 0.0, 0.0], ..Default::default() },
            2 => BodyKin { vel: [-0.1, 0.0, 0.0], ..Default::default() },
            _ => BodyKin::default(),
        };
        let ev = eval_tendon(&wps, params, bodies, 0.0, 0.0, &[0.0; 3]);
        let poly = eval_tendon_polyline(&wps, bodies, &ev.roller_senses, &ev.segment_tensions);
        assert_eq!(poly.len(), tendon_polyline_len(&wps));
        assert_eq!(poly.len(), ROLLER_ARC_SAMPLES + 4);

        // Start anchor, entry tangent, exit tangent, end anchor
        assert!((poly[0][0] as f64 - (-1.0)).abs() < 1e-5);
        assert!((poly[0][1] as f64 - r).abs() < 1e-5);
        assert!((poly[1][0] as f64).abs() < 1e-5);
        assert!((poly[1][1] as f64 - r).abs() < 1e-5);
        assert!((poly[ROLLER_ARC_SAMPLES + 2][0] as f64).abs() < 1e-5);
        assert!((poly[ROLLER_ARC_SAMPLES + 2][1] as f64 - (-r)).abs() < 1e-5);
        assert!((poly[ROLLER_ARC_SAMPLES + 3][0] as f64 - (-1.0)).abs() < 1e-5);

        // Every sampled point on the arc lies on the roller cylinder radius R on the +X side
        for pt in &poly[1..=(ROLLER_ARC_SAMPLES + 2)] {
            let rad = ((pt[0] as f64).hypot(pt[1] as f64) - r).abs();
            assert!(rad < 1e-5, "arc point off cylinder: {:?}", pt);
            assert!(pt[0] >= -1e-5, "arc point on wrong side: {:?}", pt);
        }
        // Tension increases monotonically from tension_start to tension_end along the capstan wrap
        assert!((poly[0][3] as f64 - ev.tension_start).abs() < 1e-3);
        assert!((poly.last().unwrap()[3] as f64 - ev.tension_end).abs() < 1e-3);
        for pair in poly.windows(2) {
            assert!(pair[1][3] + 1e-4 >= pair[0][3]);
        }

        // Unilateral roller lift-off keeps the exact same vertex count and collapses smoothly onto the chord
        let wps_uni = vec![
            anchor(0, [-1.0, 0.0, 0.0]),
            roller(1, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.1, 0.2, 0),
            anchor(2, [1.0, 0.0, 0.0]),
        ];
        let lift_bodies = |id: i32| match id {
            0 | 2 => BodyKin { pos: [0.0, 0.5, 0.0], ..Default::default() },
            _ => BodyKin::default(),
        };
        let poly_lifted = eval_tendon_polyline(&wps_uni, lift_bodies, &[0.0, -1.0, 0.0], &[250.0]);
        assert_eq!(poly_lifted.len(), tendon_polyline_len(&wps_uni));
        for pt in &poly_lifted {
            assert!((pt[1] as f64 - 0.5).abs() < 1e-5, "lifted point not on chord: {:?}", pt);
            assert!((pt[3] as f64 - 250.0).abs() < 1e-3);
        }
    }

    #[test]
    fn unilateral_finite_segment_liftoff_sense_reset_and_capstan_unwrap() {
        // 1. Finite segment [ua, ub] clears roller while its infinite line extension would intersect it:
        //    ua = (-0.5, 0.25), ub = (-0.2, 0.12), R = 0.1 -> d_seg = ||ub|| = 0.233 > 0.1 -> must lift off!
        let (_, _, wrap, sgn, act) = solve_roller_tangents(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            0.1,
            [-0.5, 0.25, 0.0],
            [-0.2, 0.12, 0.0],
            0,
            0.0,
            false,
            -1.0,
        );
        assert!(!act, "finite segment clearing cylinder must lift off (wrap={wrap})");
        assert_eq!(sgn, 0.0, "side == 0 && !act must keep sense = 0.0");

        // 2. Capstan continuous unwrapping across 0 / 2*pi boundary without 2*pi jump:
        let mut th_prev = 0.05 + TAU; // turns = 1.0, just past 2*pi (theta_raw ~ +0.05)
        let (_, _, th_step1, _, _) = solve_roller_tangents_with_prev(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            0.1,
            [-1.0, 0.1, 0.0],
            [1.0, 0.05, 0.0],
            -1,
            1.0,
            true,
            -1.0,
            Some(th_prev),
        );
        // Now cross across 0 rad on theta_raw (to ~ -0.05 rad) -> must step smoothly downward below TAU, NOT jump!
        th_prev = th_step1;
        let (_, _, th_step2, _, _) = solve_roller_tangents_with_prev(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            0.1,
            [-1.0, 0.1, 0.0],
            [1.0, 0.15, 0.0],
            -1,
            1.0,
            true,
            -1.0,
            Some(th_prev),
        );
        assert!((th_step2 - th_step1).abs() < 0.25, "capstan unwrap jumped: th1={th_step1}, th2={th_step2}");
    }

    #[test]
    fn slip_velocity_accounts_for_roller_arc_rate_and_slide() {
        // Anchor 0 at (-1, R), fixed CW Roller 1 at (0, 0) with R=0.1, Anchor 2 at (R, -1).
        // Pure entry unpeel (v0 = [0, +0.5, 0]) or pure exit unpeel (v2 = [+0.5, 0, 0]) keeps
        // dL/dt = 0 and slides zero rope across the fixed peg -> capstan_ratio == 1.0.
        // Without slide_before - R*phi_in_dot canceling at entry/exit, v_cable would falsely drift!
        let r = 0.1;
        let wps = vec![
            anchor(0, [-1.0, r, 0.0]),
            roller(1, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], r, 0.5, -1),
            anchor(2, [0.0, -r, 0.0]), // base pos, overridden by Body 2 below
        ];
        let params = TendonParams { stiffness: 1000.0, damping: 0.0, rest_length: 1.5, v_eps: 1e-4, winch_radius: 0.0 };
        let bodies_entry_unpeel = |id: i32| match id {
            0 => BodyKin { vel: [0.0, 0.5, 0.0], ..Default::default() },
            2 => BodyKin { pos: [r, -1.0 + r, 0.0], ..Default::default() },
            _ => BodyKin::default(),
        };
        let ev_entry = eval_tendon(&wps, params, bodies_entry_unpeel, 0.0, 0.0, &[-1.0; 3]);
        assert!(
            (ev_entry.length_rate).abs() < 1e-12 && (ev_entry.capstan_ratio - 1.0).abs() < 1e-12,
            "pure entry unpeel must not generate spurious slip (dL/dt={}, ratio={})",
            ev_entry.length_rate,
            ev_entry.capstan_ratio
        );

        let bodies_exit_unpeel = |id: i32| match id {
            2 => BodyKin { pos: [r, -1.0 + r, 0.0], vel: [0.5, 0.0, 0.0], ..Default::default() },
            _ => BodyKin::default(),
        };
        let ev_exit = eval_tendon(&wps, params, bodies_exit_unpeel, 0.0, 0.0, &[-1.0; 3]);
        assert!(
            (ev_exit.length_rate).abs() < 1e-12 && (ev_exit.capstan_ratio - 1.0).abs() < 1e-12,
            "pure exit unpeel must not generate spurious slip (dL/dt={}, ratio={})",
            ev_exit.length_rate,
            ev_exit.capstan_ratio
        );

        let bodies_pull_unpeel = |id: i32| match id {
            2 => BodyKin {
                pos: [r, -1.0 + r, 0.0],
                vel: [0.5, -0.01, 0.0], // unwrap + stretch +0.01 along -y
                ..Default::default()
            },
            _ => BodyKin::default(),
        };
        let ev_unpeel = eval_tendon(&wps, params, bodies_pull_unpeel, 0.0, 0.0, &[-1.0; 3]);
        assert!(
            ev_unpeel.capstan_ratio > 1.0,
            "v_slip must stay positive when cable pulls out while unwrapping (ratio={})",
            ev_unpeel.capstan_ratio
        );
    }
}
