//! Rigid-body contact wrench sensor (`sensor_contact`).
//!
//! Reads per-body or per-body-pair contact forces and torques directly from Chrono's
//! `ChContactContainer::ReportAllContacts` callback (works on every build, without requiring
//! `Chrono::Sensor` or a ray-tracing backend).
//!
//! # Governing equations (SI units)
//!
//! For target rigid body $B$ (center of mass $\mathbf{x}_{\mathrm{CoM},B}$) and optional
//! counterpart rigid body $C$, sum over every active contact $i$ involving $B$ (and $C$, when
//! `counterpart` is non-empty) whose local reaction wrench is non-zero
//! ($\|\mathbf{f}_{\mathrm{loc},i}\|^2 + \|\boldsymbol{\tau}_{\mathrm{loc},i}\|^2 > 0$):
//!
//! - Contact frame $\mathbf{A}_i = [\hat{\mathbf{n}}_i,\, \hat{\mathbf{u}}_i,\, \hat{\mathbf{v}}_i]$
//!   has its local $x$ axis along the contact normal pointing from `objA` to `objB`.
//! - Local reaction force $\mathbf{f}_{\mathrm{loc},i} = [f_{n,i},\, f_{u,i},\, f_{v,i}]^\top$ [N]
//!   and rolling/spinning reaction torque $\boldsymbol{\tau}_{\mathrm{loc},i}$ [N·m].
//! - Action–reaction sign $s_i = -1$ when $B = \mathrm{objA}$, and $s_i = +1$ when $B = \mathrm{objB}$
//!   (Chrono convention, so $\mathbf{F}_B + \mathbf{F}_C = \mathbf{0}$ identically across any pair).
//! - World-frame contact force acting on $B$:
//!   $$\mathbf{F}_i = s_i\,\mathbf{A}_i\,\mathbf{f}_{\mathrm{loc},i} \quad [\mathrm{N}]$$
//! - Contact lever arm about the center of mass of $B$:
//!   $$\mathbf{r}_i = \mathbf{p}_{B,i} - \mathbf{x}_{\mathrm{CoM},B} \quad [\mathrm{m}]$$
//! - World-frame contact torque acting on $B$ about its center of mass:
//!   $$\boldsymbol{\tau}_i = \mathbf{r}_i \times \mathbf{F}_i + s_i\,\mathbf{A}_i\,\boldsymbol{\tau}_{\mathrm{loc},i} \quad [\mathrm{N\cdot m}]$$
//!
//! # Result channels (SI units)
//! * `fn` [N]: summed normal contact force magnitude $\sum_i |f_{n,i}|$.
//! * `ft` [N]: summed tangential friction force magnitude $\sum_i \sqrt{f_{u,i}^2 + f_{v,i}^2}$.
//! * `fx`, `fy`, `fz` [N]: net contact force vector $\mathbf{F} = \sum_i \mathbf{F}_i$ in the world frame.
//! * `tx`, `ty`, `tz` [N·m]: net contact torque $\mathbf{T} = \sum_i \boldsymbol{\tau}_i$ about the body CoM in the world frame.
//! * `n_contacts` [-]: number of active force-bearing contacts matching the filter.
//!
//! # Control-signal outputs (`Domain::Signal`)
//! Exposes `fn`, `ft`, `fx`, `fy`, `fz` on the right side so `ctl_*` blocks (such as hybrid force
//! controllers or grasp monitors) can wire directly to `sensor_contact`.

use crate::assemble::{Ctx, Target, Visual};
use crate::chrono::Sim;
use crate::comp_def::{Cat, CompDef, Dim, Domain, InterfaceDef, Side, interface};
use crate::issue::Issue;
use crate::model::{Component, Project};
use crate::params::P;
use crate::scene::{Anchor, ArrowMeta, ArrowSrc};
use std::collections::HashMap;

/// Component kind identifier for the contact wrench sensor.
pub const CONTACT: &str = "sensor_contact";

/// Result channels emitted by `sensor_contact`: `(name, unit)`.
pub const CHANNELS: &[(&str, &str)] = &[
    ("fn", "N"),
    ("ft", "N"),
    ("fx", "N"),
    ("fy", "N"),
    ("fz", "N"),
    ("tx", "N·m"),
    ("ty", "N·m"),
    ("tz", "N·m"),
    ("n_contacts", "-"),
];

/// Control-signal outputs of `sensor_contact`: `(interface_name, result_channel_name)`.
pub const SIGNALS: &[(&str, &str)] = &[("fn", "fn"), ("ft", "ft"), ("fx", "fx"), ("fy", "fy"), ("fz", "fz")];

/// Runtime state of one `sensor_contact` instance.
#[derive(Clone, Debug)]
pub struct ContactSensorItem {
    /// Target rigid body Chrono handle (`>= 0`).
    pub body: i32,
    /// Optional counterpart rigid body Chrono handle (`-1` = all counterparts).
    pub counterpart: i32,
    /// First index of this sensor's 9 channels in `SensorRt::out`.
    pub base: usize,
    /// Optional sampling rate [Hz]; `0.0` samples every Chrono step.
    pub rate: f64,
    /// Next simulation time [s] at which to sample when `rate > 0.0`.
    pub next_t: f64,
}

impl ContactSensorItem {
    /// Returns `true` when this sensor should sample at simulation time `t` [s].
    #[inline]
    pub fn is_due(&self, t: f64) -> bool {
        self.rate <= 0.0 || t + 1e-12 >= self.next_t
    }

    /// Writes a pre-fetched 9-channel contact wrench into `out[self.base..self.base + 9]`
    /// and advances the rate-limited sampling schedule `next_t`.
    pub fn update_from_wrench(&mut self, wrench: [f64; 9], t: f64, out: &mut [f64]) {
        out[self.base..self.base + CHANNELS.len()].copy_from_slice(&wrench);
        if self.rate > 0.0 {
            let period = 1.0 / self.rate;
            if self.next_t <= 0.0 {
                self.next_t = t + period;
            } else {
                while self.next_t <= t + 1e-12 {
                    self.next_t += period;
                }
            }
        }
    }

    /// Resets sampling schedule state back to `t = 0`.
    pub fn reset(&mut self) {
        self.next_t = 0.0;
    }

    /// Reads the contact wrench from `sim` and writes the 9 channels into `out[self.base..self.base + 9]`.
    pub fn sample(&mut self, sim: &Sim, t: f64, out: &mut [f64]) -> Result<(), String> {
        if !self.is_due(t) {
            return Ok(());
        }
        let w = sim.contact_wrench(self.body, self.counterpart)?;
        self.update_from_wrench(w, t, out);
        Ok(())
    }
}

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `sensor_contact`.
    pub struct ContactSensorParams {
        counterpart: text("Counterpart body (optional)", "Contact", "")
            .help("Exact component name of a counterpart rigid body, floor or vehicle chassis. Leave empty to sum all contacts on the target body."),
        rate: num("Sample rate (0 = every step)", "Sampling", "Hz", 0.0)
            .help("0 samples at every Chrono step. A positive rate samples with zero-order hold at that frequency."),
    }
}

/// Library definition for `sensor_contact`.
pub fn def() -> CompDef {
    let mut interfaces: Vec<InterfaceDef> = vec![interface("body", Domain::Mech, false, Side::Left)];
    for (sig, _) in SIGNALS {
        interfaces.push(interface(sig, Domain::Signal, true, Side::Right));
    }
    CompDef {
        kind: CONTACT,
        name: "Contact force sensor",
        dim: Dim::D3,
        cat: Cat::Analysis,
        also: &[],
        icon: "⇶",
        chrono: "Chrono ChContactContainer::ReportAllContacts (per-body / per-pair contact wrench)",
        description: "Measures the contact wrench acting on the wired rigid body ('body'), optionally filtered to contacts against a single named counterpart body ('counterpart'; empty sums all contacts on the body). Reports summed normal force magnitude fn [N], summed tangential friction magnitude ft [N], net world-frame contact force fx, fy, fz [N], net world-frame contact torque tx, ty, tz [N·m] about the body center of mass, and the active contact count n_contacts [-]. Exposes fn, ft, fx, fy, fz as control-signal outputs for ctl_* blocks (hybrid force control, grasp or foot-contact monitoring). Works in any Transient study without requiring Chrono::Sensor or ray tracing.",
        interfaces,
        params: ContactSensorParams::param_defs(),
    }
}

/// Validates a single `sensor_contact` component.
pub fn validate(c: &Component, p: &Project, out: &mut Vec<Issue>) {
    let pp = P { comp: c, project: p, case: 0 };
    let err = |out: &mut Vec<Issue>, msg: String| out.push(Issue { error: true, comp: Some(c.id), conn: None, msg });
    let warn = |out: &mut Vec<Issue>, msg: String| out.push(Issue { error: false, comp: Some(c.id), conn: None, msg });

    if let Ok(r) = pp.num("rate") {
        if r < 0.0 {
            err(out, "the sample rate must be >= 0 (0 = every step)".into());
        } else if r > 0.0 && p.study.dt > 0.0 && r * p.study.dt > 1.0 + 1e-9 {
            warn(
                out,
                format!(
                    "the rate {r} Hz is above the study step rate {} Hz: the sensor samples once per step",
                    crate::model::fmt_num(1.0 / p.study.dt)
                ),
            );
        }
    }

    let cp_raw = pp.text("counterpart");
    let cp = cp_raw.trim();
    if !cp.is_empty() {
        let Some(target_comp) = p.components.iter().find(|o| o.name == cp) else {
            err(out, format!("counterpart body '{cp}' was not found in the model"));
            return;
        };
        // Check if the counterpart is the same component wired to `body`
        let wired_to_self = p.connections.iter().any(|k| {
            (k.a.comp == c.id && k.a.interface == "body" && k.b.comp == target_comp.id)
                || (k.b.comp == c.id && k.b.interface == "body" && k.a.comp == target_comp.id)
        });
        if wired_to_self {
            warn(
                out,
                format!("counterpart '{cp}' is the same body wired to 'body': a rigid body does not self-contact"),
            );
        }
    }
}

/// Emits the 3D Animation Viewer marker (`'s'`) and selectable contact-wrench vector arrow
/// (`ArrowSrc::Contact(body)`) for a `sensor_contact` component during assembly.
pub(crate) fn register_visuals(cx: &mut Ctx, comp: &Component, body: i32) {
    let at = Anchor { body, local: [0.0; 3] };
    cx.visuals.push(Visual::Marker { at, comp: comp.id, name: comp.name.clone(), kind: 's' });
    cx.arrows.push(ArrowMeta { comp: comp.id, name: comp.name.clone(), at, src: ArrowSrc::Contact(body) });
}

/// Resolves an optional `counterpart` component name to its Chrono body handle (`-1` when empty).
pub(crate) fn resolve_counterpart_body(
    cx: &Ctx,
    project: &Project,
    targets: &HashMap<(u32, String), Target>,
    counterpart_name: &str,
) -> Result<i32, String> {
    let cp = counterpart_name.trim();
    if cp.is_empty() {
        return Ok(-1);
    }
    if let Some(comp) = project.components.iter().find(|o| o.name == cp) {
        // Primary lookup: `targets` covers rigid_body, floor, vehicle chassis, etc.
        if let Some(Target::Body(id)) = targets.get(&(comp.id, "frame".to_string())) {
            return Ok(*id);
        }
        if let Some(Target::Body(id)) = targets.get(&(comp.id, "chassis".to_string())) {
            return Ok(*id);
        }
        for ((cid, _), t) in targets {
            if *cid == comp.id
                && let Target::Body(id) = t
            {
                return Ok(*id);
            }
        }
        // Fallback: Visual::Body entries (e.g. conveyor or sub-body visuals)
        for v in &cx.visuals {
            if let Visual::Body { id, comp: vcomp, .. } = v
                && *vcomp == comp.id
            {
                return Ok(*id);
            }
        }
        return Err(format!("counterpart '{cp}' is not a rigid body with a Chrono body handle"));
    }
    // Secondary fallback: exact match against a visual body label (e.g. vehicle sub-bodies)
    for v in &cx.visuals {
        if let Visual::Body { id, name, .. } = v
            && name == cp
        {
            return Ok(*id);
        }
    }
    Err(format!("counterpart body '{cp}' not found in the model"))
}
