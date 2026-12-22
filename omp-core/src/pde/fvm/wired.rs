//! Values that wired CFD flow items (`cfd_inlet`, `cfd_probe`) hand to the finite-volume flow
//! solvers (`fvm_flow_2d`, `fvm_twofluid_2d`), and the list of their attributes that these
//! solvers do not use (reported by the model check instead of being silently ignored).
//!
//! Inlet mass flow: a wired `cfd_inlet` in 'Gas jet' mode with its `gas` and `liquid` interfaces
//! open prescribes the mass flow ṁ [kg/s] (value at t = 0) through the inlet patch of the 2D mesh.
//! With the density ρ [kg/m³] and the inlet area A = Σ |S_f| [m²] (patch length × depth) the
//! reference inlet speed is u = ṁ / (ρ A). For the uniform and the parabolic profile u is the mean
//! speed, so ṁ = ρ u A is the mass flow through the patch; for the power-law profile u is the
//! free-stream speed and ṁ = ρ u A is the convention of the reference speed.

use crate::cfd::defs::INLET_MODES;
use crate::model::{Component, FnSpec, Project, Value};
use crate::validate::analysis_map;

/// Wired `cfd_inlet` items of a flow solver component (interface `fluid`).
fn inlets<'a>(project: &'a Project, comp: &Component) -> Vec<&'a Component> {
    analysis_map::connected_by_kinds(project, comp.id, &["fluid"], &["cfd_inlet"])
}

/// Wired `cfd_probe` items of a flow solver component (interface `fluid`).
fn probes<'a>(project: &'a Project, comp: &Component) -> Vec<&'a Component> {
    analysis_map::connected_by_kinds(project, comp.id, &["fluid"], &["cfd_probe"])
}

/// What the wired inlets supply to the solver.
#[derive(Default)]
pub struct InletImport {
    /// Total mass flow [kg/s] of the wired gas-jet inlets at t = 0 (none: not set on any inlet).
    pub mass_flow: Option<f64>,
    /// Inlet temperature [K] (mass-flow weighted over the wired inlets that set it).
    pub temperature: Option<f64>,
    /// Log lines (run log) about what was taken or not applied.
    pub notes: Vec<String>,
}

/// Collects `flow` and `T` of the wired `cfd_inlet` items of `comp`. Values left at the library
/// default are not taken (the default of a gas jet, 1 g/s at 600 K, is a placeholder, not an intent).
pub fn inlet_import(project: &Project, case: usize, comp: &Component) -> InletImport {
    let mut out = InletImport::default();
    let name = &comp.name;
    let (mut total, mut any_flow) = (0.0_f64, false);
    let mut temps: Vec<(f64, f64)> = Vec::new();
    for inl in inlets(project, comp) {
        let iname = &inl.name;
        if analysis_map::eval_comp_choice(project, case, inl, "mode") != INLET_MODES[0] {
            out.notes.push(format!("warning: {name}: cfd_inlet '{iname}' is not a gas jet: not applied"));
            continue;
        }
        if !analysis_map::connected_on_iface(project, inl.id, "gas").is_empty()
            || !analysis_map::connected_on_iface(project, inl.id, "liquid").is_empty()
        {
            out.notes.push(format!(
                "warning: {name}: cfd_inlet '{iname}' takes its flow from a wired gas / liquid network, which the finite-volume solver does not exchange with: not applied"
            ));
            continue;
        }
        let mut flow_here = None;
        if analysis_map::has_non_default_param(inl, "flow") {
            if let Some(m) = analysis_map::eval_fn0(project, case, inl, "flow")
                && m.is_finite()
                && m > 0.0
            {
                total += m;
                any_flow = true;
                flow_here = Some(m);
                if let Some(Value::Func(f)) = inl.params.get("flow")
                    && !matches!(f, FnSpec::Const { .. })
                {
                    out.notes.push(format!(
                        "{name}: cfd_inlet '{iname}' mass flow is taken at t = 0 ({m:.5e} kg/s); its time variation is not followed"
                    ));
                }
            }
        } else {
            out.notes.push(format!(
                "{name}: cfd_inlet '{iname}' mass flow is at its default: not applied (inlet speed comes from 'u_in' / the domain)"
            ));
        }
        if analysis_map::has_non_default_param(inl, "T")
            && let Some(t) = analysis_map::eval_fn0(project, case, inl, "T")
            && t.is_finite()
            && t > 0.0
        {
            temps.push((flow_here.unwrap_or(1.0), t));
        }
    }
    if any_flow {
        out.mass_flow = Some(total);
    }
    let wsum: f64 = temps.iter().map(|(w, _)| w).sum();
    if wsum > 0.0 {
        out.temperature = Some(temps.iter().map(|(w, t)| w * t).sum::<f64>() / wsum);
    }
    out
}

/// Position of the first wired `cfd_probe` in 'Point probe' mode; notes name the probe taken and
/// the ones left over (the finite-volume solvers sample at one point).
pub fn probe_import(project: &Project, case: usize, comp: &Component) -> (Option<[f64; 3]>, Vec<String>) {
    let mut notes = Vec::new();
    let name = &comp.name;
    let ps = probes(project, comp);
    let mut taken: Option<[f64; 3]> = None;
    for pr in ps {
        let pname = &pr.name;
        if analysis_map::eval_comp_choice(project, case, pr, "mode") != crate::cfd::defs::PROBE_MODES[0] {
            notes.push(format!("warning: {name}: cfd_probe '{pname}' is not a point probe: not applied"));
            continue;
        }
        if taken.is_some() {
            notes.push(format!(
                "warning: {name}: more than one cfd_probe is wired: '{pname}' is not sampled (only the first point is)"
            ));
            continue;
        }
        let pos = crate::topopt::map_extract::eval_vec3(project, case, pr, "pos");
        notes.push(format!("{name}: probe point ({:.5}, {:.5}) m from the wired cfd_probe '{pname}'", pos[0], pos[1]));
        taken = Some(pos);
    }
    (taken, notes)
}

/// Model-check warnings about wired CFD flow items whose attributes the finite-volume solvers do
/// not use. `uses_energy`: the solver solves a temperature (inlet `T` acts); `uses_probe`: the
/// solver samples a probe point; `uses_flow`: the inlet mass flow acts.
pub fn unused_attribute_warnings(
    project: &Project,
    comp: &Component,
    solver: &str,
    uses_flow: bool,
    uses_energy: bool,
    uses_probe: bool,
) -> Vec<String> {
    let mut v = Vec::new();
    let name = &comp.name;
    for inl in inlets(project, comp) {
        let mut ignored: Vec<&str> = Vec::new();
        if analysis_map::eval_comp_choice(project, 0, inl, "mode") != INLET_MODES[0] {
            v.push(format!(
                "cfd_inlet '{}' wired to '{name}' is not a gas jet: the {solver} solver does not use it",
                inl.name
            ));
            continue;
        }
        for k in ["depth", "momentum", "p_amb", "x_in"] {
            if analysis_map::has_non_default_param(inl, k) {
                ignored.push(k);
            }
        }
        if !uses_flow && analysis_map::has_non_default_param(inl, "flow") {
            ignored.push("flow");
        }
        if !uses_energy && analysis_map::has_non_default_param(inl, "T") {
            ignored.push("T");
        }
        if !ignored.is_empty() {
            v.push(format!(
                "cfd_inlet '{}' wired to '{name}' ({solver}): attribute(s) {} have no effect",
                inl.name,
                ignored.join(", ")
            ));
        }
    }
    let ps = probes(project, comp);
    if !uses_probe && !ps.is_empty() {
        v.push(format!(
            "cfd_probe wired to '{name}' ({solver}): it has no effect, the solver does not sample probes from the model map"
        ));
    }
    for pr in ps {
        if !uses_probe {
            break;
        }
        let mut ignored: Vec<&str> = Vec::new();
        for k in ["tau", "ref_probe", "fwh_radius", "fwh_panels", "fwh_observers", "fwh_c0"] {
            if analysis_map::has_non_default_param(pr, k) {
                ignored.push(k);
            }
        }
        if !ignored.is_empty() {
            v.push(format!(
                "cfd_probe '{}' wired to '{name}' ({solver}): attribute(s) {} have no effect (only 'pos' is used)",
                pr.name,
                ignored.join(", ")
            ));
        }
    }
    v
}
