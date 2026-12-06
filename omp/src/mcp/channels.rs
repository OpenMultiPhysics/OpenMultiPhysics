//! Result channels of a component kind, found by assembling a minimal model that holds one
//! component of that kind (plus what it needs to exist: a circuit ground, a refrigerant loop).
//! The channel names come from the same code that fills the results of a run, so they never go
//! stale. Kinds that are expensive or need hardware to assemble (CFD, FE parts, vehicles,
//! acoustics) are not probed.

use crate::library::{self, Domain};
use crate::model::Project;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Kinds that are not assembled for a probe, with the text shown instead.
fn skipped(kind: &str) -> Option<&'static str> {
    const FE: &[&str] = &["fe_line", "fe_shell", "fe_solid", "peri_solid"];
    if kind == "cfd_domain" {
        return Some("channels depend on enabled features (with free_surface = true: liquid mass [kg], liquid volume [m³], interface cells [-], plus extra scalar field 'fill fraction φ'; with thermal: heat content of the fluid [J], heat into the fluid [W]; with reactions: heat release rate [W], <fuel> burned [kg/s], <fuel> conversion [-], chemistry substeps; with multiple rotors: combined rotor acoustics); see component notes");
    }
    if kind == "cfd_liquid" {
        return Some("initial VOF liquid fill region (φ = 1); produces no result channels of its own (liquid mass [kg], liquid volume [m³], interface cells [-], and fill fraction φ appear on the wired cfd_domain)");
    }
    if kind == "cfd_particles" {
        return Some("channels exist after a run: active count [-], mean x/y/z [m], mean speed [m/s], mean vx/vy/vz [m/s], max speed [m/s], kinetic energy [J]");
    }
    if kind.starts_with("cfd_") {
        return Some("channels are created per domain and object when the run starts (forces, torques, loads, heat flow, rotor thrust/torque/noise, inlet mass/enthalpy, probe values); see the manual");
    }
    if FE.contains(&kind) {
        return Some("channels (displacements, stresses, temperatures per geometry interface) exist after a run and depend on the mesh");
    }
    if kind.starts_with("vehicle_") || kind.starts_with("veh_") {
        return Some("channels exist after a run: chassis motion (also roll / pitch rate and, with Cd > 0, the aerodynamic drag force), engine, transmission (also the torque converter: slippage, torques, output speed), driver inputs, per wheel tire forces, slip, camber angle, tire deflection and suspension values, tracked vehicles: sprocket and maximum track shoe tension; a vehicle terrain on SCM soil adds the soil sinkage under each wheel");
    }
    if kind.starts_with("ac_") || kind.starts_with("wbm_") {
        return Some("results are spectra (sound pressure levels), not time channels");
    }
    if kind == "chem_reactor" {
        return None;
    }
    if kind == "mag_ground" {
        return Some("magnetic scalar potential reference node (U = 0 A·turns); produces no result channels of its own");
    }
    if matches!(kind, "mag_domain_2d" | "mag_domain_axi" | "mag_domain_3d") {
        return Some("channels (stored energy, co-energy, max |B|, total eddy loss, total core loss) exist after a run and depend on the bound geometry / regions and mesh");
    }
    if kind.starts_with("chem_") {
        return Some("results are curves and metrics of the study, not time channels");
    }
    None
}

type ChannelMap = HashMap<String, Option<Vec<(String, String)>>>;

fn fixed_channels(kind: &str) -> Option<Vec<(String, String)>> {
    match kind {
        "cfd_particles" => Some(collapse(vec![
            ("active count".into(), "-".into()),
            ("mean x".into(), "m".into()),
            ("mean y".into(), "m".into()),
            ("mean z".into(), "m".into()),
            ("mean speed".into(), "m/s".into()),
            ("mean vx".into(), "m/s".into()),
            ("mean vy".into(), "m/s".into()),
            ("mean vz".into(), "m/s".into()),
            ("max speed".into(), "m/s".into()),
            ("kinetic energy".into(), "J".into()),
        ])),
        _ => None,
    }
}

/// Result channels of `kind` as (name, unit), x / y / z variants collapsed, or `None` when the
/// kind cannot be probed (see [`note`]). Cached.
pub fn channels_of(kind: &str) -> Option<Vec<(String, String)>> {
    static CACHE: OnceLock<Mutex<ChannelMap>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(v) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(kind) {
        return v.clone();
    }
    let v = if let Some(ch) = fixed_channels(kind) {
        Some(ch)
    } else if skipped(kind).is_some() || library::def(kind).is_none() {
        None
    } else {
        // assembling can fail or even panic for an odd lone component: that only means "no list"
        std::panic::catch_unwind(|| probe(kind)).ok().flatten()
    };
    cache.lock().unwrap_or_else(|e| e.into_inner()).insert(kind.to_string(), v.clone());
    v
}

/// Why no channel list is available for `kind` (a hint to read channels after a run).
pub fn note(kind: &str) -> &'static str {
    skipped(kind).unwrap_or("channels appear after the first run (this component needs other components around it to be assembled alone)")
}

fn probe(kind: &str) -> Option<Vec<(String, String)>> {
    let mut p = Project::default();
    p.components.clear();
    p.geometries.clear();
    let id = p.add(kind, [0.0, 0.0]);
    if kind.starts_with("el_") && kind != "el_ground" {
        let g = p.add("el_ground", [150.0, 0.0]);
        if let Some(def) = library::def(kind) {
            let pins: Vec<&str> = def
                .interfaces
                .iter()
                .filter(|x| x.domain == Domain::Electric)
                .map(|x| x.name.as_str())
                .collect();
            let mut has_ref = false;
            for (idx, pin) in pins.iter().enumerate() {
                let is_ref = matches!(
                    *pin,
                    "s" | "b" | "e" | "vss" | "vref_n" | "inm" | "n" | "n1" | "n2" | "cn" | "dcn"
                );
                if is_ref || (!has_ref && idx + 1 == pins.len()) {
                    has_ref = true;
                    p.connect((id, *pin), (g, "p"));
                } else {
                    let r = p.add("el_resistor", [300.0, (idx as f32) * 80.0]);
                    p.set(r, "r", crate::model::Value::Num(1000.0));
                    p.connect((id, *pin), (r, "p"));
                    p.connect((r, "n"), (g, "p"));
                }
            }
        }
    }
    if kind.starts_with("mag_") && kind != "mag_ground" {
        if matches!(kind, "mag_mmf" | "mag_reluctance" | "mag_core" | "mag_pm" | "mag_flux_probe") {
            let mg = p.add("mag_ground", [150.0, 0.0]);
            p.connect((id, "a"), (mg, "m"));
            p.connect((id, "b"), (mg, "m"));
        } else if matches!(kind, "mag_winding" | "mag_magnet" | "mag_motion_link" | "mag_field_probe") {
            let dom = p.add("mag_domain_2d", [150.0, 0.0]);
            p.set(dom, "size", crate::model::Value::Num(0.1));
            if let Some(dc) = p.comp_mut(dom) {
                dc.mag_regions = Some(
                    r#"[{"name":"air","material":"Air","features":[{"op":"Union","shape":{"type":"Rect","center":[0.0,0.0],"size":[0.2,0.2],"angle":0.0}}]}]"#.to_string(),
                );
            }
            p.connect((id, "domain"), (dom, "domain"));
        }
    }
    if matches!(kind, "ref_compressor" | "ref_condenser" | "ref_evaporator" | "ref_valve") {
        let mut ids = vec![];
        for (k, x) in [("ref_compressor", 0.0), ("ref_condenser", 150.0), ("ref_valve", 300.0), ("ref_evaporator", 450.0)] {
            ids.push(if k == kind { id } else { p.add(k, [x, 0.0]) });
        }
        for w in 0..4 {
            p.connect((ids[w], "out"), (ids[(w + 1) % 4], "in"));
        }
    }
    p.study.t_end = 0.1;
    let built = crate::assemble::assemble(&p, 0).ok()?;
    let name = p.comp(id)?.name.clone();
    let mut seen = std::collections::HashSet::new();
    let own: Vec<(String, String)> = built.channels.iter().filter(|c| c.comp == name).map(|c| (c.name.clone(), c.unit.clone())).filter(|c| seen.insert(c.clone())).collect();
    if own.is_empty() {
        return None;
    }
    Some(collapse(own))
}

/// "position x", "position y", "position z" -> "position x/y/z".
fn collapse(v: Vec<(String, String)>) -> Vec<(String, String)> {
    // (name head or full name, axes collected, unit)
    let mut rows: Vec<(String, String, String)> = vec![];
    for (n, u) in v {
        if let Some((head, last)) = n.rsplit_once(' ')
            && matches!(last, "x" | "y" | "z")
            && !head.is_empty()
            && let Some(r) = rows.last_mut()
            && r.0 == head
            && r.2 == u
            && !r.1.is_empty()
        {
            r.1 += &format!("/{last}");
            continue;
        }
        match n.rsplit_once(' ') {
            Some((head, last)) if matches!(last, "x" | "y" | "z") && !head.is_empty() => rows.push((head.to_string(), last.to_string(), u)),
            _ => rows.push((n, String::new(), u)),
        }
    }
    rows.into_iter().map(|(h, a, u)| (if a.is_empty() { h } else { format!("{h} {a}") }, u)).collect()
}
