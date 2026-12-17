//! Post-run STOP (Structural-Thermal-Optical Performance) detection, standard telescope/LiDAR
//! optical prescriptions, and `CaseResult` metrics/curves attachment.
//!
//! # Governing relations (SI units)
//! * **Descartes–Fermat plano-convex hyperbolic objective singlet** (refractive index ratio
//!   $n_{\text{rel}} = n_{\text{glass}}(\lambda, T_0) / n_{\text{air}}(\lambda, T_0)$, back focal
//!   length $f_b$ [m]):
//!   $$c_2 = -\frac{1}{f_b (n_{\text{rel}} - 1)}, \qquad k_2 = -n_{\text{rel}}^2$$
//!   achieving zero on-axis spherical aberration at nominal $(\lambda, T_0)$.
//! * **Classical two-mirror Cassegrain telescope** (parabolic primary focal length $f_1 > 0$,
//!   mirror separation $s_1 \in (0, f_1)$, secondary magnification $m_2 > 1$, effective focal
//!   length $\text{EFL} = m_2 f_1$):
//!   $$c_1 = -\frac{1}{2 f_1},\; k_1 = -1, \qquad
//!     c_2 = -\frac{m_2 - 1}{2 m_2 (f_1 - s_1)},\; k_2 = -\left(\frac{m_2 + 1}{m_2 - 1}\right)^2$$
//!   with back focal distance $s_2' = m_2 (f_1 - s_1)$ from the secondary mirror vertex.
//! * **MTF interpolation** along the incoherent cutoff $[0, \nu_c]$ where
//!   $\nu_c = 1 / (\lambda \, F/\#)$ [cycles/m].

use crate::assemble::Visual;
use crate::model::{Component, Project};
use crate::optics::fe_bridge::{StopFeOptions, StopFeReport, evaluate_stop_from_fe_result_with_options};
use crate::optics::mtf::MtfCurve;
use crate::optics::raytrace::{OpticalMaterial, OpticalSurface, OpticalSystem, SurfaceInteraction, SurfaceShape};
use crate::params::P;
use crate::result::{Curve, CurveDomain};
use crate::run::CaseResult;

/// Standard Descartes–Fermat aberration-free plano-convex hyperbolic N-BK7 objective singlet
/// matched to a 32 mm optical barrel front cell (clear semi-diameter 12 mm, thickness 6 mm,
/// back focal length 60 mm, working F/2.5).
///
/// Returns `(system, powered_surface_idx)` where `powered_surface_idx = 2` (`RearHyperbolic`).
pub fn default_lidar_objective_prescription(wavelength_m: f64, t_ref_k: f64) -> (OpticalSystem, usize) {
    let lam = if wavelength_m.is_finite() && wavelength_m > 0.0 { wavelength_m } else { 632.8e-9 };
    let t_nom = if t_ref_k.is_finite() && t_ref_k > 0.0 { t_ref_k } else { 293.15 };
    let n_bk7 = OpticalMaterial::Bk7.refractive_index(lam, t_nom);
    let n_air = OpticalMaterial::Air.refractive_index(lam, t_nom);
    let n_rel = (n_bk7 / n_air).max(1.01);
    let d_f = 0.060_f64;
    let lens_t = 0.006_f64;
    let r_ap = 0.012_f64;

    let sys = OpticalSystem::new(
        OpticalMaterial::Air,
        vec![
            OpticalSurface::aperture_stop("Stop", 0.0, r_ap),
            OpticalSurface {
                name: "FrontPlano".into(),
                z_vertex: 0.0,
                semi_diameter: 0.014,
                shape: SurfaceShape::Plane,
                interaction: SurfaceInteraction::Refract,
                material_after: OpticalMaterial::Bk7,
                cte: OpticalMaterial::Bk7.cte(),
            },
            OpticalSurface {
                name: "RearHyperbolic".into(),
                z_vertex: lens_t,
                semi_diameter: 0.014,
                shape: SurfaceShape::ConicAsphere {
                    curvature: -1.0 / (d_f * (n_rel - 1.0)),
                    conic: -n_rel * n_rel,
                    a4: 0.0,
                    a6: 0.0,
                    a8: 0.0,
                },
                interaction: SurfaceInteraction::Refract,
                material_after: OpticalMaterial::Air,
                cte: OpticalMaterial::Bk7.cte(),
            },
            OpticalSurface::image_plane("Image", lens_t + d_f, 0.015),
        ],
    );
    (sys, 2)
}

/// Classical two-mirror Cassegrain reflecting telescope (parabolic primary + hyperbolic secondary)
/// achieving zero on-axis spherical aberration at nominal geometry.
///
/// * `aperture_radius_m`: entrance-pupil / primary semi-diameter [m] (e.g. `0.075` m for 150 mm telescope).
/// * `f_primary_m`: primary mirror focal length $f_1 > 0$ [m] (e.g. `0.30` m for F/2 primary).
/// * `m_secondary`: secondary mirror magnification $m_2 > 1.2$ [-] (e.g. `3.0` giving F/6 system).
///
/// Returns `(system, primary_surface_idx)` where `primary_surface_idx = 1` (`PrimaryMirror`).
pub fn default_cassegrain_telescope_prescription(
    aperture_radius_m: f64,
    f_primary_m: f64,
    m_secondary: f64,
) -> (OpticalSystem, usize) {
    let r_ap = aperture_radius_m.clamp(0.005, 5.0);
    let f1 = f_primary_m.max(2.0 * r_ap);
    let m2 = m_secondary.clamp(1.25, 10.0);
    // Keep separation s1 < m2 / (1 + m2) * f1 so the focal plane sits behind the primary vertex.
    let s1_frac = (0.65_f64).min(0.85 * m2 / (1.0 + m2));
    let s1 = s1_frac * f1;
    let s1_rem = f1 - s1;
    let s2_img = m2 * s1_rem;

    let c1 = -1.0 / (2.0 * f1);
    let r_sec = (r_ap * (s1_rem / f1) * 1.25).max(0.15 * r_ap);
    let c2 = -(m2 - 1.0) / (2.0 * m2 * s1_rem);
    let e2 = (m2 + 1.0) / (m2 - 1.0);
    let k2 = -(e2 * e2);

    let sys = OpticalSystem::new(
        OpticalMaterial::Vacuum,
        vec![
            OpticalSurface::aperture_stop("EntrancePupil", 0.0, r_ap),
            OpticalSurface {
                name: "PrimaryMirror".into(),
                z_vertex: s1,
                semi_diameter: r_ap * 1.05,
                shape: SurfaceShape::ConicAsphere { curvature: c1, conic: -1.0, a4: 0.0, a6: 0.0, a8: 0.0 },
                interaction: SurfaceInteraction::Reflect,
                material_after: OpticalMaterial::Vacuum,
                cte: 0.55e-6, // fused-silica / ULE mirror substrate class
            },
            OpticalSurface {
                name: "SecondaryMirror".into(),
                z_vertex: 0.0,
                semi_diameter: r_sec,
                shape: SurfaceShape::ConicAsphere { curvature: c2, conic: k2, a4: 0.0, a6: 0.0, a8: 0.0 },
                interaction: SurfaceInteraction::Reflect,
                material_after: OpticalMaterial::Vacuum,
                cte: 0.55e-6,
            },
            OpticalSurface::image_plane("FocalPlane", s2_img, r_ap * 0.5),
        ],
    );
    (sys, 1)
}

/// Linearly interpolates `(mtf_tangential, mtf_sagittal, mtf_diffraction_limit)` from an
/// [`MtfCurve`] at `freq_cpmm` [cycles/mm]. Returns `(0.0, 0.0, 0.0)` past cutoff.
pub fn sample_mtf_at_cpmm(curve: &MtfCurve, freq_cpmm: f64) -> (f64, f64, f64) {
    let freqs = &curve.freq_cycles_per_mm;
    let n = freqs.len();
    if n == 0 || !freq_cpmm.is_finite() || freq_cpmm < 0.0 {
        return (0.0, 0.0, 0.0);
    }
    if freq_cpmm <= freqs[0] {
        return (curve.mtf_tangential[0], curve.mtf_sagittal[0], curve.mtf_diffraction_limit[0]);
    }
    if freq_cpmm >= freqs[n - 1] {
        return (0.0, 0.0, 0.0);
    }
    let idx = freqs.partition_point(|&f| f < freq_cpmm).clamp(1, n - 1);
    let f0 = freqs[idx - 1];
    let f1 = freqs[idx];
    let t = if (f1 - f0).abs() > 1e-18 { ((freq_cpmm - f0) / (f1 - f0)).clamp(0.0, 1.0) } else { 0.0 };
    let lerp = |a: f64, b: f64| a * (1.0 - t) + b * t;
    (
        lerp(curve.mtf_tangential[idx - 1], curve.mtf_tangential[idx]),
        lerp(curve.mtf_sagittal[idx - 1], curve.mtf_sagittal[idx]),
        lerp(curve.mtf_diffraction_limit[idx - 1], curve.mtf_diffraction_limit[idx]),
    )
}

/// Parses an optical material name (`"air"`, `"vacuum"`, `"bk7"`, `"fused_silica"`, `"caf2"`, `"znse"`).
pub fn parse_optical_material(name: &str) -> Result<OpticalMaterial, String> {
    let k: String = name.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect();
    match k.as_str() {
        "vacuum" | "vac" => Ok(OpticalMaterial::Vacuum),
        "air" => Ok(OpticalMaterial::Air),
        "bk7" | "nbk7" => Ok(OpticalMaterial::Bk7),
        "fusedsilica" | "sio2" | "silica" | "quartz" => Ok(OpticalMaterial::FusedSilica),
        "caf2" | "calciumfluoride" => Ok(OpticalMaterial::CaF2),
        "znse" | "zincselenide" => Ok(OpticalMaterial::ZnSe),
        other => Err(format!("unknown optical material '{other}'; use air, vacuum, bk7, fused_silica, caf2, or znse")),
    }
}

/// Builds an [`OpticalSystem`] and default driven `surface_idx` from a JSON prescription object
/// (`{initial_material?, surfaces: [{name?, z_vertex, semi_diameter, interaction?, radius_m?, curvature?, conic?, a4?, a6?, a8?, material_after?, cte?}], surface_idx?}`).
pub fn parse_optical_system_json(val: &serde_json::Value) -> Result<(OpticalSystem, usize), String> {
    let obj = val.as_object().ok_or("optical prescription must be a JSON object")?;
    let initial_material = match obj.get("initial_material").and_then(|v| v.as_str()) {
        Some(s) => parse_optical_material(s)?,
        None => OpticalMaterial::Air,
    };
    let arr = obj
        .get("surfaces")
        .and_then(|v| v.as_array())
        .ok_or("custom optical prescription requires 'surfaces' array")?;
    if arr.is_empty() {
        return Err("optical prescription 'surfaces' array is empty".into());
    }
    let mut surfaces = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let so = item.as_object().ok_or_else(|| format!("surfaces[{idx}] must be an object"))?;
        let name = so.get("name").and_then(|v| v.as_str()).map(str::to_string).unwrap_or_else(|| format!("S{idx}"));
        let z_vertex = so
            .get("z_vertex")
            .and_then(|v| v.as_f64())
            .ok_or_else(|| format!("surfaces[{idx}] missing finite 'z_vertex' [m]"))?;
        let semi_diameter = so
            .get("semi_diameter")
            .and_then(|v| v.as_f64())
            .filter(|v| *v > 0.0)
            .ok_or_else(|| format!("surfaces[{idx}] missing positive 'semi_diameter' [m]"))?;
        let inter_str = so.get("interaction").and_then(|v| v.as_str()).unwrap_or("refract");
        let inter_norm: String =
            inter_str.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect();
        let interaction = match inter_norm.as_str() {
            "refract" | "lens" => SurfaceInteraction::Refract,
            "reflect" | "mirror" => SurfaceInteraction::Reflect,
            "stop" | "aperture" => SurfaceInteraction::Stop,
            "image" | "detector" | "focalplane" => SurfaceInteraction::Image,
            other => {
                return Err(format!(
                    "surfaces[{idx}] unknown interaction '{other}'; use refract, reflect, stop, or image"
                ));
            }
        };
        let material_after = match so.get("material_after").and_then(|v| v.as_str()) {
            Some(s) => parse_optical_material(s)?,
            None => {
                if matches!(interaction, SurfaceInteraction::Stop | SurfaceInteraction::Image) {
                    OpticalMaterial::Vacuum
                } else {
                    initial_material.clone()
                }
            }
        };
        let curvature = if let Some(c) = so.get("curvature").and_then(|v| v.as_f64()) {
            c
        } else if let Some(r) = so.get("radius_m").and_then(|v| v.as_f64()) {
            if r.abs() > 1e-12 && r.is_finite() { 1.0 / r } else { 0.0 }
        } else {
            0.0
        };
        let conic = so.get("conic").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let a4 = so.get("a4").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let a6 = so.get("a6").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let a8 = so.get("a8").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let shape = if curvature == 0.0 && a4 == 0.0 && a6 == 0.0 && a8 == 0.0 {
            SurfaceShape::Plane
        } else {
            SurfaceShape::ConicAsphere { curvature, conic, a4, a6, a8 }
        };
        let cte = so.get("cte").and_then(|v| v.as_f64()).unwrap_or_else(|| material_after.cte());
        surfaces.push(OpticalSurface { name, z_vertex, semi_diameter, shape, interaction, material_after, cte });
    }
    let default_idx = obj
        .get("surface_idx")
        .and_then(|v| v.as_u64())
        .map(|u| u as usize)
        .or_else(|| {
            surfaces
                .iter()
                .position(|s| matches!(s.interaction, SurfaceInteraction::Reflect | SurfaceInteraction::Refract))
        })
        .unwrap_or(0);
    if default_idx >= surfaces.len() {
        return Err(format!("surface_idx {default_idx} out of bounds for {} surfaces", surfaces.len()));
    }
    Ok((OpticalSystem::new(initial_material, surfaces), default_idx))
}

fn has_mesh_visual(res: &CaseResult, name: &str) -> bool {
    res.visuals.iter().any(|v| matches!(v, Visual::Mesh { name: n, .. } if n.eq_ignore_ascii_case(name)))
}

fn is_optical_context(project: &Project) -> bool {
    let text = format!("{} {}", project.name, project.description).to_ascii_lowercase();
    text.contains("stop")
        && (text.contains("optical") || text.contains("lidar") || text.contains("telescope") || text.contains("athermal"))
        || text.contains("lidar optical barrel")
        || text.contains("optical_prescription")
}

fn is_optical_fe_component(comp: &Component, project_is_optical: bool) -> bool {
    if !matches!(comp.kind.as_str(), "fe_solid" | "fe_shell" | "fe_plate") {
        return false;
    }
    let nl = comp.name.to_ascii_lowercase();
    let note = comp.note.to_ascii_lowercase();
    if note.contains("stop_optics") || note.contains("optical_prescription") {
        return true;
    }
    if nl.contains("opticalbarrel") || nl.contains("optical_barrel") || nl.contains("telescopemirror") {
        return true;
    }
    project_is_optical && (nl.contains("optical") || nl.contains("mirror") || nl.contains("lens") || nl.contains("barrel"))
}

/// Detects an optical/STOP FE component in `project` + `res` and builds the matching optical
/// prescription, driven surface index, and [`StopFeOptions`].
///
/// Returns `None` for non-optical projects or cases without FE snapshot frames.
pub fn detect_stop_optics_target(
    project: &Project,
    res: &CaseResult,
) -> Option<(String, OpticalSystem, usize, StopFeOptions)> {
    if res.frame_count() < 2 {
        return None;
    }
    let proj_opt = is_optical_context(project);
    let comp = project
        .components
        .iter()
        .find(|c| is_optical_fe_component(c, proj_opt) && has_mesh_visual(res, &c.name))?;

    let p = P { comp, project, case: res.case };
    let t_ref_k = p.num("T0").ok().filter(|v| v.is_finite() && *v > 1.0).unwrap_or(293.15);
    let wavelength_m = 632.8e-9_f64;

    let nl = comp.name.to_ascii_lowercase();
    let note = comp.note.to_ascii_lowercase();
    let (sys, surf_idx) = if note.contains("cassegrain") || (nl.contains("mirror") && !nl.contains("barrel")) {
        default_cassegrain_telescope_prescription(0.075, 0.30, 3.0)
    } else {
        default_lidar_objective_prescription(wavelength_m, t_ref_k)
    };

    let mut opts = StopFeOptions::default();
    opts.wavelength_m = wavelength_m;
    opts.t_ref_k = t_ref_k;
    Some((comp.name.clone(), sys, surf_idx, opts))
}

fn push_metric_unique(res: &mut CaseResult, comp: &str, name: &str, value: f64, unit: &str) {
    if !value.is_finite() {
        return;
    }
    if let Some(existing) = res.metrics.iter_mut().find(|m| m.0 == comp && m.1 == name) {
        existing.2 = value;
        existing.3 = unit.to_string();
    } else {
        res.metrics.push((comp.to_string(), name.to_string(), value, unit.to_string()));
    }
}

/// Appends wavefront RMS, Strehl ratio, Zernike aberration RMS, active refocus shift, and
/// tangential/sagittal/diffraction-limited MTF curves from a [`StopFeReport`] into `res`.
pub fn append_stop_report_to_case(res: &mut CaseResult, report: &StopFeReport) {
    let comp = &report.part_name;
    push_metric_unique(res, comp, "STOP wavefront RMS (nominal)", report.nominal.rms_wfe_waves, "waves");
    push_metric_unique(res, comp, "STOP wavefront RMS (deformed)", report.deformed.rms_wfe_waves, "waves");
    push_metric_unique(res, comp, "STOP wavefront RMS (athermalized)", report.athermalized.rms_wfe_waves, "waves");
    push_metric_unique(res, comp, "STOP wavefront PV (deformed)", report.deformed.pv_waves, "waves");
    push_metric_unique(res, comp, "STOP Strehl ratio (deformed)", report.deformed.strehl_psf, "-");
    push_metric_unique(res, comp, "STOP Strehl ratio (athermalized)", report.athermalized.strehl_psf, "-");
    push_metric_unique(res, comp, "STOP Strehl Marechal (deformed)", report.deformed.strehl_marechal, "-");
    push_metric_unique(
        res,
        comp,
        "STOP Zernike RMS no-piston-tilt (deformed)",
        report.deformed.zernike.rms_wfe_no_piston_tilt,
        "waves",
    );
    push_metric_unique(res, comp, "STOP defocus Z4 (deformed)", report.deformed.defocus_z4_waves, "waves");
    push_metric_unique(res, comp, "STOP MTF at 0.5*cutoff (deformed)", report.deformed.mtf_at_half_cutoff_avg, "-");
    push_metric_unique(
        res,
        comp,
        "STOP MTF at 0.5*cutoff (athermalized)",
        report.athermalized.mtf_at_half_cutoff_avg,
        "-",
    );
    push_metric_unique(res, comp, "STOP axial despace", report.axial_despace_m, "m");
    push_metric_unique(res, comp, "STOP focal shift", report.focal_shift_m, "m");
    push_metric_unique(res, comp, "STOP active refocus shift", report.active_refocus_shift_m, "m");
    push_metric_unique(res, comp, "STOP FE surface RMS sag", report.fe_surface_rms_sag_m, "m");
    push_metric_unique(res, comp, "STOP FE surface PV sag", report.fe_surface_pv_sag_m, "m");
    if let Some(dt_fe) = report.fe_surface_temp_delta_k {
        push_metric_unique(res, comp, "STOP FE surface dT", dt_fe, "K");
    }

    let push_curve = |res: &mut CaseResult, name: &str, x: Vec<f64>, y: Vec<f64>| {
        if x.is_empty() || x.len() != y.len() {
            return;
        }
        res.curves.retain(|c| !(c.comp == *comp && c.name == name));
        res.curves.push(Curve {
            comp: comp.clone(),
            name: name.to_string(),
            x_name: "Spatial frequency".into(),
            x_unit: "cycles/mm".into(),
            unit: "-".into(),
            x,
            y,
            log_x: false,
            log_y: false,
            domain: CurveDomain::Other,
        });
    };

    let def_c = &report.deformed.mtf.curve;
    push_curve(res, "STOP MTF tangential (deformed)", def_c.freq_cycles_per_mm.clone(), def_c.mtf_tangential.clone());
    push_curve(res, "STOP MTF sagittal (deformed)", def_c.freq_cycles_per_mm.clone(), def_c.mtf_sagittal.clone());
    push_curve(
        res,
        "STOP MTF diffraction limit",
        def_c.freq_cycles_per_mm.clone(),
        def_c.mtf_diffraction_limit.clone(),
    );
    let ath_c = &report.athermalized.mtf.curve;
    push_curve(
        res,
        "STOP MTF tangential (athermalized)",
        ath_c.freq_cycles_per_mm.clone(),
        ath_c.mtf_tangential.clone(),
    );
}

/// Automatically runs coupled FE -> STOP ray-tracing, Zernike decomposition, Strehl, and 2D FFT
/// MTF post-processing after a static/transient FE run whenever `project` contains an optical STOP
/// component, appending real optical metrics and MTF curves to `res`.
pub fn run_stop_post_analysis(project: &Project, res: &mut CaseResult) -> Option<StopFeReport> {
    if res.error.is_some() {
        return None;
    }
    let (part_name, sys, surf_idx, opts) = detect_stop_optics_target(project, res)?;
    let report =
        evaluate_stop_from_fe_result_with_options(res, &part_name, &sys, surf_idx, f64::NAN, &opts).or_else(|_| {
            // Purely structural FE parts carry no nodal temperature channel; fall back to dT = 0 K.
            evaluate_stop_from_fe_result_with_options(res, &part_name, &sys, surf_idx, 0.0, &opts)
        });
    let report = report.ok()?;
    append_stop_report_to_case(res, &report);
    Some(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assemble::Visual;
    use crate::model::{Component, Project, Value};
    use crate::result::Snapshot;
    use crate::run::empty_result;
    use crate::scene::NodeSrc;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    fn synthetic_optical_barrel_case(axial_despace_m: f64, sag_quad_m: f64, dt_k: f64) -> (Project, CaseResult) {
        let mut proj = Project::default();
        proj.name = "LiDAR optical barrel - thermo-elastic STOP athermalization".into();
        let mut params = BTreeMap::new();
        params.insert("T0".into(), Value::Num(293.15));
        proj.components.push(Component {
            id: 1,
            kind: "fe_solid".into(),
            name: "OpticalBarrel".into(),
            pos: [0.0, 0.0],
            params,
            note: "stop_optics".into(),
            legacy_fe: None,
            interface_places: BTreeMap::new(),
            size: None,
            image: None,
            units: BTreeMap::new(),
            fn_exprs: BTreeMap::new(),
            sub: None,
            geom: None,
            mag_regions: None,
            material: None,
            table_links: BTreeMap::new(),
            cad_link: None,
        });

        let mut res = empty_result(&proj, 0);
        let n_grid = 7usize;
        let r_max = 0.015_f64;
        let mut mp0 = Vec::new();
        let mut mp1 = Vec::new();
        let mut node_ids = Vec::new();
        let mut idx = 0i32;
        for iz in 0..n_grid {
            let z = -r_max + 2.0 * r_max * iz as f64 / (n_grid - 1) as f64;
            for iy in 0..n_grid {
                let y = -r_max + 2.0 * r_max * iy as f64 / (n_grid - 1) as f64;
                // Rear fixed face (x = 0)
                mp0.push([0.0_f32, y as f32, z as f32, 293.15_f32]);
                mp1.push([0.0_f32, y as f32, z as f32, 293.15_f32]);
                node_ids.push(idx);
                idx += 1;
                // Front optical cell face (x = 0.10 m) with axial despace + parabolic sag
                let r2_norm = (y * y + z * z) / (0.012 * 0.012);
                let dx = axial_despace_m + sag_quad_m * r2_norm;
                mp0.push([0.10_f32, y as f32, z as f32, 293.15_f32]);
                mp1.push([(0.10 + dx) as f32, y as f32, z as f32, (293.15 + dt_k) as f32]);
                node_ids.push(idx);
                idx += 1;
            }
        }
        res.visuals.push(Visual::Mesh {
            comp: 1,
            src: NodeSrc::Mp(0),
            nodes: Arc::new(node_ids),
            tris: Arc::new(vec![]),
            tri_elem: Arc::new(vec![]),
            lines: Arc::new(vec![]),
            color: [120, 120, 120],
            name: "OpticalBarrel".into(),
            stress: None,
            scalar: false,
            efield: None,
            line_radius: 0.0,
        });
        res.frames.push(Snapshot { t: 0.0, mp: vec![mp0], ..Default::default() });
        res.frames.push(Snapshot { t: 120.0, mp: vec![mp1], ..Default::default() });
        (proj, res)
    }

    #[test]
    fn default_prescriptions_are_diffraction_limited() {
        let (lidar, _) = default_lidar_objective_prescription(632.8e-9, 293.15);
        let tr_lidar = lidar.trace_pupil_grid([0.0, 0.0], 632.8e-9, 293.15, 25, None).expect("lidar trace");
        assert!(
            tr_lidar.rms_wfe_waves < 1e-4,
            "nominal LiDAR hyperbolic singlet should be diffraction-limited, got {} waves",
            tr_lidar.rms_wfe_waves
        );

        let (cass, _) = default_cassegrain_telescope_prescription(0.075, 0.30, 3.0);
        let (efl, _) = cass.paraxial_efl_bfl(632.8e-9, 293.15).expect("cassegrain efl");
        assert!((efl - 0.90).abs() < 1e-6, "expected EFL = 0.90 m, got {efl}");
        let tr_cass = cass.trace_pupil_grid([0.0, 0.0], 632.8e-9, 293.15, 25, None).expect("cassegrain trace");
        assert!(
            tr_cass.rms_wfe_waves < 1e-4,
            "nominal classical Cassegrain should be diffraction-limited, got {} waves",
            tr_cass.rms_wfe_waves
        );
    }

    #[test]
    fn post_run_stop_appends_wavefront_strehl_and_mtf_curves() {
        let (proj, mut res) = synthetic_optical_barrel_case(35.0e-6, 0.8e-6, 20.0);
        let report = run_stop_post_analysis(&proj, &mut res).expect("STOP post-run report");
        assert!(report.nominal.rms_wfe_waves < 1e-3);
        assert!(report.deformed.rms_wfe_waves > 0.05, "expected thermal defocus WFE > 0.05 waves");
        assert!(report.athermalized.strehl_psf > report.deformed.strehl_psf);
        assert!(res.metrics.iter().any(|m| m.1 == "STOP wavefront RMS (deformed)"));
        assert!(res.metrics.iter().any(|m| m.1 == "STOP Strehl ratio (deformed)"));
        assert!(res.metrics.iter().any(|m| m.1 == "STOP MTF at 0.5*cutoff (athermalized)"));
        assert!(res.curves.iter().any(|c| c.name == "STOP MTF tangential (deformed)"));
        let (mt, ms, mdl) = sample_mtf_at_cpmm(&report.nominal.mtf.curve, 0.5 * report.nominal.mtf.cutoff_cycles_per_mm);
        assert!((mt - mdl).abs() < 0.05 && (ms - mdl).abs() < 0.05);
    }
}
