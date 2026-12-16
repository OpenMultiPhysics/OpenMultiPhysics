use super::build::norm3;
use super::{DomainSolver, FeProbeMeta};
use crate::assemble::Built;
use crate::mag::fem2d::Fem2dModel;
use crate::mag::viz::ReluctanceBranchViz;
use crate::model::Study;
use std::collections::HashSet;
use std::f64::consts::PI;

/// Per-region spatial field statistics computed from a 2D/axisymmetric or 3D magnetic frame.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MagRegionFieldStats {
    pub region: String,
    pub elem_count: usize,
    /// Cross-sectional area [m²] (2D planar/meridional) or volume [m³] (3D / axisymmetric).
    pub volume_m3: f64,
    pub peak_b_t: f64,
    pub mean_b_t: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_h_am: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_j_am2: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loss_w: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stored_energy_j: Option<f64>,
}

/// Summary of one 0D reluctance island, 2D/axisymmetric FE domain, or 3D FE domain at one frame.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MagDomainFieldSummary {
    pub comp: String,
    pub kind: String,
    pub frame_index: usize,
    pub n_frames: usize,
    pub t_s: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub freq_hz: Option<f64>,
    pub peak_b_t: f64,
    pub stored_energy_j: f64,
    pub coenergy_j: f64,
    pub core_loss_w: f64,
    pub eddy_loss_w: f64,
    pub copper_loss_w: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_demag_margin_pct: Option<f64>,
    pub demagnetized: bool,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub inductances_h: std::collections::BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regions: Vec<MagRegionFieldStats>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub branches: Vec<ReluctanceBranchViz>,
}

/// Summary of one magnetic winding (`mag_winding` or `mag_mmf`) from result channels.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MagWindingSummary {
    pub comp: String,
    pub current_a: f64,
    pub peak_current_a: f64,
    pub voltage_v: f64,
    pub flux_linkage_wb: f64,
    pub peak_flux_linkage_wb: f64,
    pub inductance_h: f64,
    pub back_emf_v: f64,
    pub copper_loss_w: f64,
    pub eddy_loss_w: f64,
}

/// Summary of electromagnetic force and torque on a `mag_motion_link` or `mag_reluctance` gap.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MagMotionSummary {
    pub comp: String,
    pub force_n: [f64; 3],
    pub force_mag_n: f64,
    pub peak_force_mag_n: f64,
    pub torque_nm: [f64; 3],
    pub torque_mag_nm: f64,
    pub peak_torque_mag_nm: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub displacement: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub velocity: Option<f64>,
}

/// Summary of a spatial `mag_field_probe`.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MagProbeSummary {
    pub comp: String,
    pub b_t: [f64; 3],
    pub b_mag_t: f64,
    pub peak_b_mag_t: f64,
    pub h_mag_am: f64,
    pub jz_am2: f64,
    /// Potential channel 'Az': A_z [Wb/m] in a planar domain, r·A_phi [Wb] in an axisymmetric one (0 in 3D domains).
    #[serde(default)]
    pub az: f64,
}

/// Summary of a permanent-magnet region (`mag_magnet` or 0D `mag_pm`).
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MagMagnetSummary {
    pub comp: String,
    pub mean_b_t: f64,
    pub min_h_parallel_am: f64,
    pub eddy_loss_w: f64,
    pub demag_margin_pct: f64,
    pub demagnetized: bool,
}

/// Peak frequency response of a harmonic MQS spectrum.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MagSpectrumPeak {
    pub comp: String,
    pub name: String,
    pub unit: String,
    pub peak_value: f64,
    pub peak_freq_hz: f64,
}

/// Complete structured magnetics summary of one [`crate::run::CaseResult`], used by MCP `get_mag_field_summary`.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MagCaseFieldSummary {
    pub case: usize,
    pub case_name: String,
    pub t_end_s: f64,
    pub peak_b_t: f64,
    pub total_stored_energy_j: f64,
    pub total_coenergy_j: f64,
    pub total_core_loss_w: f64,
    pub total_eddy_loss_w: f64,
    pub total_copper_loss_w: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_demag_margin_pct: Option<f64>,
    pub demagnetized: bool,
    pub domains: Vec<MagDomainFieldSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub windings: Vec<MagWindingSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub motions: Vec<MagMotionSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub probes: Vec<MagProbeSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub magnets: Vec<MagMagnetSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spectra_peaks: Vec<MagSpectrumPeak>,
}

/// Builds a structured [`MagCaseFieldSummary`] from a completed [`crate::run::CaseResult`]
/// (covering 0D reluctance islands, 2D/axisymmetric FEA, 3D FEA, windings, forces/torques,
/// inductances, losses, probes, magnets, and harmonic MQS spectra).
///
/// Returns `None` if the case contains no magnetics data.
pub fn summarize_case_result(
    res: &crate::run::CaseResult,
    domain_filter: Option<&str>,
    frame: Option<usize>,
) -> Option<MagCaseFieldSummary> {
    use std::collections::BTreeMap;

    let flt = domain_filter.map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty());
    let matches_flt = |name: &str| -> bool {
        match &flt {
            Some(f) => name.to_ascii_lowercase().contains(f),
            None => true,
        }
    };

    // Index channels by component name -> channel name -> (last, max_abs)
    let mut ch_map: BTreeMap<String, BTreeMap<String, (f64, f64, String)>> = BTreeMap::new();
    for (ci, ch) in res.channels.iter().enumerate() {
        let Some(series) = res.data.get(ci) else { continue };
        if series.is_empty() {
            continue;
        }
        let last = series.last().copied().unwrap_or(0.0);
        let max_abs = series.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        ch_map.entry(ch.comp.clone()).or_default().insert(ch.name.clone(), (last, max_abs, ch.unit.clone()));
    }

    // Index metrics by component name -> metric name -> value
    let mut met_map: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    for (comp, name, val, _) in &res.metrics {
        met_map.entry(comp.clone()).or_default().insert(name.clone(), *val);
    }

    let mut out = MagCaseFieldSummary {
        case: res.case,
        case_name: res.case_name.clone(),
        t_end_s: res.time.last().copied().unwrap_or(0.0),
        ..Default::default()
    };
    let mut any_mag = false;
    let mut min_margin_opt: Option<f64> = None;

    // 1. 0D reluctance islands
    if let Some(mv) = &res.mag {
        for isl in &mv.islands {
            if isl.frames.is_empty() {
                continue;
            }
            any_mag = true;
            if !matches_flt(&isl.name) {
                continue;
            }
            let fi = frame.map(|k| k.min(isl.frames.len() - 1)).unwrap_or(isl.frames.len() - 1);
            let fr = &isl.frames[fi];
            let has_pm = fr.branches.iter().any(|b| b.kind == "mag_pm");
            let margin = if has_pm || fr.demagnetized || fr.min_demag_margin_pct < 100.0 {
                min_margin_opt =
                    Some(min_margin_opt.map_or(fr.min_demag_margin_pct, |m| m.min(fr.min_demag_margin_pct)));
                Some(fr.min_demag_margin_pct)
            } else {
                None
            };
            out.peak_b_t = out.peak_b_t.max(fr.peak_b_t);
            out.total_stored_energy_j += fr.stored_energy_j;
            out.total_coenergy_j += fr.stored_energy_j;
            out.total_core_loss_w += fr.core_loss_w;
            out.total_copper_loss_w += fr.copper_loss_w;
            out.demagnetized |= fr.demagnetized;
            out.domains.push(MagDomainFieldSummary {
                comp: isl.name.clone(),
                kind: "0D reluctance network".into(),
                frame_index: fi,
                n_frames: isl.frames.len(),
                t_s: fr.t,
                freq_hz: fr.freq,
                peak_b_t: fr.peak_b_t,
                stored_energy_j: fr.stored_energy_j,
                coenergy_j: fr.stored_energy_j,
                core_loss_w: fr.core_loss_w,
                eddy_loss_w: 0.0,
                copper_loss_w: fr.copper_loss_w,
                min_demag_margin_pct: margin,
                demagnetized: fr.demagnetized,
                inductances_h: BTreeMap::new(),
                regions: Vec::new(),
                branches: fr.branches.clone(),
            });
        }

        // 2. 2D planar & axisymmetric FE domains
        for dom in &mv.domains {
            if dom.frames.is_empty() {
                continue;
            }
            any_mag = true;
            if !matches_flt(&dom.comp) {
                continue;
            }
            let fi = frame.map(|k| k.min(dom.frames.len() - 1)).unwrap_or(dom.frames.len() - 1);
            let fr = &dom.frames[fi];
            let base_comp =
                dom.comp.strip_suffix(" (stator)").or_else(|| dom.comp.strip_suffix(" (rotor)")).unwrap_or(&dom.comp);
            let is_rotor_part = dom.comp.ends_with(" (rotor)");

            let n_reg = dom.region_names.len().max(1);
            let mut reg_stats: Vec<MagRegionFieldStats> = (0..n_reg)
                .map(|r| MagRegionFieldStats {
                    region: dom.region_names.get(r).cloned().unwrap_or_else(|| format!("region_{r}")),
                    ..Default::default()
                })
                .collect();
            let mut b_wsum = vec![0.0f64; n_reg];
            let mut h_wsum = vec![0.0f64; n_reg];
            let mut has_h = vec![false; n_reg];
            let mut has_j = vec![false; n_reg];
            let mut peak_j = vec![0.0f64; n_reg];
            let mut loss_acc = vec![0.0f64; n_reg];
            let mut has_loss = vec![false; n_reg];
            let mut en_acc = vec![0.0f64; n_reg];
            let mut has_en = vec![false; n_reg];

            let mut dom_peak_b = 0.0f64;
            let mut dom_en = 0.0f64;
            let mut dom_eddy = 0.0f64;

            for (ei, tri) in dom.tris.iter().enumerate() {
                let p0 = dom.nodes.get(tri[0] as usize).copied().unwrap_or([0.0, 0.0]);
                let p1 = dom.nodes.get(tri[1] as usize).copied().unwrap_or([0.0, 0.0]);
                let p2 = dom.nodes.get(tri[2] as usize).copied().unwrap_or([0.0, 0.0]);
                let area = 0.5
                    * (((p1[0] - p0[0]) as f64) * ((p2[1] - p0[1]) as f64)
                        - ((p2[0] - p0[0]) as f64) * ((p1[1] - p0[1]) as f64))
                        .abs();
                let vol = if dom.axisymmetric {
                    let rc = ((p0[0] + p1[0] + p2[0]) as f64 / 3.0).abs();
                    2.0 * PI * rc * area
                } else {
                    area * dom.depth.max(1e-12)
                };
                let bm = if let Some(&v) = fr.b_mag.get(ei) {
                    v as f64
                } else {
                    let bx = fr.bx.get(ei).copied().unwrap_or(0.0) as f64;
                    let by = fr.by.get(ei).copied().unwrap_or(0.0) as f64;
                    bx.hypot(by)
                };
                dom_peak_b = dom_peak_b.max(bm);

                let rid = (dom.elem_region.get(ei).copied().unwrap_or(0) as usize).min(n_reg - 1);
                let rs = &mut reg_stats[rid];
                rs.elem_count += 1;
                rs.volume_m3 += vol;
                rs.peak_b_t = rs.peak_b_t.max(bm);
                b_wsum[rid] += bm * vol;

                if ei < fr.hx.len() && ei < fr.hy.len() {
                    let hm = (fr.hx[ei] as f64).hypot(fr.hy[ei] as f64);
                    h_wsum[rid] += hm * vol;
                    has_h[rid] = true;
                }
                if let Some(&jm) = fr.j_mag.get(ei) {
                    peak_j[rid] = peak_j[rid].max((jm as f64).abs());
                    has_j[rid] = true;
                }
                if let Some(&ld) = fr.loss_density.get(ei) {
                    let lw = (ld as f64).max(0.0) * vol;
                    loss_acc[rid] += lw;
                    dom_eddy += lw;
                    has_loss[rid] = true;
                }
                if let Some(&ed) = fr.energy_density.get(ei) {
                    let ej = (ed as f64).max(0.0) * vol;
                    en_acc[rid] += ej;
                    dom_en += ej;
                    has_en[rid] = true;
                }
            }
            for r in 0..n_reg {
                let v = reg_stats[r].volume_m3;
                if v > 1e-30 {
                    reg_stats[r].mean_b_t = b_wsum[r] / v;
                    if has_h[r] {
                        reg_stats[r].mean_h_am = Some(h_wsum[r] / v);
                    }
                }
                if has_j[r] && peak_j[r] > 0.0 {
                    reg_stats[r].peak_j_am2 = Some(peak_j[r]);
                }
                if has_loss[r] && loss_acc[r] > 0.0 {
                    reg_stats[r].loss_w = Some(loss_acc[r]);
                }
                if has_en[r] {
                    reg_stats[r].stored_energy_j = Some(en_acc[r]);
                }
            }
            reg_stats.retain(|r| r.elem_count > 0);

            // Overlay authoritative domain metrics/channels when present (avoid double-counting rotor half)
            let mets = if is_rotor_part { None } else { met_map.get(base_comp) };
            let chs = if is_rotor_part { None } else { ch_map.get(base_comp) };
            let stored_e = mets
                .and_then(|m| m.get("stored energy").copied())
                .or_else(|| chs.and_then(|c| c.get("stored energy").map(|x| x.0)))
                .unwrap_or(dom_en);
            let coenergy = chs.and_then(|c| c.get("co-energy").map(|x| x.0)).unwrap_or(stored_e);
            let core_loss = mets
                .and_then(|m| m.get("core loss").copied())
                .or_else(|| chs.and_then(|c| c.get("total core loss").map(|x| x.0)))
                .unwrap_or(0.0);
            let eddy_loss = mets
                .and_then(|m| m.get("eddy loss").copied())
                .or_else(|| chs.and_then(|c| c.get("total eddy loss").map(|x| x.0)))
                .unwrap_or(dom_eddy);
            let copper_loss = mets.and_then(|m| m.get("copper loss").copied()).unwrap_or(0.0);
            let min_demag = mets.and_then(|m| m.get("min demag margin").copied());
            let demag = min_demag.is_some_and(|m| m <= 0.0);
            if let Some(m) = min_demag {
                min_margin_opt = Some(min_margin_opt.map_or(m, |cur| cur.min(m)));
            }
            let mut inductances = BTreeMap::new();
            if let Some(m) = mets {
                for (k, &v) in m {
                    if k.starts_with("inductance ") || k.starts_with("mutual inductance ") {
                        inductances.insert(k.clone(), v);
                    }
                }
            }
            out.peak_b_t = out.peak_b_t.max(dom_peak_b);
            if !is_rotor_part {
                out.total_stored_energy_j += stored_e;
                out.total_coenergy_j += coenergy;
                out.total_core_loss_w += core_loss;
                out.total_eddy_loss_w += eddy_loss;
                out.total_copper_loss_w += copper_loss;
                out.demagnetized |= demag;
            }
            out.domains.push(MagDomainFieldSummary {
                comp: dom.comp.clone(),
                kind: if dom.axisymmetric { "2D axisymmetric".into() } else { "2D planar".into() },
                frame_index: fi,
                n_frames: dom.frames.len(),
                t_s: fr.t,
                freq_hz: fr.freq,
                peak_b_t: dom_peak_b,
                stored_energy_j: stored_e,
                coenergy_j: coenergy,
                core_loss_w: core_loss,
                eddy_loss_w: eddy_loss,
                copper_loss_w: copper_loss,
                min_demag_margin_pct: min_demag,
                demagnetized: demag,
                inductances_h: inductances,
                regions: reg_stats,
                branches: Vec::new(),
            });
        }
    }

    // 3. 3D FE domains
    if let Some(m3d) = &res.mag_3d {
        for dom in &m3d.domains {
            if dom.frames.is_empty() {
                continue;
            }
            any_mag = true;
            if !matches_flt(&dom.comp) {
                continue;
            }
            let fi = frame.map(|k| k.min(dom.frames.len() - 1)).unwrap_or(dom.frames.len() - 1);
            let fr = &dom.frames[fi];
            let b_mag = if !fr.b_mag.is_empty() { fr.b_mag.decode() } else { Vec::new() };
            let j_mag = if !fr.j_mag.is_empty() { fr.j_mag.decode() } else { Vec::new() };
            let loss_d = if !fr.loss_density.is_empty() { fr.loss_density.decode() } else { Vec::new() };

            let n_reg = dom.region_names.len().max(1);
            let mut reg_stats: Vec<MagRegionFieldStats> = (0..n_reg)
                .map(|r| MagRegionFieldStats {
                    region: dom.region_names.get(r).cloned().unwrap_or_else(|| format!("region_{r}")),
                    ..Default::default()
                })
                .collect();
            let mut b_wsum = vec![0.0f64; n_reg];
            let mut peak_j = vec![0.0f64; n_reg];
            let mut has_j = vec![false; n_reg];
            let mut loss_acc = vec![0.0f64; n_reg];
            let mut has_loss = vec![false; n_reg];
            let mut dom_peak_b = 0.0f64;
            let mut dom_eddy = 0.0f64;

            for (ei, tet) in dom.tets.iter().enumerate() {
                let p0 = dom.verts.get(tet[0] as usize).copied().unwrap_or([0.0; 3]);
                let p1 = dom.verts.get(tet[1] as usize).copied().unwrap_or([0.0; 3]);
                let p2 = dom.verts.get(tet[2] as usize).copied().unwrap_or([0.0; 3]);
                let p3 = dom.verts.get(tet[3] as usize).copied().unwrap_or([0.0; 3]);
                let a = [(p1[0] - p0[0]) as f64, (p1[1] - p0[1]) as f64, (p1[2] - p0[2]) as f64];
                let b = [(p2[0] - p0[0]) as f64, (p2[1] - p0[1]) as f64, (p2[2] - p0[2]) as f64];
                let c = [(p3[0] - p0[0]) as f64, (p3[1] - p0[1]) as f64, (p3[2] - p0[2]) as f64];
                let cx = b[1] * c[2] - b[2] * c[1];
                let cy = b[2] * c[0] - b[0] * c[2];
                let cz = b[0] * c[1] - b[1] * c[0];
                let vol = (a[0] * cx + a[1] * cy + a[2] * cz).abs() / 6.0;

                let bm = b_mag.get(ei).copied().unwrap_or(0.0) as f64;
                dom_peak_b = dom_peak_b.max(bm);
                let rid = (dom.elem_region.get(ei).copied().unwrap_or(0) as usize).min(n_reg - 1);
                let rs = &mut reg_stats[rid];
                rs.elem_count += 1;
                rs.volume_m3 += vol;
                rs.peak_b_t = rs.peak_b_t.max(bm);
                b_wsum[rid] += bm * vol;

                if let Some(&jm) = j_mag.get(ei) {
                    peak_j[rid] = peak_j[rid].max((jm as f64).abs());
                    has_j[rid] = true;
                }
                if let Some(&ld) = loss_d.get(ei) {
                    let lw = (ld as f64).max(0.0) * vol;
                    loss_acc[rid] += lw;
                    dom_eddy += lw;
                    has_loss[rid] = true;
                }
            }
            for r in 0..n_reg {
                let v = reg_stats[r].volume_m3;
                if v > 1e-30 {
                    reg_stats[r].mean_b_t = b_wsum[r] / v;
                }
                if has_j[r] && peak_j[r] > 0.0 {
                    reg_stats[r].peak_j_am2 = Some(peak_j[r]);
                }
                if has_loss[r] && loss_acc[r] > 0.0 {
                    reg_stats[r].loss_w = Some(loss_acc[r]);
                }
            }
            reg_stats.retain(|r| r.elem_count > 0);

            let mets = met_map.get(&dom.comp);
            let chs = ch_map.get(&dom.comp);
            let stored_e = mets
                .and_then(|m| m.get("stored energy").copied())
                .or_else(|| chs.and_then(|c| c.get("stored energy").map(|x| x.0)))
                .unwrap_or(0.0);
            let coenergy = chs.and_then(|c| c.get("co-energy").map(|x| x.0)).unwrap_or(stored_e);
            let core_loss = mets
                .and_then(|m| m.get("core loss").copied())
                .or_else(|| chs.and_then(|c| c.get("total core loss").map(|x| x.0)))
                .unwrap_or(0.0);
            let eddy_loss = mets
                .and_then(|m| m.get("eddy loss").copied())
                .or_else(|| chs.and_then(|c| c.get("total eddy loss").map(|x| x.0)))
                .unwrap_or(dom_eddy);
            let copper_loss = mets.and_then(|m| m.get("copper loss").copied()).unwrap_or(0.0);
            let mut inductances = BTreeMap::new();
            if let Some(m) = mets {
                for (k, &v) in m {
                    if k.starts_with("inductance ") || k.starts_with("mutual inductance ") {
                        inductances.insert(k.clone(), v);
                    }
                }
            }
            out.peak_b_t = out.peak_b_t.max(dom_peak_b);
            out.total_stored_energy_j += stored_e;
            out.total_coenergy_j += coenergy;
            out.total_core_loss_w += core_loss;
            out.total_eddy_loss_w += eddy_loss;
            out.total_copper_loss_w += copper_loss;
            out.domains.push(MagDomainFieldSummary {
                comp: dom.comp.clone(),
                kind: "3D".into(),
                frame_index: fi,
                n_frames: dom.frames.len(),
                t_s: fr.t,
                freq_hz: fr.freq,
                peak_b_t: dom_peak_b,
                stored_energy_j: stored_e,
                coenergy_j: coenergy,
                core_loss_w: core_loss,
                eddy_loss_w: eddy_loss,
                copper_loss_w: copper_loss,
                min_demag_margin_pct: None,
                demagnetized: false,
                inductances_h: inductances,
                regions: reg_stats,
                branches: Vec::new(),
            });
        }
    }

    // 4. Component-level magnetics channels (windings, motions, probes, magnets)
    for (comp, chs) in &ch_map {
        let is_winding = chs.contains_key("flux linkage Ψ") || chs.contains_key("inductance L");
        let is_motion = chs.contains_key("force |F|") && chs.contains_key("torque z");
        let is_probe = chs.contains_key("Bx") && chs.contains_key("|B|");
        let is_magnet = chs.contains_key("min H_parallel") && chs.contains_key("demag margin");

        if is_winding {
            any_mag = true;
            if matches_flt(comp) {
                let get = |k: &str| chs.get(k).map(|x| x.0).unwrap_or(0.0);
                let pk = |k: &str| chs.get(k).map(|x| x.1).unwrap_or(0.0);
                out.windings.push(MagWindingSummary {
                    comp: comp.clone(),
                    current_a: get("current"),
                    peak_current_a: pk("current"),
                    voltage_v: get("voltage"),
                    flux_linkage_wb: get("flux linkage Ψ"),
                    peak_flux_linkage_wb: pk("flux linkage Ψ"),
                    inductance_h: get("inductance L"),
                    back_emf_v: get("back-EMF"),
                    copper_loss_w: get("copper loss"),
                    eddy_loss_w: get("eddy loss"),
                });
            }
        }
        if is_motion {
            any_mag = true;
            if matches_flt(comp) {
                let get = |k: &str| chs.get(k).map(|x| x.0).unwrap_or(0.0);
                let pk = |k: &str| chs.get(k).map(|x| x.1).unwrap_or(0.0);
                let f = [get("force x"), get("force y"), get("force z")];
                let tr = [get("torque x"), get("torque y"), get("torque z")];
                let t_mag = norm3(tr);
                let pk_t = pk("torque x").hypot(pk("torque y")).hypot(pk("torque z"));
                out.motions.push(MagMotionSummary {
                    comp: comp.clone(),
                    force_n: f,
                    force_mag_n: get("force |F|"),
                    peak_force_mag_n: pk("force |F|"),
                    torque_nm: tr,
                    torque_mag_nm: t_mag,
                    peak_torque_mag_nm: pk_t,
                    displacement: chs.get("displacement").map(|x| x.0),
                    velocity: chs.get("velocity").map(|x| x.0),
                });
            }
        }
        if is_probe {
            any_mag = true;
            if matches_flt(comp) {
                let get = |k: &str| chs.get(k).map(|x| x.0).unwrap_or(0.0);
                let pk = |k: &str| chs.get(k).map(|x| x.1).unwrap_or(0.0);
                out.probes.push(MagProbeSummary {
                    comp: comp.clone(),
                    b_t: [get("Bx"), get("By"), get("Bz")],
                    b_mag_t: get("|B|"),
                    peak_b_mag_t: pk("|B|"),
                    h_mag_am: get("|H|"),
                    jz_am2: get("Jz"),
                    az: get("Az"),
                });
            }
        }
        if is_magnet {
            any_mag = true;
            if matches_flt(comp) {
                let get = |k: &str| chs.get(k).map(|x| x.0).unwrap_or(0.0);
                let margin = get("demag margin");
                let demag = margin <= 0.0;
                min_margin_opt = Some(min_margin_opt.map_or(margin, |cur| cur.min(margin)));
                out.demagnetized |= demag;
                out.magnets.push(MagMagnetSummary {
                    comp: comp.clone(),
                    mean_b_t: get("mean B"),
                    min_h_parallel_am: get("min H_parallel"),
                    eddy_loss_w: get("eddy loss"),
                    demag_margin_pct: margin,
                    demagnetized: demag,
                });
            }
        }
    }

    // 5. Harmonic MQS spectra peaks (if present)
    for sp in &res.spectra {
        let is_mag_spec =
            matches!(sp.name.as_str(), "eddy loss" | "core loss" | "max |B|" | "flux amplitude" | "impedance |Z|")
                && (out.domains.iter().any(|d| d.comp == sp.comp)
                    || ch_map.contains_key(&sp.comp)
                    || met_map.contains_key(&sp.comp));
        if !is_mag_spec || sp.data.is_empty() || sp.freq.is_empty() {
            continue;
        }
        any_mag = true;
        if !matches_flt(&sp.comp) {
            continue;
        }
        let mut best_i = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for (i, &v) in sp.data.iter().enumerate() {
            if v.is_finite() && v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        if best_v.is_finite() {
            out.spectra_peaks.push(MagSpectrumPeak {
                comp: sp.comp.clone(),
                name: sp.name.clone(),
                unit: sp.unit.clone(),
                peak_value: best_v,
                peak_freq_hz: sp.freq.get(best_i).copied().unwrap_or(0.0),
            });
        }
    }

    out.min_demag_margin_pct = min_margin_opt;
    any_mag.then_some(out)
}

pub(super) fn infer_airgap_radii(model: &Fem2dModel, air_rids: &[u32], center: [f64; 2]) -> (f64, f64) {
    let reg_set: HashSet<u32> = air_rids.iter().copied().collect();
    let mut r_min = f64::INFINITY;
    let mut r_max = 0.0f64;
    for (ei, e) in model.elems.iter().enumerate() {
        if !reg_set.is_empty() && !reg_set.contains(&model.mesh.elem_region_of(ei)) {
            continue;
        }
        for &n in &e[..3] {
            let r = (model.nodes[n][0] - center[0]).hypot(model.nodes[n][1] - center[1]);
            r_min = r_min.min(r);
            r_max = r_max.max(r);
        }
    }
    if r_min.is_finite() && r_max > r_min + 1e-9 { (r_min, r_max) } else { (0.01, 0.05) }
}

/// Samples `(B [T], |H| [A/m], J_out_of_plane [A/m²], potential)` at the probe point.
///
/// The potential is interpolated with the element shape functions of the solution field:
/// * planar domains: out-of-plane vector potential A_z [Wb/m] (B = curl(A_z e_z) = (dA_z/dy, -dA_z/dx));
/// * axisymmetric domains: flux function r·A_phi [Wb] = Psi(r, z) / (2 pi), the nodal unknown of the solver
///   (B_r = -(1/r) d(rA_phi)/dz, B_z = (1/r) d(rA_phi)/dr); its contours are the flux lines and the difference of two
///   values times 2 pi is the flux through the annulus between them;
/// * 3D domains: not defined (gauge-dependent edge circulations), 0.0 here; the model check rejects an 'Az' probe there.
pub(super) fn sample_domain_probe(solver: &DomainSolver, pr: &FeProbeMeta) -> ([f64; 3], f64, f64, f64) {
    match solver {
        DomainSolver::Planar { model, last_sol, .. } => {
            if let Some(s) = model.eval_field_at(last_sol, [pr.pos[0], pr.pos[1]]) {
                ([s.b[0], s.b[1], 0.0], s.h[0].hypot(s.h[1]), s.jz, s.az)
            } else {
                ([0.0; 3], 0.0, 0.0, 0.0)
            }
        }
        DomainSolver::PlanarSliding { model, last_stator, last_rotor, .. } => {
            if let Some(s) = model.stator.eval_field_at(last_stator, [pr.pos[0], pr.pos[1]]) {
                ([s.b[0], s.b[1], 0.0], s.h[0].hypot(s.h[1]), s.jz, s.az)
            } else if let Some(s) = model.rotor.eval_field_at(last_rotor, [pr.pos[0], pr.pos[1]]) {
                ([s.b[0], s.b[1], 0.0], s.h[0].hypot(s.h[1]), s.jz, s.az)
            } else {
                ([0.0; 3], 0.0, 0.0, 0.0)
            }
        }
        DomainSolver::PlanarMultiSliding { model, last_stator, last_movers, .. } => {
            if let Some(s) = model.stator.eval_field_at(last_stator, [pr.pos[0], pr.pos[1]]) {
                ([s.b[0], s.b[1], 0.0], s.h[0].hypot(s.h[1]), s.jz, s.az)
            } else {
                for (mv, ms) in model.movers.iter().zip(last_movers) {
                    if let Some(s) = mv.eval_field_at(ms, [pr.pos[0], pr.pos[1]]) {
                        return ([s.b[0], s.b[1], 0.0], s.h[0].hypot(s.h[1]), s.jz, s.az);
                    }
                }
                ([0.0; 3], 0.0, 0.0, 0.0)
            }
        }
        DomainSolver::Axi { model, last_sol, .. } => {
            if let Some(s) = model.eval_field_at(last_sol, [pr.pos[0], pr.pos[1]]) {
                ([s.b[0], 0.0, s.b[1]], s.h[0].hypot(s.h[1]), s.j_phi, s.u)
            } else {
                ([0.0; 3], 0.0, 0.0, 0.0)
            }
        }
        DomainSolver::Scalar3D { mesh, last_sol, .. } => {
            let mut best_ei = None;
            let mut best_d2 = f64::INFINITY;
            for (ei, e) in mesh.elems.iter().enumerate() {
                let mut cen = [0.0; 3];
                for &nd in &e[..4] {
                    let p = mesh.nodes[nd as usize];
                    cen[0] += 0.25 * p[0];
                    cen[1] += 0.25 * p[1];
                    cen[2] += 0.25 * p[2];
                }
                let d2 = (cen[0] - pr.pos[0]).powi(2) + (cen[1] - pr.pos[1]).powi(2) + (cen[2] - pr.pos[2]).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_ei = Some(ei);
                }
            }
            if let Some(ei) = best_ei {
                let b = last_sol.elem_b.get(ei).copied().unwrap_or([0.0; 3]);
                let h = last_sol.elem_h.get(ei).copied().unwrap_or([0.0; 3]);
                (b, norm3(h), 0.0, 0.0)
            } else {
                ([0.0; 3], 0.0, 0.0, 0.0)
            }
        }
        DomainSolver::Edge3D { mesh, last_b, last_h, last_je, .. } => {
            let mut best_ei = None;
            let mut best_d2 = f64::INFINITY;
            for (ei, e) in mesh.elems.iter().enumerate() {
                let mut cen = [0.0; 3];
                for &nd in &e[..4] {
                    let p = mesh.nodes[nd as usize];
                    cen[0] += 0.25 * p[0];
                    cen[1] += 0.25 * p[1];
                    cen[2] += 0.25 * p[2];
                }
                let d2 = (cen[0] - pr.pos[0]).powi(2) + (cen[1] - pr.pos[1]).powi(2) + (cen[2] - pr.pos[2]).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_ei = Some(ei);
                }
            }
            if let Some(ei) = best_ei {
                let b = last_b.get(ei).copied().unwrap_or([0.0; 3]);
                let h = last_h.get(ei).copied().unwrap_or([0.0; 3]);
                let j = last_je.get(ei).copied().unwrap_or([0.0; 3]);
                (b, norm3(h), j[2], 0.0)
            } else {
                ([0.0; 3], 0.0, 0.0, 0.0)
            }
        }
    }
}

// ===================================================================================================
// Standalone Frequency-Domain Helper (for Built::run_freq in run.rs)
// ===================================================================================================

pub fn run_freq(
    b: &mut Built,
    st: &Study,
    res: &mut crate::run::CaseResult,
    say: &mut dyn FnMut(String),
) -> Result<bool, String> {
    let Some(mag) = b.mag_mut() else { return Ok(false) };
    let freqs = crate::model::sweep_freqs(st.f_min, st.f_max, st.n_freq, st.freq_log);
    say(format!(
        "magnetics frequency sweep: {} frequencies {}–{} Hz",
        freqs.len(),
        crate::model::fmt_num(freqs[0]),
        crate::model::fmt_num(*freqs.last().unwrap())
    ));
    let (fields, specs) = mag.solve_frequency(&freqs)?;
    res.fields.extend(fields);
    res.spectra.extend(specs);
    let (mv, mv3) = mag.finish_viz();
    res.mag = mv;
    res.mag_3d = mv3;
    Ok(mag.pure)
}
