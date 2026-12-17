//! Per-element high-cycle fatigue life and Palmgren–Miner damage mapping across stored FE
//! [`StressTensorFrame`] histories.
//!
//! # Governing equations (SI units: Pa, cycles)
//! * **Stress scalarization** per element $e$ and frame $k$ from Voigt tensor
//!   $[\sigma_{xx}, \sigma_{yy}, \sigma_{zz}, \tau_{xy}, \tau_{yz}, \tau_{xz}]$:
//!   - Signed von Mises (default): $\sigma_e(t_k) = \operatorname{sign}(\sigma_1 + \sigma_2 + \sigma_3)\,\sigma_{\text{vM}}$
//!   - Maximum principal: $\sigma_e(t_k) = \sigma_1$
//!   - Absolute maximum principal: $\sigma_e(t_k) = \sigma_1$ if $|\sigma_1| \ge |\sigma_3|$ else $\sigma_3$
//! * **Cycle counting**: ASTM E1049-85 three-point rainflow counting with optional hysteresis gate.
//! * **Mean-stress correction** (equivalent fully-reversed amplitude $\sigma_{ar}$ for $(\sigma_a, \sigma_m)$,
//!   compressive mean stress $\sigma_m \le 0$ treated conservatively as $\sigma_{ar} = \sigma_a$ except Walker):
//!   - Goodman: $\sigma_{ar} = \sigma_a / (1 - \sigma_m / S_u)$
//!   - Gerber: $\sigma_{ar} = \sigma_a / (1 - (\sigma_m / S_u)^2)$
//!   - Soderberg: $\sigma_{ar} = \sigma_a / (1 - \sigma_m / S_y)$
//!   - Morrow: $\sigma_{ar} = \sigma_a / (1 - \sigma_m / \sigma_f')$
//!   - Walker: $\sigma_{ar} = \sigma_{\max}^{1-\gamma}\sigma_a^\gamma$
//! * **Basquin S–N law**: $\sigma_{ar}/k_{\text{marin}} = \sigma_f' (2 N_f)^b$ ($b < 0$),
//!   i.e. $N_f = \max\big(\tfrac12, \tfrac12 (\sigma_{ar}/(k_{\text{marin}}\sigma_f'))^{1/b}\big)$.
//! * **Palmgren–Miner cumulative damage** over the recorded frame sequence:
//!   $$D_e = \sum_i \frac{n_i}{N_{f,i}}, \qquad N_{\text{life},e} = \frac{\sum_i n_i}{D_e}$$
//!   (where $N_{\text{life},e} = \infty$ if $D_e = 0$; for constant-amplitude loading of any cycle count,
//!   $N_{\text{life},e}$ equals the exact Basquin cycles to failure $N_f$).

use crate::life::rainflow::rainflow;
use crate::life::sn::{BelowLimit, MeanStress, SnCurve};
use crate::result::{FatigueMapResult, StressTensorFrame};
use crate::run::CaseResult;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

fn default_one() -> f64 {
    1.0
}

/// Mean-stress correction rule for per-element FE S–N fatigue mapping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum MeanStressCorrection {
    #[default]
    None,
    Goodman,
    Gerber,
    Soderberg,
    Morrow,
    Walker(f64),
}

impl MeanStressCorrection {
    /// Parses a mean-stress correction name (`none`, `goodman`, `gerber`, `soderberg`, `morrow`, `walker`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "none" => Ok(Self::None),
            "goodman" => Ok(Self::Goodman),
            "gerber" => Ok(Self::Gerber),
            "soderberg" => Ok(Self::Soderberg),
            "morrow" => Ok(Self::Morrow),
            "walker" => Ok(Self::Walker(0.5)),
            other => Err(format!(
                "unknown mean_stress_correction '{other}'; use none, goodman, gerber, soderberg, morrow, or walker"
            )),
        }
    }

    pub fn label(&self) -> String {
        match self {
            Self::None => "None".into(),
            Self::Goodman => "Goodman".into(),
            Self::Gerber => "Gerber".into(),
            Self::Soderberg => "Soderberg".into(),
            Self::Morrow => "Morrow".into(),
            Self::Walker(g) => format!("Walker({g:.2})"),
        }
    }
}

impl From<MeanStressCorrection> for MeanStress {
    fn from(m: MeanStressCorrection) -> Self {
        match m {
            MeanStressCorrection::None => MeanStress::None,
            MeanStressCorrection::Goodman => MeanStress::Goodman,
            MeanStressCorrection::Gerber => MeanStress::Gerber,
            MeanStressCorrection::Soderberg => MeanStress::Soderberg,
            MeanStressCorrection::Morrow => MeanStress::Morrow,
            MeanStressCorrection::Walker(g) => MeanStress::Walker(g),
        }
    }
}

impl From<MeanStress> for MeanStressCorrection {
    fn from(m: MeanStress) -> Self {
        match m {
            MeanStress::None => MeanStressCorrection::None,
            MeanStress::Goodman => MeanStressCorrection::Goodman,
            MeanStress::Gerber => MeanStressCorrection::Gerber,
            MeanStress::Soderberg => MeanStressCorrection::Soderberg,
            MeanStress::Morrow => MeanStressCorrection::Morrow,
            MeanStress::Walker(g) => MeanStressCorrection::Walker(g),
        }
    }
}

/// Multiaxial-to-uniaxial stress scalarization rule applied at each element and time frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FeStressMetric {
    /// Signed von Mises stress `sign(s1 + s2 + s3) * vm` [Pa].
    #[default]
    SignedVonMises,
    /// Largest algebraic principal stress `s1` [Pa].
    MaxPrincipal,
    /// Absolute-maximum principal stress (`s1` if `|s1| >= |s3|` else `s3`) [Pa].
    AbsMaxPrincipal,
}

impl FeStressMetric {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "" | "signed_von_mises" | "signedvonmises" | "signed_vm" | "svm" => Ok(Self::SignedVonMises),
            "max_principal" | "maxprincipal" | "s1" | "principal" => Ok(Self::MaxPrincipal),
            "abs_max_principal" | "absmaxprincipal" | "absmaxp" => Ok(Self::AbsMaxPrincipal),
            other => Err(format!(
                "unknown stress_metric '{other}'; use signed_von_mises, max_principal, or abs_max_principal"
            )),
        }
    }

    #[inline]
    fn eval(&self, t: [f32; 6]) -> f64 {
        let s = [t[0] as f64, t[1] as f64, t[2] as f64, t[3] as f64, t[4] as f64, t[5] as f64];
        match self {
            Self::SignedVonMises => StressTensorFrame::tensor_signed_von_mises(s),
            Self::MaxPrincipal => StressTensorFrame::tensor_principals(s)[0],
            Self::AbsMaxPrincipal => {
                let p = StressTensorFrame::tensor_principals(s);
                if p[0].abs() >= p[2].abs() { p[0] } else { p[2] }
            }
        }
    }

    fn label(&self) -> &'static str {
        match self {
            Self::SignedVonMises => "SignedVonMises",
            Self::MaxPrincipal => "MaxPrincipal",
            Self::AbsMaxPrincipal => "AbsMaxPrincipal",
        }
    }
}

/// Material S–N parameters for per-element FE fatigue evaluation (all stresses in [Pa]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FatigueMaterial {
    /// Basquin fatigue strength coefficient $\sigma_f'$ [Pa] (`> 0`).
    pub sf: f64,
    /// Basquin fatigue strength exponent $b$ (`< 0`, e.g. `-0.09`).
    pub b: f64,
    /// Ultimate tensile strength $S_u$ [Pa] (used by Goodman / Gerber; `0` = unused).
    #[serde(default)]
    pub su: f64,
    /// Yield strength $S_y$ [Pa] (used by Soderberg; `0` = unused).
    #[serde(default)]
    pub sy: f64,
    /// Specimen endurance limit $S_e$ [Pa] (`0` = no knee).
    #[serde(default)]
    pub se: f64,
    /// Combined Marin derating factor $k = k_a k_b k_c k_d k_e k_f$ (default `1.0`).
    #[serde(default = "default_one")]
    pub k_marin: f64,
    /// Rainflow hysteresis gate [Pa] (default `0.0`).
    #[serde(default)]
    pub gate: f64,
    /// Use Haibach slope $2k - 1$ below $S_e$ instead of ignoring cycles below $S_e$.
    #[serde(default)]
    pub haibach_below_se: bool,
    /// Multiaxial stress scalarization metric (default `SignedVonMises`).
    #[serde(default)]
    pub metric: FeStressMetric,
}

impl Default for FatigueMaterial {
    fn default() -> Self {
        Self {
            sf: 900.0e6,
            b: -0.09,
            su: 510.0e6,
            sy: 355.0e6,
            se: 0.0,
            k_marin: 1.0,
            gate: 0.0,
            haibach_below_se: false,
            metric: FeStressMetric::SignedVonMises,
        }
    }
}

impl FatigueMaterial {
    /// Pure Basquin material with no endurance limit and `k_marin = 1.0`.
    pub fn basquin(sf: f64, b: f64) -> Self {
        Self {
            sf,
            b,
            su: 0.0,
            sy: 0.0,
            se: 0.0,
            k_marin: 1.0,
            gate: 0.0,
            haibach_below_se: false,
            metric: FeStressMetric::SignedVonMises,
        }
    }

    /// Builds a [`FatigueMaterial`] from an existing [`SnCurve`].
    pub fn from_sn_curve(c: &SnCurve) -> Self {
        Self {
            sf: c.sf,
            b: c.b,
            su: c.su,
            sy: c.sy,
            se: c.se,
            k_marin: c.k_marin,
            gate: 0.0,
            haibach_below_se: c.below == BelowLimit::Haibach,
            metric: FeStressMetric::SignedVonMises,
        }
    }

    /// Converts this material definition and mean-stress rule into an [`SnCurve`].
    pub fn to_sn_curve(&self, mean_stress_corr: MeanStressCorrection) -> SnCurve {
        SnCurve {
            sf: self.sf,
            b: self.b,
            su: self.su,
            sy: self.sy,
            se: self.se,
            below: if self.haibach_below_se { BelowLimit::Haibach } else { BelowLimit::Ignore },
            mean: mean_stress_corr.into(),
            k_marin: if self.k_marin > 0.0 && self.k_marin.is_finite() { self.k_marin } else { 1.0 },
        }
    }
}

/// Evaluates a per-element rainflow + Basquin/Miner fatigue map across stored FE
/// [`StressTensorFrame`]s.
///
/// Parallelizes across elements with Rayon when `n_elems >= 1024`.
pub fn evaluate_fe_fatigue_map(
    frames: &[StressTensorFrame],
    mat: &FatigueMaterial,
    mean_stress_corr: MeanStressCorrection,
) -> FatigueMapResult {
    evaluate_fe_fatigue_map_with_positions(frames, None, mat, mean_stress_corr)
}

/// Same as [`evaluate_fe_fatigue_map`], optionally using element centroid positions
/// `elem_positions[elem] = [x, y, z]` [m] to report the exact `critical_pos`.
pub fn evaluate_fe_fatigue_map_with_positions(
    frames: &[StressTensorFrame],
    elem_positions: Option<&[[f64; 3]]>,
    mat: &FatigueMaterial,
    mean_stress_corr: MeanStressCorrection,
) -> FatigueMapResult {
    let method = format!(
        "Rainflow + Basquin/Miner ({}, {})",
        mat.metric.label(),
        mean_stress_corr.label()
    );
    if frames.is_empty() {
        return FatigueMapResult { min_life_cycles: f64::INFINITY, method, ..Default::default() };
    }
    let part = frames[0].part.clone();
    let n_elems = frames.iter().map(|f| f.tensors.len()).min().unwrap_or(0);
    if n_elems == 0 || !(mat.sf > 0.0 && mat.b < 0.0 && mat.sf.is_finite() && mat.b.is_finite()) {
        return FatigueMapResult { part, min_life_cycles: f64::INFINITY, method, ..Default::default() };
    }

    let curve = mat.to_sn_curve(mean_stress_corr);
    let gate = mat.gate.max(0.0);
    let metric = mat.metric;
    let n_frames = frames.len();

    let eval_elem = |ei: usize| -> (f64, f64) {
        let mut hist = Vec::with_capacity(n_frames);
        for f in frames {
            hist.push(metric.eval(f.tensors[ei]));
        }
        let cycles = rainflow(&hist, gate);
        if cycles.is_empty() {
            return (0.0, f64::INFINITY);
        }
        let total_cycles: f64 = cycles.iter().map(|c| c.count).sum();
        let damage = curve.miner(&cycles);
        let life = if damage > 0.0 && damage.is_finite() {
            total_cycles / damage
        } else if damage.is_infinite() {
            0.0
        } else {
            f64::INFINITY
        };
        (damage, life)
    };

    let pairs: Vec<(f64, f64)> = if n_elems >= 1024 {
        (0..n_elems).into_par_iter().map(eval_elem).collect()
    } else {
        (0..n_elems).map(eval_elem).collect()
    };

    let mut elem_damage = Vec::with_capacity(n_elems);
    let mut elem_life_cycles = Vec::with_capacity(n_elems);
    let mut max_damage = 0.0f64;
    let mut min_life_cycles = f64::INFINITY;
    let mut critical_elem = 0u32;
    let mut found_crit = false;

    for (ei, (d, life)) in pairs.into_iter().enumerate() {
        elem_damage.push(d);
        elem_life_cycles.push(life);
        let better = !found_crit
            || d > max_damage
            || ((d - max_damage).abs() <= 1e-18 && life < min_life_cycles);
        if better {
            found_crit = true;
            max_damage = d;
            min_life_cycles = life;
            critical_elem = ei as u32;
        }
    }

    let critical_pos = elem_positions
        .and_then(|ps| ps.get(critical_elem as usize).copied())
        .or_else(|| {
            frames
                .iter()
                .filter(|f| f.max_elem == critical_elem && f.max_pos != [0.0; 3])
                .max_by(|a, b| a.max_vm.total_cmp(&b.max_vm))
                .map(|f| f.max_pos)
        })
        .unwrap_or([0.0; 3]);

    FatigueMapResult {
        part,
        elem_life_cycles,
        elem_damage,
        min_life_cycles,
        max_damage,
        critical_elem,
        critical_pos,
        method,
    }
}

/// Evaluates a per-element FE fatigue map directly from a [`CaseResult`]'s stored
/// `stress_tensors`, automatically resolving element centroids from `fe_volumes` / `visuals`
/// to populate `critical_pos`.
pub fn evaluate_case_fe_fatigue_map(
    res: &CaseResult,
    part: Option<&str>,
    mat: &FatigueMaterial,
    mean_stress_corr: MeanStressCorrection,
) -> Result<FatigueMapResult, String> {
    if !(mat.sf > 0.0 && mat.b < 0.0 && mat.sf.is_finite() && mat.b.is_finite()) {
        return Err("Basquin fatigue material requires finite sf > 0 and b < 0".into());
    }
    let frame_refs = crate::post::part_stress_tensor_frames(res, part)?;
    if frame_refs.len() < 2 {
        return Err(format!(
            "FE fatigue map for part '{}' requires at least 2 stress tensor frames (found {})",
            frame_refs[0].part,
            frame_refs.len()
        ));
    }
    let frames: Vec<StressTensorFrame> = frame_refs.iter().map(|f| (*f).clone()).collect();
    let t_ref = frames.last().map_or(0.0, |f| f.t);
    let centroids = crate::post::part_element_centroids(res, &frames[0].part, t_ref);
    Ok(evaluate_fe_fatigue_map_with_positions(&frames, centroids.as_deref(), mat, mean_stress_corr))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_cyclic_frames(elem_amps: &[f32], elem_means: &[f32], n_cycles: usize) -> Vec<StressTensorFrame> {
        let mut frames = Vec::with_capacity(2 * n_cycles + 1);
        for k in 0..=2 * n_cycles {
            let sgn = if k % 2 == 0 { 1.0f32 } else { -1.0f32 };
            let mut tensors = Vec::with_capacity(elem_amps.len());
            for (&amp, &mean) in elem_amps.iter().zip(elem_means) {
                tensors.push([mean + sgn * amp, 0.0, 0.0, 0.0, 0.0, 0.0]);
            }
            let mut f = StressTensorFrame {
                part: "Bracket".into(),
                t: k as f64 * 0.01,
                tensors,
                ..Default::default()
            };
            f.recompute_max(None);
            frames.push(f);
        }
        frames
    }

    #[test]
    fn exact_cyclic_stress_history_matches_basquin_miner_and_identifies_hotspot() {
        // 3 elements: 100 MPa, 150 MPa, 250 MPa fully reversed (mean = 0) over 10 exact cycles.
        // Basquin: sf = 900 MPa, b = -0.1 => N_f(sa) = 0.5 * (sa / sf)^(1 / b) = 0.5 * (sf / sa)^10.
        let mat = FatigueMaterial::basquin(900.0e6, -0.1);
        let amps = [100.0e6f32, 150.0e6, 250.0e6];
        let means = [0.0f32; 3];
        let n_cycles = 10usize;
        let frames = make_cyclic_frames(&amps, &means, n_cycles);
        let positions = [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.10, 0.02, 0.01]];

        let map = evaluate_fe_fatigue_map_with_positions(&frames, Some(&positions), &mat, MeanStressCorrection::None);
        assert_eq!(map.part, "Bracket");
        assert_eq!(map.elem_damage.len(), 3);
        assert_eq!(map.critical_elem, 2);
        assert_eq!(map.critical_pos, [0.10, 0.02, 0.01]);

        for (ei, &sa_f32) in amps.iter().enumerate() {
            let sa = sa_f32 as f64;
            let nf_exact = 0.5 * (sa / mat.sf).powf(1.0 / mat.b);
            let d_exact = n_cycles as f64 / nf_exact;
            assert!(
                (map.elem_damage[ei] - d_exact).abs() / d_exact < 1e-10,
                "elem {ei}: damage {} vs {d_exact}",
                map.elem_damage[ei]
            );
            assert!(
                (map.elem_life_cycles[ei] - nf_exact).abs() / nf_exact < 1e-10,
                "elem {ei}: life {} vs {nf_exact}",
                map.elem_life_cycles[ei]
            );
        }
        assert!((map.max_damage - map.elem_damage[2]).abs() < 1e-15);
        assert!((map.min_life_cycles - map.elem_life_cycles[2]).abs() < 1e-6);
    }

    #[test]
    fn mean_stress_corrections_goodman_gerber_morrow_match_closed_form() {
        // Tensile mean stress sm = 200 MPa, amplitude sa = 150 MPa -> sigma oscillates [50, 350] MPa
        let mut mat = FatigueMaterial::basquin(900.0e6, -0.1);
        mat.su = 600.0e6;
        let sa = 150.0e6;
        let sm = 200.0e6;
        let n_cycles = 5usize;
        let frames = make_cyclic_frames(&[sa as f32], &[sm as f32], n_cycles);

        let check = |corr: MeanStressCorrection, sa_eq: f64| {
            let map = evaluate_fe_fatigue_map(&frames, &mat, corr);
            let nf = 0.5 * (sa_eq / mat.sf).powf(1.0 / mat.b);
            let d = n_cycles as f64 / nf;
            assert!((map.max_damage - d).abs() / d < 1e-6, "{corr:?}: {} vs {d}", map.max_damage);
            assert!((map.min_life_cycles - nf).abs() / nf < 1e-6);
        };

        check(MeanStressCorrection::Goodman, sa / (1.0 - sm / mat.su));
        check(MeanStressCorrection::Gerber, sa / (1.0 - (sm / mat.su).powi(2)));
        check(MeanStressCorrection::Morrow, sa / (1.0 - sm / mat.sf));
    }

    #[test]
    fn rayon_parallel_path_handles_large_mesh_and_finds_hotspot() {
        let n_elems = 1500usize;
        let hot = 1234usize;
        let mut amps = vec![80.0e6f32; n_elems];
        amps[hot] = 280.0e6;
        let means = vec![0.0f32; n_elems];
        let frames = make_cyclic_frames(&amps, &means, 4);
        let mat = FatigueMaterial::basquin(900.0e6, -0.09);

        let map = evaluate_fe_fatigue_map(&frames, &mat, MeanStressCorrection::None);
        assert_eq!(map.elem_damage.len(), n_elems);
        assert_eq!(map.critical_elem, hot as u32);
        let nf_hot = 0.5 * (280.0e6_f64 / 900.0e6).powf(1.0 / -0.09);
        assert!((map.min_life_cycles - nf_hot).abs() / nf_hot < 1e-6);
        assert!((map.max_damage - 4.0 / nf_hot).abs() / (4.0 / nf_hot) < 1e-6);
    }
}
