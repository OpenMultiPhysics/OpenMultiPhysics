//! Severity-ranked PCB physics review report (`review_pcb`).
//!
//! Turns L0/L1/L2/L3 evaluation metrics and [`DesignIntent`] thresholds into an actionable,
//! severity-ordered engineering review listing each finding's KPI value, threshold, board
//! coordinates, physics explanation, suggested layout change, open reference, unchecked design
//! intent entries, solver/wall-time budgets, and V&V engineering disclaimer.

use super::board::Point2;
use super::intent::DesignIntent;
use super::l0::rule_library;
use super::{EvalReport, Fidelity};
use serde::{Deserialize, Serialize};

/// Severity rank of a physics violation (ordered Critical -> Info).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Severity {
    Critical,
    High,
    Medium,
    Low,
    Info,
}

impl Severity {
    pub fn as_str(self) -> &'static str {
        match self {
            Severity::Critical => "CRITICAL",
            Severity::High => "HIGH",
            Severity::Medium => "MEDIUM",
            Severity::Low => "LOW",
            Severity::Info => "INFO",
        }
    }
}

/// One actionable finding inside a [`PcbReviewReport`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReviewFinding {
    pub severity: Severity,
    pub kpi_id: String,
    pub target: String,
    pub value: f64,
    pub threshold: f64,
    pub unit: String,
    pub location_mm: Option<Point2>,
    pub physics_explanation: String,
    pub suggested_fix: String,
    pub reference: String,
}

/// Complete severity-ranked review of a PCB layout.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PcbReviewReport {
    pub board_name: String,
    pub fidelity: Fidelity,
    pub findings: Vec<ReviewFinding>,
    pub unchecked_intent: Vec<String>,
    pub validity_warnings: Vec<String>,
    pub wall_time_ms: f64,
    pub solver_time_ms: f64,
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub summary_line: String,
    pub disclaimer: String,
}

/// Builds a severity-ranked [`PcbReviewReport`] from an [`EvalReport`] and [`DesignIntent`].
pub fn build_review_report(eval: &EvalReport, intent: &DesignIntent) -> PcbReviewReport {
    let mut findings = Vec::new();
    let rules = rule_library();
    let rule_info = |id: &str| -> (&'static str, &'static str) {
        rules
            .iter()
            .find(|r| r.id == id)
            .map(|r| (r.physics, r.reference))
            .unwrap_or((
                "Computed physics KPI exceeded design-intent threshold.",
                "OpenMultiPhysics PCB physics engine",
            ))
    };

    // 1. L0 rule violations.
    for chk in &eval.l0.checks {
        if chk.passed {
            continue;
        }
        let (phys, reference) = rule_info(&chk.rule_id);
        let (severity, fix) = match chk.rule_id.as_str() {
            "stackup_ref_plane" => (
                Severity::Critical,
                format!("Add an adjacent continuous GND/PWR plane next to '{}' or move high-speed signals to a plane-referenced layer.", chk.target),
            ),
            "return_path_split" => (
                Severity::Critical,
                format!("Reroute '{}' away from the reference-plane slot, close the plane split, or bridge with a return stitching capacitor.", chk.target),
            ),
            "trace_temp_rise" => (
                Severity::High,
                format!("Widen trace '{}' or increase copper weight (e.g., 2 oz) / add parallel copper pour to lower I²R heating.", chk.target),
            ),
            "hot_loop_inductance" => (
                Severity::High,
                "Move the input bypass capacitor directly adjacent to the high-side/low-side MOSFET drains and sources on the same layer with multiple GND vias.".into(),
            ),
            "trace_impedance_err" => (
                Severity::High,
                format!("Adjust trace width/gap or prepreg height for '{}' to match target impedance within tolerance.", chk.target),
            ),
            "crosstalk_max" => (
                Severity::Medium,
                format!("Increase center-to-center spacing or shorten parallel coupled length between '{}', or move closer to the reference plane.", chk.target),
            ),
            "stitching_via_dist" => (
                Severity::Medium,
                format!("Place a GND stitching via within {:.1} mm of the layer-transition via on '{}'.", chk.threshold, chk.target),
            ),
            "decap_mount_inductance" => (
                Severity::Medium,
                format!("Shorten pad-to-via trace on '{}' (< 0.5 mm), use dual side-by-side vias, or move closer to the shallowest reference plane.", chk.target),
            ),
            "mixed_signal_separation" => (
                Severity::Medium,
                format!("Increase separation between '{}' and keep analog return currents isolated from digital switching paths.", chk.target),
            ),
            _ => (
                Severity::Low,
                format!("Review '{}' layout geometry against design-intent limit.", chk.target),
            ),
        };
        findings.push(ReviewFinding {
            severity,
            kpi_id: chk.rule_id.clone(),
            target: chk.target.clone(),
            value: chk.value,
            threshold: chk.threshold,
            unit: chk.unit.clone(),
            location_mm: chk.location_mm,
            physics_explanation: format!("{} {}", chk.detail, phys),
            suggested_fix: fix,
            reference: reference.into(),
        });
    }

    // 2. L1 PDN DC IR drop finding.
    if let Some(pdn) = &eval.l1_pdn_dc {
        let ir_lim = intent
            .rails
            .first()
            .map(|r| r.max_ir_drop_mv)
            .unwrap_or(50.0);
        if pdn.worst_ir_drop_mv > ir_lim {
            findings.push(ReviewFinding {
                severity: Severity::High,
                kpi_id: "pdn_dc_ir_drop".into(),
                target: intent
                    .rails
                    .first()
                    .map(|r| r.net.clone())
                    .unwrap_or_else(|| "PWR".into()),
                value: pdn.worst_ir_drop_mv,
                threshold: ir_lim,
                unit: "mV".into(),
                location_mm: Some(pdn.hotspot_mm),
                physics_explanation: format!(
                    "2D Tri3 sheet-conductance FEM shows {:.1} mV IR drop (limit {:.1} mV), peak J = {:.1} A/mm², plane Joule loss {:.3} W.",
                    pdn.worst_ir_drop_mv, ir_lim, pdn.max_current_density_a_mm2, pdn.total_joule_w
                ),
                suggested_fix: "Widen the power pour neck, remove plane cutouts near the hotspot, add parallel power planes/vias, or move the VRM closer to the load.".into(),
                reference: "2D sheet-conductance FEM (-∇·(σ t ∇V) = J)".into(),
            });
        }
    }

    // 3. L1 Board thermal finding.
    if let Some(th) = &eval.l1_thermal {
        let t_lim = intent
            .thermal_limits
            .iter()
            .map(|t| t.t_max_c)
            .fold(105.0_f64, f64::min);
        if th.t_max_c > t_lim {
            findings.push(ReviewFinding {
                severity: Severity::Critical,
                kpi_id: "board_t_max".into(),
                target: "board_thermal".into(),
                value: th.t_max_c,
                threshold: t_lim,
                unit: "°C".into(),
                location_mm: Some(th.hotspot_mm),
                physics_explanation: format!(
                    "2.5D layered thermal FEM predicts peak board temperature {:.1} °C exceeding {:.1} °C limit (P_in = {:.2} W, P_out = {:.2} W).",
                    th.t_max_c, t_lim, th.total_power_in_w, th.total_power_out_w
                ),
                suggested_fix: "Add a thermal via array under the hot package to inner/bottom copper planes, enlarge copper spreading pours, or add forced convection / heatsink.".into(),
                reference: "2.5D orthotropic PCB conduction + Robin convection/radiation".into(),
            });
        }
    }

    // 4. L2 PDN AC target impedance finding.
    if let Some(pdn_ac) = &eval.l2_pdn_ac
        && !pdn_ac.meets_target
    {
        findings.push(ReviewFinding {
            severity: Severity::High,
            kpi_id: "pdn_ac_peak_z".into(),
            target: "PDN_Z(f)".into(),
            value: pdn_ac.peak_z_ohm,
            threshold: pdn_ac.z_target_ohm,
            unit: "Ω".into(),
            location_mm: None,
            physics_explanation: format!(
                "PDN impedance peaks at {:.4} Ω at {:.2} MHz, exceeding Z_target = {:.4} Ω due to decap ESL/cavity anti-resonance.",
                pdn_ac.peak_z_ohm,
                pdn_ac.peak_freq_hz * 1e-6,
                pdn_ac.z_target_ohm
            ),
            suggested_fix: "Run optimize_pcb (mode='decap') to tune decoupling capacitance values and reduce mounting ESL at the anti-resonance frequency.".into(),
            reference: "Smith & Bogatin (2017); Lei–Techentin–Gilbert cavity impedance".into(),
        });
    }

    // Sort strictly by severity (Critical first), then descending normalized exceedance.
    findings.sort_by(|a, b| {
        a.severity.cmp(&b.severity).then_with(|| {
            let ea = (a.value - a.threshold).abs() / a.threshold.abs().max(1.0);
            let eb = (b.value - b.threshold).abs() / b.threshold.abs().max(1.0);
            eb.total_cmp(&ea)
        })
    });

    let unchecked_intent = intent.unchecked_items();
    let n_crit = findings
        .iter()
        .filter(|f| f.severity == Severity::Critical)
        .count();
    let n_high = findings
        .iter()
        .filter(|f| f.severity == Severity::High)
        .count();
    let summary_line = format!(
        "Board '{}' ({:?}): {} findings ({} critical, {} high), {} unchecked intent items, {:.1} ms wall.",
        eval.board_name,
        eval.fidelity,
        findings.len(),
        n_crit,
        n_high,
        unchecked_intent.len(),
        eval.wall_time_ms
    );

    PcbReviewReport {
        board_name: eval.board_name.clone(),
        fidelity: eval.fidelity,
        findings,
        unchecked_intent,
        validity_warnings: eval.validity_warnings.clone(),
        wall_time_ms: eval.wall_time_ms,
        solver_time_ms: eval.solver_time_ms,
        cache_hits: eval.cache_hits,
        cache_misses: eval.cache_misses,
        summary_line,
        disclaimer: "Verification & engineering design-review summary only; not a regulatory EMC/safety certification. Licensed engineer sign-off required.".into(),
    }
}

impl PcbReviewReport {
    /// Formats the review report as compact human/agent-readable Markdown.
    pub fn to_markdown(&self) -> String {
        let mut s = format!("# PCB Physics Review: {}\n\n{}\n\n", self.board_name, self.summary_line);
        if self.findings.is_empty() {
            s.push_str("All checked physics criteria met at this fidelity level.\n\n");
        } else {
            s.push_str("## Findings (ranked by severity)\n");
            for (i, f) in self.findings.iter().enumerate() {
                let loc = match f.location_mm {
                    Some(p) => format!(" @ ({:.1}, {:.1}) mm", p[0], p[1]),
                    None => String::new(),
                };
                s.push_str(&format!(
                    "{}. **[{}]** `{}` on `{}`{}: {:.3} {} (limit {:.3} {})\n   - Physics: {}\n   - Fix: {}\n   - Ref: {}\n",
                    i + 1,
                    f.severity.as_str(),
                    f.kpi_id,
                    f.target,
                    loc,
                    f.value,
                    f.unit,
                    f.threshold,
                    f.unit,
                    f.physics_explanation,
                    f.suggested_fix,
                    f.reference
                ));
            }
            s.push('\n');
        }
        if !self.unchecked_intent.is_empty() {
            s.push_str("## Unchecked / Unconfirmed Design Intent\n");
            for u in &self.unchecked_intent {
                s.push_str(&format!("- {u}\n"));
            }
            s.push('\n');
        }
        if !self.validity_warnings.is_empty() {
            s.push_str("## Model Validity Warnings\n");
            for w in &self.validity_warnings {
                s.push_str(&format!("- {w}\n"));
            }
            s.push('\n');
        }
        s.push_str(&format!(
            "Timing: wall {:.2} ms, solver {:.2} ms (cache hits {}, misses {}).\n> {}\n",
            self.wall_time_ms, self.solver_time_ms, self.cache_hits, self.cache_misses, self.disclaimer
        ));
        s
    }
}
