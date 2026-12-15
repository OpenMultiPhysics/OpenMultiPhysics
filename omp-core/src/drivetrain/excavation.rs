//! Off-highway excavation terramechanics: McKyes–Ali (1977) 3D passive earthmoving wedge
//! cutting force model and wheel-loader / excavator dig-cycle energy accounting.
//!
//! References:
//! * E. McKyes & O. S. Ali, "The cutting of soil by narrow blades," *J. Terramechanics* 14(2),
//!   43–58, 1977.
//! * E. McKyes, *Soil Cutting and Tillage*, Elsevier, 1985, Ch. 4.
//!
//! All quantities use SI units (m, s, kg, Pa, N, J, W) unless degrees are explicitly marked.

use serde::{Deserialize, Serialize};

/// Geotechnical properties of the excavated soil / granular medium.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SoilProps {
    /// Bulk wet soil density $\rho$ [kg/m³].
    pub rho_kg_m3: f64,
    /// Soil cohesion $c$ [Pa].
    pub cohesion_pa: f64,
    /// Internal friction angle $\phi$ [deg].
    pub phi_deg: f64,
    /// Soil–metal interface friction angle $\delta$ [deg].
    pub delta_deg: f64,
    /// Soil–metal adhesion $c_a$ [Pa].
    pub adhesion_pa: f64,
    /// Surface surcharge pressure $q$ [Pa].
    pub surcharge_pa: f64,
    /// Gravitational acceleration $g$ [m/s²].
    pub gravity_mps2: f64,
}

impl SoilProps {
    /// Dry cohesionless sand preset ($\phi = 32^\circ$, $c = 0$).
    pub fn dry_sand() -> Self {
        Self {
            rho_kg_m3: 1650.0,
            cohesion_pa: 0.0,
            phi_deg: 32.0,
            delta_deg: 18.0,
            adhesion_pa: 0.0,
            surcharge_pa: 0.0,
            gravity_mps2: 9.81,
        }
    }

    /// Agricultural / construction loam preset ($c = 15\text{ kPa}$, $\phi = 28^\circ$).
    pub fn loam() -> Self {
        Self {
            rho_kg_m3: 1850.0,
            cohesion_pa: 15_000.0,
            phi_deg: 28.0,
            delta_deg: 16.0,
            adhesion_pa: 3_000.0,
            surcharge_pa: 0.0,
            gravity_mps2: 9.81,
        }
    }

    /// Stiff cohesive clay preset ($c = 45\text{ kPa}$, $\phi = 18^\circ$).
    pub fn stiff_clay() -> Self {
        Self {
            rho_kg_m3: 1950.0,
            cohesion_pa: 45_000.0,
            phi_deg: 18.0,
            delta_deg: 12.0,
            adhesion_pa: 12_000.0,
            surcharge_pa: 0.0,
            gravity_mps2: 9.81,
        }
    }

    /// Specific unit weight $\gamma = \rho g$ [N/m³].
    #[inline]
    pub fn unit_weight_n_m3(&self) -> f64 {
        self.rho_kg_m3.max(0.0) * self.gravity_mps2.max(0.0)
    }
}

/// Geometry and motion of a flat soil-cutting blade / bucket cutting edge.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BladeTool {
    /// Blade / bucket cutting width $w$ [m].
    pub width_m: f64,
    /// Cutting penetration depth $d$ [m].
    pub depth_m: f64,
    /// Tool rake angle $\alpha$ measured from the forward horizontal floor [deg] (90° = vertical wall).
    pub rake_deg: f64,
    /// Forward cutting velocity $v$ [m/s].
    pub speed_mps: f64,
}

/// Output of the McKyes–Ali 3D passive soil-wedge limit-equilibrium solver.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct McKyesAliResult {
    /// Minimum total resultant blade cutting force $P$ [N].
    pub total_force_n: f64,
    /// Horizontal draft cutting force $F_H = P\sin(\alpha+\delta) + c_a w d \cot\alpha$ [N].
    pub horizontal_draft_n: f64,
    /// Vertical force exerted by blade on soil (positive upward, downward reaction on blade is $-F_V$) [N].
    pub vertical_force_n: f64,
    /// Optimal failure rupture plane angle $\beta^*$ [deg].
    pub failure_angle_beta_deg: f64,
    /// Forward surface rupture reach $r = d(\cot\alpha + \cot\beta^*)$ [m].
    pub rupture_distance_m: f64,
    /// Lateral 3D side-crescent extent $s = d\sqrt{\cot^2\beta^* + 2\cot\alpha\cot\beta^*}$ [m].
    pub side_crescent_m: f64,
    /// Dimensionless McKyes–Ali force factors at $\beta^*$: weight, cohesion, surcharge, adhesion, inertia.
    pub n_gamma: f64,
    pub n_c: f64,
    pub n_q: f64,
    pub n_ca: f64,
    pub n_a: f64,
}

fn eval_mckyes_at_beta(soil: &SoilProps, tool: &BladeTool, beta_rad: f64) -> Option<McKyesAliResult> {
    let alpha = tool.rake_deg.clamp(5.0, 150.0).to_radians();
    let phi = soil.phi_deg.clamp(0.0, 60.0).to_radians();
    let delta = soil.delta_deg.clamp(0.0, 50.0).to_radians();
    let d = tool.depth_m;
    let w = tool.width_m.max(1e-4);
    if d <= 0.0 {
        return Some(McKyesAliResult {
            total_force_n: 0.0,
            horizontal_draft_n: 0.0,
            vertical_force_n: 0.0,
            failure_angle_beta_deg: 45.0 - 0.5 * soil.phi_deg,
            rupture_distance_m: 0.0,
            side_crescent_m: 0.0,
            n_gamma: 0.0,
            n_c: 0.0,
            n_q: 0.0,
            n_ca: 0.0,
            n_a: 0.0,
        });
    }
    let cot_a = 1.0 / alpha.tan();
    let cot_b = 1.0 / beta_rad.tan();
    let tan_bp = (beta_rad + phi).tan();
    if tan_bp.abs() < 1e-12 {
        return None;
    }
    let cot_bp = 1.0 / tan_bp;
    let ad = alpha + delta;
    let denom = ad.cos() + ad.sin() * cot_bp;
    if denom <= 1e-6 {
        return None;
    }

    let r_over_d = cot_a + cot_b;
    let s_sq = cot_b * cot_b + 2.0 * cot_a * cot_b;
    if s_sq < 0.0 || r_over_d <= 0.0 {
        return None;
    }
    let s_over_d = s_sq.sqrt();
    let s = d * s_over_d;
    let r = d * r_over_d;

    let n_gamma = 0.5 * r_over_d * (1.0 + 2.0 * s / (3.0 * w)) / denom;
    let n_c = (1.0 + cot_b * cot_bp) * (1.0 + s / w) / denom;
    let n_q = r_over_d * (1.0 + s / w) / denom;
    let n_ca = (1.0 - cot_a * cot_bp) / denom;
    let n_a = ((beta_rad.tan() + cot_bp) / (1.0 + beta_rad.tan() * cot_a)) / denom;

    let gamma = soil.unit_weight_n_m3();
    let p_tot = (gamma * d * d * n_gamma
        + soil.cohesion_pa * d * n_c
        + soil.surcharge_pa * d * n_q
        + soil.adhesion_pa * d * n_ca
        + soil.rho_kg_m3 * tool.speed_mps.powi(2) * d * n_a)
        * w;

    if !p_tot.is_finite() || p_tot < 0.0 {
        return None;
    }
    let fh = p_tot * ad.sin() + soil.adhesion_pa * w * d * cot_a;
    let fv = p_tot * ad.cos() - soil.adhesion_pa * w * d;

    Some(McKyesAliResult {
        total_force_n: p_tot,
        horizontal_draft_n: fh,
        vertical_force_n: fv,
        failure_angle_beta_deg: beta_rad.to_degrees(),
        rupture_distance_m: r,
        side_crescent_m: s,
        n_gamma,
        n_c,
        n_q,
        n_ca,
        n_a,
    })
}

/// Computes the McKyes–Ali (1977) 3D passive earthmoving wedge cutting force by minimizing
/// total blade force over failure plane angle $\beta$.
pub fn mckyes_ali_3d_force(soil: &SoilProps, tool: &BladeTool) -> McKyesAliResult {
    if tool.depth_m <= 0.0 {
        return eval_mckyes_at_beta(soil, tool, (45.0 - 0.5 * soil.phi_deg).to_radians())
            .unwrap();
    }
    let b_min = 3.0_f64.to_radians();
    let b_max = (89.0 - soil.phi_deg.clamp(0.0, 60.0)).max(8.0).to_radians();
    let n_scan = 180;
    let mut best_beta = 0.5 * (b_min + b_max);
    let mut best_res: Option<McKyesAliResult> = None;

    for i in 0..=n_scan {
        let beta = b_min + (b_max - b_min) * (i as f64 / n_scan as f64);
        if let Some(res) = eval_mckyes_at_beta(soil, tool, beta)
            && best_res.as_ref().is_none_or(|b| res.total_force_n < b.total_force_n)
        {
            best_beta = beta;
            best_res = Some(res);
        }
    }

    // Golden-section local refinement around best_beta
    let step = (b_max - b_min) / (n_scan as f64);
    let mut lo = (best_beta - step).max(b_min);
    let mut hi = (best_beta + step).min(b_max);
    let gr = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut x1 = hi - gr * (hi - lo);
    let mut x2 = lo + gr * (hi - lo);
    let f_val = |b: f64| {
        eval_mckyes_at_beta(soil, tool, b)
            .map_or(f64::INFINITY, |r| r.total_force_n)
    };
    let mut f1 = f_val(x1);
    let mut f2 = f_val(x2);
    for _ in 0..35 {
        if f1 < f2 {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - gr * (hi - lo);
            f1 = f_val(x1);
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + gr * (hi - lo);
            f2 = f_val(x2);
        }
    }
    let b_opt = 0.5 * (lo + hi);
    eval_mckyes_at_beta(soil, tool, b_opt).or(best_res).unwrap()
}

/// Time sample of a wheel-loader / excavator bucket dig-and-lift cycle.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DigCycleSample {
    pub time_s: f64,
    pub depth_m: f64,
    pub speed_mps: f64,
    pub lift_height_m: f64,
    pub cutting_draft_n: f64,
    pub cutting_vertical_n: f64,
    pub payload_mass_kg: f64,
    pub traction_power_w: f64,
    pub lift_power_w: f64,
    pub total_mech_power_w: f64,
}

/// Summary energy accounting of a complete excavation cycle.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DigCycleSummary {
    pub peak_draft_n: f64,
    pub excavated_volume_m3: f64,
    pub excavated_mass_kg: f64,
    pub cutting_energy_j: f64,
    pub lifting_energy_j: f64,
    pub total_mechanical_energy_j: f64,
    pub specific_energy_j_m3: f64,
    pub electrical_battery_energy_j: f64,
}

/// Simulates a prescribed bucket dig-and-lift cycle `(t, depth(t), speed(t), lift_height(t))`
/// and accounts cutting, gravitational lifting, and drivetrain energy.
pub fn simulate_dig_cycle(
    soil: &SoilProps,
    bucket_width_m: f64,
    rake_deg: f64,
    bucket_capacity_m3: f64,
    drivetrain_efficiency: f64,
    profile: &[(f64, f64, f64, f64)],
) -> (Vec<DigCycleSample>, DigCycleSummary) {
    let mut samples = Vec::with_capacity(profile.len());
    let mut vol = 0.0_f64;
    let mut e_cut = 0.0_f64;
    let mut e_lift = 0.0_f64;
    let mut peak_draft = 0.0_f64;

    for i in 0..profile.len() {
        let (t, d, v, z) = profile[i];
        let tool = BladeTool {
            width_m: bucket_width_m,
            depth_m: d.max(0.0),
            rake_deg,
            speed_mps: v.max(0.0),
        };
        let res = mckyes_ali_3d_force(soil, &tool);
        if i > 0 {
            let (tp, dp, vp, zp) = profile[i - 1];
            let dt = (t - tp).max(0.0);
            let ds = 0.5 * (v.max(0.0) + vp.max(0.0)) * dt;
            let d_avg = 0.5 * (d.max(0.0) + dp.max(0.0));
            vol = (vol + bucket_width_m * d_avg * ds).min(bucket_capacity_m3);
            let prev: &DigCycleSample = &samples[i - 1];
            e_cut += 0.5 * (prev.traction_power_w + res.horizontal_draft_n * v.max(0.0)) * dt;
            let vz = if dt > 1e-12 { (z - zp).max(0.0) / dt } else { 0.0 };
            let m_cur = vol * soil.rho_kg_m3;
            let p_lift = m_cur * soil.gravity_mps2 * vz;
            e_lift += 0.5 * (prev.lift_power_w + p_lift) * dt;
        }
        let m_cur = vol * soil.rho_kg_m3;
        let vz = if i > 0 {
            let dt = (t - profile[i - 1].0).max(1e-12);
            (z - profile[i - 1].3).max(0.0) / dt
        } else {
            0.0
        };
        let p_trac = res.horizontal_draft_n * v.max(0.0);
        let p_lift = m_cur * soil.gravity_mps2 * vz;
        peak_draft = peak_draft.max(res.horizontal_draft_n);
        samples.push(DigCycleSample {
            time_s: t,
            depth_m: d,
            speed_mps: v,
            lift_height_m: z,
            cutting_draft_n: res.horizontal_draft_n,
            cutting_vertical_n: res.vertical_force_n,
            payload_mass_kg: m_cur,
            traction_power_w: p_trac,
            lift_power_w: p_lift,
            total_mech_power_w: p_trac + p_lift,
        });
    }

    let e_tot = e_cut + e_lift;
    let spec_e = if vol > 1e-9 { e_tot / vol } else { 0.0 };
    let eta = drivetrain_efficiency.clamp(0.1, 1.0);
    let summary = DigCycleSummary {
        peak_draft_n: peak_draft,
        excavated_volume_m3: vol,
        excavated_mass_kg: vol * soil.rho_kg_m3,
        cutting_energy_j: e_cut,
        lifting_energy_j: e_lift,
        total_mechanical_energy_j: e_tot,
        specific_energy_j_m3: spec_e,
        electrical_battery_energy_j: e_tot / eta,
    };
    (samples, summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mckyes_ali_rankine_passive_limit() {
        let soil = SoilProps {
            rho_kg_m3: 1800.0,
            cohesion_pa: 0.0,
            phi_deg: 30.0,
            delta_deg: 0.0,
            adhesion_pa: 0.0,
            surcharge_pa: 0.0,
            gravity_mps2: 9.81,
        };
        let tool = BladeTool { width_m: 1.0e6, depth_m: 0.5, rake_deg: 90.0, speed_mps: 0.0 };
        let res = mckyes_ali_3d_force(&soil, &tool);
        let kp = (45.0_f64 + 15.0).to_radians().tan().powi(2);
        let exact = 0.5 * soil.unit_weight_n_m3() * tool.width_m * tool.depth_m.powi(2) * kp;
        assert!((res.horizontal_draft_n - exact).abs() / exact < 1e-5);
        assert!((res.failure_angle_beta_deg - 30.0).abs() < 0.05);
    }
}
