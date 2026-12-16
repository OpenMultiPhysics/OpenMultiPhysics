//! Single-cylinder engine with simulated valvetrains (`vt_engine_cylinder`): the valve lifts that set the flow area
//! follow the lobes of the cams on the flywheel shaft (half crank speed), the cylinder produces positive indicated work
//! consistent with First-Law and Otto thermodynamic limits, and the cam torque loads the shaft.
//!
//! Analytic / thermodynamic checks (86 mm bore × 86 mm stroke, V_d = (π/4)·B²·S = 4.9956×10⁻⁴ m³, CR r_c = 10,
//! stoichiometric CH4–air, 50° Wiebe burn, Woschni wall heat transfer, ~3000 rpm WOT):
//! * Kinematic peak lifts: rocker ratio r = 30/20 = 1.5 with 0.10 mm tip lash gives 1.5×6.06 − 0.10 = 8.99 mm (intake)
//!   and 1.5×5.70 − 0.10 = 8.45 mm (exhaust).
//! * Indicated work / IMEP identity: IMEP_net = W_ind / V_d, independently corroborated by trapezoidal integration
//!   ∮ p·dV over the last complete 720° cycle from the cylinder `pressure` and `volume` channels (2 % tolerance for
//!   output-interval quadrature at out_dt = 0.1 ms ≈ 1.8° CA).
//! * Thermodynamic bounds (Heywood, *Internal Combustion Engine Fundamentals*, ch. 5): indicated thermal efficiency
//!   η_i = W_ind / Q_fuel sits strictly below the fuel–air Otto limit η_Otto(γ_eff = 1.30) = 1 − r_c^(1 − 1.30) = 0.4988
//!   and above 0.30 for WOT SI combustion, while First-Law energy closure requires W_ind + Q_wall < Q_fuel_released
//!   (leaving positive exhaust enthalpy).
//! * Regression guard: net IMEP ≈ 10.54 bar (±5 %; origin: baseline run of `vt_engine_cylinder` coupled 0D+1D gas
//!   exchange + finger-follower valvetrain, 10.49–10.54 bar).

use crate::common::*;

fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics
        .iter()
        .find(|m| m.0 == comp && m.1 == name)
        .unwrap_or_else(|| {
            panic!("metric {comp}:{name} in {:?}", r.metrics.iter().map(|m| (&m.0, &m.1)).collect::<Vec<_>>())
        })
        .2
}

#[test]
fn simulated_valve_lift_opens_the_cylinder_at_the_cam_angles() {
    let p = demo_id("vt_engine_cylinder");
    let r = run(&p, 0);
    let ang_i = channel(&r, "IntakeCam", "angle");
    let lift_i = channel(&r, "IntakeValve", "lift");
    let ang_e = channel(&r, "ExhaustCam", "angle");
    let lift_e = channel(&r, "ExhaustValve", "lift");
    let max = |v: &[f64]| v.iter().cloned().fold(f64::MIN, f64::max);
    // peak lifts of the kinematic design: (l_out / l_in) × cam lift − lash = 1.5 × cam lift − 0.10 mm
    let rocker_ratio = 30.0 / 20.0;
    let lash = 0.10;
    let kin_intake = rocker_ratio * 6.06 - lash;
    let kin_exhaust = rocker_ratio * 5.70 - lash;
    assert!(
        (max(&lift_i) - kin_intake).abs() < 0.1,
        "intake valve peak lift {} mm vs kinematic {kin_intake} mm",
        max(&lift_i)
    );
    assert!(
        (max(&lift_e) - kin_exhaust).abs() < 0.1,
        "exhaust valve peak lift {} mm vs kinematic {kin_exhaust} mm",
        max(&lift_e)
    );
    // the lift is only positive on the lobe: nominal 175° to 290° (intake) and 65° to 185° (exhaust) of the cam angle
    for i in 0..lift_i.len() {
        if lift_i[i] > 0.05 {
            assert!(
                ang_i[i] > 175.0 && ang_i[i] < 290.0,
                "intake valve open ({} mm) at the cam angle {}°",
                lift_i[i],
                ang_i[i]
            );
        }
        if lift_i[i] > 8.0 {
            assert!(
                ang_i[i] > 215.0 && ang_i[i] < 245.0,
                "intake valve at {} mm at the cam angle {}°",
                lift_i[i],
                ang_i[i]
            );
        }
        if lift_e[i] > 0.05 {
            assert!(
                ang_e[i] > 65.0 && ang_e[i] < 185.0,
                "exhaust valve open ({} mm) at the cam angle {}°",
                lift_e[i],
                ang_e[i]
            );
        }
    }
    // the cam turns at half the crank speed: one lobe per two flywheel revolutions (3000 rpm = 50 rev/s: 40 ms per 4-stroke cycle, 0.4 s = 10 cycles)
    let crank_rpm = channel(&r, "Flywheel", "speed (rpm)");
    let icam_rpm = channel(&r, "IntakeCam", "speed");
    let ecam_rpm = channel(&r, "ExhaustCam", "speed");
    for i in (10..crank_rpm.len()).step_by(20) {
        assert!(
            (icam_rpm[i] / crank_rpm[i] - 0.5).abs() < 1e-3,
            "intake cam/crank speed ratio {} at t={}",
            icam_rpm[i] / crank_rpm[i],
            r.time[i]
        );
        assert!(
            (ecam_rpm[i] / crank_rpm[i] - 0.5).abs() < 1e-3,
            "exhaust cam/crank speed ratio {} at t={}",
            ecam_rpm[i] / crank_rpm[i],
            r.time[i]
        );
    }
    let nb = metric(&r, "IntakeValve", "kinematic maximum lift");
    assert!((nb - kin_intake).abs() < 0.05, "kinematic maximum lift {nb} mm vs {kin_intake} mm");
    // the spring valves do not float at 1500 cam rpm
    assert_eq!(*channel(&r, "IntakeValve", "bounces").last().unwrap() as i64, 0);
    assert_eq!(*channel(&r, "ExhaustValve", "bounces").last().unwrap() as i64, 0);

    // Independent thermodynamic closure: IMEP = W_ind / V_d = (∮ p dV) / V_d, bounded by Otto efficiency & First Law
    let (bore, stroke, cr): (f64, f64, f64) = (0.086, 0.086, 10.0);
    let v_d = 0.25 * std::f64::consts::PI * bore * bore * stroke;
    let imep = metric(&r, "Cylinder", "IMEP (net, last cycle)");
    let w_ind = metric(&r, "Cylinder", "indicated work per cycle");
    let q_rel = metric(&r, "Cylinder", "fuel energy released per cycle");
    let q_sup = metric(&r, "Cylinder", "fuel energy supplied per cycle");
    let eta_i = metric(&r, "Cylinder", "indicated efficiency");
    // Exact IMEP definition: IMEP_net [bar] = W_ind / V_d * 1e-5
    assert!(rel(imep, w_ind / v_d * 1e-5) < 1e-3, "IMEP {imep} bar vs W_ind/V_d = {} bar", w_ind / v_d * 1e-5);
    // Independent ∮ p dV and ∫ Q_wall dt over the last complete 720° cycle from output channels
    let ca = channel(&r, "Cylinder", "crank angle (cycle)");
    let p_ch = channel(&r, "Cylinder", "pressure");
    let v_ch = channel(&r, "Cylinder", "volume");
    let qw_ch = channel(&r, "Cylinder", "wall heat loss (step mean)");
    let wraps: Vec<usize> = (1..ca.len()).filter(|&k| ca[k] < ca[k - 1] - 360.0).collect();
    assert!(wraps.len() >= 2, "expected at least two 720° cycle wraps, got {}", wraps.len());
    let (i0, i1) = (wraps[wraps.len() - 2], wraps[wraps.len() - 1]);
    let w_pv: f64 = (i0..i1).map(|k| 0.5 * (p_ch[k] + p_ch[k + 1]) * (v_ch[k + 1] - v_ch[k])).sum();
    let q_wall: f64 = (i0..i1).map(|k| 0.5 * (qw_ch[k] + qw_ch[k + 1]) * (r.time[k + 1] - r.time[k])).sum();
    assert!(rel(w_pv, w_ind) < 0.02, "channel integral ∮p dV = {w_pv} J vs metric indicated work {w_ind} J");
    // Thermodynamic efficiency and First-Law bounds (Heywood ch. 5: fuel–air Otto limit at γ_eff = 1.30)
    let eta_otto_fuel_air = 1.0 - cr.powf(1.0 - 1.30);
    assert!(
        eta_i > 0.30 && eta_i < eta_otto_fuel_air,
        "indicated efficiency {eta_i} outside (0.30, Otto {eta_otto_fuel_air:.4})"
    );
    assert!(rel(eta_i, w_ind / q_sup) < 1e-3, "efficiency {eta_i} vs W_ind/Q_sup = {}", w_ind / q_sup);
    assert!(
        q_wall > 0.0 && w_ind + q_wall < q_rel,
        "First-Law closure violated: W_ind ({w_ind} J) + Q_wall ({q_wall} J) >= Q_rel ({q_rel} J)"
    );

    // Regression guard (origin: baseline run of `vt_engine_cylinder` coupled 0D+1D gas exchange + valvetrain,
    // stoichiometric 0.5 L CR 10 CH4–air SI engine at 3000 rpm WOT with 50° Wiebe burn and Woschni heat transfer;
    // tolerance 5 % covers intake/exhaust wave phasing sensitivity to simulated valve-lift dynamics).
    assert!(rel(imep, 10.54) < 0.05, "IMEP {imep} bar vs regression-guard baseline 10.54 bar");
}
