//! Gate-oxide wear-out monitor (`ctl_life_semiconductor`, TDDB E-model) of the example `life_power_module_alt`, in all three cases,
//! against the model of McPherson and Mogul (1998) evaluated on the recorded channels.
//!
//! * Oxide field E = 10·V_gs/t_ox with t_ox = 50 nm: the gate pulse of 15 V gives 3.0 MV/cm, the 18 V overdrive of case 3 gives 3.6 MV/cm.
//! * Area scaling of the characteristic life (10 mm² reference die, 16 mm² gate, Weibull shape 1.5): (10/16)^(1/1.5) = 0.731004.
//! * Time to breakdown L(E, T) = L_ref exp[−γ (E − E_ref)] exp[E_a/k (1/T − 1/T_ref)] (A_ref/A)^(1/β) with L_ref = 10⁵ h, γ = 1.5 cm/MV,
//!   E_ref = field at the reference voltage 15 V (3.0 MV/cm), E_a = 0.7 eV, T_ref = 150 °C = 423.15 K, T = junction temperature in K.
//! * Damage over the last 12 s (one pulse period): D = ∫ dt/(3600 s/h · L). Samples with no gate bias have infinite life and add nothing.
//! The reference integrates the recorded junction temperature and gate voltage by the trapezoid rule on the monitor's samples, so only
//! roundoff separates them (1e-9); the peak field depends on the flat top of the pulse (1e-6).

use crate::common::*;
use crate::metric;

/// Runs case `case` and evaluates the life monitors unless the run already did.
fn run_life_case(p: &Project, case: usize) -> CaseResult {
    let mut r = run(p, case);
    let has = r.metrics.iter().any(|m| p.components.iter().any(|c| omp::life::is_life(&c.kind) && c.name == m.0));
    if !has {
        omp::life::finalize(p, case, &mut r);
    }
    r
}

#[test]
fn tddb_monitor_matches_the_e_model_on_the_recorded_channels() {
    let p = demo_id("life_power_module_alt");
    let k_b = 8.617333262e-5;
    let v_gs = [15.0, 15.0, 18.0];
    let area_scale = (10.0f64 / 16.0).powf(1.0 / 1.5);
    let mut damage_by_case = vec![];
    for case in 0..3 {
        let r = run_life_case(&p, case);
        let name = "GateOxide_TDDB";
        assert_rel_close(metric(&r, name, "area Weibull factor"), area_scale, 1e-9, "area Weibull factor");
        assert_rel_close(
            metric(&r, name, "peak oxide field"),
            10.0 * v_gs[case] / 50.0,
            1e-6,
            &format!("case {case} peak oxide field"),
        );

        let n = r.time.len();
        let t_cut = r.time[n - 1] - 12.0;
        let start = r.time.iter().position(|&x| x >= t_cut - 1e-12 * r.time[n - 1].max(1.0)).unwrap().min(n - 2);
        let t = &r.time[start..];
        let tj = &channel(&r, "SiC_Junction", "temperature")[start..];
        let vg = &channel(&r, "R_GateLoad", "voltage")[start..];
        let rate = |k: usize| {
            let e = 10.0 * vg[k].abs() / 50.0;
            if e <= 0.0 {
                return 0.0;
            }
            let l_h =
                1.0e5 * (-1.5 * (e - 3.0)).exp() * ((0.7 / k_b) * (1.0 / tj[k] - 1.0 / 423.15)).exp() * area_scale;
            1.0 / (l_h * 3600.0)
        };
        let mut damage = 0.0;
        for k in 1..t.len() {
            damage += 0.5 * (rate(k - 1) + rate(k)) * (t[k] - t[k - 1]);
        }
        assert_rel_close(metric(&r, name, "damage"), damage, 1e-9, &format!("case {case} damage"));
        let span = t[t.len() - 1] - t[0];
        // life = window / damage in hours (one pulse period repeats)
        assert_rel_close(metric(&r, name, "life"), span / 3600.0 / damage, 1e-6, &format!("case {case} life"));
        let t_peak = tj.iter().cloned().fold(f64::MIN, f64::max);
        assert_rel_close(
            metric(&r, name, "peak junction temperature"),
            t_peak,
            1e-9,
            &format!("case {case} peak junction temperature"),
        );
        damage_by_case.push(damage);
    }
    // the overvoltage and the hot coolant of the accelerated test raise the damage by more than two orders of magnitude (about 690 times)
    assert!(
        damage_by_case[0] < damage_by_case[1] && damage_by_case[1] < damage_by_case[2],
        "damage by case: {damage_by_case:?}"
    );
    assert!(
        damage_by_case[2] / damage_by_case[0] > 100.0,
        "accelerated / city damage {:.3e}",
        damage_by_case[2] / damage_by_case[0]
    );
}
