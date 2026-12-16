//! Multi-case mission combiner (`ctl_life_mission`) of the example `life_power_module_alt`: three operating regimes weighted 55 / 35 / 10 %
//! by a lookup table, plus the thermal cycles between regimes.
//!
//! * Steady state: the annual damage is the weighted sum D = Σ w_k D_k of the annual damage of the `SiC_Module_Life` monitor of each case
//!   (weights 0.55, 0.35, 0.10 normalized by their sum, 1), so the steady-state annual damage equals Σ w_k D_k and the damage share of
//!   case k is w_k D_k / (steady-state + transition damage).
//! * Transitions: 730 trips per year drive the module through the regime sequence 1, 2, 3, 2, 1. The regime temperature is the mean junction
//!   temperature over the second half of each run; the periodic rainflow count of the sequence [T₁, T₂, T₃, T₂, T₁] closes one cycle of
//!   range T_max − T_min and mean (T_max + T_min)/2. Its life is the Bayerer relation N = 0.35·9.34e14 ΔT^−4.416 exp(1285/T_min) t_on^−0.463
//!   I^−0.716 (V/100)^−0.761 d^−0.5 with t_on = 60 s, I = 18 A, V = 1200 V, d = 300 µm (0.35 is the SiC Al-wire factor of the monitor), and
//!   the transition damage is 730 / N per year.
//! The cases run together (`run_cases`) because the combiner needs all of them; the references use the recorded channels and metrics of the
//! same results, so the tolerance is roundoff (1e-9 on sums, 1e-6 on the transition law whose exponentials amplify a roundoff of the temperatures).

use crate::common::*;
use crate::metric;
use omp::run::{RunMsg, run_cases};

#[test]
fn mission_combiner_weights_case_damage_and_adds_the_regime_transitions() {
    let p = demo_id("life_power_module_alt");
    let cases: Vec<usize> = (0..p.cases.cases.len()).filter(|i| p.cases.cases[*i].active).collect();
    assert_eq!(cases.len(), 3, "three regimes");
    let cancel = AtomicBool::new(false);
    let (tx, rx) = std::sync::mpsc::channel();
    let mut done: Vec<CaseResult> = vec![];
    std::thread::scope(|s| {
        let (p, cases, cancel) = (&p, &cases, &cancel);
        s.spawn(move || run_cases(p, cases, cancel, &tx, false));
        for m in rx {
            if let RunMsg::Done(r) = m {
                done.push(*r);
            }
        }
    });
    done.sort_by_key(|r| r.case);
    assert_eq!(done.len(), 3);
    for r in &done {
        assert!(r.error.is_none(), "{:?}", r.error);
    }
    let name = "Fleet_Mission_Life";
    let w = [0.55, 0.35, 0.10];

    // steady-state annual damage
    let ann: Vec<f64> = done.iter().map(|r| metric(r, "SiC_Module_Life", "annual damage")).collect();
    let steady: f64 = (0..3).map(|k| w[k] * ann[k]).sum();
    for r in &done {
        assert_rel_close(metric(r, name, "steady-state annual damage"), steady, 1e-9, "steady-state annual damage");
        assert_rel_close(metric(r, name, "cases combined"), 3.0, 1e-12, "cases combined");
    }
    let m = &done[0];

    // macro swing: mean of the second half of the junction temperature of each case
    let temps: Vec<f64> = done
        .iter()
        .map(|r| {
            let tj = channel(r, "SiC_Junction", "temperature");
            let tail = &tj[tj.len() / 2..];
            tail.iter().sum::<f64>() / tail.len() as f64
        })
        .collect();
    let seq: Vec<f64> = [0usize, 1, 2, 1, 0].iter().map(|&i| temps[i]).collect();
    let cycles = omp::life::rainflow::rainflow_periodic(&seq, 1.0);
    let swing = cycles.iter().filter(|c| c.range > 1.0).map(|c| c.range).fold(0.0, f64::max);
    let t_max = temps.iter().cloned().fold(f64::MIN, f64::max);
    let t_min = temps.iter().cloned().fold(f64::MAX, f64::min);
    assert_rel_close(swing, t_max - t_min, 1e-9, "largest closed cycle of the regime sequence");
    assert_rel_close(metric(m, name, "macro temperature swing"), t_max - t_min, 1e-9, "macro temperature swing");

    // transition damage: Bayerer with the SiC Al-wire factor
    let bayerer = |range: f64, t_mean: f64| {
        let t_lo = t_mean - 0.5 * range;
        0.35 * 9.34e14
            * range.powf(-4.416)
            * (1285.0 / t_lo).exp()
            * 60f64.powf(-0.463)
            * 18f64.powf(-0.716)
            * 12f64.powf(-0.761)
            * 300f64.powf(-0.5)
    };
    let transitions: f64 =
        cycles.iter().filter(|c| c.range > 1.0).map(|c| 730.0 * c.count / bayerer(c.range, c.mean)).sum();
    assert_rel_close(
        metric(m, name, "inter-case transition damage"),
        transitions,
        1e-6,
        "inter-case transition damage",
    );
    let counted: f64 = cycles.iter().filter(|c| c.range > 1.0).map(|c| c.count).sum();
    assert_rel_close(metric(m, name, "macro cycles per trip"), counted, 1e-9, "macro cycles per trip");

    // total damage, life and the shares
    let total = steady + transitions;
    assert_rel_close(metric(m, name, "annual damage"), total, 1e-6, "total annual damage");
    for k in 0..3 {
        assert_rel_close(
            metric(m, name, &format!("case {} damage share", k + 1)),
            w[k] * ann[k] / total,
            1e-6,
            &format!("share of case {}", k + 1),
        );
    }
    let shares: f64 = (0..3).map(|k| metric(m, name, &format!("case {} damage share", k + 1))).sum();
    let trans_share = transitions / total;
    assert_rel_close(shares + trans_share, 1.0, 1e-6, "the shares and the transition share add up to one");
    // the annual damage of a regime grows with its severity (coolant temperature, current, bus voltage)
    assert!(ann[0] < ann[1] && ann[1] < ann[2], "annual damage by regime {ann:?}");
}
