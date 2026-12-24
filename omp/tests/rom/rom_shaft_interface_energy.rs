//! A reduced rotating load on a shaft interface (`rom_shaft`): a flexible two-inertia load (spring-damper stages
//! k₀ = 800, k₁ = 300 N·m/rad, c₀ = c₁ = 0.05 N·m·s/rad, inertias 0.02 and 0.05 kg·m², viscous drag 0.01 and
//! 0.5 N·m·s/rad to ground) driven by the speed ω of a shaft, returning the torque of the first stage,
//! `T = k₀ φ₀ + c₀ (ω − ω₁)`. The 4-state model is identified by operator inference from exact data (r = 4, no
//! truncation, so the ROM equals the model to round-off; prototype 6e-14).
//!
//! * Passivity: the speed-to-torque admittance of a spring-damper-inertia network is positive real
//!   (min Re G(jω) = c₀ + … > 0); the ROM passes the check on the imaginary axis and on the unit circle of the
//!   backward-Euler step map at Δt = 1 ms and 5 ms.
//! * Coupling (the split of `rom::couple`): a shaft J_s = 0.05 kg·m² under a 20 N·m drive torque with the ROM load,
//!   the linear part of the step torque as an implicit damper c = dT/dω and the rest explicit, follows the
//!   monolithic backward-Euler solution of shaft + load to 1e-9 (relative), the torque applied equals the ROM torque
//!   at the end-of-step speed (coupling residual at round-off), and the discrete work balance
//!   `Σ T_d ω_{n+1} Δt = Σ J_s (ω_{n+1} − ω_n) ω_{n+1} + E_ROM` closes to round-off.
//! * Steady state: the drag of both inertias carries the drive torque, ω_∞ = T_d / (c_g1 + c_g2) = 39.2157 rad/s.
//! * Model run (needs the `rom_shaft` component in the library): the Chrono shaft with the embedded ROM reaches ω_∞
//!   to 1e-4 and follows the monolithic solution to 1e-3, with the coupling residual at round-off.

use crate::common::measure;
use omp::rom::interface::{InterfaceData, InterfaceRomOptions, admittance, fit_interface_rom, scheme};
use omp::rom::io::RomFile;
use omp::rom::linalg::{DMat, Lu};
use omp::rom::{OpInfOptions, PodOptions, ReducedSystem, TimeMode, passivity};

const J1: f64 = 0.02;
const J2: f64 = 0.05;
const K0: f64 = 800.0;
const K1: f64 = 300.0;
const C0: f64 = 0.05;
const C1: f64 = 0.05;
const CG1: f64 = 0.01;
const CG2: f64 = 0.5;
const JS: f64 = 0.05;
const TD: f64 = 20.0;

/// State z = [φ₀, φ₁, ω₁, ω₂] of the load: `dz/dt = A z + B ω`, torque `T = C z + D ω`.
fn load() -> (DMat, Vec<f64>, Vec<f64>, f64) {
    let a = DMat::from_rows(&[
        vec![0.0, 0.0, -1.0, 0.0],
        vec![0.0, 0.0, 1.0, -1.0],
        vec![K0 / J1, -K1 / J1, -(C0 + C1 + CG1) / J1, C1 / J1],
        vec![0.0, K1 / J2, C1 / J2, -(C1 + CG2) / J2],
    ])
    .unwrap();
    (a, vec![1.0, 0.0, C0 / J1, 0.0], vec![K0, 0.0, -C0, 0.0], C0)
}

fn be_step(a: &DMat, b: &[f64], z: &[f64], w: f64, h: f64) -> Vec<f64> {
    let n = z.len();
    let m = DMat::from_fn(n, n, |i, j| (if i == j { 1.0 } else { 0.0 }) - h * a.at(i, j));
    let rhs: Vec<f64> = (0..n).map(|i| z[i] + h * b[i] * w).collect();
    Lu::new(&m).unwrap().solve(&rhs)
}

/// Deterministic speed steps in [−100, 100] rad/s.
fn speed_level(k: usize) -> f64 {
    let x = ((k as f64 + 1.0) * 12.9898).sin() * 43758.5453;
    200.0 * (x - x.floor()) - 100.0
}

/// The load identified by operator inference from exact data (4 trajectories of 4 s, Δt = 1 ms).
pub fn shaft_rom() -> ReducedSystem {
    let (a, b, c, d) = load();
    let h = 1e-3;
    let mut data = vec![];
    let mut lvl = 0;
    for _ in 0..4 {
        let mut z = vec![0.0; 4];
        let mut tr = InterfaceData::default();
        let mut w = 0.0;
        let mut next = 0;
        for s in 0..4000 {
            if s == next {
                lvl += 1;
                w = speed_level(lvl);
                next = s + 50 + ((speed_level(lvl + 1000) + 100.0) * 2.75) as usize;
            }
            let mut dz = a.matvec(&z);
            for i in 0..4 {
                dz[i] += b[i] * w;
            }
            let t: f64 = (0..4).map(|i| c[i] * z[i]).sum::<f64>() + d * w;
            tr.times.push(s as f64 * h);
            tr.states.push(z.clone());
            tr.derivs.get_or_insert_with(Vec::new).push(dz);
            tr.inputs.push(vec![w]);
            tr.outputs.push(vec![t]);
            z = be_step(&a, &b, &z, w, h);
        }
        data.push(tr);
    }
    let opts = InterfaceRomOptions {
        pod: PodOptions { energy: 1.0, max_rank: 4, center: false, weights: None },
        opinf: OpInfOptions {
            mode: TimeMode::Continuous { max_step: 0.0 },
            constant: false,
            quadratic: false,
            reg_linear: 0.0,
            reg_quadratic: 0.0,
        },
        input_names: vec!["shaft speed".into()],
        input_units: vec!["rad/s".into()],
        output_names: vec!["load torque".into()],
        output_units: vec!["N·m".into()],
        ..Default::default()
    };
    fit_interface_rom(&data, &opts).expect("training the shaft ROM")
}

/// Shaft + load, monolithic backward Euler: speeds and the work taken by the load per step.
fn monolithic(dt: f64, steps: usize) -> (Vec<f64>, f64) {
    let (a, b, c, d) = load();
    let n = 4;
    let mut w = 0.0;
    let mut z = vec![0.0; n];
    let mut e = 0.0;
    let mut out = vec![];
    for _ in 0..steps {
        let mut m = DMat::zeros(n + 1, n + 1);
        let mut rhs = vec![0.0; n + 1];
        m.set(0, 0, JS / dt + d);
        for j in 0..n {
            m.set(0, j + 1, c[j]);
        }
        rhs[0] = JS / dt * w + TD;
        for i in 0..n {
            m.set(i + 1, 0, -b[i]);
            for j in 0..n {
                m.set(i + 1, j + 1, (if i == j { 1.0 / dt } else { 0.0 }) - a.at(i, j));
            }
            rhs[i + 1] = z[i] / dt;
        }
        let s = Lu::new(&m).unwrap().solve(&rhs);
        w = s[0];
        z = s[1..].to_vec();
        let t: f64 = (0..n).map(|i| c[i] * z[i]).sum::<f64>() + d * w;
        e += t * w * dt;
        out.push(w);
    }
    (out, e)
}

#[test]
fn shaft_rom_is_passive_and_couples_without_energy_error() {
    let sys = shaft_rom();
    assert_eq!((sys.r, sys.m), (4, 1));
    for dt in [1e-3, 5e-3] {
        let p = passivity(&sys, &[0.0; 4], &[0.0], scheme(&sys, dt, 0.0), 1.0).unwrap();
        assert!(p.passive(), "Δt = {dt} s: {}", p.summary());
    }
    let w_inf = TD / (CG1 + CG2);
    for dt in [1e-3, 5e-3] {
        let steps = (6.0 / dt) as usize;
        // coupled as in rom::couple: damper c = G (implicit), explicit −T_p + c ω̂, Chrono-like backward Euler of the shaft
        let mut x = vec![0.0; 4];
        let (mut w, mut acc) = (0.0_f64, 0.0_f64);
        let (mut e, mut work, mut kin, mut resid) = (0.0, 0.0, 0.0, 0.0_f64);
        let mut ws = vec![];
        for _ in 0..steps {
            let w_hat = w + dt * acc;
            let adm = admittance(&sys, &x, &[w_hat], scheme(&sys, dt, 0.0)).unwrap();
            let damp = adm.g.at(0, 0).max(0.0);
            let t_ex = -adm.y_pred[0] + damp * w_hat;
            let w1 = (JS / dt * w + TD + t_ex) / (JS / dt + damp);
            x = adm.state_at(&[w1]);
            let t_rom = sys.output(&x, &[w1])[0];
            let applied = t_ex - damp * w1;
            resid = resid.max((applied + t_rom).abs());
            e += t_rom * w1 * dt;
            work += TD * w1 * dt;
            kin += JS * (w1 - w) * w1;
            acc = (w1 - w) / dt;
            w = w1;
            ws.push(w);
        }
        let (full, e_full) = monolithic(dt, steps);
        let dmax = ws.iter().zip(&full).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        measure(&format!("shaft_rom_speed_vs_monolithic_dt{dt}"), dmax / w_inf, 0.0);
        measure(&format!("shaft_rom_work_vs_monolithic_dt{dt}"), e, e_full);
        measure(&format!("shaft_rom_coupling_residual_dt{dt}"), resid / TD, 0.0);
        measure(&format!("shaft_rom_work_balance_dt{dt}"), (work - kin - e) / work, 0.0);
        measure(&format!("shaft_rom_final_speed_dt{dt}"), w, w_inf);
        // The ROM is the exact discrete image of the full model, so the differences are round-off. Observed: speed
        // 1.1e-13 and work 9e-14 (relative to the monolithic solution), torque residual 1.2e-15, work balance 9e-15,
        // final speed 1e-11 (the remainder of the settling at t = 6 s); the bounds are about 10 times these.
        assert!(dmax < 1e-12 * w_inf, "Δt = {dt} s: speed off the monolithic solution by {dmax} rad/s");
        assert!((e - e_full).abs() < 1e-12 * e_full, "Δt = {dt} s: ROM work {e} J vs full {e_full} J");
        assert!(resid < 1e-14 * TD, "Δt = {dt} s: applied torque differs from the ROM torque by {resid} N·m");
        assert!((work - kin - e).abs() < 1e-13 * work, "Δt = {dt} s: work balance off by {} J", work - kin - e);
        assert!((w - w_inf).abs() < 1e-10 * w_inf, "Δt = {dt} s: final speed {w} rad/s vs T_d/Σc_g = {w_inf}");
    }
}

#[test]
fn shaft_rom_component_drives_a_chrono_shaft() {
    use crate::common::run_case;
    use omp::demos::{B, ch, f, n, txt};
    use omp::model::{FnSpec, StudyKind};
    use std::sync::atomic::AtomicBool;
    let sys = shaft_rom();
    let json = serde_json::to_string(&RomFile::System(sys)).unwrap();
    let mut b = B::new("shaft ROM load", "");
    let sh = b.add("shaft", "Shaft", 0.0, 0.0, &[("inertia", n(JS))]);
    let src = b.add("applied_torque", "Drive", -150.0, 0.0, &[("torque", f(FnSpec::Const { v: TD }))]);
    let rom = b.add(
        "rom_shaft",
        "Load ROM",
        150.0,
        0.0,
        &[("source", ch("Embedded in the model")), ("rom_data", txt(&json))],
    );
    b.con(src, "shaft", sh, "shaft");
    b.con(rom, "shaft", sh, "shaft");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 6.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.01;
    let r = run_case(&p, 0, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{:?}", r.error);
    let chan = |comp: &str, name: &str| -> Vec<f64> {
        let k = r
            .channels
            .iter()
            .position(|c| c.comp == comp && c.name == name)
            .unwrap_or_else(|| panic!("channel {comp}:{name}"));
        r.data[k].clone()
    };
    let w = chan("Shaft", "speed");
    let w_inf = TD / (CG1 + CG2);
    measure("chrono_shaft_rom_final_speed", *w.last().unwrap(), w_inf);
    // observed -8.2e-12 (the remainder of the settling at t = 6 s)
    assert!((w.last().unwrap() - w_inf).abs() < 1e-10 * w_inf, "final speed {} vs {w_inf}", w.last().unwrap());
    let (full, e_full) = monolithic(1e-3, 6000);
    // output samples every 10 steps
    let dmax =
        w.iter().enumerate().skip(1).map(|(k, v)| (v - full[(10 * k).min(full.len()) - 1]).abs()).fold(0.0, f64::max);
    measure("chrono_shaft_rom_speed_vs_monolithic", dmax / w_inf, 0.0);
    // observed 2.3e-5: the shaft is advanced by Chrono's own integrator with the ROM damper and explicit torque,
    // which differs from the monolithic scheme at the level of the 1 ms step, so 5e-5
    assert!(dmax < 5e-5 * w_inf, "Chrono shaft vs monolithic: {dmax} rad/s");
    let e = *chan("Load ROM", "energy absorbed").last().unwrap();
    measure("chrono_shaft_rom_work", e, e_full);
    // observed 7.1e-7, bound 2e-6
    assert!((e - e_full).abs() < 2e-6 * e_full, "ROM work {e} J vs full {e_full} J");
    let resid = chan("Load ROM", "coupling residual").iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    measure("chrono_shaft_rom_coupling_residual", resid / TD, 0.0);
    // observed 5.3e-16 (round-off of the torque balance), bound 1e-14
    assert!(resid < 1e-14 * TD, "coupling residual {resid} N·m");
}
