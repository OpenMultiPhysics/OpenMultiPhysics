//! Direct kernel parity checks for `omp::realtime` against the offline `omp::run::run_case`
//! solver under `SteppingMode::Fixed`:
//!
//! 1. **Synchronous `build_and_init` stepping parity (mechanics + electrical):**
//!    Initializes both a mechanical damped spring-mass oscillator (`spring`) and an electrical RC
//!    step response (`el_rc_step`) via `omp::realtime::build_and_init` with `SteppingMode::Fixed`
//!    and `out_dt = dt`, advances `b.step_ex(dt, false)` step-by-step, and verifies that every
//!    output channel at every step matches the offline `run()` trajectory to machine precision
//!    ($< 10^{-11}$), and matches the closed-form RC analytic solution $v_C(t) = 5(1 - e^{-t/RC})$.
//!
//! 2. **Threaded `spawn_realtime_handle` worker lifecycle parity:**
//!    Spawns the real-time worker thread on `el_rc_step` (with `SteppingMode::Fixed`, `dt = 1e-5` s,
//!    `out_dt = 1e-5` s, `t_end = 5e-3` s) and on a fast mechanical spring-mass model (`dt = 2e-3` s,
//!    `out_dt = 2e-3` s, `t_end = 2.0` s). Disables the RT fast-profile relaxation
//!    (`RtCmd::SetFastProfile(false)`), resets to $t = 0$ (`RtCmd::Reset`), enables recording
//!    (`RtCmd::SetRecording(true)`), runs past a target time, and stops with
//!    `RtCmd::Stop { save_to_results: true }`. Verifies that every recorded real-time sample lies
//!    on the exact `k * dt` offline time grid and matches every channel of the offline `run()`
//!    solution to $< 10^{-10}$ (relative/absolute).

use crate::common::*;
use omp::model::SteppingMode;
use omp::realtime::{RtCmd, RtEvent, build_and_init, spawn_realtime_handle};
use std::time::{Duration, Instant};

fn is_timing_channel(comp: &str, _name: &str) -> bool {
    comp == "Solver"
}

fn assert_channel_sample_matches(
    rt_val: f64,
    off_val: f64,
    tol: f64,
    label: &str,
) {
    let scale = off_val.abs().max(1.0);
    let err = (rt_val - off_val).abs() / scale;
    assert!(
        rt_val.is_finite() && off_val.is_finite() && err < tol,
        "{label}: realtime = {rt_val:.12e} vs offline = {off_val:.12e} (scaled err = {err:.3e} >= {tol:.1e})"
    );
}

#[test]
fn realtime_build_and_init_matches_offline_run_step_for_step() {
    // 1. Electrical RC step response (R = 1 kOhm, C = 1 uF, tau = 1 ms, V = 5 V).
    let mut p_rc = demo_id("el_rc_step");
    p_rc.study.substeps.mode = SteppingMode::Fixed;
    p_rc.study.dt = 2.0e-5;
    p_rc.study.out_dt = 2.0e-5;
    p_rc.study.t_end = 2.0e-3; // 100 steps = 2 * tau

    let off_rc = run(&p_rc, 0);
    let cancel = AtomicBool::new(false);
    let mut logs = Vec::new();
    let (mut b_rc, init_rc, _) =
        build_and_init(&p_rc, 0, &cancel, &mut logs, &mut |_| {}).expect("build_and_init RC");
    assert!((init_rc.dt - p_rc.study.dt).abs() < 1e-15);
    assert_eq!(b_rc.channels.len(), off_rc.channels.len());

    let n_steps = off_rc.time.len() - 1;
    let mut rt_vc = Vec::with_capacity(off_rc.time.len());
    let vc_idx = off_rc
        .channels
        .iter()
        .position(|c| c.comp == "C1" && c.name == "voltage")
        .expect("C1:voltage channel");

    // Step 0 (t = 0)
    b_rc.flush_deferred_outputs();
    let s0 = omp::run::record_sample(&mut b_rc);
    for (ci, ch) in off_rc.channels.iter().enumerate() {
        if is_timing_channel(&ch.comp, &ch.name) {
            continue;
        }
        assert_channel_sample_matches(s0[ci], off_rc.data[ci][0], 1e-11, &format!("RC t=0 {}:{}", ch.comp, ch.name));
    }
    rt_vc.push(s0[vc_idx]);

    for k in 1..=n_steps {
        b_rc.step_ex(init_rc.dt, false).expect("RT RC step");
        b_rc.flush_deferred_outputs();
        let sk = omp::run::record_sample(&mut b_rc);
        for (ci, ch) in off_rc.channels.iter().enumerate() {
            if is_timing_channel(&ch.comp, &ch.name) {
                continue;
            }
            assert_channel_sample_matches(
                sk[ci],
                off_rc.data[ci][k],
                1e-11,
                &format!("RC step {k} {}:{}", ch.comp, ch.name),
            );
        }
        rt_vc.push(sk[vc_idx]);
    }

    // Independent analytic check at t = tau = 1 ms: v_C(tau) = 5 * (1 - e^-1) = 3.16060279 V.
    let k_tau = 50usize; // 50 * 20 us = 1 ms
    let exact_tau = 5.0 * (1.0 - (-1.0_f64).exp());
    assert!(
        (rt_vc[k_tau] - exact_tau).abs() < 0.01,
        "RC voltage at t = tau: {:.6} V vs analytic {exact_tau:.6} V",
        rt_vc[k_tau]
    );

    // 2. Mechanical spring-damper oscillator under gravity (Chrono MBS).
    let mut p_mech = demo_id("spring");
    p_mech.study.substeps.mode = SteppingMode::Fixed;
    p_mech.study.dt = 2.0e-3;
    p_mech.study.out_dt = 2.0e-3;
    p_mech.study.t_end = 0.40; // 200 steps

    let off_mech = run(&p_mech, 0);
    let mut logs_m = Vec::new();
    let (mut b_m, init_m, _) =
        build_and_init(&p_mech, 0, &cancel, &mut logs_m, &mut |_| {}).expect("build_and_init spring");
    let mech_pairs: Vec<(usize, usize)> = b_m
        .channels
        .iter()
        .enumerate()
        .filter(|(_, ch)| !is_timing_channel(&ch.comp, &ch.name))
        .filter_map(|(rci, rch)| {
            off_mech
                .channels
                .iter()
                .position(|och| och.comp == rch.comp && och.name == rch.name)
                .map(|oci| (rci, oci))
        })
        .collect();
    let non_timing_mech = b_m.channels.iter().filter(|ch| !is_timing_channel(&ch.comp, &ch.name)).count();
    assert_eq!(
        mech_pairs.len(),
        non_timing_mech,
        "expected every non-diagnostic spring realtime channel to match offline channels ({} matched of {})",
        mech_pairs.len(),
        non_timing_mech
    );

    b_m.flush_deferred_outputs();
    let m0 = omp::run::record_sample(&mut b_m);
    for &(rci, oci) in &mech_pairs {
        let ch = &b_m.channels[rci];
        assert_channel_sample_matches(m0[rci], off_mech.data[oci][0], 1e-11, &format!("spring t=0 {}:{}", ch.comp, ch.name));
    }

    for k in 1..off_mech.time.len() {
        b_m.step_ex(init_m.dt, false).expect("RT spring step");
        b_m.flush_deferred_outputs();
        let mk = omp::run::record_sample(&mut b_m);
        for &(rci, oci) in &mech_pairs {
            let ch = &b_m.channels[rci];
            assert_channel_sample_matches(
                mk[rci],
                off_mech.data[oci][k],
                1e-11,
                &format!("spring step {k} {}:{}", ch.comp, ch.name),
            );
        }
    }
}

/// Runs a project through the threaded `spawn_realtime_handle` worker (fast profile disabled,
/// reset cleanly at t = 0 with recording on) up to `target_sim_time`, stops with `save_to_results`,
/// and verifies every recorded sample matches the offline `run()` trajectory on the exact `k * dt`
/// grid.
fn verify_threaded_realtime_matches_offline(
    proj: &Project,
    target_sim_time: f64,
    speed: f64,
    label: &str,
) {
    let dt = proj.study.dt;
    let off = run(proj, 0);

    let handle = spawn_realtime_handle(proj.clone(), 0, Box::new(|| {}));

    // Wait for initial Ready event.
    let wait_ready = |rx: &std::sync::mpsc::Receiver<RtEvent>, stage: &str| {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let rem = deadline.saturating_duration_since(Instant::now());
            assert!(!rem.is_zero(), "{label}: timed out waiting for Ready ({stage})");
            match rx.recv_timeout(rem) {
                Ok(RtEvent::Ready(_)) => return,
                Ok(RtEvent::Log(_)) | Ok(RtEvent::Frame(_)) => {}
                Ok(RtEvent::Error(e)) => panic!("{label}: realtime error during {stage}: {e}"),
                Ok(RtEvent::Stopped(_)) => panic!("{label}: realtime stopped unexpectedly during {stage}"),
                Err(e) => panic!("{label}: channel error waiting for Ready ({stage}): {e}"),
            }
        }
    };

    wait_ready(&handle.rx, "initial startup");

    // Pause, disable RT fast-profile relaxations so settings match offline `run()`, enable
    // recording, set fast wall speed, and reset to t = 0 so the recorded trajectory starts fresh.
    handle.cmd.send(RtCmd::SetPaused(true)).unwrap();
    handle.cmd.send(RtCmd::SetFastProfile(false)).unwrap();
    handle.cmd.send(RtCmd::SetRecording(true)).unwrap();
    handle.cmd.send(RtCmd::SetSpeed(speed)).unwrap();
    handle.cmd.send(RtCmd::Reset).unwrap();

    wait_ready(&handle.rx, "post-reset");
    // Drain the t = 0 frame from the mailbox before unpausing.
    let _ = handle.take_latest_frame();

    handle.cmd.send(RtCmd::SetPaused(false)).unwrap();

    let run_deadline = Instant::now() + Duration::from_secs(20);
    let mut reached = 0.0_f64;
    while reached < target_sim_time {
        assert!(
            Instant::now() < run_deadline,
            "{label}: timed out waiting for realtime sim_time >= {target_sim_time} (reached {reached:.6})"
        );
        while let Ok(ev) = handle.rx.try_recv() {
            if let RtEvent::Error(e) = ev {
                panic!("{label}: realtime worker error while stepping: {e}");
            }
        }
        if let Some(frame) = handle.take_latest_frame() {
            reached = frame.sim_time;
        } else {
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    handle.cmd.send(RtCmd::Stop { save_to_results: true }).unwrap();

    let stop_deadline = Instant::now() + Duration::from_secs(20);
    let rt_res = loop {
        let rem = stop_deadline.saturating_duration_since(Instant::now());
        assert!(!rem.is_zero(), "{label}: timed out waiting for Stopped(CaseResult)");
        match handle.rx.recv_timeout(rem) {
            Ok(RtEvent::Stopped(Some(res))) => break *res,
            Ok(RtEvent::Stopped(None)) => panic!("{label}: Stop(save_to_results=true) returned None"),
            Ok(RtEvent::Error(e)) => panic!("{label}: realtime error on stop: {e}"),
            Ok(_) => {}
            Err(e) => panic!("{label}: channel error waiting for Stopped: {e}"),
        }
    };

    // Map each recorded realtime channel to its matching `(comp, name)` channel in the offline run
    // (offline `run()` may append post-processed summary/energy channels not produced in realtime).
    let ch_pairs: Vec<(usize, usize)> = rt_res
        .channels
        .iter()
        .enumerate()
        .filter(|(_, ch)| !is_timing_channel(&ch.comp, &ch.name))
        .filter_map(|(rci, rch)| {
            off.channels
                .iter()
                .position(|och| och.comp == rch.comp && och.name == rch.name)
                .map(|oci| (rci, oci))
        })
        .collect();
    let non_timing_rt = rt_res.channels.iter().filter(|ch| !is_timing_channel(&ch.comp, &ch.name)).count();
    assert_eq!(
        ch_pairs.len(),
        non_timing_rt,
        "{label}: expected every non-diagnostic realtime channel to match offline channels ({} matched of {})",
        ch_pairs.len(),
        non_timing_rt
    );
    assert!(rt_res.time.len() >= 2, "{label}: expected >= 2 recorded samples, got {}", rt_res.time.len());
    assert!(rt_res.time[0].abs() < 1e-12, "{label}: first recorded time should be 0, got {}", rt_res.time[0]);

    let mut compared_nonzero = 0usize;
    for (ri, &t_rt) in rt_res.time.iter().enumerate() {
        if t_rt > proj.study.t_end + 1e-9 {
            continue;
        }
        let k = (t_rt / dt).round() as usize;
        assert!(k < off.time.len(), "{label}: step index {k} out of offline bounds {}", off.time.len());
        assert!(
            (off.time[k] - t_rt).abs() < 1e-8 * dt.max(1e-6),
            "{label}: recorded time t_rt={t_rt:.12e} not aligned with offline grid t[{k}]={:.12e}",
            off.time[k]
        );
        if t_rt >= 0.5 * target_sim_time {
            compared_nonzero += 1;
        }
        for &(rci, oci) in &ch_pairs {
            let ch = &rt_res.channels[rci];
            assert_channel_sample_matches(
                rt_res.data[rci][ri],
                off.data[oci][k],
                1e-10,
                &format!("{label} t={t_rt:.6} {}:{}", ch.comp, ch.name),
            );
        }
    }
    assert!(
        compared_nonzero >= 1,
        "{label}: expected at least 1 recorded sample within [{:.4}, {:.4}] s (recorded times: {:?})",
        0.5 * target_sim_time,
        proj.study.t_end,
        rt_res.time
    );
}

#[test]
fn threaded_realtime_worker_matches_offline_run_for_mechanics_and_circuit() {
    let mut p_mech = demo_id("spring");
    p_mech.study.substeps.mode = SteppingMode::Fixed;
    p_mech.study.dt = 2.0e-3;
    p_mech.study.out_dt = 2.0e-3;
    p_mech.study.t_end = 3.0;
    verify_threaded_realtime_matches_offline(&p_mech, 0.25, 1.5, "spring");

    let mut p_rc = demo_id("el_rc_step");
    p_rc.study.substeps.mode = SteppingMode::Fixed;
    p_rc.study.dt = 2.0e-5;
    p_rc.study.out_dt = 2.0e-5;
    p_rc.study.t_end = 0.05;
    verify_threaded_realtime_matches_offline(&p_rc, 4.0e-3, 0.02, "el_rc_step");
}
