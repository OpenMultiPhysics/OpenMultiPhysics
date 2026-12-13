//! Integration regression tests for core FFI soundness, batched state queries, per-system
//! collision isolation, coupled multi-domain stepping parity, and graceful error guards.

use crate::common::*;
use omp::assemble::assemble;
use omp::audit::AuditStatus;
use omp::chrono::{BodySpec, Sim};
use omp::model::{ContactMethod, sweep_freqs};
use std::sync::{Arc, Barrier};

#[test]
fn ffi_cancel_arc_outlives_caller_and_clears_cleanly() {
    let mut sim = Sim::new(false).expect("create SMC Sim");
    sim.set_gravity([0.0, 0.0, -9.81]);
    let body = sim
        .body_add(&BodySpec {
            shape: 1,
            dims: [0.1, 0.1, 0.1],
            pos: [0.0, 0.0, 1.0],
            ..BodySpec::default()
        })
        .expect("add rigid sphere");

    // Attach an Arc<AtomicBool> and drop the caller's clone while Sim keeps ownership.
    let flag = Arc::new(AtomicBool::new(false));
    sim.set_cancel_arc(Some(Arc::clone(&flag)));
    drop(flag);

    sim.step(1e-3).expect("step while Sim owns cancel Arc");
    let st = sim.body_get(body);
    assert!(st.iter().all(|v| v.is_finite()), "non-finite body state: {st:?}");
    assert!(st[2] < 1.0, "expected body to fall under gravity, z = {}", st[2]);

    // Attach a tripped cancel flag, clear it, drop the caller clone, and continue stepping.
    let tripped = Arc::new(AtomicBool::new(true));
    sim.set_cancel_arc(Some(Arc::clone(&tripped)));
    sim.clear_cancel();
    drop(tripped);

    sim.step(1e-3).expect("step after clear_cancel");
    let st2 = sim.body_get(body);
    assert!(st2.iter().all(|v| v.is_finite()), "non-finite body state after clear_cancel: {st2:?}");
    assert!(st2[2] < st[2], "expected continued downward motion: {} -> {}", st[2], st2[2]);

    sim.set_cancel_arc(None);
}

#[test]
fn batched_body_getter_and_num_contacts_parity() {
    // 1. Separated bodies: zero contacts both via num_contacts() and contacts().
    {
        let mut bld = B::new("separated bodies", "");
        let fl = bld.add("floor", "Floor", 0.0, 0.0, &[("friction", n(0.4)), ("restitution", n(0.1)), ("young", n(1e7))]);
        bld.set_geom(fl, box_asset("Floor", [0.0, 0.0, -0.1], [10.0, 10.0, 0.2], [0.0; 3]));
        let ball = bld.add("body", "Ball", 200.0, 0.0, &[("pos", v3(0.0, 0.0, 1.0)), ("collide", b(true)), ("young", n(1e7))]);
        bld.set_geom(ball, sphere_asset("Ball", [0.0; 3], 0.1));
        let mut p = bld.p;
        p.study.gravity = [0.0, 0.0, -9.81];
        p.study.contact_method = ContactMethod::Smc;
        let mut built = assemble(&p, 0).expect("assemble separated model");
        built.sim.step(1e-3).expect("step separated model");
        assert_eq!(built.sim.num_contacts(), 0, "expected 0 contacts when sphere is airborne");
        assert!(built.sim.contacts(64).is_empty(), "expected empty contacts() when airborne");
    }

    // 2. Multi-body system with active SMC contacts on two spheres + one airborne sphere.
    let mut bld = B::new("batched getter and contacts", "");
    let fl = bld.add("floor", "Floor", 0.0, 0.0, &[("friction", n(0.4)), ("restitution", n(0.1)), ("young", n(1e7))]);
    bld.set_geom(fl, box_asset("Floor", [0.0, 0.0, -0.1], [10.0, 10.0, 0.2], [0.0; 3]));
    for (name, pos) in [
        ("BallA", [-1.0, 0.0, 0.098]),
        ("BallB", [1.0, 0.0, 0.098]),
        ("BallAir", [0.0, 0.0, 1.0]),
    ] {
        let id = bld.add("body", name, 200.0, 0.0, &[("pos", v3(pos[0], pos[1], pos[2])), ("collide", b(true)), ("young", n(1e7))]);
        bld.set_geom(id, sphere_asset(name, [0.0; 3], 0.1));
    }
    let mut p = bld.p;
    p.study.gravity = [0.0, 0.0, -9.81];
    p.study.contact_method = ContactMethod::Smc;

    let mut built = assemble(&p, 0).expect("assemble multi-body model");
    assert_eq!(built.n_bodies, 4, "expected floor + 3 spheres");

    for _ in 0..40 {
        built.sim.step(1e-3).expect("step multi-body model");
    }

    // Empty batch must succeed cleanly.
    built.sim.bodies_get_batch(&[], &mut []).expect("empty bodies_get_batch");

    // Bit-for-bit parity between bodies_get_batch and per-body body_get across all bodies.
    let ids: Vec<i32> = (0..built.n_bodies as i32).collect();
    let mut batch = vec![[0.0f64; 16]; ids.len()];
    built.sim.bodies_get_batch(&ids, &mut batch).expect("bodies_get_batch");
    for (k, &id) in ids.iter().enumerate() {
        let single = built.sim.body_get(id);
        for j in 0..16 {
            assert!(single[j].is_finite(), "body {id} field {j} is non-finite");
            assert_eq!(
                batch[k][j].to_bits(),
                single[j].to_bits(),
                "bodies_get_batch mismatch for body {id} field {j}: {} vs {}",
                batch[k][j],
                single[j]
            );
        }
    }

    let n_contacts = built.sim.num_contacts();
    let contacts = built.sim.contacts(n_contacts.max(64));
    assert!(n_contacts > 0, "expected active floor contacts on SMC spheres");
    assert_eq!(
        n_contacts,
        contacts.len(),
        "num_contacts() ({n_contacts}) must match contacts().len() ({})",
        contacts.len()
    );
}

#[test]
fn per_system_collision_envelope_isolation() {
    let make_model = |name: &str, env: f64, margin: f64| -> Project {
        let mut bld = B::new(name, "");
        let bx = bld.add("body", "Block", 100.0, 100.0, &[("pos", v3(0.0, 0.0, 0.5)), ("collide", b(true))]);
        bld.set_geom(bx, box_asset("Block", [0.0; 3], [0.4, 0.4, 0.4], [0.0; 3]));
        let mut p = bld.p;
        p.study.contact_method = ContactMethod::Nsc;
        p.study.collision_envelope = env;
        p.study.collision_margin = margin;
        p
    };

    let (env_a, margin_a) = (0.004, 0.001);
    let (env_b, margin_b) = (0.020, 0.005);
    let p_a = make_model("Envelope A", env_a, margin_a);
    let p_b = make_model("Envelope B", env_b, margin_b);

    // Assemble both systems concurrently across several rounds and verify each retains its own
    // envelope and safe margin without cross-contamination.
    for round in 0..4 {
        let barrier = Barrier::new(2);
        let (mut built_a, mut built_b) = std::thread::scope(|s| {
            let ha = s.spawn(|| {
                barrier.wait();
                assemble(&p_a, 0).expect("assemble Envelope A")
            });
            let hb = s.spawn(|| {
                barrier.wait();
                assemble(&p_b, 0).expect("assemble Envelope B")
            });
            (ha.join().expect("thread A"), hb.join().expect("thread B"))
        });

        let col_a = built_a.sim.body_collision(0);
        let col_b = built_b.sim.body_collision(0);
        assert_eq!(col_a[3], 1.0, "round {round}: model A collision disabled");
        assert_eq!(col_b[3], 1.0, "round {round}: model B collision disabled");
        assert!(
            (col_a[0] - env_a).abs() < 1e-5 && (col_a[1] - margin_a).abs() < 1e-5,
            "round {round}: model A envelope/margin mutated: got ({}, {}), expected ({env_a}, {margin_a})",
            col_a[0],
            col_a[1]
        );
        assert!(
            (col_b[0] - env_b).abs() < 1e-5 && (col_b[1] - margin_b).abs() < 1e-5,
            "round {round}: model B envelope/margin mutated: got ({}, {}), expected ({env_b}, {margin_b})",
            col_b[0],
            col_b[1]
        );
    }
}

#[test]
fn coupled_control_gas_and_switching_circuit_stepping_parity() {
    let assert_clean = |id: &str, case: usize| -> CaseResult {
        let p = demo_id(id);
        let r = run_case(&p, case, &AtomicBool::new(false), &mut |_| {});
        assert!(r.error.is_none(), "{id} case {case} failed: {:?}", r.error);
        assert!(!r.time.is_empty(), "{id} produced empty time vector");
        assert!(r.time.iter().all(|t| t.is_finite()), "{id} has non-finite time samples");
        for (ch, vals) in r.channels.iter().zip(&r.data) {
            assert_eq!(vals.len(), r.time.len(), "{id}: {}:{} length mismatch", ch.comp, ch.name);
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "{id}: {}:{} contains non-finite values",
                ch.comp,
                ch.name
            );
        }
        let audit = r.audit.as_ref().unwrap_or_else(|| panic!("{id}: missing PhysicsAudit"));
        assert_eq!(
            audit.status,
            AuditStatus::Pass,
            "{id}: expected AuditStatus::Pass, got {:?} ({})",
            audit.status,
            audit.summary
        );
        r
    };

    // Coupled control + mechanics (PI cruise control driving a Chrono linear actuator on a slope).
    let r_ctl = assert_clean("ctl_cruise_control", 0);
    let v_end = last(&r_ctl, "Drive", "speed");
    assert!((v_end - 25.0).abs() < 0.1, "ctl_cruise_control final speed {v_end} m/s vs 25.0 m/s");

    // Gas dynamics (0D choked-orifice tank blowdown).
    let r_gas = assert_clean("gas_blowdown", 0);
    let p_end = last(&r_gas, "Tank", "pressure");
    assert!(p_end > 9.5e4 && p_end < 1.1e5, "gas_blowdown final pressure {p_end} Pa");

    // Nonlinear switching circuit (100 kHz MOSFET + Schottky diode buck converter).
    let r_el = assert_clean("el_buck", 0);
    let v_out = last(&r_el, "C1", "voltage");
    assert!(v_out > 10.5 && v_out < 13.0, "el_buck final C1 voltage {v_out} V");
}

#[test]
fn empty_frequency_sweep_and_unknown_param_fail_gracefully() {
    // 1. Unknown case parameter key fails cleanly during assemble() and run_case() without panicking.
    let mut bld = B::new("unknown param guard", "");
    let body = bld.add(
        "body",
        "Block",
        100.0,
        100.0,
        &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", Value::Param("nonexistent_case_param".into()))],
    );
    bld.set_geom(body, box_asset("Block", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let p_bad = bld.p;

    let err = assemble(&p_bad, 0).err().expect("unknown case param must fail assembly");
    assert!(
        err.contains("nonexistent_case_param"),
        "expected error naming unknown param, got: {err}"
    );
    let res = run_case(&p_bad, 0, &AtomicBool::new(false), &mut |_| {});
    assert!(res.error.is_some(), "run_case with unknown case param must return an error");

    // 2. Empty/degenerate frequency sweep inputs fail or clamp gracefully without panicking.
    let f0 = sweep_freqs(0.0, 0.0, 0, false);
    assert!(!f0.is_empty() && f0.iter().all(|v| v.is_finite() && *v > 0.0), "bad sweep_freqs(0,0,0): {f0:?}");
    let f1 = sweep_freqs(10.0, 5.0, 0, true);
    assert!(!f1.is_empty() && f1.iter().all(|v| v.is_finite() && *v > 0.0), "bad sweep_freqs(10,5,0): {f1:?}");

    let mut sim = Sim::new(false).expect("create Sim for empty freq sweep guard");
    sim.body_add(&BodySpec::default()).expect("add body");
    assert!(
        sim.freq_prepare(&[], 0.01).is_err(),
        "freq_prepare on empty slice must fail gracefully instead of panicking or causing UB"
    );
    assert!(
        sim.freq_response(&[], 0.01).is_err(),
        "freq_response on empty slice must fail gracefully instead of panicking or causing UB"
    );
}
