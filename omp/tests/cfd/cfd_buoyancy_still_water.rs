//! Bodies in still water (2D lattice, FluidX3D): a fixed cylinder gets exactly the buoyancy ρ·g·V and no flow force, two
//! probes 0.2 m apart report the hydrostatic pressure difference ρ·g·Δh
//! (the lattice holds no hydrostatic pressure, so a spurious one would show up here); a cylinder of twice the water's
//! density released from rest on a vertical rail starts to sink with a = (m − ρV)·g / (m + m_a), the added mass of a
//! circular cylinder being m_a = ρV (potential flow), so a = g/3. The same released cylinder in a lattice that follows
//! it (the box accelerates with the body: fictitious force −ρ·a on the fluid) must sink the same way.
//!
//! The sinking velocity is lower than (g/3)·t by the viscous history (Basset) force of the Stokes layer that grows on the
//! accelerating cylinder: from the Rayleigh layer at the potential-flow slip velocity 2v·sinθ, the skin friction is
//! 2πμRv/√(πνt) per unit span, and with the pressure share of the displacement effect (half the friction, as for the
//! Basset force of a sphere) F_h = 3πμR∫ a/√(πν(t − τ)) dτ = (6/√π)·√(ν·t)/R × ρπR²·a, i.e. an added-mass factor 1 + h(t),
//! h = 3.39·√(νt)/R = 0.19 at t1 (√(νt1)/R = 0.055, Re = v·D/ν ≈ 170 at t1, so the layer is thin). With a = g/(3 + h(t)),
//! v(t1) = (g/3)·t1·(1 − (2/9)·h(t1)) = −4.1 %. Measured with 20 cells across the radius: −3.9 % (following box −3.1 %);
//! with 10 cells −6.5 % (the bounce-back wall of a coarse body carries some fluid with it, now that the re-placements give
//! the body all the momentum they give the fluid; before, it read −0.2 %, with that momentum missing). Asserted: within
//! 5 % of (g/3)·t1 and not faster than it. Skipped without the FluidX3D helper or an OpenCL device.

use crate::common::*;

const R: f64 = 0.02;
const RHO: f64 = 1000.0;

fn model(follow: bool) -> Project {
    let mut b = B::new("Buoyancy in still water", "");
    let gnd = b.add("ground", "Ground", 0.0, 0.0, &[]);
    let dom = b.add(
        "cfd_domain",
        "Water",
        0.0,
        100.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(480)),
            ("fluid", ch("Custom")),
            ("rho", n(RHO)),
            ("nu", n(3e-5)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("init_flow", Value::Bool(false)),
            ("u_ref", n(0.4)),
            ("frame_px", i(16)),
        ],
    );
    let dom_center = if follow { [-0.1, 0.0] } else { [0.0, 0.0] };
    b.set_geom(dom, rect_asset("Water", dom_center, [0.48, 0.4], 0.0));
    // fixed cylinder (no Chrono body): buoyancy and flow force
    let fixed = b.add("cfd_body", "Fixed", 100.0, 0.0, &[("source", ch("Geometry asset"))]);
    b.set_geom(fixed, circle_asset("Fixed", [-0.12, 0.0], R));
    b.con(fixed, "domain", dom, "objects");
    // two probes 0.2 m apart vertically: the pressure difference includes the hydrostatic part ρ·g·Δh
    let lo = b.add("cfd_probe", "Low", 0.0, 200.0, &[("pos", v3(-0.12, -0.1, 0.0)), ("ref_probe", Value::Text("High".into()))]);
    let hi = b.add("cfd_probe", "High", 100.0, 200.0, &[("pos", v3(-0.12, 0.1, 0.0))]);
    b.con(lo, "domain", dom, "objects");
    b.con(hi, "domain", dom, "objects");
    // released cylinder of twice the water's density on a vertical rail
    let m = 2.0 * RHO * std::f64::consts::PI * R * R;
    let cyl = b.add("body", "Sinker", 200.0, 0.0, &[("mass", n(m)), ("pos", v3(0.1, 0.0, 0.0))]);
    b.set_geom(cyl, cyl_asset("Sinker", [0.0, 0.0, -0.5], [0.0, 0.0, 0.5], R));
    let rail = b.add("prismatic", "Rail", 300.0, 0.0, &[("pos", v3(0.1, 0.0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
    b.con(rail, "A", cyl, "frame");
    b.con(rail, "B", gnd, "frame");
    let flow = b.add("cfd_body", "Sinker flow", 300.0, 100.0, &[("source", ch("Wired body")), ("relax", n(0.6))]);
    b.con(flow, "body", cyl, "frame");
    b.con(flow, "domain", dom, "objects");
    if follow {
        b.con(dom, "follow", cyl, "frame");
    }
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0, -9.81, 0.0];
    p.study.t_end = 0.06;
    p.study.dt = 1e-3;
    p.study.out_dt = 1e-3;
    p
}

#[test]
fn buoyancy_and_added_mass_in_still_water() {
    if omp::cfd::helper::locate("omp-fluidx3d-2d").is_none() || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no FluidX3D helper or no OpenCL device");
        return;
    }
    let v = std::f64::consts::PI * R * R;
    let b_exact = RHO * 9.81 * v;
    // sinking velocity at t1: a·t1 with a = g/3, minus the history force (≈ −4 %, see above)
    let t1 = 0.04;
    let v_exact = -9.81 / 3.0 * t1;
    for follow in [false, true] {
        let r = run(&model(follow), 0);
        let at = |c: &str, n: &str| {
            let y = channel(&r, c, n);
            let k = r.time.iter().position(|t| *t >= t1 - 1e-9).unwrap();
            y[k]
        };
        if !follow {
            let by = last(&r, "Fixed", "buoyancy y");
            assert!(rel(by, b_exact) < 2e-3, "buoyancy {by} N vs ρgV = {b_exact} N");
            let fy = last(&r, "Fixed", "force y").abs().max(last(&r, "Fixed", "force x").abs());
            assert!(fy < 0.02 * b_exact, "flow force {fy} N on a body in still water (buoyancy {b_exact} N)");
            let dp = last(&r, "Low", "pressure difference");
            let dp_exact = RHO * 9.81 * 0.2;
            assert!(rel(dp, dp_exact) < 0.01, "pressure difference {dp} Pa vs ρ·g·Δh = {dp_exact} Pa");
        }
        let vy = at("Sinker", "velocity y");
        // following: the box is not an inertial frame; without the fictitious force on the fluid it sank 50 % too fast
        let tol = 0.05;
        assert!(rel(vy, v_exact) < tol, "follow = {follow}: sinking velocity {vy} m/s at t = {t1} s vs (g/3)·t = {v_exact} m/s");
        // the history force can only slow it down (velocities are negative: downward)
        assert!(vy > 1.005 * v_exact, "follow = {follow}: sinking velocity {vy} m/s faster than (g/3)·t = {v_exact} m/s");
    }
}
