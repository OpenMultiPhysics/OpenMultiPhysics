//! The 3D slider-crank engine (cylinder volume and timing taken from a Chrono piston body, gas force applied to the
//! piston and its reaction to the block) reproduces the cylinder pressure of the same engine with the 0D crank
//! kinematics, both at constant speed (a very heavy flywheel).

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

/// The example with a heavy flywheel (constant speed).
fn constant_speed(mut p: Project) -> Project {
    let fw = p.components.iter_mut().find(|c| c.name == "Flywheel").expect("Flywheel");
    fw.params.insert("inertia".into(), Value::Num(50.0));
    p
}

/// The same engine without the Chrono bodies: the piston / block interfaces are open, the cylinder follows the crank shaft.
fn crank_only(mut p: Project) -> Project {
    let mech = ["ground", "body", "revolute", "spherical", "prismatic", "bushing", "shaft_body"];
    let gone: Vec<u32> = p.components.iter().filter(|c| mech.contains(&c.kind.as_str())).map(|c| c.id).collect();
    p.components.retain(|c| !gone.contains(&c.id));
    p.connections.retain(|k| !gone.contains(&k.a.comp) && !gone.contains(&k.b.comp));
    p
}

#[test]
fn piston_body_matches_crank_kinematics() {
    let p3 = constant_speed(demo_id("gas_engine_3d"));
    let p0 = crank_only(p3.clone());
    assert!(p0.components.iter().all(|c| c.kind != "body") && p3.components.iter().any(|c| c.kind == "body"));
    let r3 = run(&p3, 0);
    let r0 = run(&p0, 0);
    let (pk3, pk0) = (metric(&r3, "Cylinder", "peak pressure"), metric(&r0, "Cylinder", "peak pressure"));
    assert!(pk0 > 30.0, "peak pressure {pk0} bar");
    assert!(rel(pk3, pk0) < 0.05, "peak pressure 3D {pk3} vs 0D {pk0} bar");
    let (i3, i0) =
        (metric(&r3, "Cylinder", "IMEP (net, last cycle)"), metric(&r0, "Cylinder", "IMEP (net, last cycle)"));
    assert!(i0 > 5.0 && rel(i3, i0) < 0.05, "IMEP 3D {i3} vs 0D {i0} bar");
    let (a3, a0) =
        (metric(&r3, "Cylinder", "angle of peak pressure"), metric(&r0, "Cylinder", "angle of peak pressure"));
    assert!((a3 - a0).abs() < 3.0, "peak angle 3D {a3} vs 0D {a0}");
    // the piston body drives the volume: the cylinder volume swings between the clearance and clearance + swept volume
    let v = channel(&r3, "Cylinder", "volume");
    let (vmin, vmax) = v.iter().fold((f64::MAX, f64::MIN), |a, x| (a.0.min(*x), a.1.max(*x)));
    let vd = 0.25 * std::f64::consts::PI * 0.086f64.powi(2) * 0.086;
    assert!(rel(vmax - vmin, vd) < 0.05, "swept volume {} vs {vd}", vmax - vmin);
    // the block on its mounts feels the gas force and the inertia of the piston and rod
    let vz = channel(&r3, "Block", "velocity z");
    let vzmax = vz.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    assert!(vzmax > 0.01, "the engine block does not move ({vzmax} m/s)");
}
