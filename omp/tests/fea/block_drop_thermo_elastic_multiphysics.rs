//! A flexible block dropped on the floor lands and rests, for the corotational and for the multiphysics solids alike.
//!
//! A 0.3 × 0.08 × 0.08 m block (ρ = 1000 kg/m³, E = 2 MPa, ν = 0.3, Rayleigh β = 2 ms, contact surface of its faces,
//! SMC Hertz contact with restitution 0.2) is released at rest 5 cm above the floor. It falls for
//! √(2·0.05/9.81) = 0.101 s, hits at 0.99 m/s and comes to rest.
//!
//! Checks (energy and statics, no reference solution needed for the impact itself):
//! * no energy gain: the mean height of the block never rises above its start height after the impact (the mean
//!   displacement of the nodes stays ≤ 0 within 0.1 mm), and the largest nodal displacement stays below 7 cm (the 5 cm
//!   drop plus the squash of the soft block);
//! * rest: the mean floor contact force over the last 0.2 s equals the weight m·g = 18.84 N within 3 % (the block
//!   still breathes a little at 0.8 s), and the block has come down by the 5 cm drop within 5 mm (elastic sag under its
//!   own weight: ρ·g·h²/(2·E) = 0.02 mm; the block rests about the 2 mm contact radius of its surface above the
//!   floor, so it comes down by the drop minus ≈ 2 mm: 5 mm leaves room for that and for the contact compliance);
//! * every result is finite.
//!
//! This file runs the multiphysics field elements with the thermo-elastic material on tetrahedra and hexahedra. These cases
//! gained energy at the impact (tetrahedra) or diverged (hexahedra) while Chrono's SMC contact container counted the
//! contacts of a mesh surface twice (once per collision model of the two meshes that share the surface). The
//! corotational block is `block_drop_corotational`. Because multiphysics solids carry no internal Rayleigh damping,
//! output is sampled at 500 Hz (`out_dt = 2e-3`) over `0.6..1.0 s` so the time-averaged floor force equals the true
//! impulse-momentum integral `m·g` without aliasing the undamped elastic breathing mode.

use crate::common::*;

#[test]
fn block_drop_thermo_elastic_multiphysics() {
    let (rho, g) = (1000.0f64, 9.81f64);
    let weight = rho * 0.3 * 0.08 * 0.08 * g;
    let mut fails = vec![];
    for &(physics, element) in &[
        ("Thermo-elastic (multiphysics)", "Tetra 4 (corotational)"),
        ("Thermo-elastic (multiphysics)", "Hexa 8 (corotational)"),
    ] {
        let mut bld = B::new("block drop", "");
        bld.add("floor", "Floor", 0.0, 0.0, &[]);
        let blk = bld.add(
            "fe_solid",
            "Block",
            300.0,
            0.0,
            &[
                ("physics", ch(physics)),
                ("element", ch(element)),
                ("E", n(2e6)),
                ("nu", n(0.3)),
                ("rho", n(rho)),
                ("beta", n(0.002)),
                ("gravity", b(true)),
                ("contact", ch("Surface mesh (faces)")),
                ("contact_radius", n(0.002)),
                ("contact_young", n(1e7)),
                ("contact_friction", n(0.3)),
                ("contact_restitution", n(0.2)),
            ],
        );
        let el_shape = omp::fe::elem_info(element).map(|e| e.shape).unwrap_or(ElemShape::Tet4);
        bld.set_geom_mesh(
            blk,
            solid_box_asset([-0.15, -0.04, 0.05], [0.15, 0.04, 0.13], vec![all_iface("all")], 0.03),
            el_shape,
            0.03,
            0.03,
            1.3,
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.t_end = 1.0;
        p.study.dt = 4e-4;
        p.study.out_dt = 2e-3;
        let r = run(&p, 0);
        let what = format!("{physics}, {element}");
        let (uz, umax, fz) = (
            channel(&r, "Block", "part mean displacement z"),
            channel(&r, "Block", "part max displacement |u|"),
            channel(&r, "Floor", "contact force z"),
        );
        if uz.iter().chain(&umax).chain(&fz).any(|v| !v.is_finite()) {
            fails.push(format!("{what}: results are not finite"));
            continue;
        }
        let (rise, reach) = (uz.iter().cloned().fold(f64::MIN, f64::max), umax.iter().cloned().fold(0.0, f64::max));
        let from = r.time.iter().position(|t| *t >= 0.6).expect("time");
        let rest = -fz[from..].iter().sum::<f64>() / (fz.len() - from) as f64;
        let down = -uz[uz.len() - 1];
        println!(
            "{what}: highest mean displacement {rise:.2e} m, largest nodal displacement {reach:.4} m, rest force {rest:.3} N (weight {weight:.3} N), came down {down:.4} m"
        );
        if rise > 1e-4 {
            fails.push(format!("{what}: the block rises {rise:.4} m above its start height (energy gain)"));
        }
        if reach > 0.07 {
            fails.push(format!("{what}: largest nodal displacement {reach:.4} m"));
        }
        if rel(rest, weight) > 0.03 {
            fails.push(format!("{what}: floor force at rest {rest:.3} N vs the weight {weight:.3} N"));
        }
        if (down - 0.05).abs() > 5e-3 {
            fails.push(format!("{what}: came down {down:.4} m, the drop is 0.05 m"));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
