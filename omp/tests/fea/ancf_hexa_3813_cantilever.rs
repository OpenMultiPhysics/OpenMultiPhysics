//! ANCF 3813 and 3813_9 brick elements (8 nodes, enhanced assumed strain)
//! in a slender cantilever: tip deflection of a clamped bar under a transverse end load against the Timoshenko beam,
//! δ = P·L³/(3 E I) + P·L/(κ G A) with κ = 5/6 (Timoshenko and Goodier, Theory of Elasticity).
//!
//! Bar L = 1 m, 0.05 × 0.05 m, E = 2 GPa, P = 1 N (linear range: δ = 0.32 mm = 0.03 % of L). The meshes have 20 × 1 × 1
//! and 40 × 2 × 2 bricks.
//! * ν = 0: δ = 0.32048 mm (shear part 0.15 %). The runs agreed within 0.1 % on both meshes; tolerance 0.5 %.
//! * ν = 0.3: G = E / 2.6, δ = 0.32062 mm. The 3D bar is slightly stiffer than the beam, because the clamped section
//!   cannot contract laterally, and a brick element with an enhanced strain field shows 0.65 % / 0.64 % under it at the two
//!   meshes (0.47 % at 80 × 4 × 4); tolerance 1.5 %. A locking element (shear or Poisson locking of a trilinear brick
//!   on a bar of 20 depths) would be several times too stiff, far outside that.

use crate::common::*;

/// Tip deflection (downwards positive) and the lateral tip displacement of the cantilever.
fn tip(element: &str, size: f64, nu: f64) -> (f64, f64) {
    let (l, h, e, p) = (1.0f64, 0.05f64, 2e9f64, 1.0f64);
    let mut bld = B::new("bar", "");
    let bar = bld.add(
        "fe_solid",
        "Bar",
        300.0,
        100.0,
        &[
            ("element", ch(element)),
            ("size", n(size)),
            ("min_size", n(size)),
            ("E", n(e)),
            ("nu", n(nu)),
            ("rho", n(1000.0)),
            ("beta", n(0.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        bar,
        solid_box(
            [0.0, 0.0, 0.0],
            [l, h, h],
            vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0])],
        ),
    );
    bld.fix(bar, "root", 100.0, 100.0);
    let fz = bld.add("force", "TipLoad", 500.0, 100.0, &[("dir", v3(0.0, 0.0, -p))]);
    bld.con(fz, "to", bar, "tip");
    let mut pr = bld.p;
    static_study(&mut pr);
    let r = run(&pr, 0);
    (-last(&r, "Bar", "tip mean displacement z"), last(&r, "Bar", "tip mean displacement y"))
}

#[test]
fn ancf_hexa_3813_cantilever() {
    let (l, h, e, p) = (1.0f64, 0.05f64, 2e9f64, 1.0f64);
    let i_ = h.powi(4) / 12.0;
    for (nu, tol) in [(0.0, 0.005), (0.3, 0.015)] {
        let g = e / (2.0 * (1.0 + nu));
        let exact = p * l.powi(3) / (3.0 * e * i_) + p * l / (5.0 / 6.0 * g * h * h);
        for size in [0.05, 0.025] {
            for (kind, key, element) in [
                ("fe_solid", "element", "Hexa ANCF 3813"),
                ("fe_solid", "element", "Hexa ANCF 3813_9"),
            ] {
                assert_eq!((kind, key), ("fe_solid", "element"));
                let (z, y) = tip(element, size, nu);
                println!(
                    "{element}, ν = {nu}, size {size}: tip deflection {z:.5e} m vs Timoshenko {exact:.5e} m ({:+.3} %), lateral {y:.2e} m",
                    100.0 * (z / exact - 1.0)
                );
                assert_rel_below(
                    z,
                    exact,
                    tol,
                    &format!("{element}, ν = {nu}, size {size}: tip deflection vs Timoshenko"),
                );
                // the load is in the symmetry plane of the bar
                assert_abs_below(
                    y,
                    0.0,
                    1e-4 * z,
                    &format!("{element}: lateral tip displacement for a deflection {z:.3e} m"),
                );
            }
        }
    }
}
