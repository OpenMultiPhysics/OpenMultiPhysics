//! Vector icons of the application, re-exported from [`omp_ui::icons`], plus the desktop
//! embedded CAD kit registration and `omp::library::Physics` icon lookup.

#![allow(dead_code)]

use std::sync::OnceLock;

pub use omp_ui::icons::{
    GEOM, Icon, SIZE, atom, atom_colored, atom_sized, button, kind, label, paint, paint_duotone, selectable, show,
    to_svg_for_kit, tool_button, ui, views,
};

/// Registers every built-in app icon into `solidcraft_embed_ui` under `"omp-<name>"` (once).
pub fn register_all_kit_icons() {
    static REGISTERED: OnceLock<()> = OnceLock::new();
    REGISTERED.get_or_init(|| {
        for set in [ui::ALL, views::ALL] {
            for &ic in set {
                let key = format!("omp-{}", ic.0);
                let _ = solidcraft_embed_ui::register_host_icon(&key, &to_svg_for_kit(ic));
            }
        }
    });
}

/// Icon of a physics type.
pub fn physics(p: omp::library::Physics) -> Icon {
    use omp::library::Physics as Ph;
    match p {
        Ph::Acoustics => Icon("phys_acoustics"),
        Ph::Chemistry => Icon("phys_chemistry"),
        Ph::Electric => Icon("phys_electric"),
        Ph::Cfd => Icon("phys_cfd"),
        Ph::Fluids => Icon("phys_fluids"),
        Ph::Mechanics => Icon("phys_mechanics"),
        Ph::Thermal => Icon("phys_thermal"),
        Ph::Magnetic => Icon("phys_magnetic"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use omp_ui::icons::{comp_mech, comp_phys, draw, pen, with_ops};
    use pen::{Op, Pen};

    fn check_bounds_and_non_degenerate(name: &str, ops: &[Op]) {
        const MIN: f32 = 0.5;
        const MAX: f32 = 23.5;
        assert!(!ops.is_empty(), "{name} draws nothing");
        for (idx, op) in ops.iter().enumerate() {
            match op {
                Op::Path { pts, closed, w } => {
                    assert!(pts.len() >= 2, "{name} op#{idx} has fewer than 2 points");
                    assert!(*w > 0.0 && w.is_finite(), "{name} op#{idx} has invalid stroke width {w}");
                    let hw = 0.5 * w;
                    for (seg, pair) in pts.windows(2).enumerate() {
                        let d = (pair[1][0] - pair[0][0]).hypot(pair[1][1] - pair[0][1]);
                        assert!(d > 1e-4, "{name} op#{idx} seg#{seg} is degenerate ({:?} -> {:?})", pair[0], pair[1]);
                    }
                    if *closed {
                        let first = pts[0];
                        let last = *pts.last().unwrap();
                        let d = (first[0] - last[0]).hypot(first[1] - last[1]);
                        assert!(d > 1e-4, "{name} op#{idx} closed path duplicates start/end ({first:?})");
                    }
                    for pt in pts {
                        assert!(pt[0].is_finite() && pt[1].is_finite(), "{name} op#{idx} has non-finite point {pt:?}");
                        assert!(
                            pt[0] - hw >= MIN && pt[0] + hw <= MAX && pt[1] - hw >= MIN && pt[1] + hw <= MAX,
                            "{name} op#{idx} point {pt:?} (half-w {hw:.2}) exceeds [{MIN}, {MAX}]"
                        );
                    }
                }
                Op::Circle { c, r, w } => {
                    assert!(*r > 1e-4 && r.is_finite(), "{name} op#{idx} has degenerate circle radius {r}");
                    assert!(*w > 0.0 && w.is_finite(), "{name} op#{idx} has invalid stroke width {w}");
                    let pad = r + 0.5 * w;
                    assert!(
                        c[0] - pad >= MIN && c[0] + pad <= MAX && c[1] - pad >= MIN && c[1] + pad <= MAX,
                        "{name} op#{idx} circle center {c:?} r={r} exceeds [{MIN}, {MAX}]"
                    );
                }
                Op::Fill { pts } => {
                    assert!(pts.len() >= 3, "{name} op#{idx} fill has fewer than 3 vertices");
                    let hw = 0.25;
                    for pt in pts {
                        assert!(
                            pt[0].is_finite() && pt[1].is_finite(),
                            "{name} op#{idx} has non-finite fill point {pt:?}"
                        );
                        assert!(
                            pt[0] - hw >= MIN && pt[0] + hw <= MAX && pt[1] - hw >= MIN && pt[1] + hw <= MAX,
                            "{name} op#{idx} fill point {pt:?} exceeds [{MIN}, {MAX}]"
                        );
                    }
                }
                Op::Dot { c, r } => {
                    assert!(*r > 1e-4 && r.is_finite(), "{name} op#{idx} has degenerate dot radius {r}");
                    assert!(
                        c[0] - r >= MIN && c[0] + r <= MAX && c[1] - r >= MIN && c[1] + r <= MAX,
                        "{name} op#{idx} dot center {c:?} r={r} exceeds [{MIN}, {MAX}]"
                    );
                }
            }
        }
    }

    #[test]
    fn all_icons_are_drawn_and_all_kinds_mapped() {
        assert!(ui::ALL.contains(&GEOM), "GEOM missing from ui::ALL");
        assert!(ui::ALL.contains(&ui::PHYS_MAGNETIC), "PHYS_MAGNETIC missing from ui::ALL");

        for set in [ui::ALL, views::ALL, comp_mech::ALL, comp_phys::ALL] {
            for i in set {
                let mut p = Pen::new();
                assert!(
                    ui::draw(i.0, &mut p)
                        || views::draw(i.0, &mut p)
                        || comp_mech::draw(i.0, &mut p)
                        || comp_phys::draw(i.0, &mut p),
                    "{:?} not drawn",
                    i.0
                );
                assert!(!p.ops.is_empty(), "{:?} draws nothing", i.0);
            }
        }
        for table in [comp_mech::BY_KIND, comp_phys::BY_KIND] {
            for (kind_name, icon) in table {
                let mut p = Pen::new();
                assert!(
                    ui::draw(icon.0, &mut p)
                        || views::draw(icon.0, &mut p)
                        || comp_mech::draw(icon.0, &mut p)
                        || comp_phys::draw(icon.0, &mut p),
                    "kind {kind_name} -> {:?} not drawn",
                    icon.0
                );
                assert!(!p.ops.is_empty(), "kind {kind_name} -> {:?} draws nothing", icon.0);
            }
        }
        for d in omp::library::library() {
            assert!(kind(d.kind) != Icon("component"), "component kind {} has no icon", d.kind);
        }
    }

    #[test]
    fn all_icons_within_bounds_and_non_degenerate() {
        for set in [ui::ALL, views::ALL, comp_mech::ALL, comp_phys::ALL] {
            for icon in set {
                let ops = draw(*icon).ops;
                check_bounds_and_non_degenerate(icon.0, &ops);
                with_ops(*icon, |cached| assert_eq!(cached.len(), ops.len(), "cache mismatch for {}", icon.0));
            }
        }
        for table in [comp_mech::BY_KIND, comp_phys::BY_KIND] {
            for (_, icon) in table {
                let ops = draw(*icon).ops;
                check_bounds_and_non_degenerate(icon.0, &ops);
            }
        }
    }
}
