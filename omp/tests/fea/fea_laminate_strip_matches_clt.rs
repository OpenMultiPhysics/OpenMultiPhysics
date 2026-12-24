//! `fe_shell` layup attribute (`materials::parse_layup`, `Sim::fe_shell_laminate_add`): the example `fea_laminate_strip`,
//! a 1 x 0.1 m strip of a [0/90]s AS4/3501-6 laminate (four plies of 0.5 mm, 0 deg along the length) clamped at one end,
//! against classical laminate theory with free lateral edges,
//! delta = P L^3 (D^-1)_11 / (3 b) + P L / (b A_s,xz).
//!
//! Also: the ply-table text equals the stacking notation (same plies, same ABD matrix), and a row with `yield=` carries the
//! yield stress to the ply table.
//!
//! Tolerance 0.5 %: for this slender strip (L/h = 500), transverse shear P L / (b A_s,xz) is < 0.02 %
//! of the bending deflection, and the 50 x 5 Reissner shell mesh reproduces CLT + FSDT within ~0.1 %.

use crate::common::*;
use omp::comp::{LaminateLayup, compute_abd};
use omp::materials::{LAYUP_STRIDE, layup_ply_table, parse_layup};

const LAYUP: &str = "[0/90]s carbon_epoxy 0.5 mm";

#[test]
fn laminate_strip_matches_clt() {
    let pr = demo_id("fea_laminate_strip");
    let strip = pr.components.iter().find(|c| c.name == "Strip").expect("strip");
    assert_eq!(strip.params.get("layup"), Some(&Value::Text(LAYUP.into())));
    let load = pr.components.iter().find(|c| c.name == "TipLoad").expect("tip load");
    let Some(Value::Vec3(f)) = load.params.get("dir") else { panic!("dir") };
    let p = -f[2];

    let layers = parse_layup(LAYUP).unwrap();
    let abd = compute_abd(&LaminateLayup { layers, symmetric: false, offset: 0.0 }).unwrap();
    let (l, bw) = (1.0f64, 0.1f64);
    let exact = p * l.powi(3) * abd.compliance[3][3] / (3.0 * bw) + p * l / (bw * abd.a_s[0][0]);
    assert_abs_below(exact, 0.02, 1e-9, "the example is sized for 20 mm");

    let r = run(&pr, 0);
    let z = -last(&r, "Strip", "tip mean displacement z");
    assert_rel_below(z, exact, 0.005, "tip deflection vs CLT");
}

#[test]
fn layup_text_is_the_stacking_notation() {
    let a = parse_layup(LAYUP).unwrap();
    let b =
        parse_layup("carbon_epoxy 0.5 mm 0\ncarbon_epoxy 0.5 mm 90; carbon_epoxy 0.0005 90\ncarbon_epoxy, 0.0005, 0")
            .unwrap();
    assert_eq!(a.len(), 4);
    assert_eq!(a, b);
    let (abd_a, abd_b) = (
        compute_abd(&LaminateLayup { layers: a.clone(), symmetric: false, offset: 0.0 }).unwrap(),
        compute_abd(&LaminateLayup { layers: b, symmetric: false, offset: 0.0 }).unwrap(),
    );
    assert_eq!(abd_a.abd, abd_b.abd);
    assert_abs_below(abd_a.total_thickness, 2e-3, 1e-15, "abd_a.total_thickness");

    // ply table: [t, ortho, E, nu, Ex, Ey, nuxy, Gxy, Gxz, Gyz, rho, damping, angle, yield, hardening]
    let t = layup_ply_table(&a, 0.0);
    assert_eq!(t.len(), 4 * LAYUP_STRIDE);
    assert_eq!((t[0], t[1], t[4], t[5], t[12]), (0.5e-3, 1.0, 147.0e9, 10.3e9, 0.0));
    assert_eq!(t[LAYUP_STRIDE + 12], 90.0);
    assert_eq!((t[13], t[14]), (0.0, 0.0));

    let y = parse_layup("custom:1e11:1e10:5e9:0.3:1600 1 mm 0 yield=2e8 h=1e9").unwrap();
    let t = layup_ply_table(&y, 0.0);
    assert_eq!((t[2], t[5], t[7], t[13], t[14]), (1e11, 1e10, 5e9, 2e8, 1e9));

    // errors name the row
    assert!(parse_layup("unobtainium 1 mm 0").unwrap_err().contains("unknown ply material"));
    assert!(parse_layup("carbon_epoxy -1 mm 0").unwrap_err().contains("thickness"));
    assert!(parse_layup("carbon_epoxy 1 mm").unwrap_err().contains("angle"));
    assert!(parse_layup("").unwrap().is_empty());
}
