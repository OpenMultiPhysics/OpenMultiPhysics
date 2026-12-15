#![allow(unused_imports)]
use super::*;
use omp_core::comp::{LaminateLayup, compute_abd};
use omp_core::fe::ElemShape;
use omp_core::geom::GeomOp;
use omp_core::materials::{layup_thickness, parse_layup};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// Ply table of the strip: bottom to top, 0° along the length of the strip.
pub const LAYUP: &str = "[0/90]s carbon_epoxy 0.5 mm";
pub const LENGTH: f64 = 1.0;
pub const WIDTH: f64 = 0.1;
pub const TIP_DEFLECTION: f64 = 0.02;

/// Tip load [N] that gives the classical-laminate-theory deflection [`TIP_DEFLECTION`] and the CLT deflection of the
/// strip for a tip load `p`: bending with the free-edge flexural compliance (D⁻¹)₁₁ plus the transverse shear of the
/// laminate, δ = P L³ (D⁻¹)₁₁ / (3 b) + P L / (b A_s,xz).
pub fn clt_tip_deflection(p: f64) -> Result<f64, String> {
    let layers = parse_layup(LAYUP)?;
    let abd = compute_abd(&LaminateLayup { layers, symmetric: false, offset: 0.0 })?;
    Ok(p * LENGTH.powi(3) * abd.compliance[3][3] / (3.0 * WIDTH) + p * LENGTH / (WIDTH * abd.a_s[0][0]))
}

pub fn build() -> Project {
    // load for a tip deflection of 20 mm: the deflection is linear in the load
    let d1 = clt_tip_deflection(1.0).expect("CLT of the layup");
    let p = TIP_DEFLECTION / d1;
    let h = layup_thickness(&parse_layup(LAYUP).expect("layup"));
    let mut b = B::new(
        "Carbon/epoxy laminate strip (CLT check)",
        &format!(
            "A 1 × 0.1 m strip of a [0/90]s carbon/epoxy laminate (AS4/3501-6, four plies of 0.5 mm, 0° along the length, h = {:.1} mm) clamped at x = 0 (Reissner shell, layup attribute) with a tip load of {p:.4} N in -z. \
             Check: classical laminate theory (compute_abd of comp.rs) with free lateral edges, δ = P L³ (D⁻¹)₁₁ / (3 b) + P L / (b A_s,xz), gives {:.1} mm at this load; \
             the shell's tip displacement (50 × 5 Quad4 mesh, 5 elements across the width) is 19.99 mm, within 0.1 % (see the test fea_laminate_strip_matches_clt).",
            h * 1e3,
            TIP_DEFLECTION * 1e3
        ),
    );
    let sh = b.add("fe_shell", "Strip", 340.0, 200.0, &[("element", ch("Reissner shell (4-node)")), ("t", n(h)), ("layup", Value::Text(LAYUP.into())), ("gravity", Value::Bool(false))]);
    b.set_geom_mesh(
        sh,
        shell_asset(
            vec![geom_union(GeomOp::Rect { center: pv2([0.5 * LENGTH, 0.5 * WIDTH]), size: pv2([LENGTH, WIDTH]), angle_deg: pnum(0.0) })],
            vec![plane_iface("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_iface("tip", [LENGTH, 0.0, 0.0], [1.0, 0.0, 0.0])],
            0.02,
        ),
        ElemShape::Quad4,
        0.02,
        0.02,
        1.0,
    );
    b.fix(sh, "root", 120.0, 200.0);
    let f = b.add("force", "TipLoad", 560.0, 200.0, &[("dir", v3(0.0, 0.0, -p))]);
    b.con(f, "to", sh, "tip");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = false;
    s.gravity = [0.0; 3];
    b.p
}
