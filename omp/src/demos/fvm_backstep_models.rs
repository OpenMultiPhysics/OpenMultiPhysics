#![allow(unused_imports)]
use super::*;
use crate::model::{Project, StudyKind, Value};

/// Turbulence-model comparison on the backward-facing step of Driver & Seegmiller (1985): three
/// `fvm_flow_2d` components with the same mesh and inlet, solved with k-ω SST, 6-parameter GEKO
/// (default coefficients C_SEP = 1.75, C_NW = 0.5, C_MIX = 0.3, C_JET = 0.9, C_CORNER = 1.0,
/// C_CURV = 1.0) and the SSG/LRR-ω Reynolds-stress model.
///
/// Reference: measured reattachment 6.26 ± 0.10 h at Re_h = 37 400 (AIAA J. 23(2):163–171). SST on this
/// 3 170-cell mesh: 6.5 h (prototype). GEKO and the Reynolds-stress model are checked by the validation
/// tests `fvm_backward_step_geko` (band 5.4–7.4 h) and `fvm_backward_step_rsm` (5.0–7.5 h).
pub fn build() -> Project {
    let mut b = B::new(
        "Backward-facing step - k-omega SST, GEKO and Reynolds-stress model compared (Driver & Seegmiller)",
        "Air at 44.2 m/s over a 12.7 mm step (Driver & Seegmiller 1985, Re_h = 37 400, expansion ratio 9/8), solved three times on the same \
3 170-cell finite-volume mesh: k-omega SST, GEKO (generalised k-omega with 6 tunable parameters: C_SEP = 1.75 [0.7..2.5], C_NW = 0.5 [-2..2], \
C_MIX = 0.3 [0..1], C_JET = 0.9 [0..1], QCR2000 corner stress C_CORNER = 1.0 [0..1.5], and Smirnov-Menter curvature C_CURV = 1.0 [0..1.5]) and the SSG/LRR-omega \
Reynolds-stress model (six stress equations). Check: each component reports the metric 'reattachment length x_r / h' (measured 6.26 +- 0.10; \
SST about 6.5 on this mesh); compare the 'wall shear stress tau_x along the bottom wall' curves. The Reynolds-stress step uses the velocity under-relaxation 0.5 (0.7 for the other two). The Reynolds-stress model also stores the \
stress fields u'u', v'v', w'w' and u'v' (anisotropic normal stresses, where linear eddy-viscosity models give 2k/3 for all three). \
Tune C_SEP (0.7 ... 2.5) to shift separation and reattachment (larger values separate earlier and reattach later), C_NW (-2 ... 2) for near-wall heat/shear, \
C_MIX (0 ... 1) and C_JET (0 ... 1) for free shear and jets, C_CORNER (0 ... 1.5) for QCR2000 normal-stress anisotropy / corner vortices, and C_CURV (0 ... 1.5) for streamline curvature.",
    );
    let params = |model: &str| -> Vec<(&'static str, Value)> {
        vec![
            ("shape", ch("Backward-facing step")),
            ("step_h", n(0.0127)),
            ("chan_h", n(0.1143)),
            ("l_up", n(0.0508)),
            ("l_down", n(0.381)),
            ("n_step", i(15)),
            ("rho", n(1.2)),
            ("mu", n(1.2 * 44.2 * 0.0127 / 37400.0)),
            ("turbulence", ch(model)),
            ("wall_treat", ch("Automatic (wall functions)")),
            ("u_in", n(44.2)),
            ("profile", ch("Power law 1/7 (turbulent)")),
            ("delta_in", n(0.01905)),
            ("tu", n(0.02)),
            ("l_turb", n(0.00127)),
            ("p_out", n(0.0)),
            ("alpha_u", n(0.7)),
            ("max_iter", i(5000)),
            ("tol", n(1e-5)),
            ("probe", v3(0.0508, 0.00635, 0.0)),
            ("profile_x", n(0.0508)),
        ]
    };
    b.add("fvm_flow_2d", "Step SST", 120.0, 160.0, &params("k-ω SST"));
    b.add("fvm_flow_2d", "Step GEKO", 320.0, 160.0, &params("GEKO (generalised k-ω)"));
    // the explicit Reynolds-stress force needs a lower velocity under-relaxation to converge (0.7 settles on a
    // bounded residual plateau)
    let mut rsm = params("Reynolds stress (SSG/LRR-ω)");
    for (k, v) in rsm.iter_mut() {
        if *k == "alpha_u" {
            *v = n(0.5);
        }
    }
    b.add("fvm_flow_2d", "Step RSM", 520.0, 160.0, &rsm);
    b.note(320.0, 60.0, "Same mesh and inlet; compare x_r / h of the three models with the measured 6.26.");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
