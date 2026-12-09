#![allow(unused_imports)]
use super::*;
use crate::model::{Project, StudyKind, Value};

/// Turbulent backward-facing step of Driver & Seegmiller (1985) with the native finite-volume flow
/// solver (`fvm_flow_2d`, steady SIMPLEC, k-ω SST, automatic wall treatment, 3 170 cells).
///
/// Reference: Driver & Seegmiller (1985), AIAA J. 23(2):163–171: step h = 12.7 mm, Re_h = 37 400,
/// expansion ratio 9/8, measured reattachment 6.26 ± 0.10 h. Prototype of this setup: 6.52 h (k-ω SST
/// results in the literature: 6.2–6.6 h), converged (residuals 1e-5) after about 360 iterations, 2 s.
pub fn build() -> Project {
    let mut b = B::new(
        "Backward-facing step - turbulent reattachment with k-omega SST (Driver & Seegmiller)",
        "Air (rho = 1.2 kg/m^3, mu = 1.8e-5 Pa s) at 44.2 m/s over a 12.7 mm step in a channel 9 step heights high downstream \
(Driver & Seegmiller 1985, Re_h = 37 400): steady RANS with the k-omega SST model and automatic wall treatment on 3 170 finite \
volumes (Flow 2D, backward-facing step). 1/7 power-law inlet profile with a 19 mm boundary layer 4 h upstream, 2 % turbulence \
intensity. Check: the metric 'reattachment length x_r / h' is about 6.5 (measured 6.26 +- 0.10; k-omega SST typically predicts \
6.2-6.6); the curve 'wall shear stress tau_x along the bottom wall' is negative in the recirculation zone behind the step and \
changes sign there. Converges in about 360 SIMPLEC iterations. Raise 'Cells across the step' to 30 (12 700 cells, about 1 060 iterations, \
35 s, x_r about 6.7 h) for the mesh study.",
    );
    b.add(
        "fvm_flow_2d",
        "Step",
        200.0,
        160.0,
        &[
            ("shape", ch("Backward-facing step")),
            ("step_h", n(0.0127)),
            ("chan_h", n(0.1143)),
            ("l_up", n(0.0508)),
            ("l_down", n(0.381)),
            ("n_step", i(15)),
            ("rho", n(1.2)),
            ("mu", n(1.2 * 44.2 * 0.0127 / 37400.0)),
            ("turbulence", ch("k-ω SST")),
            ("wall_treat", ch("Automatic (wall functions)")),
            ("u_in", n(44.2)),
            ("profile", ch("Power law 1/7 (turbulent)")),
            ("delta_in", n(0.01905)),
            ("tu", n(0.02)),
            ("l_turb", n(0.00127)),
            ("p_out", n(0.0)),
            ("alpha_u", n(0.7)),
            ("max_iter", i(3000)),
            ("tol", n(1e-5)),
            ("probe", v3(0.0508, 0.00635, 0.0)),
            ("profile_x", n(0.0508)),
        ],
    );
    b.note(200.0, 60.0, "Re_h = 37 400, expansion 9/8. Reattachment about 6.5 h (measured 6.26 h).");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
