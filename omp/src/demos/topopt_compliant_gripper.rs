//! 2D compliant force-inverter / micro-gripper mechanism topology optimization (mutual strain energy adjoint).
#![allow(unused_imports)]
use super::*;
use crate::model::{Project, StudyKind, Value};

/// 2D compliant force-inverter mechanism topology optimization (`topopt_solid_adv`, problem
/// `"Compliant Force Inverter 2D"`) on a `24 x 12` half-symmetry design domain ($V_f = 0.35$,
/// density filter radius $r_{\min} = 1.6$ elements, $\sigma_{\mathrm{allow}} = 220\text{ MPa}$,
/// 30 MMA iterations).
///
/// Analytic & benchmark checks (Sigmund 1997; Bendsøe & Sigmund 2003; Svanberg 1987):
/// - Primal actuator equilibrium $\mathbf{K}\mathbf{u} = \mathbf{f}_{\mathrm{in}}$ with finite
///   input actuator spring $k_{\mathrm{in}}$ and output workpiece spring $k_{\mathrm{out}}$ is
///   paired with the unit-dummy-load adjoint $\mathbf{K}\boldsymbol{\lambda} = \mathbf{l}_{\mathrm{out}}$.
/// - Exact mutual strain-energy sensitivity
///   $\frac{d u_{\mathrm{out}}}{d\bar{\rho}_e} = -\boldsymbol{\lambda}_e^T
///    \frac{\partial \mathbf{K}_e}{\partial \bar{\rho}_e} \mathbf{u}_e$
///   drives MMA to form monolithic flexure hinges and lever arms without separate pinned joints.
/// - Uniform initial density ($x_e = 0.35$) produces non-inverted output motion in the input
///   direction ($u_{\mathrm{out}} > 0$); optimal compliant mechanism synthesis reverses the output
///   port motion ($u_{\mathrm{out}} < 0$, positive force/displacement inversion) while meeting the
///   volume constraint $V_f \le 0.35$.
pub fn build() -> Project {
    let mut b = B::new(
        "Compliant force inverter and micro-gripper topology optimization 2D",
        "2D monolithic compliant force-inverter mechanism topology optimization on a 24x12 \
half-symmetry design domain (target volume fraction V_f = 0.35, filter radius r_min = 1.6 \
elements, sigma_allow = 220 MPa, 30 MMA iterations). Solves primal actuator equilibrium \
K u = f_in with input/output port springs and the dummy-load adjoint K lambda = l_out to maximize \
inverted output displacement (-u_out) via exact mutual strain-energy sensitivities. Analytic check \
(Sigmund 1997; Bendsoe & Sigmund 2003): the uniform initial domain moves forward (u_out > 0), \
whereas the optimized flexure-hinge topology achieves clean motion inversion (u_out < 0) with a \
well-defined compliant lever structure at V_f <= 0.35.",
    );

    b.add(
        "topopt_solid_adv",
        "Compliant_Gripper",
        280.0,
        180.0,
        &[
            ("problem", ch("Compliant Force Inverter 2D")),
            ("nx", i(24)),
            ("ny", i(12)),
            ("vol_frac", n(0.35)),
            ("r_min", n(1.6)),
            ("sigma_allow_mpa", n(220.0)),
            ("max_iter", i(30)),
        ],
    );

    b.note(
        280.0,
        60.0,
        "2D Compliant Force Inverter (24x12, Vf = 0.35, 30 MMA iters): mutual strain-energy adjoint reverses output motion (u_out < 0).",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
