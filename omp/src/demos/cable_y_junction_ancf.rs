#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Integrator, LinearSolver, Project, StudyKind, Value};
use std::f64::consts::PI;

/// Branched 3-way Y-junction ANCF cable network (`ChElementCableANCF`) supporting a central rigid
/// junction mass under gravity, checking exact static catenary force equilibrium.
///
/// Analytic / physical check (3-fold symmetric elastic catenary network):
/// - Three identical ANCF cable branches arranged at azimuths `0 deg`, `120 deg`, `240 deg` connect
///   pinned upper anchors at radius `R_a = 1.04 m`, elevation `z_a = 1.00 m` to a central rigid
///   `Junction` sphere (`r_hub = 0.04 m`, `M_hub = 3.0 kg`, initial elevation `z_0 = 0.50 m`).
/// - Each branch spans horizontal distance `S = R_a - r_hub = 1.00 m` and initial drop `h_0 = 0.50 m`
///   -> unstretched chord length `L = sqrt(S^2 + h_0^2) = 1.118034 m` (8 elements per branch,
///   `d = 14 mm`, `A = 1.5394e-4 m^2`, `E = 200 MPa`, `EA = 30.788 kN`, `rho = 1500 kg/m^3`,
///   `beta = 2.0e-3 s`). A zero-stiffness translational / light rotational `bushing` (`kt = 0`,
///   `ct = 120 N·s/m`, `kr = 1 N·m/rad`, `cr = 0.2 N·m·s/rad`) stabilizes the hub spin modes and
///   critically damps vertical transients with zero static equilibrium load.
/// - Mass & weight budget (`g = 9.81 m/s^2`):
///   - One cable branch: `m_c = rho * A * L = 0.2582 kg`, `W_c = 2.533 N`.
///   - All 3 branches: `3 * m_c = 0.7745 kg`, `3 * W_c = 7.598 N`.
///   - Central hub: `M_hub = 3.000 kg`, `W_hub = 29.430 N`.
///   - Total system weight: `W_total = W_hub + 3 * W_c = 37.028 N`.
/// - Static equilibrium:
///   - Vertical anchor reactions sum to total weight: each anchor carries `R_z = W_total / 3 = 12.343 N`
///     (reported FE nodal support reaction excludes the half-element mass lumped directly on the
///     fixed pin, `m_c / 16 * g = 0.158 N`, giving `Anchor_k | reaction Fz ~= 12.184 N` and sum
///     `~= 36.55 N`).
///   - Horizontal reactions cancel identically by 120 deg symmetry (`sum Fx = sum Fy = 0`).
///   - Elastic elongation `Delta L ~= 0.9 mm` lowers `Junction` from `z = 0.500 m` to `z_eq ~= 0.498 m`,
///     with horizontal tension `H ~= (W_hub/3 + W_c/2) * (S / h_eq) ~= 22.07 N` and upper-anchor
///     cable tension `T_top = sqrt(H^2 + R_z^2) ~= 25.29 N` (verified directly against
///     `Anchor1..3 | reaction |F|`, the total pin reaction magnitude `sqrt(Fx^2 + Fy^2 + Fz^2)`).
pub fn build() -> Project {
    let r_anchor: f64 = 1.04;
    let r_hub: f64 = 0.04;
    let z_anchor: f64 = 1.00;
    let z_hub: f64 = 0.50;
    let span: f64 = r_anchor - r_hub;
    let drop0: f64 = z_anchor - z_hub;
    let length = span.hypot(drop0);

    let d_cable = 0.014;
    let e_mod = 2.0e8;
    let rho_cable = 1500.0;
    let m_hub = 3.0;
    let g = 9.81;

    let area = 0.25 * PI * d_cable * d_cable;
    let m_branch = rho_cable * area * length;
    let w_branch = m_branch * g;
    let w_hub = m_hub * g;
    let w_total = w_hub + 3.0 * w_branch;
    let rz_each = w_total / 3.0;
    let ea = e_mod * area;
    let sin_a = drop0 / length;
    let t_approx = (w_hub / 3.0 + 0.5 * w_branch) / sin_a;
    let dl = t_approx * length / ea;
    let dz = dl / sin_a;
    let h_eq = drop0 + dz;
    let h_tens = (w_hub / 3.0 + 0.5 * w_branch) * (span / h_eq);
    let t_top = h_tens.hypot(rz_each);

    let mut b = B::new(
        "Branched Y-junction ANCF cable network - catenary equilibrium",
        &format!(
            "Three identical 14 mm ANCF cable branches (ChElementCableANCF, L = {length:.3} m, 8 elements \
             each, E = 200 MPa, rho = {rho_cable:.0} kg/m^3, beta = 2e-3 s) spaced at 120 deg azimuth \
             connect pinned upper anchors at radius R = {r_anchor:.2} m, z = {z_anchor:.2} m to a central \
             {m_hub:.1} kg rigid Junction sphere (r = {r_hub:.2} m, initial z = {z_hub:.2} m) under gravity. \
             Analytic static catenary equilibrium checks: (1) weight budget W_hub = {w_hub:.3} N + \
             3*W_branch = {:.3} N -> W_total = {w_total:.3} N; (2) vertical anchor reactions satisfy \
             sum(Anchor_k | reaction Fz) = W_total ({rz_each:.3} N per anchor, or {:.3} N excluding the \
             0.158 N half-element mass lumped directly on each pin) while horizontal reactions cancel to \
             zero by 3-fold symmetry; (3) elastic stretch (~{:.1} mm) settles Junction to z_eq ~= {:.3} m \
             with horizontal tension H ~= {h_tens:.2} N and upper-anchor cable tension T_top = sqrt(H^2 + Rz^2) \
             ~= {t_top:.2} N (verified directly against Anchor1..3 | reaction |F|).",
            3.0 * w_branch,
            rz_each - (w_branch / 16.0),
            dl * 1e3,
            z_hub - dz,
        ),
    );

    let gnd = b.add("ground", "Ground", 600.0, 380.0, &[]);
    let hub = b.add(
        "body",
        "Junction",
        600.0,
        220.0,
        &[("mass", n(m_hub)), ("pos", v3(0.0, 0.0, z_hub))],
    );
    b.set_geom(hub, sphere_asset("Junction", [0.0; 3], r_hub));
    let damper = b.add(
        "bushing",
        "HubDamper",
        760.0,
        300.0,
        &[
            ("pos", v3(0.0, 0.0, z_hub)),
            ("kt", v3(0.0, 0.0, 0.0)),
            ("ct", v3(120.0, 120.0, 120.0)),
            ("kr", v3(1.0, 1.0, 1.0)),
            ("cr", v3(0.2, 0.2, 0.2)),
        ],
    );
    b.con(damper, "A", gnd, "frame");
    b.con(damper, "B", hub, "frame");

    let ys = [80.0_f32, 220.0_f32, 360.0_f32];
    for (k, &y_map) in ys.iter().enumerate() {
        let phi = (k as f64) * 2.0 * PI / 3.0;
        let (c, s) = (phi.cos(), phi.sin());
        let p_anchor = [r_anchor * c, r_anchor * s, z_anchor];
        let p_hub = [r_hub * c, r_hub * s, z_hub];

        let branch_name = format!("Branch{}", k + 1);
        let anchor_name = format!("Anchor{}", k + 1);

        let cable = b.add(
            "fe_line",
            &branch_name,
            340.0,
            y_map,
            &[
                ("element", ch("ANCF cable")),
                ("d", n(d_cable)),
                ("E", n(e_mod)),
                ("rho", n(rho_cable)),
                ("beta", n(2.0e-3)),
            ],
        );
        let mut asset = line_asset(vec![p_anchor, p_hub], vec![], length / 8.0);
        asset.name = branch_name;
        b.set_geom(cable, asset);

        let pin = b.add(
            "fixed_support",
            &anchor_name,
            100.0,
            y_map,
            &[("crx", no()), ("cry", no()), ("crz", no())],
        );

        b.con(pin, "to", cable, "end A");
        b.con(cable, "end B", hub, "frame");
    }

    b.note(
        80.0,
        20.0,
        "3-branch symmetric ANCF Y-junction: W_hub (29.43 N) + 3*W_cable (7.60 N) = 37.03 N -> Rz ~= 12.18 N/anchor, T_top ~= 25.29 N",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.0;
    s.dt = 1.0e-3;
    s.out_dt = 0.01;
    s.max_iters = 20;
    s.gravity = [0.0, 0.0, -g];
    s.integrator = Integrator::EulerImplicitLinearized;
    s.solver_qr = true;
    if LinearSolver::PardisoMkl.available() {
        s.solver = Some(LinearSolver::PardisoMkl);
    }
    b.p
}
