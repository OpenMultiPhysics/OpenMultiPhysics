use crate::prelude::*;
use std::f64::consts::PI;

/// The junction: a ball with one socket per cable branch, at 0, 120 and 240 degrees. The cables start at radius `r`.
fn junction_asset(r: f64) -> GeometryAsset {
    let socket = |deg: f64| {
        let (s, c) = deg.to_radians().sin_cos();
        GeomOp::Cylinder { a: pv3([0.0; 3]), b: pv3([(r + 0.004) * c, (r + 0.004) * s, 0.0]), radius: pnum(0.012) }
    };
    cad_union(
        "Junction",
        vec![
            ("Ball", GeomOp::Sphere { center: pv3([0.0; 3]), radius: pnum(0.84 * r) }),
            ("Socket 1", socket(0.0)),
            ("Socket 2", socket(120.0)),
            ("Socket 3", socket(240.0)),
        ],
    )
}

/// Branched 3-way Y-junction ANCF cable network (`ChElementCableANCF`) supporting a central rigid
/// junction mass under gravity, checking exact static catenary force equilibrium.
///
/// Analytic / physical check (3-fold symmetric elastic catenary network):
/// - Three identical ANCF cable branches arranged at azimuths `0 deg`, `120 deg`, `240 deg` connect
///   pinned upper anchors atop three grounded steel support posts (`R_a = 1.04 m`, `z_a = 1.00 m`)
///   to a central rigid `Junction` with three cable sockets (`r_hub = 0.05 m`, `M_hub = 8.0 kg`, initial elevation
///   `z_0 = 0.50 m`).
/// - Each branch spans horizontal distance `S = R_a - r_hub = 0.99 m` and initial drop `h_0 = 0.50 m`
///   -> unstretched chord length `L = sqrt(S^2 + h_0^2) = 1.1091 m` (8 elements per branch,
///   `d = 14 mm`, `A = 1.5394e-4 m^2`, `E = 12 MPa`, `EA = 1.847 kN`, `rho = 1500 kg/m^3`,
///   `beta = 3.0e-3 s`). A zero-stiffness translational / light rotational `bushing` (`kt = 0`,
///   `ct = 140 N·s/m`, `kr = 1 N·m/rad`, `cr = 0.2 N·m·s/rad`) stabilizes hub spin modes and
///   critically damps vertical transients with zero static equilibrium load.
/// - Under the 8.0 kg central mass and compliant `E = 12 MPa` cable elasticity, the junction sags
///   visibly (~80 mm vertical drop from `z = 0.50 m` to `z_eq ~= 0.42 m`) while vertical anchor
///   reactions balance total system weight `W_total = W_hub + 3 * W_branch = 86.02 N` (`Rz = 28.67 N`
///   per anchor, or `28.51 N` excluding the half-element mass lumped on the fixed pin) and horizontal
///   reactions cancel to zero by 120 deg symmetry.
pub fn build() -> Project {
    let r_anchor: f64 = 1.04;
    let r_hub: f64 = 0.05;
    let z_anchor: f64 = 1.00;
    let z_hub: f64 = 0.50;
    let span: f64 = r_anchor - r_hub;
    let drop0: f64 = z_anchor - z_hub;
    let length = span.hypot(drop0);

    let d_cable = 0.014;
    let e_mod = 1.2e7;
    let rho_cable = 1500.0;
    let m_hub = 8.0;
    let g = 9.81;

    let area = 0.25 * PI * d_cable * d_cable;
    let m_branch = rho_cable * area * length;
    let w_branch = m_branch * g;
    let w_hub = m_hub * g;
    let w_total = w_hub + 3.0 * w_branch;
    let rz_each = w_total / 3.0;
    let ea = e_mod * area;

    // Nonlinear geometric-elastic equilibrium for central drop h_eq:
    //   3 * EA * ((sqrt(S^2 + h^2) - L) / L) * (h / sqrt(S^2 + h^2)) = W_hub + 1.5 * W_branch
    let f_vert_eff = w_hub + 1.5 * w_branch;
    let mut h_eq = drop0 + 0.08;
    for _ in 0..30 {
        let l_cur = span.hypot(h_eq);
        let t_cur = ea * (l_cur - length) / length;
        let res = 3.0 * t_cur * (h_eq / l_cur) - f_vert_eff;
        let d_res = 3.0 * (ea / length) * (1.0 - length * span * span / (l_cur * l_cur * l_cur));
        h_eq -= res / d_res;
    }
    let l_eq = span.hypot(h_eq);
    let dl = l_eq - length;
    let dz = h_eq - drop0;
    let h_tens = (w_hub / 3.0 + 0.5 * w_branch) * (span / h_eq);
    let t_top = h_tens.hypot(rz_each);

    let mut b = B::new(
        "Branched Y-junction ANCF cable network - catenary equilibrium",
        &format!(
            "Three identical 14 mm compliant ANCF cable branches (ChElementCableANCF, L = {length:.3} m, \
             8 elements each, E = 12 MPa, rho = {rho_cable:.0} kg/m^3, beta = 3e-3 s) spaced at 120 deg \
             azimuth connect pinned upper anchors atop three grounded steel support posts (R = {r_anchor:.2} m, \
             z = {z_anchor:.2} m) to a central {m_hub:.1} kg rigid Junction (a ball with three cable sockets at r = {r_hub:.2} m, initial \
             z = {z_hub:.2} m) under gravity, integrated with HHT-alpha. Analytic static catenary equilibrium \
             checks: (1) weight budget W_hub = {w_hub:.3} N + 3*W_branch = {:.3} N -> W_total = {w_total:.3} N; \
             (2) vertical anchor reactions satisfy sum(Anchor_k | reaction Fz) = W_total ({rz_each:.3} N per \
             anchor, or {:.3} N excluding the {:.3} N half-element mass lumped directly on each pin) while \
             horizontal reactions cancel to zero by 3-fold symmetry; (3) elastic elongation ({:.1} mm) visibly \
             drops Junction by {:.1} mm to z_eq ~= {:.3} m with horizontal tension H ~= {h_tens:.2} N and \
             upper-anchor tension T_top = sqrt(H^2 + Rz^2) ~= {t_top:.2} N (matching Anchor1..3 | reaction |F|). \
             The AnchorPost bodies are fixed visuals of the supports: the cable ends are pinned at the post tops by the Anchor supports (which also provide the reaction channels), not by the posts.",
            3.0 * w_branch,
            rz_each - (w_branch / 16.0),
            w_branch / 16.0,
            dl * 1e3,
            dz * 1e3,
            z_hub - dz,
        ),
    );

    let gnd = b.add("ground", "Ground", 600.0, 380.0, &[]);
    let floor = b.add("floor", "Floor", 600.0, 480.0, &[("friction", n(0.6)), ("restitution", n(0.05))]);
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.03], [2.6, 2.6, 0.06], [0.0; 3]));
    // inertia of a solid ball of radius r_hub; the sockets are only drawn
    let j_hub = 0.4 * m_hub * r_hub * r_hub;
    let hub = b.add(
        "body",
        "Junction",
        600.0,
        220.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m_hub)),
            ("inertia", v3(j_hub, j_hub, j_hub)),
            ("pos", v3(0.0, 0.0, z_hub)),
        ],
    );
    b.set_geom(hub, junction_asset(r_hub));
    b.p.comp_mut(hub).unwrap().material = Some("brass_c360".into());
    let damper = b.add(
        "bushing",
        "HubDamper",
        760.0,
        300.0,
        &[
            ("pos", v3(0.0, 0.0, z_hub)),
            ("kt", v3(0.0, 0.0, 0.0)),
            ("ct", v3(140.0, 140.0, 140.0)),
            ("kr", v3(1.0, 1.0, 1.0)),
            ("cr", v3(0.2, 0.2, 0.2)),
        ],
    );
    b.con(damper, "A", gnd, "frame");
    b.con(damper, "B", hub, "frame");

    let ys = [80.0_f32, 220.0_f32, 360.0_f32];
    // the three posts share one CAD part
    let mut post_part = None;
    for (k, &y_map) in ys.iter().enumerate() {
        let phi = (k as f64) * 2.0 * PI / 3.0;
        let (c, s) = (phi.cos(), phi.sin());
        let p_anchor = [r_anchor * c, r_anchor * s, z_anchor];
        let p_hub = [r_hub * c, r_hub * s, z_hub];

        let branch_name = format!("Branch{}", k + 1);
        let anchor_name = format!("Anchor{}", k + 1);

        // Grounded steel support post rising from Floor (z = 0) up to anchor elevation z = 1.00 m
        let post = b.add(
            "body",
            &format!("AnchorPost{}", k + 1),
            -60.0,
            y_map,
            &[("fixed", yes()), ("pos", v3(p_anchor[0], p_anchor[1], 0.0)), ("rot", v3(0.0, 0.0, phi.to_degrees()))],
        );
        b.p.comp_mut(post).unwrap().material = Some("steel_s355".into());
        match post_part {
            Some(id) => b.bind_geom(post, id),
            None => post_part = Some(import_step(&mut b, post, "anchor_post")),
        }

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
                ("beta", n(3.0e-3)),
            ],
        );
        let mut asset = line_asset(vec![p_anchor, p_hub], vec![], length / 8.0);
        asset.name = branch_name;
        b.set_geom(cable, asset);

        let pin = b.add("fixed_support", &anchor_name, 100.0, y_map, &[("crx", no()), ("cry", no()), ("crz", no())]);

        b.con(pin, "to", cable, "end A");
        b.con(cable, "end B", hub, "frame");
    }

    b.note(
        80.0,
        20.0,
        &format!("3-branch symmetric ANCF Y-junction: W_total = {w_total:.2} N -> Rz ~= {:.2} N/anchor, sag ~= {:.0} mm, T_top ~= {t_top:.2} N", rz_each - w_branch / 16.0, dz * 1e3),
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.2;
    s.dt = 1.0e-3;
    s.out_dt = 0.01;
    s.max_iters = 20;
    s.gravity = [0.0, 0.0, -g];
    s.integrator = Integrator::Hht;
    s.solver_qr = true;
    if LinearSolver::PardisoMkl.available() {
        s.solver = Some(LinearSolver::PardisoMkl);
    }
    b.p
}
