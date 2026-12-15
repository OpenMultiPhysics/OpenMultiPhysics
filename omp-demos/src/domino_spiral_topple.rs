#![allow(unused_imports)]
use super::*;
use omp_core::model::{ContactMethod, FnSpec, Integrator, LinearSolver, Project, StudyKind, Value};

/// 32 rigid rectangular dominoes arranged along one full turn of an Archimedean spiral on a
/// frictional floor, solved with non-smooth contact (ChSystemNSC) and the APGD VI solver.
///
/// Geometry & parameters:
/// - Domino dimensions: thickness h = 8 mm (along spiral tangent), width w = 24 mm, height H = 48 mm
///   (aspect ratio H:w:h = 6:3:1), density rho = 1200 kg/m^3 => m = 11.06 g
/// - Archimedean spiral r(theta) = r0 + b * theta with r0 = 0.068 m, b = 0.0125 m/rad
///   (radial turn pitch 2*pi*b = 78.5 mm > H + w = 72 mm, preventing turn-to-turn collision)
/// - N = 32 dominoes placed at uniform arc-length spacing d_cc = 20 mm = 0.417*H (clear gap
///   s = d_cc - h = 12 mm = 0.25*H; inner-edge gap >= 8.6 mm; total chain arc length S = 31 * 0.020 = 0.620 m)
/// - Friction mu = 0.6 (above the ~0.4 base-slip threshold of van Leeuwen 2010), restitution e = 0.1
/// - Domino 1 is tipped forward about its bottom front edge with omega_0 = 8.0 rad/s (exceeding the
///   minimum static-barrier tipping rate omega_min = sqrt(3*g*(sqrt(H^2+h^2)-H)/(H^2+h^2)) = 2.87 rad/s)
///
/// Analytic reference (Shaw 1978, Am. J. Phys. 46:640; Stronge 1987, Proc. R. Soc. Lond. A 409:199;
/// van Leeuwen 2010, Am. J. Phys. 78:695):
/// - Characteristic gravity-height speed: sqrt(g * H) = 0.6862 m/s
/// - Critical static tipping angle: arctan(h/H) = 9.46 deg; impact tilt angle: arcsin(s/H) = 14.48 deg
/// - Curved-spiral toppling wave speed for d_cc/H = 0.417, h/H = 1/6, mu = 0.6, e = 0.1 (oblique
///   outer-edge impacts along the curved path reduce wave speed ~15-20% below the straight-line limit):
///   v_wave ~ (0.80..1.10) * sqrt(g * H) = 0.55..0.75 m/s
/// - Expected wave transit time across all 32 dominoes (S = 0.620 m): ~0.85..1.15 s (Domino32 onset
///   well before t_end = 1.5 s)
/// - Stability check: downstream dominoes (e.g. Domino32) remain undisturbed at z = 0.024 m with
///   zero premature collapse until the toppling wave arrives.
pub fn build() -> Project {
    let n_dom: usize = 32;
    let (h, w, height) = (0.008_f64, 0.024_f64, 0.048_f64);
    let d_cc = 0.020_f64;
    let (r0, spiral_b) = (0.068_f64, 0.0125_f64);
    let omega0 = 8.0_f64;

    let mut b = B::new(
        "Domino spiral topple - wave propagation on an Archimedean spiral (NSC, APGD)",
        "Thirty-two rigid rectangular dominoes (8 x 24 x 48 mm, rho = 1200 kg/m^3, m = 11.1 g) arranged at \
uniform 20 mm arc-length spacing (0.417*H, clear gap 12 mm, inner-edge gap >= 8.6 mm) along 0.94 turns of \
an Archimedean spiral r(theta) = 0.068 + 0.0125*theta m (radial pitch 78.5 mm > H + w so adjacent turns \
never collide) on a floor with mu = 0.6 and e = 0.1 (non-smooth NSC contact, ChSolverAPGD, dt = 1 ms, \
t_end = 1.5 s). Domino 1 is tipped forward about its front bottom edge at omega_0 = 8.0 rad/s (> tipping \
threshold 2.87 rad/s; critical tilt arctan(h/H) = 9.46 deg, impact tilt arcsin(s/H) = 14.48 deg). Analytic \
checks (Shaw 1978; Stronge 1987; van Leeuwen 2010): characteristic scale sqrt(g*H) = 0.686 m/s; oblique \
curved-spiral impacts give steady toppling wave speed v_wave ~ 0.80..1.10*sqrt(g*H) = 0.55..0.75 m/s and \
total transit across S = 0.620 m in ~0.85..1.15 s; downstream dominoes stay undisturbed at z = 24.0 mm \
(zero premature collapse) until the wave reaches them.",
    );

    let floor = b.add("floor", "Floor", 300.0, 520.0, &[("friction", n(0.6)), ("restitution", n(0.1))]);
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.05], [0.8, 0.8, 0.1], [0.0; 3]));

    let dom_geom = b.add_geom(box_asset("Domino", [0.0; 3], [h, w, height], [0.0; 3]));

    // Place N dominoes at equal arc-length spacing d_cc via 4th-order Runge-Kutta on dtheta/ds = 1/sqrt(r^2 + b^2).
    let mut theta = 0.0_f64;
    let dtheta_ds = |th: f64| 1.0 / (r0 + spiral_b * th).hypot(spiral_b);
    for k in 0..n_dom {
        if k > 0 {
            let sub = 10;
            let ds = d_cc / sub as f64;
            for _ in 0..sub {
                let k1 = dtheta_ds(theta);
                let k2 = dtheta_ds(theta + 0.5 * ds * k1);
                let k3 = dtheta_ds(theta + 0.5 * ds * k2);
                let k4 = dtheta_ds(theta + ds * k3);
                theta += ds * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
            }
        }
        let r = r0 + spiral_b * theta;
        let px = r * theta.cos();
        let py = r * theta.sin();
        // Spiral tangent vector T = (dx/dtheta, dy/dtheta) sets local +x pointing toward the next domino.
        let tx = spiral_b * theta.cos() - r * theta.sin();
        let ty = spiral_b * theta.sin() + r * theta.cos();
        let phi = ty.atan2(tx);
        let phi_deg = phi.to_degrees();

        let mx = 360.0 + (px * 1500.0) as f32;
        let my = 280.0 - (py * 1500.0) as f32;

        let id = if k == 0 {
            // Pure forward rolling about bottom front edge: omega along local +y = (-sin phi, cos phi, 0).
            let wx = -phi.sin() * omega0;
            let wy = phi.cos() * omega0;
            let vx = 0.5 * height * omega0 * phi.cos();
            let vy = 0.5 * height * omega0 * phi.sin();
            let vz = 0.5 * h * omega0;
            b.add(
                "body",
                "Domino1",
                mx,
                my,
                &[
                    ("density", n(1200.0)),
                    ("pos", v3(px, py, 0.5 * height)),
                    ("rot", v3(0.0, 0.0, phi_deg)),
                    ("vel", v3(vx, vy, vz)),
                    ("angvel", v3(wx, wy, 0.0)),
                    ("collide", Value::Bool(true)),
                    ("friction", n(0.6)),
                    ("restitution", n(0.1)),
                ],
            )
        } else {
            b.add(
                "body",
                &format!("Domino{}", k + 1),
                mx,
                my,
                &[
                    ("density", n(1200.0)),
                    ("pos", v3(px, py, 0.5 * height)),
                    ("rot", v3(0.0, 0.0, phi_deg)),
                    ("collide", Value::Bool(true)),
                    ("friction", n(0.6)),
                    ("restitution", n(0.1)),
                ],
            )
        };
        b.bind_geom(id, dom_geom);
    }

    b.add("energy_probe", "Energy", 720.0, 520.0, &[]);

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.contact_method = ContactMethod::Nsc;
    s.solver = Some(LinearSolver::Apgd);
    s.solver_qr = false;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.max_iters = 80;
    s.t_end = 1.5;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    b.p
}
