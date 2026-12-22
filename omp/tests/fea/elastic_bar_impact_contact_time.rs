//! Elastic steel bar axial impact against a rigid wall: contact duration and stress-wave plateau.
//!
//! Reference: Graff, K. F., *Wave Motion in Elastic Solids*, Dover, §2.1 (Longitudinal impact of
//! an elastic rod on a rigid boundary).
//!
//! A uniform elastic bar of length $L = 1.0\,\text{m}$, diameter $d = 0.02\,\text{m}$
//! ($A = \pi d^2 / 4 = 3.14159 \times 10^{-4}\,\text{m}^2$), Young's modulus $E = 210\,\text{GPa}$,
//! and density $\rho = 7850\,\text{kg/m}^3$ travels at axial speed $v_0 = 1.0\,\text{m/s}$ into a
//! stationary rigid wall:
//! - Longitudinal bar wave speed: $c = \sqrt{E / \rho} = 5172.19\,\text{m/s}$.
//! - Exact contact duration (compression wave to free rear end and tensile release wave back to
//!   impact face):
//!   $$t_c = \frac{2 L}{c} = 0.38668\,\text{ms}.$$
//! - Exact compressive wave stress behind the wavefront (and wall contact pressure):
//!   $$\sigma = \rho c v_0 = 40.6017\,\text{MPa}, \qquad F_{\text{wall}} = \sigma A = 12.755\,\text{kN}.$$
//! - Exact elastic rebound impulse: $J = \int F_{\text{wall}}\,dt = 2 m v_0 = 4.9323\,\text{N}\cdot\text{s}$.
//!
//! Verified with `fe_line` (`Truss bar`, zero Rayleigh damping, `Node cloud` SMC contact against a
//! stiff rigid floor, HHT time integrator with `SteppingMode::Fixed`) at two mesh/step levels:
//! - Coarse: $N = 40$ elements, $\Delta t = 2\,\mu\text{s}$ ($E_c = 10^{13}\,\text{Pa}$);
//! - Fine: $N = 80$ elements, $\Delta t = 1\,\mu\text{s}$ ($E_c = 10^{14}\,\text{Pa}$).
//!
//! Tolerances: 3 % on contact duration $t_c$ (finite SMC penalty rise/fall ramp + discrete step
//! sampling; observed +1.89 % at $N = 40$, +0.60 % at $N = 80$), 5 % on compressive wave stress
//! (observed +0.03 % on contact stress plateau and -4.0 % on bar-mean von Mises peak due to
//! wavefront dispersion across discrete elements), and 2 % on elastic rebound impulse.

use crate::common::*;
use std::f64::consts::PI;

const L: f64 = 1.0;
const D: f64 = 0.02;
const E_MOD: f64 = 210.0e9;
const RHO: f64 = 7850.0;
const V0: f64 = 1.0;

fn run_bar_impact(ndiv: usize, dt: f64, contact_young: f64) -> (f64, f64, f64, f64) {
    let area = 0.25 * PI * D * D;
    let c = (E_MOD / RHO).sqrt();
    let f_exact = RHO * c * V0 * area;
    let r_c = 0.01;
    let gap = 2.0e-5;

    let mut bld = B::new("Elastic bar rigid wall impact", "");
    bld.add(
        "floor",
        "Wall",
        100.0,
        200.0,
        &[("young", n(contact_young)), ("restitution", n(1.0)), ("friction", n(0.0))],
    );
    let (kind, key, option) = ("fe_line", "contact", "Node cloud");
    let bar = bld.add(
        kind,
        "Bar",
        300.0,
        100.0,
        &[
            ("element", ch("Truss bar")),
            ("size", n(L / ndiv as f64)),
            ("min_size", n(L / ndiv as f64)),
            ("d", n(D)),
            ("E", n(E_MOD)),
            ("rho", n(RHO)),
            ("beta", n(0.0)),
            ("gravity", b(false)),
            ("vel", v3(0.0, 0.0, -V0)),
            (key, ch(option)),
            ("contact_radius", n(r_c)),
            ("contact_young", n(contact_young)),
            ("contact_restitution", n(1.0)),
            ("contact_friction", n(0.0)),
        ],
    );
    bld.set_fe(bar, line(vec![[0.0, 0.0, r_c + gap], [0.0, 0.0, L + r_c + gap]], vec![]));

    let mut prj = bld.p;
    prj.study.kind = StudyKind::Transient;
    prj.study.integrator = Integrator::Hht;
    prj.study.gravity = [0.0; 3];
    prj.study.t_end = 6.0e-4;
    prj.study.dt = dt;
    prj.study.out_dt = dt;
    prj.study.substeps.mode = omp::model::SteppingMode::Fixed;

    let r = run(&prj, 0);
    let fz = channel(&r, "Wall", "contact force z");
    let vm_mean = channel(&r, "Bar", "von Mises stress mean");
    let forces: Vec<f64> = fz.iter().map(|&v| -v).collect();

    // Contact duration: interval where wall compressive force exceeds 5 % of the analytical plateau.
    let active: Vec<f64> =
        r.time.iter().zip(&forces).filter(|&(_, &f)| f > 0.05 * f_exact).map(|(&t, _)| t).collect();
    assert!(active.len() >= 10, "contact window too short ({} samples)", active.len());
    let tc = active[active.len() - 1] - active[0];

    // Plateau compressive stress averaged across the central 60 % of the contact pulse.
    let (t0, t1) = (active[0] + 0.2 * tc, active[active.len() - 1] - 0.2 * tc);
    let plat_samples: Vec<f64> =
        r.time.iter().zip(&forces).filter(|&(&t, _)| t >= t0 && t <= t1).map(|(_, &f)| f).collect();
    let sigma_plat = (plat_samples.iter().sum::<f64>() / plat_samples.len() as f64) / area;

    // Peak bar-average axial stress (occurs at t = L/c when the whole bar is compressed).
    let peak_mean_vm = vm_mean.iter().copied().fold(0.0_f64, f64::max);

    // Total impulse by trapezoidal quadrature.
    let impulse: f64 = r.time.windows(2).zip(forces.windows(2)).map(|(t, f)| 0.5 * (f[0] + f[1]) * (t[1] - t[0])).sum();

    (tc, sigma_plat, peak_mean_vm, impulse)
}

#[test]
fn elastic_bar_impact_contact_time_and_wave_stress() {
    let c = (E_MOD / RHO).sqrt();
    let tc_exact = 2.0 * L / c; // 0.38668 ms
    let sigma_exact = RHO * c * V0; // 40.602 MPa
    let area = 0.25 * PI * D * D;
    let j_exact = 2.0 * (RHO * area * L) * V0;

    let (tc_c, sig_c, vm_c, j_c) = run_bar_impact(40, 2.0e-6, 1.0e13);
    let (tc_f, sig_f, vm_f, j_f) = run_bar_impact(80, 1.0e-6, 1.0e14);

    println!(
        "Bar impact N=40: tc={:.4} ms ({:+.2}%), sigma_plat={:.3} MPa ({:+.2}%), peak_mean_vm={:.3} MPa ({:+.2}%), J={:.4} ({:+.2}%)",
        tc_c * 1e3,
        (tc_c / tc_exact - 1.0) * 100.0,
        sig_c / 1e6,
        (sig_c / sigma_exact - 1.0) * 100.0,
        vm_c / 1e6,
        (vm_c / sigma_exact - 1.0) * 100.0,
        j_c,
        (j_c / j_exact - 1.0) * 100.0
    );
    println!(
        "Bar impact N=80: tc={:.4} ms ({:+.2}%), sigma_plat={:.3} MPa ({:+.2}%), peak_mean_vm={:.3} MPa ({:+.2}%), J={:.4} ({:+.2}%)",
        tc_f * 1e3,
        (tc_f / tc_exact - 1.0) * 100.0,
        sig_f / 1e6,
        (sig_f / sigma_exact - 1.0) * 100.0,
        vm_f / 1e6,
        (vm_f / sigma_exact - 1.0) * 100.0,
        j_f,
        (j_f / j_exact - 1.0) * 100.0
    );

    measure("bar_impact_tc_coarse", tc_c, tc_exact);
    measure("bar_impact_tc_fine", tc_f, tc_exact);
    measure("bar_impact_sigma_fine", sig_f, sigma_exact);
    measure("bar_impact_impulse_fine", j_f, j_exact);
    // Contact duration converges under mesh/step/stiffness refinement within 3 %.
    assert!(rel(tc_f, tc_exact) < rel(tc_c, tc_exact), "contact time error did not decrease on refinement");
    assert!(rel(tc_c, tc_exact) < 0.03, "coarse tc = {:.4} ms vs {:.4} ms", tc_c * 1e3, tc_exact * 1e3);
    assert!(rel(tc_f, tc_exact) < 0.03, "fine tc = {:.4} ms vs {:.4} ms", tc_f * 1e3, tc_exact * 1e3);

    // Compressive wave stress within 5 % (both contact plateau and internal bar-mean stress peak).
    assert!(rel(sig_c, sigma_exact) < 0.05, "coarse sigma_plat = {:.3} MPa vs {:.3} MPa", sig_c / 1e6, sigma_exact / 1e6);
    assert!(rel(sig_f, sigma_exact) < 0.05, "fine sigma_plat = {:.3} MPa vs {:.3} MPa", sig_f / 1e6, sigma_exact / 1e6);
    assert!(rel(vm_f, sigma_exact) < 0.05, "fine bar peak mean stress = {:.3} MPa vs {:.3} MPa", vm_f / 1e6, sigma_exact / 1e6);

    // Elastic rebound momentum balance: impulse J = 2 m v_0 within 2 %.
    assert!(rel(j_c, j_exact) < 0.02, "coarse impulse {j_c:.4} vs {j_exact:.4} N*s");
    assert!(rel(j_f, j_exact) < 0.02, "fine impulse {j_f:.4} vs {j_exact:.4} N*s");
}
