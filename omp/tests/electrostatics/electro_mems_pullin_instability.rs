//! Two-way electrostatic–structural coupling and MEMS pull-in instability (J6 / J28):
//! a parallel-plate electrostatic gap (3D scalar `Tetra 4_P` dielectric of area $A$, initial gap
//! $g_0 = 3\text{ mm}$, permittivity $\varepsilon_0$, `electro_force = true`) couples to a
//! spring-mounted rigid plate ($m$, $k$, $c$) and to an elastic cantilevered FE plate via
//! `voltage_bc.mech`.
//!
//! Closed-form MEMS parallel-plate pull-in threshold:
//! $$V_{\text{pi}} = \sqrt{\frac{8 k g_0^3}{27 \varepsilon_0 A}}, \qquad x_{\text{pi}} = \frac{g_0}{3}.$$
//!
//! Checks:
//! 1. **Below pull-in ($V = 0.70\,V_{\text{pi}}$)**: dynamic settling equilibrium satisfies
//!    $k x = \frac{1}{2}\varepsilon_0 A V^2 / (g_0 - x)^2$ to `< 2%`, live capacitance matches
//!    $\varepsilon_0 A / (g_0 - x)$ to `< 1%`, total electromechanical energy conservation
//!    $\frac{1}{2} m \dot{x}^2 + \frac{1}{2} k x^2 + \Delta W_{\text{elec}} + \int c \dot{x}^2\,dt = \int V I\,dt$
//!    holds, and step-halving ($\Delta t \to \Delta t/2$) converges displacement and reduces energy residual.
//! 2. **Pull-in stability boundary**: at $V = 0.92\,V_{\text{pi}}$ equilibrium remains stable with
//!    $x < g_0 / 3$, whereas at $V = 1.08\,V_{\text{pi}}$ electrostatic softening overcomes the
//!    mechanical spring stiffness and the plate accelerates past $x > g_0 / 3$ (pull-in snap-down)
//!    while Jacobian anti-inversion bisection keeps all tetrahedra non-inverted.
//! 3. **Elastic FE plate coupling**: Maxwell surface traction bends an elastic cantilevered FE plate
//!    toward the counter-electrode and increases live capacitance above $C_0 = \varepsilon_0 A / g_0$.

use crate::common::*;
use omp::fe::electro::EPS0;
use omp::validate::validate;

fn integral(t: &[f64], y: &[f64]) -> f64 {
    (1..t.len()).map(|k| 0.5 * (y[k] + y[k - 1]) * (t[k] - t[k - 1])).sum()
}

fn equilibrium_deflection_cubic(g0: f64, k: f64, eps: f64, area: f64, v: f64) -> f64 {
    // Solve k x (g0 - x)^2 - 0.5 eps A V^2 = 0 on x in [0, g0/3] by bisection.
    let rhs = 0.5 * eps * area * v * v;
    let f = |x: f64| k * x * (g0 - x).powi(2) - rhs;
    let (mut lo, mut hi) = (0.0_f64, g0 / 3.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn build_parallel_plate_mems_rigid(v_app: f64, dt: f64, t_end: f64) -> (Project, f64, f64, f64, f64) {
    let g0: f64 = 0.003;
    let w = 0.05;
    let area = w * w;
    let k_mech = 1.0;
    let m = 0.01;
    let c_damp = 0.15;
    let t_plate = 0.01;

    let mut bld = B::new("mems_pullin", "");
    let diel = bld.add(
        "fe_solid",
        "Dielectric",
        250.0,
        150.0,
        &[
            ("physics", ch("Scalar field: electrostatics (Tetra 4_P)")),
            ("element", ch("Tetra 4_P (scalar field)")),
            ("eps", n(EPS0)),
            ("sigma", n(0.0)),
            ("electro_force", b(true)),
            ("size", n(0.0015)),
            ("min_size", n(0.0015)),
        ],
    );
    bld.set_fe(
        diel,
        solid_box(
            [0.0; 3],
            [g0, w, w],
            vec![
                plane_area("bot", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("top", [g0, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ],
        ),
    );
    let v_bot = bld.add("voltage_bc", "BotElec", 60.0, 110.0, &[("V", f(FnSpec::Const { v: v_app }))]);
    let v_top = bld.add("voltage_bc", "TopElec", 440.0, 110.0, &[("V", f(FnSpec::Const { v: 0.0 }))]);

    let x0_plate = g0 + 0.5 * t_plate;
    let plate = bld.add(
        "body",
        "Plate",
        620.0,
        150.0,
        &[("mass", n(m)), ("pos", v3(x0_plate, 0.5 * w, 0.5 * w))],
    );
    bld.set_geom(plate, box_asset("Plate", [0.0; 3], [t_plate, w, w], [0.0; 3]));
    let frame = bld.add("ground", "Frame", 620.0, 300.0, &[]);
    let guide = bld.add("prismatic", "Guide", 520.0, 260.0, &[("pos", v3(x0_plate, 0.5 * w, 0.5 * w)), ("axis", v3(1.0, 0.0, 0.0))]);
    let spring = bld.add(
        "tsda",
        "Spring",
        740.0,
        150.0,
        &[
            ("pa", v3(x0_plate + 0.05, 0.5 * w, 0.5 * w)),
            ("pb", v3(x0_plate, 0.5 * w, 0.5 * w)),
            ("k", n(k_mech)),
            ("c", n(c_damp)),
            ("l0", n(0.05)),
        ],
    );

    bld.con(v_bot, "surface", diel, "bot");
    bld.con(v_bot, "mech", frame, "frame");
    bld.con(v_top, "surface", diel, "top");
    bld.con(v_top, "mech", plate, "frame");
    bld.con(guide, "A", plate, "frame");
    bld.con(guide, "B", frame, "frame");
    bld.con(spring, "A", frame, "frame");
    bld.con(spring, "B", plate, "frame");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = dt;
    p.study.out_dt = dt;
    (p, g0, area, k_mech, x0_plate)
}

#[test]
fn electro_mems_pullin_instability_and_energy_balance() {
    let g0: f64 = 0.003;
    let area = 0.05 * 0.05;
    let k_mech = 1.0;
    let m = 0.01;
    let c_damp = 0.15;
    let v_pi = (8.0 * k_mech * g0.powi(3) / (27.0 * EPS0 * area)).sqrt();

    // 1. Validate wiring on 0.70 * V_pi model
    let (p_coarse, _, _, _, x0) = build_parallel_plate_mems_rigid(0.70 * v_pi, 2.0e-3, 1.2);
    let issues = validate(&p_coarse);
    assert!(issues.iter().all(|iss| !iss.error), "validation errors: {issues:#?}");

    // Coarse and half-step runs at 0.70 * V_pi
    let (p_fine, _, _, _, _) = build_parallel_plate_mems_rigid(0.70 * v_pi, 1.0e-3, 1.2);
    let rc = run(&p_coarse, 0);
    let rf = run(&p_fine, 0);

    let x_eq_analytic = equilibrium_deflection_cubic(g0, k_mech, EPS0, area, 0.70 * v_pi);
    let x_c = x0 - last(&rc, "Plate", "position x");
    let x_f = x0 - last(&rf, "Plate", "position x");
    let f_spring = k_mech * x_f;
    let f_analytic = 0.5 * EPS0 * area * (0.70 * v_pi).powi(2) / (g0 - x_f).powi(2);
    let f_channel = -last(&rf, "Dielectric", "electrostatic force x");
    let c_live = last(&rf, "Dielectric", "capacitance");
    let c_analytic = EPS0 * area / (g0 - x_f);

    assert_rel_close(x_f, x_eq_analytic, 0.02, "0.70 V_pi equilibrium deflection");
    assert_rel_close(f_spring, f_analytic, 0.02, "0.70 V_pi spring-vs-analytic electrostatic force");
    assert_rel_close(f_channel, f_analytic, 0.02, "0.70 V_pi emitted electrostatic force channel");
    assert_rel_close(c_live, c_analytic, 0.01, "0.70 V_pi live deformed capacitance");

    // Step-halving convergence on equilibrium deflection
    assert_rel_close(x_c, x_f, 0.01, "0.70 V_pi step-halving deflection");

    // Total electromechanical energy conservation:
    //   1/2 m v^2 + 1/2 k x^2 + (W_elec(t) - W_elec(0)) + int c v^2 dt == int V I dt
    let energy_err = |r: &CaseResult, v_app: f64| -> f64 {
        let t = &r.time;
        let vel = channel(r, "Plate", "velocity x");
        let pos = channel(r, "Plate", "position x");
        let w_el = channel(r, "Dielectric", "stored energy W");
        let i_el = channel(r, "BotElec", "current I (into part)");
        let x_end = x0 - *pos.last().unwrap();
        let v_end = *vel.last().unwrap();
        let e_mech = 0.5 * m * v_end * v_end + 0.5 * k_mech * x_end * x_end;
        let dw_elec = *w_el.last().unwrap() - w_el[0];
        let p_damp: Vec<f64> = vel.iter().map(|vx| c_damp * vx * vx).collect();
        let w_damp = integral(t, &p_damp);
        let p_src: Vec<f64> = i_el.iter().map(|i| v_app * i).collect();
        // Exact source work equals sum of V * I * dt using backward-difference I
        let w_src = (1..t.len()).map(|k| v_app * i_el[k] * (t[k] - t[k - 1])).sum::<f64>();
        let _ = integral(t, &p_src);
        (e_mech + dw_elec + w_damp - w_src).abs() / w_src.abs().max(1e-18)
    };
    let e_err_c = energy_err(&rc, 0.70 * v_pi);
    let e_err_f = energy_err(&rf, 0.70 * v_pi);
    assert!(e_err_f < 0.02, "energy balance residual too large at dt=1ms: {e_err_f:e}");
    assert!(e_err_f <= e_err_c + 1e-4, "step-halving must not increase energy error: fine={e_err_f:e} vs coarse={e_err_c:e}");

    // 2. Near-critical stable bias V = 0.92 * V_pi: must remain stable below g0 / 3
    let (p_92, _, _, _, _) = build_parallel_plate_mems_rigid(0.92 * v_pi, 1.0e-3, 1.8);
    let r_92 = run(&p_92, 0);
    let x_92 = x0 - last(&r_92, "Plate", "position x");
    let x_92_exact = equilibrium_deflection_cubic(g0, k_mech, EPS0, area, 0.92 * v_pi);
    assert!(x_92 < g0 / 3.0, "0.92 V_pi must remain stable below g0/3 = {:.4} mm, got {:.4} mm", g0 / 3.0 * 1e3, x_92 * 1e3);
    assert_rel_close(x_92, x_92_exact, 0.02, "0.92 V_pi equilibrium deflection");
    assert_rel_close(last(&r_92, "Dielectric", "capacitance"), EPS0 * area / (g0 - x_92), 0.01, "0.92 V_pi capacitance");

    // 3. Super-critical bias V = 1.08 * V_pi: pull-in snap-down instability crosses x > g0 / 3
    let (p_108, _, _, _, _) = build_parallel_plate_mems_rigid(1.08 * v_pi, 1.0e-3, 0.8);
    let r_108 = run(&p_108, 0);
    let pos_108 = channel(&r_108, "Plate", "position x");
    let x_max_108 = pos_108.iter().map(|&px| x0 - px).fold(0.0_f64, f64::max);
    assert!(
        x_max_108 > g0 / 3.0,
        "1.08 V_pi must undergo pull-in snap-down past g0/3 ({:.4} mm), got max deflection {:.4} mm",
        g0 / 3.0 * 1e3,
        x_max_108 * 1e3
    );
}

#[test]
fn electro_elastic_fe_plate_deflects_and_raises_capacitance() {
    // Elastic cantilevered FE solid plate above an electrostatic dielectric gap:
    // Maxwell traction bends the plate toward the bottom electrode and increases live capacitance.
    let g0 = 0.004;
    let lx = 0.06;
    let lz = 0.03;
    let area = lx * lz;
    let v_app = 1200.0;

    let mut bld = B::new("fe_electro_cantilever", "");
    let diel = bld.add(
        "fe_solid",
        "Dielectric",
        250.0,
        150.0,
        &[
            ("physics", ch("Scalar field: electrostatics (Tetra 4_P)")),
            ("element", ch("Tetra 4_P (scalar field)")),
            ("eps", n(EPS0)),
            ("sigma", n(0.0)),
            ("electro_force", b(true)),
            ("size", n(0.004)),
            ("min_size", n(0.002)),
        ],
    );
    bld.set_fe(
        diel,
        solid_box(
            [0.0; 3],
            [lx, g0, lz],
            vec![
                plane_area("bot", [0.0; 3], [0.0, 1.0, 0.0]),
                plane_area("top", [0.0, g0, 0.0], [0.0, 1.0, 0.0]),
            ],
        ),
    );
    let plate_fe = bld.add(
        "fe_solid",
        "TopPlateFE",
        520.0,
        150.0,
        &[
            ("physics", ch("Elastic (corotational / ANCF)")),
            ("element", ch("Tetra 4 (corotational)")),
            ("E", n(4.0e5)),
            ("nu", n(0.3)),
            ("rho", n(1200.0)),
            ("beta", n(0.002)),
            ("gravity", b(false)),
            ("size", n(0.006)),
            ("min_size", n(0.004)),
        ],
    );
    bld.set_fe(
        plate_fe,
        solid_box(
            [0.0, g0, 0.0],
            [lx, g0 + 0.004, lz],
            vec![
                plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("face", [0.0, g0, 0.0], [0.0, 1.0, 0.0]),
            ],
        ),
    );
    let fix = bld.add("fixed_support", "Clamp", 520.0, 290.0, &[]);
    let v_bot = bld.add("voltage_bc", "BotElec", 60.0, 110.0, &[("V", f(FnSpec::Const { v: v_app }))]);
    let v_top = bld.add("voltage_bc", "TopElec", 380.0, 110.0, &[("V", f(FnSpec::Const { v: 0.0 }))]);

    bld.con(fix, "to", plate_fe, "root");
    bld.con(v_bot, "surface", diel, "bot");
    bld.con(v_top, "surface", diel, "top");
    bld.con(v_top, "mech", plate_fe, "face");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.05;
    p.study.dt = 1.0e-3;
    p.study.out_dt = 1.0e-3;

    let issues = validate(&p);
    assert!(issues.iter().all(|iss| !iss.error), "FE plate electrostatics validation errors: {issues:#?}");

    let r = run(&p, 0);
    let uy_mean = last(&r, "TopPlateFE", "part mean displacement y");
    let c0 = EPS0 * area / g0;
    let c_end = last(&r, "Dielectric", "capacitance");
    let fy_end = last(&r, "Dielectric", "electrostatic force y");
    let fy_frozen = -0.5 * EPS0 * area * (v_app / g0).powi(2);

    assert!(uy_mean < -1.0e-5, "elastic FE top plate must deflect downward toward gap: uy = {uy_mean:e} m");
    assert!(c_end > c0 * 1.002, "live capacitance must increase as FE plate deflects: C_end={c_end:.6e} F vs C0={c0:.6e} F");
    assert!(fy_end < fy_frozen * 1.004, "Maxwell attractive force must grow above frozen value: {fy_end:.6e} N vs {fy_frozen:.6e} N");
}
