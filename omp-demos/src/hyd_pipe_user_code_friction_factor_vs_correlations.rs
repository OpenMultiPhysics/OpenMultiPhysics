#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// Friction correlations of a smooth water pipe, including the sandboxed user-code factor: three identical pipes (2 m, 20 mm bore, smooth wall) between a 1.006 bar and a 1.000 bar reservoir
/// (300 K water) carry the flow at which the 600 Pa drop equals the Darcy-Weisbach loss f (L/D) rho v^2/2. The factors are Colebrook-White 1/sqrt(f) = -2 log10(2.51/(Re sqrt(f))),
/// Haaland 1/sqrt(f) = -1.8 log10(6.9/Re) (smooth wall) and the user-code module builtin:physics, whose omp_friction returns the Blasius factor f = 0.3164 Re^(-1/4) for turbulent flow.
pub fn build() -> Project {
    let mut b = B::new(
        "Pipe friction factor from user code - Colebrook-White, Haaland and the omp_friction module (analytic flow)",
        concat!(
            "Three identical smooth pipes (2 m, 20 mm bore, zero roughness) run in parallel between a 1.006 bar and a 1.000 bar water reservoir (300 K, 0.6 kPa drop): 'Colebrook' uses the Colebrook-White friction factor, 'Haaland' the Haaland explicit formula, and 'User code' has Friction = 'User code (omp_friction)' with the built-in module 'builtin:physics' (64/Re laminar, Blasius turbulent); a WebAssembly or WAT module of your own is selected through the Friction module path instead.
",
            "Analytic check (Darcy-Weisbach, steady flow): 600 Pa = f (L/D) rho v^2/2 with rho = 996.5 kg/m^3, nu = 8.57e-7 m^2/s, so Re = 23 338 v. Solving for v gives 0.6603 m/s (12.447 L/min) with Colebrook (f = 0.0276 at Re = 15 410; simulated 12.4466 L/min), 0.6617 m/s (12.472 L/min) with Haaland (f = 0.0275; simulated 12.4720 L/min) and 0.6499 m/s (12.250 L/min) with Blasius (f = 0.0285 at Re = 15 167; simulated 12.2499 L/min), all within 0.01 %. The Blasius module gives 1.6 % less flow than Colebrook-White since its factor is 3 % higher at this Reynolds number, which is why Blasius is limited to Re < 1e5 smooth pipes (Blasius 1913; White, Fluid Mechanics).",
        ),
    );
    let inlet = b.add(
        "hyd_ambient",
        "Inlet",
        0.0,
        100.0,
        &[
            ("fluid", ch("Water")),
            ("p", fc(1.006)),
            ("T", fc(300.0)),
        ],
    );
    let outlet = b.add(
        "hyd_ambient",
        "Outlet",
        700.0,
        100.0,
        &[
            ("fluid", ch("Water")),
            ("p", fc(1.0)),
            ("T", fc(300.0)),
        ],
    );
    let colebrook = b.add(
        "hyd_pipe",
        "Colebrook",
        350.0,
        0.0,
        &[
            ("corr", ch("Colebrook–White")),
            ("len", n(2.0)),
            ("d", n(20.0)),
            ("rough", n(0.0)),
            ("T0", n(300.0)),
        ],
    );
    let haaland = b.add(
        "hyd_pipe",
        "Haaland",
        350.0,
        100.0,
        &[
            ("corr", ch("Haaland")),
            ("len", n(2.0)),
            ("d", n(20.0)),
            ("rough", n(0.0)),
            ("T0", n(300.0)),
        ],
    );
    let user_code = b.add(
        "hyd_pipe",
        "User code",
        350.0,
        200.0,
        &[
            ("corr", ch("User code (omp_friction)")),
            ("friction_module", ch("builtin:physics")),
            ("len", n(2.0)),
            ("d", n(20.0)),
            ("rough", n(0.0)),
            ("T0", n(300.0)),
        ],
    );
    b.con(inlet, "node", colebrook, "in");
    b.con(colebrook, "out", outlet, "node");
    b.con(inlet, "node", haaland, "in");
    b.con(haaland, "out", outlet, "node");
    b.con(inlet, "node", user_code, "in");
    b.con(user_code, "out", outlet, "node");
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 10.0;
s.dt = 0.05;
s.out_dt = 1.0;
    b.p
}
