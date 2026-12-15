#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Two identical water pipes (2 m, 20 mm bore, 12 subvolumes) with an isothermal 305 K wall and 300 K inlet water, driven by the same
/// 6 mbar: the film coefficient of 'Gnielinski' is the built-in Nusselt correlation, the film coefficient of 'DittusBoelter' comes
/// from the user-code module `builtin:physics` (`omp_htc`: h = 0.023 Re^0.8 Pr^0.4 k/D).
///
/// Analytic check: N equal cells in series with an isothermal wall give `T_out = T_w − (T_w − T_in)/(1 + a/N)^N`, `a = h π D L/(ṁ c_p)`
/// (NTU of the pipe, the exponential limit `exp(−a)` for N → ∞); the heat from the wall is `ṁ c_p (T_out − T_in)`.
pub fn build() -> Project {
    let mut b = B::new(
        "Pipe heat transfer - built-in Gnielinski vs user-code Dittus-Boelter film coefficient",
        "Two identical water pipes (2 m, 20 mm bore, 15 µm roughness, 12 subvolumes) between a 1.006 bar and a 1 bar reservoir (300 K) pass about 0.202 kg/s (12.15 L/min, 0.644 m/s, Re ≈ 15 100, Pr ≈ 5.8: the 600 Pa drop equals f·L/D·ρv²/2 with the Colebrook factor f = 0.029 at ε/D = 7.5·10⁻⁴) through a wall held at 305 K. \
         'Gnielinski' uses the built-in Nusselt number of the pipe (3.66 laminar, Gnielinski turbulent). 'DittusBoelter' takes the film coefficient from a sandboxed user-code module: Film coefficient = 'User code (omp_htc)', Heat transfer module = builtin:physics, which returns h = 0.023 Re^0.8 Pr^0.4 k/D (the module is called with [Re, Pr, k, D, L/D, μ_bulk/μ_wall]; write your own as WAT or WebAssembly and give its path). \
         Friction is the same in both pipes, so both carry the same flow and only h differs. \
         Analytic check: N equal cells in series against an isothermal wall give T_out = T_w − (T_w − T_in)/(1 + a/N)^N with N = 12 and a = h π D L/(ṁ c_p), and the wall heat flow is ṁ c_p (T_out − T_in). With h from Gnielinski (Nu ≈ 108, h ≈ 3.3 kW/(m²·K), water properties at 301 K): a ≈ 0.50, T_out ≈ 301.9 K, heat from the wall 1.62 kW (formula 1620 W, measured on the built-in pipe: 1623 W). With Dittus-Boelter (Nu = 0.023 Re^0.8 Pr^0.4 ≈ 103, h ≈ 3.2 kW/(m²·K), 5 % below Gnielinski here): a ≈ 0.47, T_out ≈ 301.85 K, heat from the wall 1.56 kW (formula 1560 W, measured on the user-code pipe: 1562 W), i.e. the two pipes differ by the Gnielinski / Dittus-Boelter ratio of h (about 4 % in heat flow, since the heat grows less than in proportion to h).",
    );
    let wall = 305.0;
    let t_in = 300.0;
    for (k, (suffix, user)) in [("Gnielinski", false), ("DittusBoelter", true)].into_iter().enumerate() {
        let y = 220.0 * k as f32;
        let inlet = b.add("hyd_ambient", &format!("Inlet{suffix}"), 0.0, y, &[("fluid", ch("Water")), ("p", f(FnSpec::Const { v: 1.006 })), ("T", f(FnSpec::Const { v: t_in }))]);
        let mut params: Vec<(&str, Value)> = vec![("len", n(2.0)), ("d", n(20.0)), ("rough", n(15.0)), ("nsub", i(12)), ("T0", n(t_in))];
        if user {
            params.push(("htc_model", ch("User code (omp_htc)")));
            params.push(("htc_module", Value::Text("builtin:physics".into())));
        }
        let pipe = b.add("hyd_pipe", suffix, 260.0, y, &params);
        let outlet = b.add("hyd_ambient", &format!("Outlet{suffix}"), 560.0, y, &[("fluid", ch("Water")), ("p", f(FnSpec::Const { v: 1.0 })), ("T", f(FnSpec::Const { v: t_in }))]);
        let w = b.add("th_temperature", &format!("Wall{suffix}"), 260.0, y + 130.0, &[("T", fc(wall))]);
        b.con(inlet, "node", pipe, "in");
        b.con(pipe, "out", outlet, "node");
        b.con(pipe, "heat", w, "node");
    }
    b.note(240.0, -60.0, "Built-in film coefficient (Nusselt number: Gnielinski)");
    b.note(240.0, 160.0, "Film coefficient from the user-code module builtin:physics (Dittus-Boelter)");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 300.0;
    s.dt = 1.0;
    s.out_dt = 10.0;
    s.gravity = [0.0; 3];
    b.p
}
