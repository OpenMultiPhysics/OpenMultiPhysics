#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// 24 V step on R = 4 Ohm, 400 turns, A = 2 cm^2, g0 = 0.5 mm. The table is psi(i, x) = psi_s tanh(L(x) i / psi_s) + L_leak i with
/// L(x) = mu0 N^2 A / (g0 + x), psi_s = N B_sat A = 0.144 Wb (B_sat = 1.8 T), L_leak = 1 mH; the force is the co-energy derivative
/// F = dW'/dx with W' = psi_s^2 / L ln cosh(L i / psi_s) + L_leak i^2 / 2. At rest: i = V / R = 6 A, and the plunger sits on the stop (x_min = 0.5 mm,
/// k_stop = 1e7 N/m) at x* = 0.4715 mm where F + k_stop (x_min - x) + k (x_rest - x) = 0: psi = 0.1411 Wb, F = -287 N (saturated; a linear core would give -767 N).
pub fn build() -> Project {
    let mut b = B::new(
        "Solenoid with a 2D flux-linkage table psi(i, x) - pull-in against a hard stop with core saturation",
        "Solenoid actuator whose magnetics are given by a tabulated 2D flux-linkage table instead of the analytic reluctance model: mag_mode = 2D LUT with psi_lut = ψ(i, x) on a 25 x 20 grid (i = 0 … 12 A, x = 0 … 6 mm, built here from the model ψ = ψ_s·tanh(L(x)·i/ψ_s) + L_leak·i, L(x) = μ0·N²·A/(g0 + x), N = 400, A = 2 cm², g0 = 0.5 mm, ψ_s = N·B_sat·A = 0.144 Wb, L_leak = 1 mH). The force is derived from the co-energy of the table (no force table). A 24 V step (1 ms rise) drives the 4 Ω coil; the plunger (50 g, return spring 400 N/m about x_rest = 5 mm, damping 2 N·s/m, internal mass-spring-damper mechanics, no shaft) starts open at x0 = 4.5 mm and is pulled onto the stop at x_min = 0.5 mm (k_stop = 10⁷ N/m, c_stop = 50 N·s/m). Transient 60 ms, 0.1 ms step. Analytic check: the steady current is I = V/R = 6 A. The plunger rests where the co-energy force balances the stop and the spring: ∂W′/∂x + k_stop·(x_min − x) + k·(x_rest − x) = 0 with W′ = (ψ_s²/L)·ln cosh(L·i/ψ_s) + L_leak·i²/2, i.e. x* = 0.4715 mm (stop penetration 28 µm). There ψ = 0.1411 Wb and F_em = −287 N (negative: toward closing); the same current in an unsaturated core would give 0.5·i²·μ0N²A/(g0 + x*)² = 767 N, so the saturation roll-off of the table cuts the holding force by a factor 2.7. Keep the table inside its grid: below x = 0 the table is extrapolated and the energy balance is lost, which is why the stop sits at 0.5 mm. Read \"Solenoid | current\", \"flux linkage\", \"force\", \"position\".",
    );
    let supply = b.add("el_vsource", "Supply", 60.0, 120.0, &[("wave", ch("Function")), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.001, y1: 24.0 }))]);
    let gnd = b.add("el_ground", "GND", 60.0, 240.0, &[]);
    let solenoid = b.add("el_solenoid", "Solenoid", 260.0, 120.0, &[("mag_mode", ch("2D LUT")), ("psi_lut", txt(&psi_lut_json())), ("r", n(4.0)), ("mass", n(0.05)), ("k_spring", n(400.0)), ("x_rest", n(0.005)), ("b", n(2.0)), ("x_min", n(0.0005)), ("x_max", n(0.006)), ("k_stop", n(10000000.0)), ("c_stop", n(50.0)), ("x0", n(0.0045)), ("w0", n(0.0))]);
    b.con(supply, "p", solenoid, "p");
    b.con(solenoid, "n", gnd, "p");
    b.con(supply, "n", gnd, "p");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.06;
    s.dt = 0.0001;
    b.p
}

/// Flux-linkage table psi(i, x) = psi_s tanh(L(x) i / psi_s) + L_leak i with L(x) = mu0 N^2 A / (g0 + x), as JSON (`i_grid`, `x_grid`, `vals[i][x]`).
fn psi_lut_json() -> String {
    let (mu0, n_turns, area, g0, psi_s, l_leak) = (4.0e-7 * std::f64::consts::PI, 400.0, 2.0e-4, 5.0e-4, 0.144, 1.0e-3);
    let i_grid: Vec<f64> = (0..25).map(|k| 0.5 * k as f64).collect();
    let x_mm = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0];
    let x_grid: Vec<f64> = x_mm.iter().map(|v| v * 1e-3).collect();
    let rows: Vec<Vec<f64>> = i_grid
        .iter()
        .map(|&i| {
            x_grid
                .iter()
                .map(|&x| {
                    let l = mu0 * n_turns * n_turns * area / (g0 + x);
                    psi_s * (l * i / psi_s).tanh() + l_leak * i
                })
                .collect()
        })
        .collect();
    serde_json::json!({ "i_grid": i_grid, "x_grid": x_grid, "vals": rows }).to_string()
}
