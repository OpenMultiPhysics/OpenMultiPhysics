use crate::prelude::*;

/// Compressor → plenum → closing throttle at constant speed: Greitzer B-parameter study (stall point, near
/// critical, mild and deep surge) by the plenum volume.
pub fn build() -> Project {
    let mut b = B::new(
        "Centrifugal compressor surge - Greitzer B-parameter study (plenum volume cases)",
        "Compressor (tip radius 50 mm at 30 000 rpm, U = 157 m/s, flow area 20 cm², duct length L_c = 0.3 m, Moore–Greitzer cubic Ψ = ψ₀ + H·(1 + 1.5 s − 0.5 s³), s = Φ/W − 1, ψ₀ = 0.3, H = W = 0.25) delivers air through a plenum into a throttle (50 mm orifice, C_d 0.7) that closes from 100 % to 20 % between 0.5 s and 4.5 s. The plenum volume V_p sets Greitzer's B = U/(2a)·√(V_p/(A_c·L_c)) (a = 340 m/s): V_p = 0.25, 1.0, 4.1, 16.2 and 64.9 L give B = 0.15, 0.3, 0.6, 1.2 and 2.4. The peak of the characteristic is at Φ = 2·W = 0.5 (Ψ_max = 0.8): the compressor loses stability when the throttle line crosses it. Analytic: linearising the two-state model (duct momentum, plenum mass) gives the Jacobian [[B·c, −B], [1/B, −1/(B·T)]] with c the slope of the compressor and T the slope of the throttle characteristic; the trace turns positive when B²·c·T > 1 and the determinant vanishes at c = T. At the peak c = 0 so that the oscillatory (surge) limit is reached beyond the peak for B > B_crit = 1/T = Φ/(2·Ψ) = 0.5/(2 · 0.8) = 0.31 (T = dΨ_T/dΦ = 2Ψ/Φ for the quadratic throttle line); below it the operating point jumps to the stalled branch at Φ ≈ 0.1 and stays there. Expected: B = 0.15 settles without oscillation on the stalled branch (mean flow 0.043 kg/s, no back flow, plenum pressure ripple below 0.001 bar); B ≥ 0.3 enters surge cycles with flow reversal (minimum flow about −0.06 to −0.1 kg/s, Φ down to −0.25) when the throttle closes to f ≈ 0.4–0.55 (onset 3.4 s at B = 0.3, 3.0 s at 0.6, 2.9 s at 1.2, 2.8 s at 2.4). The surge frequency falls with B and stays below the Helmholtz frequency ω_H = a·√(A_c/(V_p·L_c)): measured 58 Hz (B = 0.6, f_H = 69 Hz), 23 Hz (B = 1.2, f_H = 35 Hz) and 7.5 Hz (B = 2.4, f_H = 17 Hz); the pressure swing of the cycles falls with B (0.27, 0.19, 0.16 bar). Watch the Compressor mass flow, flow coefficient, pressure ratio and Plenum pressure of each case. The surge margin SM = (Φ − 2W)/(2W) is +0.33 at the fully open throttle (Φ = 0.66 against the peak at Φ = 0.5), falls to 0 when the throttle line meets the peak and is about −0.77 on the stalled branch (Φ = ṁ/(ρ·A·U) = 0.0425 kg/s / (1.2 · 2·10⁻³ · 157) = 0.11), where it stays for B = 0.15; in the surge cases it swings negative with the flow reversal. The speed is constant, so the corrected speed is 30 000 rpm (T01 = 288.15 K, p01 = 101 325 Pa: corrected flow = ṁ·√θ/δ), and the Compressor map curves (pressure ratio against corrected flow: speed lines at 50–110 % of 30 000 rpm, the surge line Φ = 2W = 0.5 and the operating trajectory) show the throttle line walking up the 100 % speed line to the surge line, then the stall jump (B = 0.15) or the closed surge loops through zero and negative flow (B ≥ 0.3).",
    );
    let amb = b.add("gas_ambient", "Ambient", 60.0, 200.0, &[("T", fc(288.15))]);
    let comp = b.add(
        "gas_compressor",
        "Compressor",
        260.0,
        200.0,
        &[
            ("r_tip", n(0.05)),
            ("area", n(2e-3)),
            ("len", n(0.3)),
            ("psi0", n(0.3)),
            ("H", n(0.25)),
            ("W", n(0.25)),
            ("eta_max", n(0.78)),
            ("phi_opt", n(0.55)),
            ("phi_w", n(0.4)),
            ("rpm", n(30000.0)),
        ],
    );
    let pl = b.add(
        "gas_volume",
        "Plenum",
        460.0,
        200.0,
        &[("v", Value::Param("V_p".into())), ("p0", n(1.0e5)), ("T0", n(288.15))],
    );
    let th = b.add(
        "gas_orifice",
        "Throttle",
        660.0,
        200.0,
        &[
            ("d", n(0.05)),
            ("cd", n(0.7)),
            ("open", f(FnSpec::Table { pts: vec![[0.0, 1.0], [0.5, 1.0], [4.5, 0.2], [7.0, 0.2]] })),
        ],
    );
    let out = b.add("gas_ambient", "Exhaust", 860.0, 200.0, &[("T", fc(288.15))]);
    b.add("gas_setup", "GasSetup", 60.0, 340.0, &[("T_amb", n(288.15))]);
    b.con(amb, "node", comp, "in");
    b.con(comp, "out", pl, "a");
    b.con(pl, "b", th, "a");
    b.con(th, "b", out, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 6.0;
    s.dt = 1e-4;
    s.out_dt = 5e-4;
    b.p.cases.cases = vec![
        Case { name: "B = 0.15 (0.25 L) - stable stalled operation".into(), active: true },
        Case { name: "B = 0.3 (1.0 L) - at the critical value".into(), active: true },
        Case { name: "B = 0.6 (4.1 L) - surge cycles".into(), active: true },
        Case { name: "B = 1.2 (16.2 L) - deep surge".into(), active: true },
        Case { name: "B = 2.4 (64.9 L) - slow deep surge".into(), active: true },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "V_p".into(),
        unit: "m^3".into(),
        description: "plenum volume (Greitzer B = 0.15, 0.3, 0.6, 1.2, 2.4)".into(),
        values: vec![2.53e-4, 1.013e-3, 4.054e-3, 1.6214e-2, 6.4858e-2],
    }];
    b.p
}
