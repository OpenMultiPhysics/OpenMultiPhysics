//! Lumped converging–diverging nozzle (`gas_nozzle`, exit-to-throat area ratio A_e/A_t = 1.5) between two constant
//! reservoirs (air, p0 = 5 bar, T0 = 300 K, discharge coefficient 1), back pressure pb in each of the three regimes of
//! quasi-1D theory (Anderson, Modern Compressible Flow, §5.3; Shapiro, ch. 4):
//!
//! * pb ≥ p_sub (first critical pressure, subsonic isentropic flow at A_e/A_t): the flow is subsonic throughout,
//!   exit pressure = pb, M_e = sqrt(2/(γ−1)((p0/pb)^((γ−1)/γ) − 1)), ṁ = ρ_e u_e A_e. At pb = 0.95 p0: M_e = 0.2718, ṁ = 0.785 kg/s.
//! * p_s2e < pb < p_sub (pressure just behind a normal shock at the exit plane < pb < first critical): the throat is
//!   choked (ṁ = A_t p0 sqrt(γ/(R T0)) (2/(γ+1))^((γ+1)/(2(γ−1))) for every pb < p_sub) and a normal shock stands in the
//!   diverging section; behind it the flow is subsonic and leaves at pb. Independent derivation: choose the shock Mach
//!   number M_s, the stagnation pressure ratio across it is σ(M_s) = [(γ+1)M_s²/((γ−1)M_s²+2)]^(γ/(γ−1)) ·
//!   [(γ+1)/(2γM_s²−(γ−1))]^(1/(γ−1)), the exit Mach number follows from pb/(σ p0) isentropically and the
//!   area–Mach relation A(M_e) = (A_e/A_t) σ must hold (the sonic area behind the shock is A_t/σ): bisect on M_s.
//!   For γ = 1.4, A_e/A_t = 1.5, p_sub = 0.8805 p0, p_s2e = 0.6157 p0, pb = 0.7481 p0 gives M_s = 1.616, M_e = 0.503.
//!   The pressure at the exit equals pb, so thrust = ṁ u_e.
//! * pb < p_s2e: the throat is choked, the exit flow is supersonic at the isentropic pressure p_s = 0.160 p0
//!   (M_e = 1.854), thrust = ṁ u_e + (p_s − pb) A_e.
//! (γ and R are those of the gas of the Gas Setup at T0, the ideal-gas constants of the reference come from the same
//! thermodynamic data.)
//!
//! Before the fix the nozzle flow function unchoked for pb/p0 > 0.528 regardless of the diverging section, so the
//! shock regime gave a mass flow below the choked value (at pb = 0.75 p0 about 10 % lower).
//!
//! Values from `omp-cli` for the same model (pb = 0.95 / 0.748 / 0.3 p0): ṁ = 0.7847 / 1.1642 / 1.1642 kg/s (choked 1.1638),
//! M_e = 0.2718 / 0.5032 / 1.8538.
//!
//! Tolerances: all references are closed form and the model evaluates the same relations, with the reservoir states
//! quasi-steady after 20 ms: 1 % on the mass flow, exit Mach number, exit velocity and thrust.

use crate::common::gas_nozzle::*;
use crate::common::*;

const AR: f64 = 1.5;

fn area_ratio(m: f64, g: f64) -> f64 {
    (1.0 / m) * (2.0 / (g + 1.0) * (1.0 + 0.5 * (g - 1.0) * m * m)).powf((g + 1.0) / (2.0 * (g - 1.0)))
}

/// Root of `f` between `a` and `b` (the sign of f(a) differs from f(b)).
fn bisect(f: impl Fn(f64) -> f64, mut a: f64, mut b: f64) -> f64 {
    let fa = f(a);
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        if (f(m) > 0.0) == (fa > 0.0) {
            a = m;
        } else {
            b = m;
        }
    }
    0.5 * (a + b)
}

fn run_at(pb: f64) -> CaseResult {
    let mut p = model(AT * AR);
    for c in p.components.iter_mut() {
        match c.name.as_str() {
            "Ambient" => {
                c.params.insert("p".into(), f(FnSpec::Const { v: pb }));
            }
            "Nozzle" => {
                c.params.insert("cd".into(), n(1.0));
            }
            _ => {}
        }
    }
    run(&p, 0)
}

#[test]
fn lumped_nozzle_stays_choked_and_recovers_through_a_normal_shock() {
    let (g, rg) = air();
    let a_h = 0.5 * (g - 1.0);
    let p_of = |m: f64| P0 * (1.0 + a_h * m * m).powf(-g / (g - 1.0));
    let m_sub = bisect(|m| area_ratio(m, g) - AR, 1e-6, 1.0);
    let m_sup = bisect(|m| area_ratio(m, g) - AR, 1.0, 5.0);
    let (p_sub, p_s) = (p_of(m_sub), p_of(m_sup));
    let p_s2e = p_s * (1.0 + 2.0 * g / (g + 1.0) * (m_sup * m_sup - 1.0));
    assert!(p_s < p_s2e && p_s2e < p_sub, "regime pressures {p_s} < {p_s2e} < {p_sub}");
    let md_choked = AT * P0 * (g / (rg * T0)).sqrt() * (2.0 / (g + 1.0)).powf((g + 1.0) / (2.0 * (g - 1.0)));
    let ue_of = |me: f64| me * (g * rg * T0 / (1.0 + a_h * me * me)).sqrt();

    // 1) subsonic: back pressure above the first critical pressure
    let pb = 0.95 * P0;
    assert!(pb > p_sub);
    let me = (2.0 / (g - 1.0) * ((P0 / pb).powf((g - 1.0) / g) - 1.0)).sqrt();
    let te = T0 / (1.0 + a_h * me * me);
    let md = pb / (rg * te) * me * (g * rg * te).sqrt() * AT * AR;
    let r = run_at(pb);
    assert!(
        rel(last(&r, "Nozzle", "exit Mach number"), me) < 0.01,
        "subsonic: exit Mach number {} vs {me}",
        last(&r, "Nozzle", "exit Mach number")
    );
    assert!(
        rel(last(&r, "Nozzle", "mass flow"), md) < 0.01,
        "subsonic: mass flow {} vs {md}",
        last(&r, "Nozzle", "mass flow")
    );
    assert!(
        rel(last(&r, "Nozzle", "thrust"), md * ue_of(me)) < 0.01,
        "subsonic: thrust {} vs {}",
        last(&r, "Nozzle", "thrust"),
        md * ue_of(me)
    );
    assert!(md < md_choked, "subsonic flow {md} below choked {md_choked}");

    // 2) normal shock in the diverging section: choked mass flow, subsonic exit at pb
    let pb = 0.5 * (p_s2e + p_sub);
    let pr = pb / P0;
    let sigma = |ms: f64| {
        ((g + 1.0) * ms * ms / ((g - 1.0) * ms * ms + 2.0)).powf(g / (g - 1.0))
            * ((g + 1.0) / (2.0 * g * ms * ms - (g - 1.0))).powf(1.0 / (g - 1.0))
    };
    let me_of = |ms: f64| (((sigma(ms) / pr).powf((g - 1.0) / g) - 1.0) / a_h).max(1e-12).sqrt();
    let ms = bisect(|ms| area_ratio(me_of(ms), g) - AR * sigma(ms), 1.0 + 1e-4, m_sup);
    assert!(ms > 1.0 && ms < m_sup, "shock Mach number {ms}");
    let me = me_of(ms);
    assert!(me < 1.0, "subsonic exit behind the shock: {me}");
    let r = run_at(pb);
    assert!(
        rel(last(&r, "Nozzle", "mass flow"), md_choked) < 0.01,
        "shock regime: mass flow {} vs choked {md_choked}",
        last(&r, "Nozzle", "mass flow")
    );
    assert!(
        rel(last(&r, "Nozzle", "exit Mach number"), me) < 0.01,
        "shock regime: exit Mach number {} vs {me} (shock at M = {ms})",
        last(&r, "Nozzle", "exit Mach number")
    );
    assert!(
        rel(last(&r, "Nozzle", "exit velocity"), ue_of(me)) < 0.01,
        "shock regime: exit velocity {} vs {}",
        last(&r, "Nozzle", "exit velocity"),
        ue_of(me)
    );
    assert!(
        rel(last(&r, "Nozzle", "thrust"), md_choked * ue_of(me)) < 0.01,
        "shock regime: thrust {} vs {}",
        last(&r, "Nozzle", "thrust"),
        md_choked * ue_of(me)
    );

    // 3) over-expanded: choked, supersonic exit at p_s, thrust with the pressure term
    let pb = 0.3 * P0;
    assert!(pb < p_s2e);
    let r = run_at(pb);
    assert!(
        rel(last(&r, "Nozzle", "mass flow"), md_choked) < 0.01,
        "over-expanded: mass flow {} vs choked {md_choked}",
        last(&r, "Nozzle", "mass flow")
    );
    assert!(
        rel(last(&r, "Nozzle", "exit Mach number"), m_sup) < 0.01,
        "over-expanded: exit Mach number {} vs {m_sup}",
        last(&r, "Nozzle", "exit Mach number")
    );
    let thrust = md_choked * ue_of(m_sup) + (p_s - pb) * AT * AR;
    assert!(
        rel(last(&r, "Nozzle", "thrust"), thrust) < 0.01,
        "over-expanded: thrust {} vs {thrust}",
        last(&r, "Nozzle", "thrust")
    );
}
