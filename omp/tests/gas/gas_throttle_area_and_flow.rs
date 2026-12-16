//! Butterfly throttle body: flow area of the tilted plate, subsonic and choked mass flow.
//!
//! Geometry (component description): the plate angle runs from θ₀ = 7° (position 0 %, closed) to 90 % (100 %, wide
//! open) linearly with the position, and the flow area is A = (π d²/4)·(1 − cos θ/cos θ₀) + A_bypass (d = 50 mm,
//! bypass 4·10⁻⁶ m²): the bypass alone at 0 %, the full bore plus bypass at 100 %.
//! Flow (isentropic one-dimensional flow through C_d·A, Anderson, Modern Compressible Flow, quasi-one-dimensional and choked flow):
//!   ṁ = C_d·A·p0/√(R·T0)·ψ(pr),  ψ = √(2γ/(γ−1)·(pr^(2/γ) − pr^((γ+1)/γ)))  (pr = p_b/p0, subsonic)
//!   ṁ = C_d·A·p0/√(R·T0)·√γ·(2/(γ+1))^((γ+1)/(2(γ−1)))                     (pr ≤ (2/(γ+1))^(γ/(γ−1)) = 0.528)
//! Five fixed positions (0, 10, 25, 50, 100 %, constant throttle position so the actuator lag does not enter) at a
//! supply pressure of 1.5 bar (pr = 0.675, subsonic) and of 3 bar (pr = 0.338, choked) into 1 atm, 300 K air.
//! Tolerance 0.3 % on the mass flow (γ at 300 K in the reference, the stagnation state in the solver) and 10⁻⁶ on the
//! area and plate angle (closed forms).

use crate::common::*;

const D: f64 = 0.05;
const THETA0: f64 = 7.0;
const BYPASS: f64 = 4.0e-6;
const CD: f64 = 0.85;
const PB: f64 = 101325.0;
const T0: f64 = 300.0;

fn run_at(pos: f64, p_supply: f64) -> CaseResult {
    let mut b = B::new("throttle", "");
    let sup = b.add(
        "gas_ambient",
        "Supply",
        0.0,
        0.0,
        &[("p", f(FnSpec::Const { v: p_supply })), ("T", f(FnSpec::Const { v: T0 }))],
    );
    let thr = b.add(
        "gas_throttle",
        "Throttle",
        200.0,
        0.0,
        &[
            ("d", n(D)),
            ("theta0", n(THETA0)),
            ("bypass", n(BYPASS)),
            ("cd", n(CD)),
            ("control", ch("Position over time")),
            ("pos", f(FnSpec::Const { v: pos })),
            ("tau", n(0.02)),
        ],
    );
    let plen = b.add(
        "gas_ambient",
        "Plenum",
        400.0,
        0.0,
        &[("p", f(FnSpec::Const { v: PB })), ("T", f(FnSpec::Const { v: T0 }))],
    );
    b.con(sup, "node", thr, "a");
    b.con(thr, "b", plen, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.02;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    run(&b.p, 0)
}

#[test]
fn throttle_area_and_mass_flow_follow_the_plate_geometry() {
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let mix = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    let g = mix.gamma(T0);
    let crit = (2.0 / (g + 1.0)).powf(g / (g - 1.0));
    let psi = |pr: f64| {
        if pr <= crit {
            g.sqrt() * (2.0 / (g + 1.0)).powf((g + 1.0) / (2.0 * (g - 1.0)))
        } else {
            (2.0 * g / (g - 1.0) * (pr.powf(2.0 / g) - pr.powf((g + 1.0) / g))).sqrt()
        }
    };
    let a0 = std::f64::consts::PI * 0.25 * D * D;
    let mut prev = [0.0f64; 2];
    for pos in [0.0, 10.0, 25.0, 50.0, 100.0] {
        let angle = THETA0 + pos / 100.0 * (90.0 - THETA0);
        let area = a0 * (1.0 - angle.to_radians().cos() / THETA0.to_radians().cos()).clamp(0.0, 1.0) + BYPASS;
        for (k, p_supply) in [1.5e5, 3.0e5].into_iter().enumerate() {
            let r = run_at(pos, p_supply);
            let (ang, ar) = (last(&r, "Throttle", "plate angle"), last(&r, "Throttle", "flow area"));
            assert!((ang - angle).abs() < 1e-6, "position {pos} %: plate angle {ang}° vs {angle}°");
            assert!(rel(ar, area) < 1e-6, "position {pos} %: flow area {ar} m² vs {area} m²");
            let md = last(&r, "Throttle", "mass flow");
            let md_ref = CD * area * p_supply / (mix.r * T0).sqrt() * psi(PB / p_supply);
            assert!(
                rel(md, md_ref) < 3e-3,
                "position {pos} %, supply {p_supply} Pa: mass flow {md} kg/s vs {md_ref} kg/s"
            );
            // opening the throttle raises the flow
            assert!(
                md > prev[k],
                "position {pos} %, supply {p_supply} Pa: flow {md} kg/s did not rise above {} kg/s",
                prev[k]
            );
            prev[k] = md;
        }
    }
}
