//! Linear static cantilever with a tip load: δ = P·L³/(3·E·I) for every beam element
//! (Euler, IGA, Timoshenko, ANCF 3243 / 3333; slender section, so shear is negligible).

mod common;
use common::*;

#[test]
fn beam_static_tip_load() {
    let (l, w, e, p) = (1.0f64, 0.01f64, 2e11f64, 0.1f64);
    let ei = e * w.powi(4) / 12.0;
    let exact = p * l.powi(3) / (3.0 * ei);
    for el in ["Euler beam", "IGA beam (Cosserat rod)", "Tapered Timoshenko beam", "ANCF beam 3243", "ANCF beam 3333"] {
        let (_, z) = beam_tip(&beam_cantilever(el, l, w, e, p, 0.1));
        assert!(rel(-z, exact) < 0.01, "{el}: {} vs {exact}", -z);
    }
}
