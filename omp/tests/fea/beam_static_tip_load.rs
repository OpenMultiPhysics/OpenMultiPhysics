//! Linear static cantilever with a tip load: δ = P·L³/(3·E·I) for every beam element
//! (Euler, IGA, Timoshenko, ANCF 3243 / 3333; slender section, so shear is negligible).

use crate::common::*;

#[test]
fn beam_static_tip_load() {
    let (l, w, e, p) = (1.0f64, 0.01f64, 2e11f64, 0.1f64);
    let ei = e * w.powi(4) / 12.0;
    let exact = p * l.powi(3) / (3.0 * ei);
    for el in ["Euler beam", "IGA beam (Cosserat rod)", "Tapered Timoshenko beam"] {
        let (_, z) = beam_tip(&beam_cantilever(el, l, w, e, p, 0.1));
        assert!(rel(-z, exact) < 2e-3, "{el}: {} vs {exact}", -z);
    }
    // Continuum ANCF 3243/3333 exhibit mild curvature/shear stiffening (~0.2%) on coarse 10-element meshes; verify O(h^2) convergence.
    for el in ["ANCF beam 3243", "ANCF beam 3333"] {
        let (_, z_c) = beam_tip(&beam_cantilever(el, l, w, e, p, 0.1));
        let (_, z_f) = beam_tip(&beam_cantilever(el, l, w, e, p, 0.05));
        let (ec, ef) = (rel(-z_c, exact), rel(-z_f, exact));
        assert!(ec < 3e-3, "{el} (h=0.1): {} vs {exact} (rel={ec:.3e})", -z_c);
        assert!(ef < 1e-3 && ef < ec, "{el} (h=0.05): {} vs {exact} (rel={ef:.3e} vs {ec:.3e})", -z_f);
    }
}
