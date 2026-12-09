//! Model check of the staggered fluid–structure coupling (added-mass instability of staggered schemes, Causin, Gerbeau & Nobile 2005, CMAME 194:4506): the run log estimates
//! the added mass of every coupled body (equivalent ellipse: ρπR² per unit span for a cylinder) and warns when the
//! lattice's feedback within one exchange, k₀ = 0.7·ρ·(β·Δx·A_w + min(c_s·Δt·A_p, 2·m_a) + A_w·√(ν·Δt)), makes
//! ω·(1 + k₀/m_s) ≥ 1.6. A spring-mounted cylinder of D = 10 mm in air (Δx = 1.25 mm, Δt = 4 ms, k_imp ≈ 7.7e-5 kg per
//! metre): at mass ratio 0.3 (k₀/m_s ≈ 1.9) the warning names strong coupling; at mass ratio 10 (the example,
//! k₀/m_s ≈ 0.06) there is none; with 'Coupling iterations' 8 the light one gets a note instead.
//! Only the first step runs. Skipped without `omp-lbm` or a compute device.

use crate::common::*;

#[test]
fn added_mass_warning_follows_the_lattice_estimate() {
    if omp::cfd::helper::locate_lbm().is_none() || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }
    let base = || {
        let mut p = demo_id("cfd_viv_2d");
        let id = |p: &Project, name: &str| p.components.iter().find(|c| c.name == name).unwrap().id;
        let (dom, fsi) = (id(&p, "Channel"), id(&p, "Cylinder flow"));
        p.set(fsi, "coupling", ch(omp::cfd::defs::COUPLINGS[1]));
        p.set(dom, "u_inf", f(FnSpec::Const { v: 0.0 }));
        p.set(dom, "u_ref", n(0.1));
        p.set(dom, "cells", i(320));
        p.set(dom, "frame_px", i(32));
        p.study.t_end = p.study.dt;
        p
    };
    let warned = |r: &CaseResult| r.log.iter().any(|l| l.contains("unstable (added mass)"));
    // heavy (the example's mass ratio 10)
    let r = run(&base(), 0);
    assert!(!warned(&r), "warning for the heavy cylinder: {:?}", r.log.iter().filter(|l| l.contains("added")).collect::<Vec<_>>());
    let ratio = last(&r, "Cylinder flow", "added-mass ratio");
    assert!(rel(ratio, 0.1) < 0.02, "added-mass ratio {ratio}, expected ρπR²/m = 0.1");
    // light (mass ratio 0.3)
    let mut p = base();
    let cyl = p.components.iter().find(|c| c.name == "Cylinder").unwrap().id;
    p.set(cyl, "mass", n(0.3 * 1.204 * std::f64::consts::PI * 0.005f64.powi(2)));
    let r = run(&p, 0);
    assert!(warned(&r), "no added-mass warning for the light cylinder");
    assert!(r.log.iter().any(|l| l.contains("unstable (added mass)") && l.contains("Coupling iterations")), "the warning does not name the strong coupling");
    assert!(!r.log.iter().any(|l| l.contains("0.3–0.7")), "the old relaxation advice is back");
    // light with strong coupling: a note, no warning
    let dom = p.components.iter().find(|c| c.name == "Channel").unwrap().id;
    p.set(dom, "fsi_iter", i(8));
    let r = run(&p, 0);
    assert!(!warned(&r), "warning with strong coupling");
    assert!(r.log.iter().any(|l| l.contains("strongly coupled")), "no strong-coupling note");
}
