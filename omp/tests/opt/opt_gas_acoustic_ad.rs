//! Discrete adjoint sensitivity validation for frequency-domain gas acoustic networks (`AcNet`).
//!
//! Model: anechoic volume-velocity `Source` (node 0) -> 2-segment viscothermal `Duct` (0 -> 1,
//! Tijdeman/Kirchhoff losses enabled) -> side-branch Helmholtz resonator (`Neck` 1 -> 2, `Volume`
//! at node 2) -> tail `Duct` (1 -> 3, viscothermal) -> anechoic `Term` (node 3), evaluated at
//! `f = 450 Hz`.
//!
//! Reference: central finite differences on `|p[3]|` via `solve_freq_adjoint`. Tolerance: relative
//! error < 1e-7 across `duct_len`, `duct_area`, `volume`, `neck_r`, `neck_l`, `neck_area`, and
//! `source_q`.

use num_complex::Complex64;
use omp::gas::acoustic::{solve_freq_adjoint, AcElem, AcNet, Medium, TermKind};
use std::f64::consts::TAU;

#[derive(Clone, Copy)]
struct AcParams {
    q_src: f64,
    a0: f64,
    l0: f64,
    a1: f64,
    l1: f64,
    a_neck: f64,
    l_neck: f64,
    r_neck: f64,
    vol: f64,
}

impl Default for AcParams {
    fn default() -> Self {
        Self {
            q_src: 1.2e-3,
            a0: 1.0e-3,
            l0: 0.25,
            a1: 2.5e-3,
            l1: 0.18,
            a_neck: 4.0e-4,
            l_neck: 0.04,
            r_neck: 120.0,
            vol: 2.0e-4,
        }
    }
}

fn air() -> Medium {
    Medium { rho: 1.2, c: 343.0, nu: 1.5e-5, gamma: 1.4, pr: 0.71 }
}

fn build_net(p: AcParams) -> AcNet {
    let m = air();
    AcNet {
        n_nodes: 4,
        elems: vec![
            AcElem::Source { comp: "src".into(), node: 0, q: p.q_src, area: 1.0e-3, m, anechoic: true },
            AcElem::Duct {
                comp: "duct".into(),
                a: 0,
                b: 1,
                segs: vec![(p.a0, p.l0), (p.a1, p.l1)],
                m,
                losses: true,
            },
            AcElem::Neck {
                comp: "neck".into(),
                a: 1,
                b: Some(2),
                area: p.a_neck,
                l_eff: p.l_neck,
                r: p.r_neck,
                m,
            },
            AcElem::Volume { comp: "vol".into(), node: 2, v: p.vol, m },
            AcElem::Duct {
                comp: "tail".into(),
                a: 1,
                b: 3,
                segs: vec![(1.5e-3, 0.30)],
                m,
                losses: true,
            },
            AcElem::Term { comp: "term".into(), node: 3, kind: TermKind::Anechoic, area: 1.5e-3, m },
        ],
        mics: vec![],
    }
}

fn assert_rel_close(got: f64, expected: f64, tol: f64, label: &str) {
    let denom = expected.abs().max(1e-12);
    let err = (got - expected).abs() / denom;
    assert!(
        err < tol,
        "{label}: adjoint = {got:.12e}, FD = {expected:.12e}, rel_err = {err:.3e} >= {tol:.1e}"
    );
}

#[test]
fn gas_acoustic_network_adjoint_matches_fd() {
    let base = AcParams::default();
    let w = TAU * 450.0;

    let net0 = build_net(base);
    let zero_dj = vec![Complex64::new(0.0, 0.0); net0.n_nodes];
    let (p0, _, _) = solve_freq_adjoint(&net0, w, &zero_dj).expect("forward solve");

    // J = |p[3]| => Wirtinger derivative dj_dp[3] = conj(p[3]) / (2 |p[3]|)
    let mut dj_dp = vec![Complex64::new(0.0, 0.0); net0.n_nodes];
    dj_dp[3] = p0[3].conj() / (2.0 * p0[3].norm());
    let (p_sol, _lam, grads) = solve_freq_adjoint(&net0, w, &dj_dp).expect("adjoint solve");
    assert!((p_sol[3] - p0[3]).norm() < 1e-12);

    let eval_pout = |par: AcParams| -> f64 {
        let net = build_net(par);
        let (p, _, _) = solve_freq_adjoint(&net, w, &zero_dj).expect("FD solve");
        p[3].norm()
    };

    let g_l0 = grads.duct_len.iter().find(|&&(e, s, _)| e == 1 && s == 0).unwrap().2;
    let g_l1 = grads.duct_len.iter().find(|&&(e, s, _)| e == 1 && s == 1).unwrap().2;
    let g_a0 = grads.duct_area.iter().find(|&&(e, s, _)| e == 1 && s == 0).unwrap().2;
    let g_a1 = grads.duct_area.iter().find(|&&(e, s, _)| e == 1 && s == 1).unwrap().2;
    let g_nr = grads.neck_r.iter().find(|&&(e, _)| e == 2).unwrap().1;
    let g_nl = grads.neck_l.iter().find(|&&(e, _)| e == 2).unwrap().1;
    let g_na = grads.neck_area.iter().find(|&&(e, _)| e == 2).unwrap().1;
    let g_vol = grads.volume.iter().find(|&&(e, _)| e == 3).unwrap().1;
    let g_q = grads.source_q.iter().find(|&&(e, _)| e == 0).unwrap().1.re;

    let checks: [(&str, f64, f64, fn(&mut AcParams, f64)); 9] = [
        ("duct_len[0]", 1e-7, g_l0, |p, d| p.l0 += d),
        ("duct_len[1]", 1e-7, g_l1, |p, d| p.l1 += d),
        ("duct_area[0]", 1e-9, g_a0, |p, d| p.a0 += d),
        ("duct_area[1]", 1e-9, g_a1, |p, d| p.a1 += d),
        ("neck_r", 1e-2, g_nr, |p, d| p.r_neck += d),
        ("neck_l", 1e-8, g_nl, |p, d| p.l_neck += d),
        ("neck_area", 1e-10, g_na, |p, d| p.a_neck += d),
        ("volume", 1e-10, g_vol, |p, d| p.vol += d),
        ("source_q", 1e-9, g_q, |p, d| p.q_src += d),
    ];

    for (name, h, adj, mutate) in checks {
        let mut pp = base;
        let mut pm = base;
        mutate(&mut pp, h);
        mutate(&mut pm, -h);
        let fd = (eval_pout(pp) - eval_pout(pm)) / (2.0 * h);
        assert_rel_close(adj, fd, 1e-7, &format!("d|p_out|/d({name})"));
    }
}
