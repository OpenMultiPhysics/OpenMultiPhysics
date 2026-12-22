//! d²-law of a droplet parcel co-simulated with a CFD domain (`cfd_particles`, mode "Droplets", evaporation
//! "Isothermal droplet (d²-law)"): one water droplet `d0 = 30 µm` at 350 K, `ρ_l = 997 kg/m³`, in still dry air of
//! 1 atm (`ρ_g = 1.204 kg/m³`, `D_v = 2.5e-5 m²/s`, `L_v = 2.26 MJ/kg`, `M_v = 18.015 g/mol`, `T_boil = 373.15 K`,
//! `M_g = 28.96 g/mol`), gravity off so that the droplet sits in quiescent gas (`Re = 0`, `Sh = 2`).
//! Closed form (Spalding): `p_sat = p_ref exp(−(L_v M_v/R)(1/T − 1/T_b))`, `X_s = p_sat/p`,
//! `Y_s = X_s M_v/(X_s M_v + (1 − X_s) M_g)`, `B_M = Y_s/(1 − Y_s)`, `K = 8 ρ_g D_v ln(1 + B_M)/ρ_l`,
//! `d² = d0² − K t`, lifetime `t_L = d0²/K` (`K ≈ 8.6e-8 m²/s`, `t_L ≈ 10.5 ms`). The parcel is advanced exactly for a
//! frozen exchange, so 'mean d²' is linear in time to round-off: tolerance 1e-3 of `d0²` at mid-life; the first
//! output time with no airborne parcel is `t_L (1 − 1e-4)` (the parcel counts as evaporated at 1 % of its diameter) rounded up to the 1 ms step. Skipped without `omp-lbm` or a compute device.

use crate::common::*;

#[test]
fn droplet_d2_law_in_domain() {
    if !crate::common::require_lbm() {
        return;
    }
    let (rho_l, d0, t_d, rho_g, d_v, l_v, m_v, t_b, m_g, p): (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) =
        (997.0, 30e-6, 350.0, 1.204, 2.5e-5, 2.26e6, 0.018015, 373.15, 0.02896, 101_325.0);
    let p_sat = 101_325.0 * (-(l_v * m_v / 8.314_462_618) * (1.0 / t_d - 1.0 / t_b)).exp();
    let xs = p_sat / p;
    let ys = xs * m_v / (xs * m_v + (1.0 - xs) * m_g);
    let bm = ys / (1.0 - ys);
    let k = 8.0 * rho_g * d_v * (1.0 + bm).ln() / rho_l;
    let t_life = d0 * d0 / k;

    let mut bld = B::new("Droplet d2-law", "");
    let dom = bld.add(
        "cfd_domain",
        "Chamber",
        0.0,
        0.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(16)),
            ("fluid", ch("Custom")),
            ("rho", n(rho_g)),
            ("nu", n(1.0e-3)),
            ("k", n(0.0257)),
            ("cp", n(1005.0)),
            ("beta", n(3.43e-3)),
            ("gravity", b(false)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("init_flow", b(false)),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("No-slip walls")),
            ("u_ref", n(0.625)),
            ("u_lat", n(0.1)),
            ("precision", ch("FP32")),
            ("frame_px", i(16)),
            ("vol_cells", i(0)),
        ],
    );
    bld.set_geom(dom, box_asset("Chamber", [0.0; 3], [0.1, 0.1, 0.1], [0.0; 3]));
    let rows = [
        ("cfd_particles", "mode", "Droplets (one-way parcels: evaporation, erosion)"),
        ("cfd_particles", "evaporation", "Isothermal droplet (d²-law)"),
    ];
    let ps = bld.add(
        rows[0].0,
        "Droplet",
        0.0,
        100.0,
        &[
            (rows[0].1, ch(rows[0].2)),
            ("count", i(1)),
            ("rho_p", n(rho_l)),
            ("diameter", n(d0)),
            ("region", ch("Point / single particle")),
            ("center", v3(0.0, 0.0, 0.0)),
            (rows[1].1, ch(rows[1].2)),
            ("t_drop", n(t_d)),
            ("t_boil", n(t_b)),
            ("h_lv", n(l_v)),
            ("m_vap", n(m_v)),
            ("d_vap", n(d_v)),
        ],
    );
    bld.con(ps, "domain", dom, "objects");
    let mut pr = bld.p;
    pr.study.kind = StudyKind::Transient;
    pr.study.gravity = [0.0; 3];
    pr.study.t_end = 0.02;
    pr.study.dt = 0.001;
    pr.study.out_dt = 0.001;

    let r = run(&pr, 0);
    let t = &r.time;
    let d2 = channel(&r, "Droplet", "mean d²");
    let air = channel(&r, "Droplet", "airborne parcels");
    // linear decay of d² over the first half of the life
    for (tk, dk) in t.iter().zip(&d2) {
        if *tk > 0.0 && *tk < 0.5 * t_life {
            let exact = d0 * d0 - k * tk;
            assert!((dk - exact).abs() < 1e-3 * d0 * d0, "t = {tk}: d² = {dk:e} vs {exact:e} (K = {k:e} m²/s)");
        }
    }
    let first_dead =
        t.iter().zip(&air).find(|(_, a)| **a < 0.5).map(|(t, _)| *t).expect("the droplet never evaporated");
    assert!(
        first_dead >= (1.0 - 1e-4) * t_life - 1e-9 && first_dead <= t_life + 1.0e-3 + 1e-9,
        "droplet gone at {first_dead} s, lifetime d0²/K = {t_life} s"
    );
    let frac = last(&r, "Droplet", "evaporated mass fraction");
    assert!((frac - 1.0).abs() < 1e-3, "evaporated mass fraction {frac}");
}
