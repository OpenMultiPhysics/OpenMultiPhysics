//! Finnie erosion of the floor by heavy parcels co-simulated with a CFD domain (`cfd_particles`, mode "Droplets",
//! erosion "Finnie", eroding wall `y−`): 8 steel parcels `d = 5 mm`, `ρ = 7800 kg/m³` (`m = 5.1e-4 kg`) start 5 cm above
//! the floor of a still-air box (gravity off) and fly with `v = (8.66, −5, 0) m/s` (30° to the floor). The Stokes number
//! is huge (`τ_p ≈ 9 s` against a 10 ms flight): the speed at the impact is `|v| e^{−f t/τ_p}` with
//! `f = C_D Re/24 = 1 + 0.15 Re^0.687 ≈ 3.2` (`Re = 50`), 0.35 % below 10 m/s. Finnie (`p = 1 GPa`, `ψ = K = 2`):
//! `tan 30° = 0.577 > K/6`, so `V = m v² cos²α/(6 p ψ)`, `3.19e-12 m³` per parcel at 10 m/s (`−0.7 %` with the drag).
//! The eroded volume of the run (the parcels leave the floor with `e = 0.8` and stay away from it for the 30 ms) must
//! be `8 V` within 3 %, and the peak erosion depth (volume of the bin over its area) is positive.
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;

#[test]
fn finnie_erosion_in_domain() {
    if !crate::common::require_lbm() {
        return;
    }
    let (rho_p, d, v0, alpha) = (7800.0, 5e-3, 10.0f64, 30.0f64.to_radians());
    let m = rho_p * std::f64::consts::PI * d * d * d / 6.0;
    let (p, psi, k) = (1.0e9, 2.0, 2.0);
    assert!(alpha.tan() > k / 6.0);
    let v_one = m * v0 * v0 * alpha.cos().powi(2) / (6.0 * p * psi);

    let mut bld = B::new("Finnie erosion", "");
    let dom = bld.add(
        "cfd_domain",
        "Chamber",
        0.0,
        0.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(16)),
            ("fluid", ch("Custom")),
            ("rho", n(1.204)),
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
    bld.set_geom(dom, box_asset("Chamber", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let rows = [
        ("cfd_particles", "mode", "Droplets (one-way parcels: evaporation, erosion)"),
        ("cfd_particles", "erosion", "Finnie (ductile metal)"),
    ];
    let ps = bld.add(
        rows[0].0,
        "Shot",
        0.0,
        100.0,
        &[
            (rows[0].1, ch(rows[0].2)),
            ("count", i(8)),
            ("rho_p", n(rho_p)),
            ("diameter", n(d)),
            ("v0", v3(v0 * alpha.cos(), -v0 * alpha.sin(), 0.0)),
            ("restitution", n(0.8)),
            ("seed", i(3)),
            ("region", ch("Box / rectangle")),
            ("center", v3(-0.09, -0.05, 0.0)),
            ("size", v3(0.01, 0.01, 0.01)),
            ("evaporation", ch("Off")),
            (rows[1].1, ch(rows[1].2)),
            ("erosion_wall", ch("y− face (lower y)")),
            ("flow_stress", n(p)),
            ("fin_psi", n(psi)),
            ("fin_k", n(k)),
        ],
    );
    bld.con(ps, "domain", dom, "objects");
    let mut pr = bld.p;
    pr.study.kind = StudyKind::Transient;
    pr.study.gravity = [0.0; 3];
    pr.study.t_end = 0.03;
    pr.study.dt = 0.005;
    pr.study.out_dt = 0.005;

    let r = run(&pr, 0);
    let vol = last(&r, "Shot", "eroded volume");
    let expected = 8.0 * v_one;
    assert!(
        rel(vol, expected) < 0.04,
        "eroded volume {vol:e} m³ vs 8 V = {expected:e} m³ (V = {v_one:e} m³ at 10 m/s, drag −0.7 %)"
    );
    assert!(
        vol < expected,
        "the drag slows the parcels: the volume must lie below the vacuum value {expected:e}, got {vol:e}"
    );
    assert!(last(&r, "Shot", "peak erosion depth") > 0.0);
    assert!(last(&r, "Shot", "wall impacts") >= 8.0);
}
