//! Soil sinkage under the wheels of a vehicle on SCM deformable terrain (SCMTerrain::GetNodeInfo):
//! equilibrium sinkage of a slowly rolling rigid wheel is checked against Bekker–Wong rigid-wheel theory
//!   z = [3 W / ((3 - n) b k_phi sqrt(D))]^(2 / (2n + 1))
//! (Bekker 1956; Wong, Theory of Ground Vehicles, Ch. 2; HMMWV rigid tire b = 0.254 m, D = 0.934 m,
//! W ≈ 25242.5 / 4 = 6311 N, Bekker n = 1.1, k_c = 0) and its power-law scaling
//! z(k_phi2) / z(k_phi1) = (k_phi2 / k_phi1)^(-1 / (n + 0.5)) across a 5× stiffness sweep
//! k_phi = 0.6 and 3.0 MPa/m^n (staying in Bekker–Wong's small-sinkage chord regime z/R ≤ 0.40),
//! plus left–right symmetry and absence of sinkage channels on rigid terrain.

use crate::common::*;

fn drive(terrain: &[(&str, Value)]) -> Project {
    let mut bld = B::new("HMMWV on soil", "");
    // HMMWV_DoubleWishbone spindle z = -0.0263 m, RigidTire radius = 0.467 m -> tire bottom at z_chassis - 0.493 m.
    // Start gently at z = 0.60 m from rest and pull slowly into virgin soil under 28% throttle (v ≈ 0.3–0.4 m/s)
    // so each wheel develops the quasi-static forward-half-arc plastic contact patch assumed by Bekker–Wong rolling
    // rigid-wheel theory without significant SCM viscous damping (R_d · dz/dt ≪ K_phi · z^n).
    let v = bld.add(
        "vehicle_wheeled",
        "HMMWV",
        360.0,
        200.0,
        &[
            ("model", ch("HMMWV (full)")),
            ("tire", ch("Rigid")),
            ("init_pos", v3(-5.0, 0.0, 0.60)),
            ("init_speed", n(0.0)),
        ],
    );
    let t = bld.add("vehicle_terrain", "Soil", 200.0, 380.0, terrain);
    let d = bld.add("vehicle_driver", "Driver", 520.0, 380.0, &[("throttle", f(FnSpec::Const { v: 0.28 }))]);
    bld.con(t, "vehicle", v, "systems");
    bld.con(d, "vehicle", v, "systems");
    let s = &mut bld.p.study;
    s.t_end = 1.5;
    s.dt = 2e-3;
    s.out_dt = 0.05;
    s.substeps.mode = omp::model::SteppingMode::Fixed;
    s.solver_qr = true;
    bld.p
}

#[test]
fn vehicle_scm_sinkage() {
    if crate::common::skip_if_slow("long run") {
        return;
    }
    // HMMWV rigid tire geometry (HMMWV_RigidTire.cpp) and Bekker-Wong parameters (n = 1.1, kc = 0)
    let (b_tire, d_tire, n_exp) = (0.254f64, 0.934f64, 1.1f64);
    let w_wheel = 2573.14 * 9.81 / 4.0;
    let bekker_z =
        |kphi: f64| (3.0 * w_wheel / ((3.0 - n_exp) * b_tire * kphi * d_tire.sqrt())).powf(2.0 / (2.0 * n_exp + 1.0));

    // Refined 4 cm SCM grid (resolution = 0.04 m, ~6.4 cells across the 25.4 cm tire width)
    let soil = |kphi: f64| {
        [
            ("type", ch("SCM deformable soil")),
            ("length", n(20.0)),
            ("width", n(6.0)),
            ("resolution", n(0.04)),
            ("kphi", n(kphi)),
        ]
    };
    let mut mean = vec![];
    for (kphi, tol) in [(0.6e6, 0.16), (3.0e6, 0.10)] {
        // 16% at soft k_phi=0.6 MPa/m^n (z/R ~ 0.35, finite-chord + elastic rebound bias ~13%);
        // 10% at stiffer k_phi=3.0 MPa/m^n (z/R ~ 0.14, measured ~7.1% below Bekker-Wong).
        let r = run(&drive(&soil(kphi)), 0);
        let z_bw = bekker_z(kphi);
        let s: Vec<f64> = ["wheel 1L", "wheel 1R", "wheel 2L", "wheel 2R"]
            .iter()
            .map(|w| *channel(&r, "Soil", &format!("{w} soil sinkage")).last().unwrap())
            .collect();
        // left-right symmetry on both front and rear axles
        assert!(rel(s[0], s[1]) < 0.02, "kphi {kphi}: front L/R sinkage {} vs {} m", s[0], s[1]);
        assert!(rel(s[2], s[3]) < 0.02, "kphi {kphi}: rear L/R sinkage {} vs {} m", s[2], s[3]);
        let m_s = s.iter().sum::<f64>() / 4.0;
        assert!(rel(m_s, z_bw) < tol, "kphi {kphi}: mean sinkage {m_s} m vs Bekker-Wong {z_bw} m (wheels {s:?})");
        mean.push(m_s);
    }
    // Bekker-Wong K_phi power-law scaling: z2 / z1 = (kphi2 / kphi1)^(-1 / (n + 0.5))
    // 10% tolerance covers elastic rebound & finite-sinkage chord curvature between soft and stiff soil (measured 6.9%).
    let ratio_bw = (3.0e6f64 / 0.6e6).powf(-1.0 / (n_exp + 0.5));
    let ratio_got = mean[1] / mean[0];
    assert!(
        rel(ratio_got, ratio_bw) < 0.10,
        "K_phi sinkage ratio {ratio_got} vs Bekker-Wong {ratio_bw} (means {mean:?})"
    );

    // rigid terrain: no sinkage channels
    let r = run(&drive(&[("type", ch("Rigid box patch")), ("length", n(40.0)), ("width", n(10.0))]), 0);
    assert!(!r.channels.iter().any(|c| c.name.contains("soil sinkage")));
}
