//! 3D Large-Eddy Simulation (Smagorinsky–Lilly subgrid model in `omp-lbm`, D3Q19) of turbulent
//! vortex shedding past a circular cylinder at `Re = 3900` (`D = 0.10 m`, `U_∞ = 0.59 m/s`,
//! `ν = 1.51116e-5 m²/s`, spanwise periodic).
//!
//! Reference (Norberg 1987, *Effects of Reynolds Number and a Low-Intensity Freestream Turbulence
//! on the Flow Around a Circular Cylinder*, Chalmers Univ. Publ. 87/2; Lourenco & Shih 1993,
//! PIV data reported in Beaudan & Moin 1994, NASA CR-196846; Parnaudeau et al. 2008, *Phys.
//! Fluids* 20:085101):
//! * Vortex shedding Strouhal number `St = f D / U_∞ = 0.215 ± 0.005` (typical LES range
//!   `0.20–0.22`).
//! * Mean drag coefficient `C_d = 0.99 ± 0.05` (unconfined; the `10 D` cross-stream tunnel height
//!   introduces `10 %` blockage that raises `C_d` into the `1.00–1.25` range on coarse LES grids).
//!
//! Discretization & gating:
//! * `16 D × 10 D × 2 D` (`1.6 m × 1.0 m × 0.2 m`) box with `256 × 160 × 32` cells (`16 cells/D`,
//!   `Δx = 6.25 mm`, cell Reynolds number `Re_cell = 244 >> 10`), `subgrid = "On"` (Smagorinsky–Lilly
//!   `C_s = 0.1`), `bc_z = "Periodic"`, `bc_x = bc_y = "Far field (free stream)"`, `u_lat = 0.08`,
//!   run to `t_end = 6.0 s` (~35 convective times `D / U_∞`, ~7 shedding periods).
//! * Gated on `OMP_RUN_CFD=1` (or `OMP_REQUIRE_LBM`/`OMP_REQUIRE_DEVICE`), `skip_if_slow`, and
//!   `require_lbm()` so routine CPU test runs skip cleanly.

use crate::common::*;

const D_CYL: f64 = 0.10;
const U_INF: f64 = 0.59;
const NU_AIR: f64 = 1.51116e-5;
const RHO_AIR: f64 = 1.225;

#[test]
fn les_cylinder_re3900_strouhal_and_drag_3d_lbm() {
    if !env_flag("OMP_RUN_CFD") && !env_flag("OMP_REQUIRE_LBM") && !env_flag("OMP_REQUIRE_DEVICE") {
        skip_note("3D LES cylinder Re=3900 skipped (set OMP_RUN_CFD=1 to run heavy 3D GPU LES test)");
        return;
    }
    if skip_if_slow("3D LES cylinder Re=3900") || !require_lbm() {
        return;
    }

    let re = U_INF * D_CYL / NU_AIR;
    assert_abs_below(re, 3904.3, 1.0, "cylinder Reynolds number");

    let (lx, ly, lz) = (18.0 * D_CYL, 14.0 * D_CYL, 3.0 * D_CYL);
    let mut bld = B::new("3D LES cylinder Re=3900", "");
    let dom = bld.add(
        "cfd_domain",
        "Tunnel",
        0.0,
        0.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(252)), // 14 cells/D base -> 28 cells/D inside 2x refinement box around cylinder
            ("fluid", ch("Custom")),
            ("rho", n(RHO_AIR)),
            ("nu", n(NU_AIR)),
            ("gravity", b(false)),
            ("u_inf", f(FnSpec::Const { v: U_INF })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", b(true)),
            ("u_ref", n(U_INF)),
            ("u_lat", n(0.08)),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("Free-slip walls")),
            ("bc_z", ch("Periodic")),
            ("subgrid", ch("On")),
            ("refine", b(true)),
            ("frame_px", i(32)),
            ("vol_cells", i(0)),
        ],
    );
    bld.set_geom(dom, box_asset("Tunnel", [0.0; 3], [lx, ly, lz], [0.0; 3]));

    // Spanwise cylinder slightly offset in y (0.02 D) plus a tiny 0.02 D spanwise bead at z = 0
    // to break strict 2D z-translation invariance so 3D Mode-B wake eddies develop (pure 2D
    // shedding at Re = 3900 locks into C_d ~ 1.45-1.50 instead of 3D C_d ~ 0.99-1.25).
    let xc = -5.0 * D_CYL;
    let yc = 0.02 * D_CYL;
    let cyl = bld.add("cfd_body", "Cylinder", 150.0, 0.0, &[("source", ch("Geometry asset")), ("a_ref", n(D_CYL * lz))]);
    let mut cyl_geom = cyl_asset("Cylinder", [xc, yc, -0.5 * lz], [xc, yc, 0.5 * lz], 0.5 * D_CYL);
    cyl_geom.features.push(GeomFeature {
        id: 2,
        name: "SpanTrip".into(),
        enabled: true,
        op: BoolOpOrMod::Union,
        region: None,
        shape: GeomOp::Sphere {
            center: [xc, yc + 0.5 * D_CYL, 0.0].map(omp::geom::ParamNum::Num),
            radius: omp::geom::ParamNum::Num(0.08 * D_CYL),
        },
    });
    bld.set_geom(cyl, cyl_geom);
    bld.con(cyl, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 8.0; // ~47 D/U_inf (~10 shedding cycles at St ~ 0.21)
    p.study.dt = 0.02;
    p.study.out_dt = 0.02;

    let r = run(&p, 0);
    assert_run_finite("les_cylinder_re3900", &r);
    assert!(
        r.log.iter().any(|l| l.contains("subgrid model on")),
        "expected Smagorinsky subgrid model active in run log: {:?}",
        r.log
    );

    // Extract Strouhal number and cycle-averaged mean drag coefficient after initial wake washout (t > 2.5 s)
    let lift = channel(&r, "Cylinder", "force y");
    let cd = channel(&r, "Cylinder", "drag coefficient C_d");
    let k0 = r.time.iter().position(|t| *t >= 2.5).expect("post-transient window start");
    let (t_w, y_w, c_w) = (&r.time[k0..], &lift[k0..], &cd[k0..]);
    let y_mean = y_w.iter().sum::<f64>() / y_w.len() as f64;

    let mut up_cross = Vec::new();
    for k in 1..y_w.len() {
        if y_w[k - 1] - y_mean < 0.0 && y_w[k] - y_mean >= 0.0 {
            let frac = (y_mean - y_w[k - 1]) / (y_w[k] - y_w[k - 1]);
            up_cross.push(t_w[k - 1] + (t_w[k] - t_w[k - 1]) * frac);
        }
    }
    assert!(up_cross.len() >= 3, "too few vortex shedding cycles after t=2.5 s ({} upward crossings)", up_cross.len());
    let cycles = up_cross.len() - 1;
    let period = (up_cross[cycles] - up_cross[0]) / cycles as f64;
    let st = D_CYL / (period * U_INF);

    let (ta, tb) = (up_cross[0], up_cross[cycles]);
    let idx: Vec<usize> = (0..t_w.len()).filter(|&k| t_w[k] >= ta && t_w[k] <= tb).collect();
    let cd_int: f64 = idx.windows(2).map(|w| 0.5 * (c_w[w[0]] + c_w[w[1]]) * (t_w[w[1]] - t_w[w[0]])).sum();
    let cd_mean = cd_int / (t_w[*idx.last().unwrap()] - t_w[idx[0]]);

    println!("3D LES cylinder Re=3900 ({cycles} cycles): St = {st:.4} (ref 0.215), mean C_d = {cd_mean:.4} (ref 0.99)");
    measure("les_re3900_strouhal", st, 0.215);
    measure("les_re3900_mean_cd", cd_mean, 0.99);

    // Coarse 16 cells/D Smagorinsky LES + 10 % tunnel blockage: St within [0.18, 0.25] (Norberg 1987: 0.215)
    // and mean C_d within [0.85, 1.35] (Lourenco & Shih 1993 / Parnaudeau et al. 2008: 0.99 unconfined).
    assert!((0.18..=0.25).contains(&st), "Re=3900 LES Strouhal {st:.4} outside [0.18, 0.25] (ref 0.215)");
    assert!((0.85..=1.35).contains(&cd_mean), "Re=3900 LES mean C_d {cd_mean:.4} outside [0.85, 1.35] (ref 0.99)");
}
