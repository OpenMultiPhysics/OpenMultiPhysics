use crate::prelude::*;
use omp_core::cfd::defs::{BCS, BODY_SOURCES, DIMS, FLUIDS};
use omp_core::materials::{MaterialAppearance, find_builtin_material};
use std::f64::consts::PI;

/// Valve opening angles [deg] swept across cases (`0 deg` = closed, `90 deg` = full open).
const ANGLES_DEG: [f64; 3] = [30.0, 60.0, 85.0];

/// Hollow circular pipe wall (`D = 1.80 m`, `R = 0.90 m`) spanning `x in [-4.49, 8.09] m`
/// inside the `12.6 m x 2.20 m x 2.20 m` fluid domain.
fn pipe_wall_asset() -> GeometryAsset {
    cad_csg(
        "ButterflyPipeWall",
        vec![
            (
                "PipeEnclosure",
                BoolOpOrMod::Union,
                GeomOp::Box {
                    center: pv3([1.8, 0.0, 0.0]),
                    size: pv3([12.58, 2.18, 2.18]),
                    rot_deg: pv3([0.0; 3]),
                },
            ),
            (
                "CircularBore",
                BoolOpOrMod::Subtract,
                GeomOp::Cylinder {
                    a: pv3([-4.6, 0.0, 0.0]),
                    b: pv3([8.2, 0.0, 0.0]),
                    radius: pnum(0.90),
                },
            ),
        ],
    )
}

/// Symmetric biconvex butterfly valve lens disc (`D_disc = 1.74 m`, max thickness `0.36 m` = `0.20 D`,
/// stem radius `0.08 m` along `z`) rotated about the vertical stem axis `z` by case parameter `alpha` [deg]:
/// `alpha = 0 deg` faces normal to `+x` (closed), `alpha = 90 deg` aligns edge-on with `+x` (full open).
fn butterfly_disc_asset() -> GeometryAsset {
    let mut asset = cad_csg(
        "ButterflyValveDisc",
        vec![
            (
                "DiscRim",
                BoolOpOrMod::Union,
                GeomOp::Cylinder {
                    a: pv3([-0.04, 0.0, 0.0]),
                    b: pv3([0.04, 0.0, 0.0]),
                    radius: pnum(0.87),
                },
            ),
            (
                "UpstreamLensFace",
                BoolOpOrMod::Union,
                GeomOp::Cone {
                    a: pv3([-0.035, 0.0, 0.0]),
                    b: pv3([-0.18, 0.0, 0.0]),
                    ra: pnum(0.868),
                    rb: pnum(0.14),
                },
            ),
            (
                "DownstreamLensFace",
                BoolOpOrMod::Union,
                GeomOp::Cone {
                    a: pv3([0.035, 0.0, 0.0]),
                    b: pv3([0.18, 0.0, 0.0]),
                    ra: pnum(0.868),
                    rb: pnum(0.14),
                },
            ),
            (
                "ValveStem",
                BoolOpOrMod::Union,
                GeomOp::Cylinder {
                    a: pv3([0.0, 0.0, -0.89]),
                    b: pv3([0.0, 0.0, 0.89]),
                    radius: pnum(0.08),
                },
            ),
        ],
    );
    let rot_id = asset.alloc_feature_id();
    asset.features.push(GeomFeature {
        id: rot_id,
        name: "OpeningAngle".into(),
        enabled: true,
        op: BoolOpOrMod::Modify,
        region: None,
        shape: GeomOp::Transform {
            translate: pv3([0.0; 3]),
            rot_deg: [pnum(0.0), pnum(0.0), ParamNum::Expr("alpha".into())],
            scale: pnum(1.0),
        },
    });
    asset
}

/// 3D internal water flow through a circular butterfly valve across three opening angles
/// (`alpha = 30 deg`, `60 deg`, `85 deg`), matching the geometry and flow conditions of
/// X. G. Song & Y. C. Park (Proc. WCECS 2007).
///
/// Reference parameters and expected trends:
/// - Circular pipe `D = 1.80 m` (`A = 2.545 m^2`, `d_in = 70.87 in`), biconvex lens disc
///   (`D_disc = 1.74 m`, max thickness `0.36 m` = `0.20 D`).
/// - Water at 20 deg C (`rho = 998.2 kg/m^3`, `nu = 1.004e-6 m^2/s`, `S_g = 0.9982`),
///   uniform inlet speed `U_in = 3.0 m/s` (`Q = 7.634 m^3/s = 121,000 US GPM`, `Re_D = 5.38e6`,
///   dynamic pressure `q = 0.5 * rho * U_in^2 = 4.49 kPa`).
/// - Flow coefficient `C_v = Q [GPM] * sqrt(S_g / dP [psi])` and torque coefficient
///   `C_t = T_z / (dP * D^3)`:
///   - Loss coefficient `K = dP / q` falls steeply by ~1.5-2 orders of magnitude from `30 deg`
///     (heavily throttled, `K ~ 15-30`, `C_v ~ 2.5-3.5e4`) through `60 deg` (`K ~ 1.5-3.0`,
///     `C_v ~ 8-12e4`) to `85 deg` (nearly full open, `K ~ 0.2-0.5`, `C_v ~ 2.2-3.0e5`).
///   - Hydrodynamic closing torque `T_z` about the valve stem (`z` axis) exhibits the classic
///     non-monotonic butterfly-valve peak in the intermediate `60-75 deg` range before dropping
///     near `85 deg` (Song & Park 2007).
pub fn build() -> Project {
    let mut b = B::new(
        "Butterfly valve flow and hydrodynamic torque across opening angles (3D CFD, cases)",
        "3D turbulent water flow through a large-diameter circular butterfly valve across three \
         opening angles (30 deg throttled, 60 deg partially open, 85 deg nearly full open), based \
         on the numerical benchmark of X. G. Song & Y. C. Park (Proc. WCECS 2007). A circular pipe \
         of diameter D = 1.80 m (A = 2.545 m^2) houses a symmetric biconvex lens butterfly disc \
         (diameter 1.74 m, maximum thickness 0.36 m = 0.20 D, vertical stem along z) rotated by the \
         case parameter [alpha] (0 deg = closed, 90 deg = full open). Water at 20 deg C \
         (rho = 998.2 kg/m^3, nu = 1.004e-6 m^2/s) enters uniformly at U_in = 3.0 m/s \
         (Q = 7.634 m^3/s = 121,000 US GPM, Re_D = 5.38e6, q = 0.5*rho*U_in^2 = 4.49 kPa) through \
         the x- inlet face and exits at a zero-gauge Zou-He pressure outlet (x+ face; free-slip y/z \
         outer box faces keep the x- inflow profile uniform across the circular pipe bore carved by \
         the translucent `Pipe wall` body). `omp-lbm` (252 x 44 x 44 D3Q19 LES cells, dx = 50 mm, \
         36 cells across the pipe diameter) computes the deflected high-speed gap jets, asymmetric \
         recirculation wake, pressure drop dP = p_up - p_down, and hydrodynamic closing torque T_z \
         on 'Valve disc'. Expected trends (Song & Park 2007): as opening angle increases from 30 deg \
         to 60 deg to 85 deg, pressure loss K = dP / q falls steeply from ~15-30 to ~1.5-3.0 to \
         ~0.2-0.5, raising flow coefficient C_v = Q_GPM * sqrt(S_g / dP_psi) by roughly an order of \
         magnitude (~3e4 to ~1e5 to ~2.5e5), while hydrodynamic torque T_z peaks in the intermediate \
         opening range before subsiding near full open. Plots: 'Downstream probe' pressure difference \
         (-dP relative to 'Upstream probe'), 'Valve disc' drag and torque z, and 'Wake probe' velocity.",
    );

    if let Some(mut m) = find_builtin_material("nbk7") {
        m.id = "valve_pipe_glass".into();
        m.name = "Translucent Valve Pipe Housing".into();
        m.color = [195, 220, 236, 255];
        m.appearance = Some(MaterialAppearance {
            color: [195, 220, 236, 255],
            roughness: 0.10,
            opacity: 0.20,
            transmission: 0.85,
            ior: 1.47,
            ..Default::default()
        });
        b.p.materials.push(m);
    }
    b.add_pbr_color(
        "al_6061_t6",
        "valve_disc_bronze",
        "Machined Valve Bronze",
        [184, 146, 86, 255],
        0.88,
        0.26,
    );

    // Domain: x in [-4.5, 8.1] (12.6 m = 2.5 D upstream + 4.5 D downstream), y, z in [-1.1, 1.1] (2.2 m).
    // 252 x 44 x 44 = 487,872 cells (dx = 50 mm, 36 cells across the 1.80 m pipe bore).
    // bc_x = Parabolic inlet / pressure outlet with bc_y/bc_z = Free-slip gives a uniform 3.0 m/s
    // plug inlet at x- and a true Zou-He zero-gauge pressure outlet at x+.
    let dom = b.add(
        "cfd_domain",
        "Water pipe",
        420.0,
        280.0,
        &[
            ("dim", ch(DIMS[1])),
            ("cells", i(252)),
            ("fluid", ch(FLUIDS[1])), // Water (20 deg C)
            ("u_inf", fc(3.0)),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", yes()),
            ("bc_x", ch(BCS[3])), // Uniform inlet (with free-slip y/z) / Zou-He pressure outlet
            ("bc_y", ch(BCS[4])), // Free-slip outer box walls (pipe bore provides real no-slip wall)
            ("bc_z", ch(BCS[4])), // Free-slip outer box walls
            ("gravity", no()),
            ("u_ref", n(18.0)), // Covers ~15-16 m/s throat jet speed at 30 deg opening
            ("u_lat", n(0.12)),
            ("revox", i(1)),
            ("frame_px", i(320)),
            ("vol_cells", i(50000)),
        ],
    );
    b.set_geom(dom, box_asset("Water pipe", [1.8, 0.0, 0.0], [12.6, 2.2, 2.2], [0.0; 3]));

    let pipe_wall = b.add(
        "cfd_body",
        "Pipe wall",
        160.0,
        160.0,
        &[
            ("source", ch(BODY_SOURCES[1])),
            ("gravity", no()),
        ],
    );
    b.set_geom(pipe_wall, pipe_wall_asset());
    if let Some(c) = b.p.comp_mut(pipe_wall) {
        c.material = Some("valve_pipe_glass".into());
    }

    let r_pipe = 0.90;
    let valve_disc = b.add(
        "cfd_body",
        "Valve disc",
        160.0,
        360.0,
        &[
            ("source", ch(BODY_SOURCES[1])),
            ("a_ref", n(PI * r_pipe * r_pipe)),
            ("gravity", no()),
        ],
    );
    b.set_geom(valve_disc, butterfly_disc_asset());
    if let Some(c) = b.p.comp_mut(valve_disc) {
        c.material = Some("valve_disc_bronze".into());
    }

    // Pressure drop probes (Upstream vs Downstream via ref_probe) and wake jet probe 1 D downstream.
    let p_up = b.add("cfd_probe", "Upstream probe", 680.0, 140.0, &[("pos", v3(-3.0, 0.0, 0.0))]);
    let p_wake = b.add("cfd_probe", "Wake probe", 680.0, 280.0, &[("pos", v3(1.8, 0.35, 0.0))]);
    let p_down = b.add(
        "cfd_probe",
        "Downstream probe",
        680.0,
        420.0,
        &[("pos", v3(6.5, 0.0, 0.0)), ("ref_probe", txt("Upstream probe"))],
    );

    for c in [pipe_wall, valve_disc, p_up, p_wake, p_down] {
        b.con(c, "domain", dom, "objects");
    }

    b.p.cases.cases = ANGLES_DEG.iter().map(|a| Case::new(format!("{a:.0} deg opening"))).collect();
    b.p.cases.params = vec![CaseParam {
        name: "alpha".into(),
        unit: "deg".into(),
        description: "valve opening angle (0 = closed, 90 = fully open)".into(),
        values: ANGLES_DEG.to_vec(),
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 6.0;
    s.dt = 0.05;
    s.out_dt = 0.10;
    b.p
}
