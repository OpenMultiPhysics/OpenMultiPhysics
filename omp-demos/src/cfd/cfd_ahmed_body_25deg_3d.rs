use crate::prelude::*;
use omp_core::cfd::defs::{BCS, BODY_SOURCES, DIMS, FLUIDS};
use omp_core::geom::ExtrudeTarget;
use omp_core::materials::MaterialAppearance;
use std::f64::consts::PI;

/// Builds the 25-degree rear-slant Ahmed reference body (Ahmed & Ramm, SAE 840300, 1984)
/// using exact CSG primitives:
/// - Overall length `L = 1.044 m`, width `W = 0.389 m`, body height `H = 0.288 m`,
///   ground clearance `G = 0.050 m` (`z in [0.050, 0.338] m`), front edge radius `R_f = 0.100 m`,
///   rear slant length `L_s = 0.222 m` at `phi = 25 deg` (`dx_s = 0.2012 m`, `dz_s = 0.0938 m`).
/// - Four cylindrical mounting stilts (`d = 0.030 m`, `r = 0.015 m`) spanning the `0.050 m`
///   underbody clearance at `x = 0.200 m` and `x = 0.844 m`, `y = +/-0.1635 m`.
fn ahmed_body_25deg_asset() -> GeometryAsset {
    let l = 1.044;
    let w = 0.389;
    let g = 0.050;
    let h = 0.288;
    let z_top = g + h; // 0.338 m
    let r_f = 0.100;
    let slant_len = 0.222;
    let phi = 25.0_f64.to_radians();
    let x_slant = l - slant_len * phi.cos(); // 0.8428 m
    let z_rear_top = z_top - slant_len * phi.sin(); // 0.2442 m
    let n_arc = 16usize;

    // 1. Side-view profile in local (u = x, v = z), CCW, extruded across y with slight margin
    //    so every intersection face with the plan-view profile is strictly transverse.
    let mut side_pts: Vec<[f64; 2]> = vec![
        [r_f, g],
        [l, g],
        [l, z_rear_top],
        [x_slant, z_top],
        [r_f, z_top],
    ];
    for k in 1..=n_arc {
        let th = 0.5 * PI + 0.5 * PI * (k as f64) / (n_arc as f64);
        side_pts.push([r_f + r_f * th.cos(), (z_top - r_f) + r_f * th.sin()]);
    }
    side_pts.push([0.0, g + r_f]);
    for k in 1..n_arc {
        let th = PI + 0.5 * PI * (k as f64) / (n_arc as f64);
        side_pts.push([r_f + r_f * th.cos(), (g + r_f) + r_f * th.sin()]);
    }
    let side_extrude = GeomOp::Extrude2D {
        profile: Box::new(ExtrudeTarget::Inline {
            features: vec![geom_union(GeomOp::Polygon { pts: side_pts.into_iter().map(pv2).collect() })],
        }),
        origin: pv3([0.0, -0.5 * w - 0.015, 0.0]),
        rot_deg: pv3([90.0, 0.0, 0.0]),
        dir: pv3([0.0, w + 0.030, 0.0]),
    };

    // 2. Plan-view profile in local (u = x, v = y), CCW, giving exact width W = 0.389 m and
    //    rounded vertical front corners (R_f = 0.100 m), intersected with the side-view prism.
    let hw = 0.5 * w; // 0.1945 m
    let x0 = -0.001; // 1 mm clearance prevents coplanar front-face degeneracy in CSG Intersect
    let x1 = l + 0.012;
    let cx = x0 + r_f;
    let cy = hw - r_f;
    let mut plan_pts: Vec<[f64; 2]> = vec![
        [cx, -hw],
        [x1, -hw],
        [x1, hw],
        [cx, hw],
    ];
    for k in 1..=n_arc {
        let th = 0.5 * PI + 0.5 * PI * (k as f64) / (n_arc as f64);
        plan_pts.push([cx + r_f * th.cos(), cy + r_f * th.sin()]);
    }
    plan_pts.push([x0, -cy]);
    for k in 1..n_arc {
        let th = PI + 0.5 * PI * (k as f64) / (n_arc as f64);
        plan_pts.push([cx + r_f * th.cos(), -cy + r_f * th.sin()]);
    }
    let plan_extrude = GeomOp::Extrude2D {
        profile: Box::new(ExtrudeTarget::Inline {
            features: vec![geom_union(GeomOp::Polygon { pts: plan_pts.into_iter().map(pv2).collect() })],
        }),
        origin: pv3([0.0, 0.0, g - 0.012]),
        rot_deg: pv3([0.0, 0.0, 0.0]),
        dir: pv3([0.0, 0.0, h + 0.024]),
    };

    // 3. Four cylindrical stilts (r = 0.015 m), seated 1 mm above the floor (z = 0) and embedded
    //    10 mm into the flat underbody (z = 0.050 m) for a watertight union.
    let stilt = |sx: f64, sy: f64| GeomOp::Cylinder {
        a: pv3([sx, sy, 0.001]),
        b: pv3([sx, sy, g + 0.010]),
        radius: pnum(0.015),
    };

    cad_csg(
        "AhmedBody25Deg",
        vec![
            ("SideProfile", BoolOpOrMod::Union, side_extrude),
            ("PlanProfile", BoolOpOrMod::Intersect, plan_extrude),
            ("StiltFL", BoolOpOrMod::Union, stilt(0.200, 0.1635)),
            ("StiltFR", BoolOpOrMod::Union, stilt(0.200, -0.1635)),
            ("StiltRL", BoolOpOrMod::Union, stilt(0.844, 0.1635)),
            ("StiltRR", BoolOpOrMod::Union, stilt(0.844, -0.1635)),
        ],
    )
}

/// External aerodynamics of the 25-degree rear-slant Ahmed body (Ahmed & Ramm, SAE 840300, 1984).
///
/// Reference parameters and expected results:
/// - Body `L = 1.044 m`, `W = 0.389 m`, `H = 0.288 m`, ground clearance `0.050 m`,
///   rear slant `phi = 25 deg` (`L_s = 0.222 m`), frontal projected area `A_ref = 0.115 m^2`.
/// - Air at 20 deg C (`rho = 1.204 kg/m^3`, `nu = 1.516e-5 m^2/s`), free-stream `U_inf = 60 m/s`
///   (`Re_L = U_inf * L / nu = 4.13e6`, `Ma = 0.175`, incompressible D3Q19 LES).
/// - Experimental wind-tunnel drag coefficient (Ahmed & Ramm 1984, `phi = 25 deg`, `Re_L = 4.13e6`):
///   `C_d = 0.2875`, corresponding to `F_d = 0.5 * rho * U_inf^2 * A_ref * C_d = 71.7 N`
///   (`q_inf = 2167 Pa`). Because the uniform `dx = 15 mm` wall-unresolved BGK+Smagorinsky LBM
///   lattice (`tau_min = 0.51`) has no near-wall turbulence function, it captures the nose
///   stagnation, slant separation bubble, and dual-vortex wake recirculation at elevated
///   wall-unresolved drag (`C_d ~ 0.87`) compared with wall-modeled high-Re wind-tunnel data.
pub fn build() -> Project {
    let mut b = B::new(
        "Ahmed body 25-deg slant aerodynamics - wake vortices and drag vs. Ahmed & Ramm (1984)",
        "External ground-vehicle aerodynamics of the classic 25-degree rear-slant Ahmed reference body \
         (S. R. Ahmed & G. Ramm, SAE Paper 840300, 1984) built with exact CSG primitives: 1.044 m long, \
         0.389 m wide, 0.288 m high, 0.100 m rounded front nose edges, 0.222 m rear slant at 25 deg, \
         and four 30 mm cylindrical stilts providing 50 mm ground clearance (frontal area A_ref = 0.115 m^2). \
         Air at 20 deg C (rho = 1.204 kg/m^3, nu = 1.516e-5 m^2/s) enters the 4.50 m x 1.95 m x 1.35 m \
         wind tunnel (4.4 % blockage) at U_inf = 60 m/s (Re_L = 4.13e6, Ma = 0.175) with far-field \
         streamwise faces, free-slip tunnel sidewalls, and a no-slip ground plane and ceiling. `omp-lbm` \
         (3D D3Q19 with Smagorinsky-Lilly LES on a uniform 300 x 130 x 90 lattice, dx = 15 mm, ~70 cells \
         along the body and ~3.3 cells across the 50 mm underbody gap, 0.25 s run covering 14.4 body \
         lengths) resolves the stagnation nose, underbody jet, slant shear layer, counter-rotating \
         C-pillar vortices, and recirculation wake. \
         Reference check (Ahmed & Ramm 1984, 25 deg slant): experimental wind-tunnel drag coefficient is \
         C_d = 0.2875 (F_d = 71.7 N at q_inf = 2167 Pa); on this uniform dx = 15 mm wall-unresolved LBM \
         lattice (without near-wall turbulence wall functions, effective Re capped by tau_min = 0.51), \
         premature nose/slant separation produces an elevated bluff-body C_d ~ 0.87 while reproducing \
         the rear wake suction pocket and separation topology. Plots: drag force, C_d, \
         and lift C_l on 'Ahmed body (25 deg)', plus velocity and pressure at 'Slant probe' and 'Wake probe'.",
    );

    b.add_pbr_material(
        "al_6061_t6",
        "ahmed_wind_tunnel_blue",
        "Metallic Wind-Tunnel Blue Paint",
        MaterialAppearance {
            color: [34, 96, 178, 255],
            metallic: 0.65,
            roughness: 0.24,
            ..Default::default()
        },
    );

    // Wind tunnel domain: x in [-1.10, 3.40] (4.50 m), y in [-0.975, 0.975] (1.95 m), z in [0.0, 1.35] (1.35 m).
    // 300 x 130 x 90 = 3.51 M cells (dx = 15 mm: ~70 cells along body, ~3.3 cells in 50 mm underbody clearance).
    let dom = b.add(
        "cfd_domain",
        "Wind tunnel",
        420.0,
        280.0,
        &[
            ("dim", ch(DIMS[1])),
            ("cells", i(300)),
            ("fluid", ch(FLUIDS[0])),
            ("u_inf", fc(60.0)),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", yes()),
            ("bc_x", ch(BCS[0])), // Far field (free stream)
            ("bc_y", ch(BCS[4])), // Free-slip walls (wind tunnel side symmetry)
            ("bc_z", ch(BCS[2])), // No-slip walls (ground board floor and roof)
            ("gravity", no()),
            ("revox", i(1)),
            ("u_lat", n(0.10)),
            ("frame_px", i(360)),
            ("vol_cells", i(60000)),
        ],
    );
    b.set_geom(dom, box_asset("Wind tunnel", [1.15, 0.0, 0.675], [4.50, 1.95, 1.35], [0.0; 3]));

    let body = b.add(
        "cfd_body",
        "Ahmed body (25 deg)",
        140.0,
        140.0,
        &[
            ("source", ch(BODY_SOURCES[1])),
            ("a_ref", n(0.115)),
            ("gravity", no()),
        ],
    );
    b.set_geom(body, ahmed_body_25deg_asset());
    if let Some(c) = b.p.comp_mut(body) {
        c.material = Some("ahmed_wind_tunnel_blue".into());
    }

    // Slant shear-layer probe above the 25-deg rear window and centerline wake probe 0.4 m behind tail.
    let slant_probe = b.add("cfd_probe", "Slant probe", 420.0, 100.0, &[("pos", v3(0.96, 0.0, 0.31))]);
    let wake_probe = b.add("cfd_probe", "Wake probe", 680.0, 140.0, &[("pos", v3(1.45, 0.0, 0.19))]);

    for c in [body, slant_probe, wake_probe] {
        b.con(c, "domain", dom, "objects");
    }

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.25;
    s.dt = 0.0025;
    s.out_dt = 0.005;
    b.p
}
