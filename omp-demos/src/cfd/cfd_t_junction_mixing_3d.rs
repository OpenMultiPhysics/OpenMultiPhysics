use crate::prelude::*;
use omp_core::cfd::defs::{BCS, BODY_SOURCES, DIMS, FLUIDS};
use omp_core::geom::convert::box_face_interfaces;
use omp_core::library::Domain;
use omp_core::materials::{MaterialAppearance, find_builtin_material};

/// Hollow 3D T-junction pipe block (`D = 51 mm` bore): an enclosing block inset 1 mm inside the
/// fluid domain with a vertical `y`-axis inlet header (`R = 25.5 mm`) meeting a horizontal `+x`
/// mixing pipe (`R = 25.4 mm`; the 0.1 mm offset keeps cylinder-cylinder boolean cuts strictly
/// transverse in OCCT) at 90 degrees.
fn t_junction_housing_asset() -> GeometryAsset {
    cad_csg(
        "TJunctionPipeWalls",
        vec![
            (
                "EnclosureBlock",
                BoolOpOrMod::Union,
                GeomOp::Box {
                    center: pv3([0.15, 0.0, 0.0]),
                    size: pv3([0.378, 0.238, 0.078]),
                    rot_deg: pv3([0.0; 3]),
                },
            ),
            (
                "BranchHeaderBore",
                BoolOpOrMod::Subtract,
                GeomOp::Cylinder {
                    a: pv3([0.0, -0.14, 0.0]),
                    b: pv3([0.0, 0.14, 0.0]),
                    radius: pnum(0.0255),
                },
            ),
            (
                "MixingPipeBore",
                BoolOpOrMod::Subtract,
                GeomOp::Cylinder {
                    a: pv3([0.0, 0.0, 0.0]),
                    b: pv3([0.36, 0.0, 0.0]),
                    radius: pnum(0.0254),
                },
            ),
        ],
    )
}

/// 3D T-junction turbulent passive-scalar and thermal mixing plume at Re_D = 27,250,
/// dynamically similar to the ETHZ T-junction benchmark (Walker et al., Nucl. Eng. Des. 239, 2009).
///
/// Reference parameters and conservation checks:
/// - Equal-diameter circular pipes `D = 0.051 m` (`A = 2.043e-3 m^2`), equal branch momentum
///   ratio `M_R = 1.0`, air at 20 deg C (`rho = 1.204 kg/m^3`, `nu = 1.516e-5 m^2/s`, `Sc = 0.7`),
///   branch bulk speed `U_b = 8.1 m/s` (`Re_D = U_b * D / nu = 27,250`, matching Walker et al. 2009).
/// - Two `cfd_inlet` streams on the no-slip `y-` and `y+` faces (`mdot = 0.01992 kg/s` each):
///   - `Cold inlet` (`y-`): `T = 293.15 K`, pure air (`Y_CO2 = 0`, normalized scalar `Theta = 0`).
///   - `Hot tracer inlet` (`y+`): `T = 333.15 K` (`dT = 40 K`), `X_CO2 = 0.10` (`Y_CO2 = 0.1450`, `Theta = 1`).
/// - Exact steady-state conservation balances across the mixing pipe (`U_out = 16.2 m/s`, `Re_mix = 54,500`):
///   - Total mass flow out: `mdot_out = 0.03984 kg/s`.
///   - CO2 tracer flow out: `mdot_CO2 = mdot_hot * Y_CO2,hot = 2.888e-3 kg/s`; fully mixed mean
///     `Y_CO2,mix = 0.0725` (`Theta_mix = 0.500`).
///   - Sensible heat flow out: `Q_out = mdot_hot * (h(333.15 K) - h(293.15 K)) ~ 0.80 kW`;
///     fully mixed mean temperature `T_mix ~ 313.15 K` (`Theta_mix = 0.500`).
pub fn build() -> Project {
    let mut b = B::new(
        "Turbulent scalar and thermal mixing in a 3D T-junction pipe (Walker et al., 2009)",
        "3D turbulent passive-scalar and thermal mixing in a circular 90-degree T-junction pipe \
         (D = 51 mm, Re_D = 27,250, equal momentum ratio M_R = 1.0), dynamically similar to the \
         single-phase T-junction mixing benchmark of C. Walker et al. (Nucl. Eng. Des. 239:116-126, 2009). \
         Two equal streams of air (rho = 1.204 kg/m^3, nu = 1.516e-5 m^2/s, Sc = 0.7, bulk speed 8.1 m/s, \
         mdot = 19.92 g/s each) enter opposite ports of a vertical 51 mm header via two `cfd_inlet` \
         components on the no-slip y- and y+ faces and turn 90 degrees into a 340 mm (6.7 D) horizontal \
         mixing pipe exiting at a zero-gauge Zou-He pressure outlet (x+ face): 'Cold inlet' enters at \
         293.15 K with pure air (Y_CO2 = 0, Theta = 0), while 'Hot tracer inlet' enters at 333.15 K \
         (dT = 40 K) seeded with 10 % mol CO2 (Y_CO2 = 0.1450, Theta = 1). A translucent borosilicate \
         `cfd_body` housing carves the exact circular T-pipe bore inside the 0.38 m x 0.24 m x 0.08 m \
         lattice (152 x 96 x 32 D3Q19 LES cells, dx = 2.5 mm, 20.4 cells across the pipe diameter) with \
         passive temperature and CO2 species transport. Exact conservation checks at steady state \
         (U_mix = 16.2 m/s): total outlet mass flow 39.84 g/s, CO2 mass flow out 2.89 g/s, sensible heat \
         flow out ~0.80 kW, and fully mixed outlet mean Theta_mix = 0.500 (T_mix ~ 313.15 K, \
         Y_CO2,mix = 0.0725). Three centerline probes at 51 mm (1.0 D), 191 mm (3.7 D), and 311 mm \
         (6.1 D) match the Walker et al. downstream measurement stations and track the turbulent \
         shear-layer mixing plume relaxing toward Theta = 0.50.",
    );

    // Translucent glass appearance for the enclosing T-pipe housing so the internal mixing plume is visible.
    if let Some(mut m) = find_builtin_material("nbk7") {
        m.id = "t_junction_glass".into();
        m.name = "Translucent T-Junction Pipe Housing".into();
        m.color = [195, 220, 238, 255];
        m.appearance = Some(MaterialAppearance {
            color: [195, 220, 238, 255],
            roughness: 0.10,
            opacity: 0.20,
            transmission: 0.85,
            ior: 1.47,
            ..Default::default()
        });
        b.p.materials.push(m);
    }

    // Domain box: x in [-0.04, 0.34] (0.38 m), y in [-0.12, 0.12] (0.24 m), z in [-0.04, 0.04] (0.08 m).
    // bc_x = Parabolic inlet / pressure outlet with u_inf = 0 closes x- (u = 0) and gives a true
    // Zou-He zero-gauge pressure outlet on x+; bc_y and bc_z are No-slip walls for both cfd_inlets.
    let dom = b.add(
        "cfd_domain",
        "T-junction",
        420.0,
        280.0,
        &[
            ("dim", ch(DIMS[1])),
            ("cells", i(152)),
            ("fluid", ch(FLUIDS[0])),
            ("u_inf", fc(0.0)),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", no()),
            ("bc_x", ch(BCS[3])), // x- closed (u = 0), x+ Zou-He pressure outlet
            ("bc_y", ch(BCS[2])), // No-slip walls carrying the two cfd_inlet ports
            ("bc_z", ch(BCS[2])), // No-slip walls
            ("gravity", no()),
            ("T0", n(293.15)),
            ("passive_t", yes()),
            ("species", txt("CO2")),
            ("sc", n(0.7)),
            ("u_ref", n(20.0)),
            ("u_lat", n(0.10)),
            ("revox", i(1)),
            ("frame_px", i(320)),
            ("vol_cells", i(50000)),
        ],
    );
    let mut dom_asset = box_asset("T-junction", [0.15, 0.0, 0.0], [0.38, 0.24, 0.08], [0.0; 3]);
    dom_asset.interfaces = box_face_interfaces(
        [0.15, 0.0, 0.0],
        [0.38, 0.24, 0.08],
        ["face x0", "face x1", "face y0", "face y1", "face z0", "face z1"],
        Some(Domain::Fluid),
    );
    b.set_geom(dom, dom_asset);

    let walls = b.add(
        "cfd_body",
        "Pipe walls",
        420.0,
        460.0,
        &[
            ("source", ch(BODY_SOURCES[1])),
            ("gravity", no()),
        ],
    );
    b.set_geom(walls, t_junction_housing_asset());
    if let Some(c) = b.p.comp_mut(walls) {
        c.material = Some("t_junction_glass".into());
    }

    // Two circular inlets centered on (x = 0, z = 0) with radius 23.5 mm (just inside the 25.5 mm bore).
    let mdot_branch = 0.01992; // rho * U_b * (pi * D^2 / 4) = 1.204 * 8.1 * 2.043e-3 kg/s
    let cold_in = b.add(
        "cfd_inlet",
        "Cold inlet",
        120.0,
        180.0,
        &[
            ("flow", fc(mdot_branch)),
            ("T", fc(293.15)),
            ("x_in", txt("O2:0.21, N2:0.79")),
            ("depth", i(2)),
        ],
    );
    b.set_geom(cold_in, circle_asset("Cold inlet opening", [0.0, 0.0], 0.0235));

    let hot_in = b.add(
        "cfd_inlet",
        "Hot tracer inlet",
        120.0,
        360.0,
        &[
            ("flow", fc(mdot_branch)),
            ("T", fc(333.15)),
            ("x_in", txt("CO2:0.10, O2:0.189, N2:0.711")),
            ("depth", i(2)),
        ],
    );
    b.set_geom(hot_in, circle_asset("Hot tracer inlet opening", [0.0, 0.0], 0.0235));

    // Downstream probes matching Walker et al. (2009) stations: 51 mm (1.0 D), 191 mm (3.7 D), 311 mm (6.1 D).
    let p1 = b.add("cfd_probe", "Station 1D (51 mm)", 720.0, 140.0, &[("pos", v3(0.051, 0.0, 0.0))]);
    let p2 = b.add("cfd_probe", "Station 3.7D (191 mm)", 720.0, 280.0, &[("pos", v3(0.191, 0.0, 0.0))]);
    let p3 = b.add("cfd_probe", "Station 6.1D (311 mm)", 720.0, 420.0, &[("pos", v3(0.311, 0.0, 0.0))]);

    b.con(cold_in, "domain", dom, "face y0");
    b.con(hot_in, "domain", dom, "face y1");
    for c in [walls, p1, p2, p3] {
        b.con(c, "domain", dom, "objects");
    }

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.15;
    s.dt = 0.002;
    s.out_dt = 0.003;
    b.p
}
