#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::geom::{GeomDim, GeomEntityKind, GeomInterfaceDef, GeomOp, GeomSelector, GeometryAsset};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// Volume region (all nodes inside the box, not only surface nodes): elements of a volumetric heat source.
fn region(name: &str, min: [f64; 3], max: [f64; 3]) -> GeomInterfaceDef {
    GeomInterfaceDef { name: name.into(), entity_kind: GeomEntityKind::Volume, selectors: vec![GeomSelector::Box { min, max }], surface_only: false, frame_axis: None, default_domain: None }
}

/// A 100 mm FE rod with a volumetric heat source, a fixed-temperature end and a radiating free end (1-D conduction
/// with a nonlinear radiation boundary condition, solved by shooting for the reference).
///
/// With T(0) = T_c, the conduction equation k·T'' = -q gives T(x) = T_c + a·x - q·x²/(2k); the gradient a at the cold end
/// follows from the radiation condition at x = L, -k·T'(L) = ε·σ·(T(L)⁴ - T_env⁴). For k = 2 W/(m·K), q = 3e5 W/m³,
/// L = 0.1 m, T_c = T_env = 300 K, ε = 0.8: T(L) = 653.8 K, T_max = 706.2 K at x = 73.6 mm, radiated power 0.792 W, the rest
/// of the 3 W generated (q·V, V = 1e-5 m³) leaves through the cold end (2.21 W). Without radiation the end would reach
/// T_c + q·L²/(2k) = 1050 K.
pub fn build() -> Project {
    let mut b = B::new(
        "FE rod with volumetric heating and a radiating end",
        "A 100 × 10 × 10 mm rod (k = 2 W/(m·K), ρ = 1500 kg/m³, c_p = 600 J/(kg·K)) of hexahedral thermal finite elements is held at 300 K at one end, heated throughout its volume by a heat source of 3e5 W/m³ (3 W in total, a stand-in for Joule heating) and loses heat from the other end by radiation to 300 K surroundings (ε = 0.8); the four long faces are adiabatic. The 20 000 s transient runs to the steady state (time constant ρ·c_p·L²/(π²·k) ≈ 3 400 s, a few multiples of which). Check: the steady state is the 1-D solution T(x) = T_c + a·x - q·x²/(2k) whose cold-end gradient a satisfies the radiation condition -k·T'(L) = ε·σ·(T(L)⁴ - T_env⁴) at the free end (σ = 5.670e-8 W/(m²·K⁴)): T(L) = 653.8 K, a maximum of 706.2 K at x = 73.6 mm, 0.792 W radiated (σ·ε·A·(T_L⁴ - T_env⁴) with A = 1e-4 m²) and 2.21 W conducted out at the cold end, together the 3 W generated; without the radiation condition (adiabatic end) the end would reach 300 + q·L²/(2k) = 1050 K. The model gives an end temperature of 653.84 K, a maximum of 706.0 K (nodal values on 5 mm elements), a radiated heat flow of 0.7923 W and the volume integral 'JouleHeating | heat power' = 3.000 W; the reaction reported at the fixed end, 2.13 W, is 3 % below the 2.21 W (nodal reaction of linear elements). The heat source selects the elements whose nodes all lie inside its volume region, here the whole rod.",
    );
    let rod = b.add(
        "fe_solid",
        "Rod",
        360.0,
        220.0,
        &[("physics", ch("Thermal (multiphysics)")), ("element", ch("Hexa 8 (corotational)")), ("k", n(2.0)), ("rho", n(1500.0)), ("cp", n(600.0)), ("T0", n(300.0))],
    );
    let (l, w) = (0.1, 0.01);
    b.set_geom_mesh(
        rod,
        solid_box_asset(
            [0.0; 3],
            [l, w, w],
            vec![plane_iface("cold", [0.0; 3], [1.0, 0.0, 0.0]), plane_iface("end", [l, 0.0, 0.0], [1.0, 0.0, 0.0]), region("core", [-0.001, -0.001, -0.001], [l + 0.001, w + 0.001, w + 0.001])],
            0.005,
        ),
        ElemShape::Hex8,
        0.005,
        0.005,
        1.3,
    );
    let cold = b.add("temperature_bc", "ColdEnd", 130.0, 220.0, &[("T", fc(300.0))]);
    b.con(cold, "surface", rod, "cold");
    let rad = b.add("radiation_bc", "RadiatingEnd", 590.0, 220.0, &[("Tenv", fc(300.0)), ("emissivity", n(0.8))]);
    b.con(rad, "surface", rod, "end");
    let src = b.add("heat_source", "JouleHeating", 360.0, 60.0, &[("q", fc(3.0e5))]);
    b.con(src, "region", rod, "core");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 20000.0;
    s.dt = 250.0;
    s.out_dt = 500.0;
    s.integrator = Integrator::EulerImplicit;
    s.gravity = [0.0; 3];
    b.p
}
