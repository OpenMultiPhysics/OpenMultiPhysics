#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::fe::Selector;
use omp_core::fe::inflation::InflationSpec;
use omp_core::fe::meshops::MeshExt;
use omp_core::geom::{GeomEntityKind, MeshSpec};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// Stagnant-water slab: conductivity [W/(m K)], density [kg/m³], specific heat [J/(kg K)].
const K: f64 = 0.6;
const RHO: f64 = 1000.0;
const CP: f64 = 4180.0;
/// Heat flux into the wall [W/m²] and run time [s].
const Q: f64 = 1000.0;
const T_END: f64 = 60.0;

/// Wall temperature rise of a semi-infinite solid under a constant flux: `2 q √(t/π) / √(k ρ c)`.
fn analytic_rise() -> f64 {
    2.0 * Q * (T_END / std::f64::consts::PI).sqrt() / (K * RHO * CP).sqrt()
}

pub fn build() -> Project {
    let dt_wall = analytic_rise();
    let delta = (K / (RHO * CP) * T_END).sqrt();
    let desc = format!(
        "Boundary-layer mesh on the heated wall of a thermal FE part (meshing option: inflation). A 25 × 25 × 50 mm block of \
         stagnant water (k = {K} W/mK, ρ = {RHO} kg/m³, c = {CP} J/kgK, 20 °C) receives a constant heat flux of {Q} W/m² on its \
         bottom wall (z = 0); the other faces are insulated, so the problem is one-dimensional in z. The thermal front \
         penetrates only δ = √(αt) = {delta_mm:.1} mm in the {T_END} s of the run, far less than the 12.5 mm cells of the base Hexa 8 mesh. \
         The mesh settings therefore inflate 10 hexahedral layers into the block from the wall (first height 0.1 mm, growth 1.3, \
         total ≈ 4.3 mm): the layer cells are stacked columns of height 0.1, 0.13, 0.17 … 1.06 mm that resolve the profile near the wall, \
         and the interior mesh is pushed away from the wall (the wall nodes and the wall face do not move). The run log of the part \
         shows the mesh quality line (aspect ratio up to about 125 in the first layer cells, scaled Jacobian 1.0 since the cells are \
         rectangular) and the inflation summary. \
         Check: the exact wall temperature of a semi-infinite solid under constant flux is T − T₀ = 2q√(t/π)/√(kρc) = {dt_wall:.2} K at \
         {T_END} s (T = {tw:.2} K); the FE wall temperature should agree within a few percent, clearly closer than the same model \
         without the inflation option (remove 'inflation' in the mesh settings of the geometry to compare). \
         Re-run with growth 1.0 or fewer layers to see the effect of the layer thickness.",
        delta_mm = delta * 1e3,
        tw = 293.15 + dt_wall,
    );
    let mut b = B::new("Boundary-layer inflation on a heated FE wall", &desc);
    let slab = b.add(
        "fe_solid",
        "Water slab",
        420.0,
        200.0,
        &[("physics", ch("Thermal (multiphysics)")), ("element", ch("Hexa 8 (corotational)")), ("rho", n(RHO)), ("k", n(K)), ("cp", n(CP)), ("T0", n(293.15)), ("gravity", Value::Bool(false))],
    );
    let mut asset = solid_box_asset([0.0; 3], [0.025, 0.025, 0.05], vec![plane_iface("wall", [0.0; 3], [0.0, 0.0, 1.0])], 0.0125);
    asset.name = "Water slab".into();
    let wall = vec![Selector::Plane { point: [0.0; 3], normal: [0.0, 0.0, 1.0], tol: 1e-6 }];
    asset.mesh_spec = Some(MeshSpec {
        enabled: true,
        shape: ElemShape::Hex8,
        size: 0.0125,
        min_size: 0.0125,
        growth: 1.3,
        ext: MeshExt { inflation: Some(InflationSpec { first_height: 1.0e-4, growth: 1.3, layers: 10, collision_fraction: 0.4, wall, ..Default::default() }), ..Default::default() },
        ..Default::default()
    });
    b.set_geom(slab, asset);
    let q = b.add("heat_flux_bc", "Wall heating", 140.0, 200.0, &[("q", f(FnSpec::Const { v: Q }))]);
    b.con(q, "surface", slab, "wall");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = T_END;
    s.dt = 0.5;
    s.out_dt = 2.0;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 20;
    // residuals of the heat equation are in W: the default absolute tolerance is never met
    s.tol = 1e-6;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
