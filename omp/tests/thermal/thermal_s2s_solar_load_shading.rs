//! Direct solar load with shading: `Q = α G Σ cosθ A v` (lit fraction `v` by shadow rays against the BVH).
//!
//! * Unshaded horizontal plate, sun 60° above the horizon: `Q = α G A sin60°`; vertical wall facing +x, sun from
//!   azimuth 90° (towards +x) at 30° elevation: `Q = α G A cos30°`; a wall facing away absorbs nothing. All exact
//!   (no shadows, every shadow ray free): 1e-12.
//! * Roof `[0.5, 2.5] × [0, 2]` at z = 1 above a floor `[0, 2]²`, sun from +x at 45°: the shadow of the roof on the
//!   floor is `x ∈ [−0.5, 1.5]` (shift `h/tan 45° = 1`), so 25 % of the floor stays lit and
//!   `Q_floor = α G sin45° · 4 m² · 0.25`, the roof is fully lit. The lit fraction is a Halton estimate with
//!   4e4 shadow rays per surface (edge-localized error well below 1 %): tolerance 1.5 %.
//! * `scale_fn` scales a time function (the solar heat source of the thermal network): `0.5 · G(t)`.

use crate::common::assert_abs_below;
use omp::model::FnSpec;
use omp::radiation::*;

#[test]
fn s2s_solar_load_and_shading() {
    let (alpha, g) = (0.6, 900.0);
    // unshaded plates and walls
    let plate = Surface::rectangle("plate", [0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.8, alpha);
    let wall = Surface::rectangle("wall", [5.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 0.8, alpha); // normal +x
    let back = Surface::rectangle("back", [-5.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], 0.8, alpha); // normal −x
    let scene = Scene::new(&[plate, wall, back]).unwrap();
    let q = solar_absorbed(&scene, &[alpha; 3], sun_direction(0.0, 60.0), g, 512);
    let exact = alpha * g * 60f64.to_radians().sin();
    assert!((q[0] - exact).abs() < 1e-9 * exact, "plate {} vs {exact}", q[0]);
    let q = solar_absorbed(&scene, &[alpha; 3], sun_direction(90.0, 30.0), g, 512);
    // the sunlit wall: the 5 m offset of the wall in x does not shade it (plate lies behind: z = 0 plane, wall above x = 5)
    let exact = alpha * g * 30f64.to_radians().cos();
    assert!((q[1] - exact).abs() < 1e-9 * exact, "wall {} vs {exact}", q[1]);
    assert_eq!(q[2], 0.0, "the wall facing away must absorb nothing");

    // roof shading the floor
    let floor = Surface::rectangle("floor", [0.0; 3], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], 0.8, alpha);
    let roof = Surface::rectangle("roof", [0.5, 0.0, 1.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], 0.8, alpha);
    let scene = Scene::new(&[floor, roof]).unwrap();
    let q = solar_absorbed(&scene, &[alpha; 2], sun_direction(90.0, 45.0), g, 40_000);
    let s45 = 45f64.to_radians().sin();
    let floor_exact = alpha * g * s45 * 4.0 * 0.25;
    let roof_exact = alpha * g * s45 * 4.0;
    assert!((q[0] - floor_exact).abs() < 0.015 * floor_exact, "floor {} vs {floor_exact}", q[0]);
    assert!((q[1] - roof_exact).abs() < 1e-9 * roof_exact, "roof {} vs {roof_exact}", q[1]);

    // time function scaling
    let f = scale_fn(&FnSpec::Ramp { y0: 100.0, slope: 2.0 }, 0.5);
    assert_abs_below(f.eval(10.0), 60.0, 1e-12, "f.eval(10.0)");
}
