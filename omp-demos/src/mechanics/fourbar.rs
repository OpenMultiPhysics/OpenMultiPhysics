use crate::cad_kit::{CadAssembly, example};
use crate::prelude::*;
use serde_json::json;

/// Half the thickness of a link, and the bore and pin radii (mm).
const HALF: f64 = 5.0;
const BORE: f64 = 5.2;
const PIN: f64 = 5.0;

/// A round-ended link between `ends` (x, z) in the layer at `y`, with a pin or a bore at each end (mm).
/// A pin reaches from the link to the far side of the layer that it is given.
fn link(cad: &mut CadAssembly, name: &str, y: f64, ends: [[f64; 2]; 2], pins: [Option<f64>; 2]) -> Result<(), String> {
    cad.part(name, |cad| {
        let sketch = format!("{name} outline");
        // x to the right and z up, seen from the front
        let plane = json!({ "origin": [0, y, 0], "x_dir": [1, 0, 0], "y_dir": [0, 0, 1] });
        cad.run("sketch.create", json!({ "plane": plane, "name": sketch }))?;
        cad.run("sketch.slot.center_to_center", json!({ "p0": ends[0], "p1": ends[1], "width": 24 }))?;
        cad.run("sketch.finish", json!({}))?;
        let body = json!({
            "sketch": sketch, "distance": 2.0 * HALF, "direction": "symmetric", "convention": "total_distance",
            "operation": "new", "body_name": name
        });
        cad.run("solid.extrude", body)?;
        for ([x, z], pin) in ends.into_iter().zip(pins) {
            let (radius, from, to, operation) = match pin {
                Some(layer) => (PIN, y, layer + HALF * (layer - y).signum(), "join"),
                None => (BORE, y - 2.0 * HALF, y + 2.0 * HALF, "cut"),
            };
            let round = json!({
                "radius": radius, "height": (to - from).abs(), "base": [x, from, z], "axis": [0, (to - from).signum(), 0],
                "operation": operation
            });
            cad.run("solid.cylinder", round)?;
        }
        Ok(())
    })
}

fn design() -> Result<Project, String> {
    let mut cad = CadAssembly::new("Four-bar linkage", "al6061_t6");
    // crank and rocker turn in the layer between the frame and the coupler
    let (frame, middle, coupler) = (0.0, 12.0, 24.0);
    let [o, a, b, c] = [[0.0, 0.0], [200.0, 0.0], [500.0, 400.0], [500.0, 0.0]];
    link(&mut cad, "Frame", frame, [o, c], [None, None])?;
    link(&mut cad, "Crank", middle, [o, a], [Some(frame), Some(coupler)])?;
    link(&mut cad, "Coupler", coupler, [a, b], [None, None])?;
    link(&mut cad, "Rocker", middle, [c, b], [Some(frame), Some(coupler)])?;
    let mut pivot = |name: &str, parts: [&str; 2], [x, z]: [f64; 2], y: f64| {
        cad.joint("revolute", name, parts, json!([x, y, z]), [0.0, 1.0, 0.0])
    };
    let drive = pivot("Crank pivot", ["Frame", "Crank"], o, frame)?;
    pivot("Crank pin", ["Crank", "Coupler"], a, coupler)?;
    pivot("Rocker pin", ["Rocker", "Coupler"], b, coupler)?;
    pivot("Rocker pivot", ["Frame", "Rocker"], c, frame)?;
    cad.speed_motor(drive, 2.0);
    cad.model()
}

pub fn build() -> Project {
    let mut p = example(
        "Four-bar linkage",
        "A CAD assembly turned into a model with Convert to model: the frame is grounded, and each pin is a revolute joint of the design. Open Geometry to change the links or the joints, then convert again to update the model. After demo_MBS_fourbar: a Grashof crank-rocker (crank 0.2 m, coupler 0.5 m, rocker 0.4 m, frame 0.5 m; s + l = 0.7 < p + q = 0.9) whose crank is turned at 2 rad/s by the motor on its pivot. Check: the rocker swings between 78.5° and 143.1° from the horizontal (limit positions with crank and coupler aligned). It starts at 90°, so its pitch runs from 11.5° to -53.1°.",
        design(),
    );
    let s = &mut p.study;
    s.t_end = 6.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    p
}
