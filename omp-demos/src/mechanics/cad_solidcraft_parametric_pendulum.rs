use crate::cad_kit::{CadAssembly, example};
use crate::prelude::*;
use serde_json::json;

fn design() -> Result<Project, String> {
    let mut cad = CadAssembly::new("Pendulum", "al6061_t6");
    cad.parameter("bar_len", "400 mm", "Length of the bar")?;
    cad.parameter("bar_w", "40 mm", "Width of the bar")?;
    cad.parameter("bar_t", "20 mm", "Thickness of the bar")?;
    cad.parameter("pivot_r", "6 mm", "Radius of the pivot bore")?;
    cad.part("Stand", |cad| {
        // a plate behind the bar with the pivot pin
        let plate = json!({
            "length": 60, "width": 60, "height": 10, "center": [0, 0, "-bar_t/2 - 7 mm"],
            "operation": "new", "body_name": "Stand"
        });
        cad.run("solid.box", plate)?;
        let pin = json!({
            "radius": "pivot_r - 0.2 mm", "height": "bar_t + 4 mm", "base": [0, 0, "-bar_t/2 - 2 mm"],
            "operation": "join"
        });
        cad.run("solid.cylinder", pin)?;
        let collar = json!({
            "radius": "pivot_r + 4 mm", "height": "5 mm", "base": [0, 0, "bar_t/2 + 0.5 mm"], "operation": "join"
        });
        cad.run("solid.cylinder", collar)?;
        // gravity acts along -y: a column behind the swing plane of the bar, down to a foot below its reach
        let column = json!({
            "length": 34, "width": "bar_len + 50 mm", "height": 10,
            "center": [0, "-(bar_len + 30 mm)/2", "-bar_t/2 - 7 mm"], "operation": "join"
        });
        cad.run("solid.box", column)?;
        let foot = json!({
            "length": 220, "width": 16, "height": 110, "center": [0, "-bar_len - 45 mm", "-bar_t/2 - 7 mm"],
            "operation": "join"
        });
        cad.run("solid.box", foot).map(|_| ())
    })?;
    cad.part("Bar", |cad| {
        // the pivot is 20 mm from the end of the bar
        let bar = json!({
            "length": "bar_len", "width": "bar_w", "height": "bar_t", "center": ["bar_len/2 - 20 mm", 0, 0],
            "operation": "new", "body_name": "Bar"
        });
        cad.run("solid.box", bar)?;
        let bore = json!({
            "radius": "pivot_r", "height": "bar_t + 10 mm", "base": [0, 0, "-bar_t/2 - 5 mm"], "operation": "cut"
        });
        cad.run("solid.cylinder", bore).map(|_| ())
    })?;
    cad.joint("revolute", "Pivot", ["Stand", "Bar"], json!([0, 0, 0]), [0.0, 0.0, 1.0])?;
    cad.model()
}

pub fn build() -> Project {
    let mut p = example(
        "Parametric CAD Pendulum",
        "An aluminum bar (Al 6061-T6, 400 × 40 × 20 mm with a Ø12 mm bore) on the pin of a grounded stand (plate, pin with collar, column and foot): a parametric CAD assembly with a revolute joint, turned into a model with Convert to model. Its named dimensions, such as bar_len, are case parameters. Open Geometry to edit the design.\n\nCheck (compound pendulum released from horizontal, pivot d = 0.18 m from the center of the bar, g = 9.81 m/s²): I/m = (L² + w²)/12 + d² = 0.04587 m², small-angle period T0 = 2π √(I/(m g d)) = 1.0127 s, and from 90° T = 1.1803 T0 = 1.195 s. The bore is concentric with the pivot, so it changes neither the moment of the weight nor, noticeably, the inertia.",
        design(),
    );
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 2.5;
    p.study.dt = 2.0e-3;
    p.study.out_dt = 1.0e-2;
    p.study.gravity = [0.0, -9.81, 0.0];
    p
}
