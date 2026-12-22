//! Result viewer, plot, animation and field control icons.
//!
//! Shared controls (play, pause, stop, settings, warning, ...) are drawn in `ui`; this module
//! has what only the result viewers need: the result tabs, slice shapes, vector and legend marks,
//! and the symbols of the thermal diagram.

use super::pen::{Icon, Pen};

// Result tabs
pub const PLOT: Icon = Icon("plot");
pub const ANIMATION: Icon = Icon("animation");
pub const FLOW: Icon = Icon("flow");
/// Same drawing as `ui::PHYS_ELECTRIC`.
pub const BOLT: Icon = super::ui::PHYS_ELECTRIC;
pub const MOTOR: Icon = Icon("motor");
pub const ENGINE: Icon = Icon("engine");
/// Same drawing as `ui::PHYS_MECHANICS`.
pub const MECHANICS: Icon = super::ui::PHYS_MECHANICS;
/// Same drawing as `ui::PHYS_THERMAL`.
pub const THERMOMETER: Icon = super::ui::PHYS_THERMAL;
pub const MODES: Icon = Icon("modes");
pub const SPECTRUM: Icon = Icon("spectrum");
pub const CURVES: Icon = Icon("curves");
pub const FIELD: Icon = Icon("field");
pub const NOZZLE: Icon = Icon("nozzle");
/// Same drawing as `ui::PHYS_MAGNETIC`.
pub const MAGNET: Icon = super::ui::PHYS_MAGNETIC;
pub const TIMING: Icon = Icon("timing");
/// Same drawing as `ui::PHYS_ACOUSTICS`.
pub const SPEAKER: Icon = super::ui::PHYS_ACOUSTICS;
pub const TABLE: Icon = Icon("table");
pub const LOG: Icon = Icon("log");
/// Same drawing as the wheeled vehicle component icon.
pub const VEHICLE: Icon = Icon("car");

// Controls
pub const SKIP_START: Icon = Icon("skip_start");
/// Loop playback toggle: closed track with an arrow head.
pub const LOOP: Icon = Icon("loop");
pub const SLICE_SQUARE: Icon = Icon("slice_square");
pub const SLICE_CIRCLE: Icon = Icon("slice_circle");

// Marks and legends
pub const VECTOR: Icon = Icon("vector");
pub const MOMENT: Icon = Icon("moment");
/// Same drawing as `ui::DOT`.
pub const DOT: Icon = super::ui::DOT;
pub const DOT_CROSS: Icon = Icon("dot_cross");
pub const TARGET: Icon = Icon("target");

// Thermal diagram and gas ambient
pub const CONDUCTION: Icon = Icon("conduction");
pub const CONVECTION: Icon = Icon("convection");
pub const RADIATION: Icon = Icon("radiation");
pub const HEAT_SOURCE: Icon = Icon("heat_source");
pub const WAVE: Icon = Icon("wave");

// Optimization, 3D filter, and comparison icons.
pub const COMPARE: Icon = Icon("x_compare");
pub const PARETO: Icon = Icon("x_pareto");
pub const PARALLEL: Icon = Icon("x_parallel");
pub const HIST: Icon = Icon("x_hist");
pub const SURFACE: Icon = Icon("x_surface");
pub const TOPOLOGY: Icon = Icon("x_topology");
pub const OPTIMIZE: Icon = Icon("x_optimize");
pub const CALIB: Icon = Icon("x_calib");
pub const ISO: Icon = Icon("x_iso");
pub const SECTION: Icon = Icon("x_section");
pub const STREAM: Icon = Icon("x_stream");
pub const DEFORM: Icon = Icon("x_deform");

/// Every icon of this module (icon gallery and tests).
pub const ALL: &[Icon] = &[
    PLOT,
    ANIMATION,
    FLOW,
    MOTOR,
    ENGINE,
    MODES,
    SPECTRUM,
    CURVES,
    FIELD,
    NOZZLE,
    TIMING,
    TABLE,
    LOG,
    SKIP_START,
    LOOP,
    SLICE_SQUARE,
    SLICE_CIRCLE,
    VECTOR,
    MOMENT,
    DOT_CROSS,
    TARGET,
    CONDUCTION,
    CONVECTION,
    RADIATION,
    HEAT_SOURCE,
    WAVE,
    COMPARE,
    PARETO,
    PARALLEL,
    HIST,
    SURFACE,
    TOPOLOGY,
    OPTIMIZE,
    CALIB,
    ISO,
    SECTION,
    STREAM,
    DEFORM,
];

/// Draws icon `name` if this module owns it.
pub fn draw(name: &str, p: &mut Pen) -> bool {
    match name {
        // axes with a measured signal
        "plot" => return super::ui::draw("chart", p),
        // axes with two smooth characteristic curves
        "curves" => {
            p.poly(&[[4.0, 3.5], [4.0, 20.0], [20.5, 20.0]]);
            p.bezier([7.0, 7.5], [11.0, 7.5], [13.0, 16.0], [20.0, 16.0]);
            p.bezier([7.0, 17.0], [11.0, 17.0], [14.0, 9.0], [20.0, 5.5]);
        }
        // film strip
        "animation" => {
            p.rect(3.5, 4.5, 20.5, 19.5, 2.0);
            p.line([8.5, 4.5], [8.5, 19.5]);
            p.line([15.5, 4.5], [15.5, 19.5]);
            p.thin(|p| {
                for y in [9.5, 14.5] {
                    p.line([3.5, y], [8.5, y]);
                    p.line([15.5, y], [20.5, y]);
                }
            });
        }
        // pipe with the flow arrow
        "flow" => {
            p.line([3.0, 5.0], [21.0, 5.0]);
            p.line([3.0, 19.0], [21.0, 19.0]);
            p.arrow([6.0, 12.0], [18.0, 12.0], 3.5);
        }
        // schematic electric machine: circle with an M
        "motor" => {
            p.circle([12.0, 12.0], 9.0);
            p.poly(&[[7.8, 15.5], [7.8, 8.8], [12.0, 13.5], [16.2, 8.8], [16.2, 15.5]]);
        }
        // combustion engine: cylinder with piston, connecting rod and crank
        "engine" => {
            p.poly(&[[6.5, 12.5], [6.5, 3.5], [17.5, 3.5], [17.5, 12.5]]);
            p.rect(6.5, 7.0, 17.5, 10.0, 0.5);
            p.line([12.0, 10.0], [12.0, 17.2]);
            p.circle([12.0, 19.2], 2.3);
        }
        // mode shape: deformed beam over the undeformed one
        "modes" => {
            p.thin(|p| p.line([3.0, 12.0], [21.0, 12.0]));
            p.wave(3.0, 21.0, 12.0, 6.0, 1.0);
        }
        "wave" => p.wave(2.5, 21.5, 12.0, 5.0, 1.5),
        // amplitude spectrum: lines over a baseline
        "spectrum" => {
            p.line([3.5, 20.0], [20.5, 20.0]);
            p.line([6.5, 20.0], [6.5, 13.0]);
            p.line([10.5, 20.0], [10.5, 5.0]);
            p.line([14.5, 20.0], [14.5, 10.0]);
            p.line([18.5, 20.0], [18.5, 15.5]);
        }
        // field map: plate with iso-lines
        "field" => {
            p.rect(3.0, 3.0, 21.0, 21.0, 2.5);
            p.bezier([3.0, 8.0], [10.0, 8.0], [14.0, 12.5], [21.0, 12.5]);
            p.bezier([3.0, 14.0], [9.0, 14.0], [13.0, 18.0], [21.0, 18.0]);
        }
        // converging-diverging nozzle silhouette with flow arrow
        "nozzle" => {
            p.poly(&[[3.0, 5.5], [6.0, 5.5], [10.0, 9.2]]);
            p.bezier([10.0, 9.2], [13.5, 8.8], [16.5, 5.2], [21.0, 4.5]);
            p.poly(&[[3.0, 18.5], [6.0, 18.5], [10.0, 14.8]]);
            p.bezier([10.0, 14.8], [13.5, 15.2], [16.5, 18.8], [21.0, 19.5]);
            p.thin(|p| p.arrow([5.0, 12.0], [18.5, 12.0], 2.8));
        }
        "table" => return super::ui::draw("cases", p),
        // log: page with text lines
        "log" => {
            p.rect(5.0, 3.5, 19.0, 20.5, 2.0);
            p.line([8.5, 9.0], [15.5, 9.0]);
            p.line([8.5, 12.5], [15.5, 12.5]);
            p.line([8.5, 16.0], [12.5, 16.0]);
        }
        "loop" => {
            p.line([7.0, 7.5], [17.0, 7.5]);
            p.bezier([17.0, 7.5], [22.5, 7.5], [22.5, 16.5], [17.0, 16.5]);
            p.arrow([17.0, 16.5], [7.0, 16.5], 4.0);
            p.bezier([7.0, 16.5], [1.5, 16.5], [1.5, 7.5], [7.0, 7.5]);
        }
        "skip_start" => {
            p.line([6.0, 5.0], [6.0, 19.0]);
            let t = [[18.0, 5.5], [18.0, 18.5], [9.0, 12.0]];
            p.closed(&t);
            p.fill(&t);
        }
        // slice planes seen in perspective
        "slice_square" => p.closed(&[[3.5, 17.5], [7.5, 6.5], [20.5, 6.5], [16.5, 17.5]]),
        "slice_circle" => p.ellipse([12.0, 12.0], 9.0, 6.0),
        "vector" => p.arrow([5.0, 19.0], [19.0, 5.0], 6.0),
        // reaction moment: open circular arrow
        "moment" => {
            p.arc([12.0, 12.0], 7.5, -40.0, 220.0);
            p.head([6.25, 7.2], -50.0, 4.5);
        }
        // conductor current out of / into the plane
        "dot_cross" => {
            p.circle([6.5, 12.0], 3.8);
            p.dot([6.5, 12.0], 1.3);
            p.circle([17.5, 12.0], 3.8);
            p.line([16.0, 10.5], [19.0, 13.5]);
            p.line([19.0, 10.5], [16.0, 13.5]);
        }
        "target" => {
            p.circle([12.0, 12.0], 8.5);
            p.dot([12.0, 12.0], 3.0);
        }
        // heat conducted through a wall
        "conduction" => {
            p.rect(8.5, 4.5, 15.5, 19.5, 1.0);
            p.line([2.5, 12.0], [8.5, 12.0]);
            p.arrow([15.5, 12.0], [21.5, 12.0], 4.0);
        }
        "convection" => {
            p.wave(3.0, 21.0, 6.0, 1.6, 1.5);
            p.wave(3.0, 21.0, 12.0, 1.6, 1.5);
            p.wave(3.0, 21.0, 18.0, 1.6, 1.5);
        }
        // sun
        "radiation" => return super::ui::draw("sun", p),
        // rising heat
        "heat_source" => {
            for x in [6.5, 12.0, 17.5] {
                p.bezier([x, 19.5], [x + 3.2, 15.5], [x - 3.2, 8.5], [x, 4.5]);
            }
        }
        // stepped digital timing diagram (logic analyzer)
        "timing" => {
            p.poly(&[
                [3.0, 9.0],
                [6.5, 9.0],
                [6.5, 4.5],
                [12.0, 4.5],
                [12.0, 9.0],
                [17.5, 9.0],
                [17.5, 4.5],
                [21.0, 4.5],
            ]);
            p.poly(&[[3.0, 14.5], [9.0, 14.5], [10.5, 18.5], [15.5, 18.5], [17.0, 14.5], [21.0, 14.5]]);
            p.poly(&[[3.0, 18.5], [9.0, 18.5], [10.5, 14.5], [15.5, 14.5], [17.0, 18.5], [21.0, 18.5]]);
        }
        "x_compare" => {
            p.rect(3.0, 5.0, 10.0, 19.0, 0.5);
            p.rect(14.0, 5.0, 21.0, 19.0, 0.5);
            p.line([12.0, 2.5], [12.0, 21.5]);
        }
        "x_pareto" => {
            p.poly(&[[4.0, 3.0], [4.0, 20.0], [21.0, 20.0]]);
            p.bezier([7.0, 6.0], [8.0, 13.0], [11.0, 16.0], [19.0, 17.0]);
            for q in [[7.0, 6.0], [9.5, 12.4], [19.0, 17.0], [15.0, 9.0], [18.0, 6.0]] {
                p.dot(q, 1.5);
            }
        }
        "x_parallel" => {
            p.line([4.0, 3.0], [4.0, 21.0]);
            p.line([12.0, 3.0], [12.0, 21.0]);
            p.line([20.0, 3.0], [20.0, 21.0]);
            p.thin(|p| {
                p.poly(&[[4.0, 7.0], [12.0, 15.0], [20.0, 6.0]]);
                p.poly(&[[4.0, 16.0], [12.0, 8.0], [20.0, 17.0]]);
            });
        }
        "x_hist" => {
            p.line([3.0, 20.0], [21.0, 20.0]);
            p.rect(5.0, 14.0, 8.0, 20.0, 0.0);
            p.rect(10.5, 6.0, 13.5, 20.0, 0.0);
            p.rect(16.0, 11.0, 19.0, 20.0, 0.0);
        }
        "x_surface" => {
            p.closed(&[[2.5, 14.0], [7.5, 9.0], [12.0, 12.0], [17.0, 14.0], [21.5, 9.0], [19.0, 18.0], [14.0, 19.5], [9.5, 17.0], [4.0, 20.0]]);
            p.thin(|p| {
                p.line([7.0, 10.0], [8.0, 17.0]);
                p.line([14.0, 13.5], [14.5, 19.0]);
            });
        }
        "x_topology" => {
            p.rect(3.0, 4.0, 7.0, 20.0, 0.0);
            p.poly(&[[7.0, 6.0], [20.0, 12.0], [7.0, 18.0]]);
            p.line([7.0, 18.0], [13.0, 8.8]);
            p.line([7.0, 6.0], [13.0, 15.2]);
        }
        "x_optimize" => {
            p.circle([12.0, 12.0], 8.5);
            p.line([12.0, 2.0], [12.0, 6.0]);
            p.line([12.0, 18.0], [12.0, 22.0]);
            p.line([2.0, 12.0], [6.0, 12.0]);
            p.line([18.0, 12.0], [22.0, 12.0]);
            p.dot([12.0, 12.0], 2.0);
        }
        "x_calib" => {
            p.poly(&[[4.0, 4.0], [4.0, 20.0], [21.0, 20.0]]);
            p.bezier([6.0, 17.0], [10.0, 16.0], [13.0, 6.0], [20.0, 5.0]);
            for q in [[8.0, 14.0], [12.0, 12.0], [15.0, 6.0]] {
                p.dot(q, 1.5);
            }
        }
        "x_iso" => {
            p.ellipse([12.0, 12.5], 8.0, 7.0);
            p.thin(|p| p.ellipse([12.0, 12.5], 4.0, 3.5));
        }
        "x_section" => {
            p.closed(&[[4.0, 8.0], [12.0, 4.0], [20.0, 8.0], [20.0, 16.0], [12.0, 20.0], [4.0, 16.0]]);
            p.line([12.0, 2.0], [12.0, 22.0]);
        }
        "x_stream" => {
            p.bezier([2.5, 7.0], [8.0, 3.0], [16.0, 8.5], [21.5, 7.0]);
            p.bezier([2.5, 13.0], [8.5, 10.0], [16.0, 14.5], [21.5, 13.0]);
            p.bezier([2.5, 19.0], [8.5, 17.0], [16.0, 20.5], [21.5, 19.0]);
        }
        "x_deform" => {
            p.thin(|p| p.line([3.0, 8.0], [21.0, 8.0]));
            p.closed(&[[3.0, 11.0], [10.0, 11.5], [16.0, 13.5], [21.0, 18.0], [21.0, 21.0], [16.0, 16.5], [10.0, 14.5], [3.0, 14.0]]);
        }
        _ => return false,
    }
    true
}
