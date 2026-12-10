//! Component icons: rigid bodies, joints, FE parts, boundary conditions, analyses, vehicles and
//! acoustics.

use super::pen::{Icon, P, Pen};
use std::f32::consts::PI;

/// Every icon of this module (icon gallery and tests).
pub const ALL: &[Icon] = &[
    // 0D power train
    Icon("flywheel"), Icon("torsion_spring"), Icon("gear_spring"), Icon("gear"), Icon("gearbox"), Icon("clutch"), Icon("freewheel"), Icon("brake_disc"),
    Icon("speed_motor"), Icon("angle_motor"), Icon("engine_piston"), Icon("planetary"), Icon("torque_converter"), Icon("hydraulic_cylinder"),
    Icon("shaft_body"), Icon("shaft_body_trans"), Icon("shaft_ground"), Icon("torque_source"), Icon("applied_torque"),
    // 1D / 2D parts
    Icon("fe_line"), Icon("beam_sleeve"), Icon("slope_clamp"), Icon("beam_stress"), Icon("fe_shell"), Icon("pressure"),
    // 3D bodies
    Icon("body"), Icon("particles"), Icon("granular"), Icon("fe_solid"), Icon("peri_solid"),
    // joints and connections
    Icon("revolute"), Icon("spherical"), Icon("prismatic"), Icon("cylindrical"), Icon("universal"), Icon("fixed_joint"), Icon("planar"), Icon("parallel_axes"),
    Icon("orthogonal_axes"), Icon("distance_z"), Icon("point_line"), Icon("point_plane"), Icon("oldham"), Icon("rev_prismatic"), Icon("align"), Icon("triad"),
    Icon("rev_sph"), Icon("rev_trans"), Icon("rod"), Icon("spring_damper"), Icon("rotary_spring"), Icon("bushing"), Icon("gear_pair"), Icon("pulley"),
    Icon("screw"), Icon("rack_pinion"), Icon("motor_m"), Icon("linear_motor"), Icon("joint_brake"), Icon("clearance"), Icon("linear_actuator"),
    Icon("point_spline"), Icon("trajectory"), Icon("driveline_motor"), Icon("driveline_linear_motor"), Icon("node_tie"), Icon("node_rigid"),
    // boundary conditions and loads
    Icon("ground"), Icon("floor"), Icon("heightfield"), Icon("conveyor"), Icon("fixed_support"), Icon("prescribed_motion"), Icon("force"), Icon("thermometer_bc"),
    Icon("heat_flux"), Icon("convection_wall"), Icon("radiation_sun"), Icon("flame"), Icon("voltage_bolt"), Icon("space_charge"), Icon("surface_charge"), Icon("dielectric_region"), Icon("feeder"), Icon("weight"), Icon("added_mass"),
    // analysis and acoustics
    Icon("point_probe"), Icon("relative_probe"), Icon("energy_probe"), Icon("speaker_waves"), Icon("ac_domain"), Icon("ac_obstacle"), Icon("ac_wall"),
    Icon("ac_source"), Icon("plane_wave"), Icon("microphone"), Icon("vibro_cavity"),
    // vehicles
    Icon("car"), Icon("vehicle_json"), Icon("car_custom"), Icon("tank"), Icon("terrain"), Icon("steering_wheel"), Icon("chassis"), Icon("axle"),
    Icon("steering_rack"), Icon("driveline"), Icon("engine_block"), Icon("shifter"), Icon("tire"), Icon("stopwatch"),
];

/// Icon of each component kind of this module.
pub const BY_KIND: &[(&str, Icon)] = &[
    ("shaft", Icon("flywheel")),
    ("torsion_spring", Icon("torsion_spring")),
    ("elastic_gear", Icon("gear_spring")),
    ("gear", Icon("gear")),
    ("gearbox", Icon("gearbox")),
    ("clutch", Icon("clutch")),
    ("freewheel", Icon("freewheel")),
    ("brake", Icon("brake_disc")),
    ("motor_speed", Icon("speed_motor")),
    ("motor_angle", Icon("angle_motor")),
    ("engine", Icon("engine_piston")),
    ("planetary", Icon("planetary")),
    ("torque_converter", Icon("torque_converter")),
    ("hydraulic_actuator", Icon("hydraulic_cylinder")),
    ("shaft_body", Icon("shaft_body")),
    ("shaft_body_trans", Icon("shaft_body_trans")),
    ("shaft_ground", Icon("shaft_ground")),
    ("torque_source", Icon("torque_source")),
    ("applied_torque", Icon("applied_torque")),
    ("fe_line", Icon("fe_line")),
    ("beam_sleeve", Icon("beam_sleeve")),
    ("slope_clamp", Icon("slope_clamp")),
    ("beam_stress", Icon("beam_stress")),
    ("fe_shell", Icon("fe_shell")),
    ("pressure", Icon("pressure")),
    ("body", Icon("body")),
    ("particle_cloud", Icon("particles")),
    ("granular", Icon("granular")),
    ("fe_solid", Icon("fe_solid")),
    ("peri_solid", Icon("peri_solid")),
    ("revolute", Icon("revolute")),
    ("spherical", Icon("spherical")),
    ("prismatic", Icon("prismatic")),
    ("cylindrical", Icon("cylindrical")),
    ("universal", Icon("universal")),
    ("fixed_joint", Icon("fixed_joint")),
    ("planar", Icon("planar")),
    ("parallel", Icon("parallel_axes")),
    ("orthogonal", Icon("orthogonal_axes")),
    ("distance_z", Icon("distance_z")),
    ("point_line", Icon("point_line")),
    ("point_plane", Icon("point_plane")),
    ("oldham", Icon("oldham")),
    ("rev_prismatic", Icon("rev_prismatic")),
    ("align", Icon("align")),
    ("generic_joint", Icon("triad")),
    ("rev_sph", Icon("rev_sph")),
    ("rev_trans", Icon("rev_trans")),
    ("distance", Icon("rod")),
    ("tsda", Icon("spring_damper")),
    ("rsda", Icon("rotary_spring")),
    ("bushing", Icon("bushing")),
    ("bearing_rolling", Icon("revolute")),
    ("bearing_journal", Icon("revolute")),
    ("fe_rbe3", Icon("node_tie")),
    ("fe_rbe2", Icon("node_rigid")),
    ("bolt_pretension", Icon("screw")),
    ("gear_3d", Icon("gear_pair")),
    ("pulley", Icon("pulley")),
    ("screw", Icon("screw")),
    ("rack_pinion", Icon("rack_pinion")),
    ("motor_rot", Icon("motor_m")),
    ("motor_lin", Icon("linear_motor")),
    ("joint_brake", Icon("joint_brake")),
    ("clearance_joint", Icon("clearance")),
    ("lin_actuator", Icon("linear_actuator")),
    ("point_spline", Icon("point_spline")),
    ("trajectory", Icon("trajectory")),
    ("motor_driveline", Icon("driveline_motor")),
    ("motor_driveline_lin", Icon("driveline_linear_motor")),
    ("node_face_tie", Icon("node_tie")),
    ("ground", Icon("ground")),
    ("floor", Icon("floor")),
    ("heightfield", Icon("heightfield")),
    ("conveyor", Icon("conveyor")),
    ("fixed_support", Icon("fixed_support")),
    ("prescribed_motion", Icon("prescribed_motion")),
    ("force", Icon("force")),
    ("temperature_bc", Icon("thermometer_bc")),
    ("heat_flux_bc", Icon("heat_flux")),
    ("convection_bc", Icon("convection_wall")),
    ("radiation_bc", Icon("radiation_sun")),
    ("heat_source", Icon("flame")),
    ("voltage_bc", Icon("voltage_bolt")),
    ("space_charge", Icon("space_charge")),
    ("surface_charge", Icon("surface_charge")),
    ("dielectric_region", Icon("dielectric_region")),
    ("feeder", Icon("feeder")),
    ("added_inertia", Icon("weight")),
    ("hydro_added_mass", Icon("added_mass")),
    ("hydro_body", Icon("added_mass")),
    ("sens_imu", Icon("point_probe")),
    ("sens_gps", Icon("point_probe")),
    ("sens_camera", Icon("point_probe")),
    ("sens_lidar", Icon("point_probe")),
    ("sens_radar", Icon("point_probe")),
    ("sensor_contact", Icon("point_probe")),
    ("spatial_tendon", Icon("pulley")),
    ("mimic_joint", Icon("gear_pair")),
    ("hydroelastic_contact", Icon("clearance")),
    ("mpm_domain", Icon("granular")),
    ("vbd_body", Icon("fe_solid")),
    ("point_probe", Icon("point_probe")),
    ("relative_probe", Icon("relative_probe")),
    ("energy_probe", Icon("energy_probe")),
    ("wbm_acoustics", Icon("speaker_waves")),
    ("ac_domain", Icon("ac_domain")),
    ("vibroacoustic_cavity", Icon("vibro_cavity")),
    ("ac_obstacle", Icon("ac_obstacle")),
    ("ac_wall", Icon("ac_wall")),
    ("ac_block", Icon("ac_domain")),
    ("ac_baffle", Icon("ac_wall")),
    ("ac_level", Icon("ac_obstacle")),
    ("ac_source", Icon("ac_source")),
    ("ac_plane_wave", Icon("plane_wave")),
    ("ac_mic", Icon("microphone")),
    ("vehicle_wheeled", Icon("car")),
    ("vehicle_json", Icon("vehicle_json")),
    ("vehicle_custom", Icon("car_custom")),
    ("vehicle_tracked", Icon("tank")),
    ("vehicle_terrain", Icon("terrain")),
    ("vehicle_driver", Icon("steering_wheel")),
    ("veh_chassis", Icon("chassis")),
    ("veh_axle", Icon("axle")),
    ("veh_steering", Icon("steering_rack")),
    ("veh_driveline", Icon("driveline")),
    ("veh_engine", Icon("engine_block")),
    ("veh_transmission", Icon("shifter")),
    ("veh_tire", Icon("tire")),
    ("vehicle_metrics", Icon("stopwatch")),
];

// ---------------------------------------------------------------------------------------------
// shared drawing helpers

fn pt(c: P, r: f32, deg: f32) -> P {
    let a = deg * PI / 180.0;
    [c[0] + r * a.cos(), c[1] + r * a.sin()]
}

/// Toothed wheel outline: `n` trapezoid teeth between radii `ri` and `ro`, rotated by `ph` degrees.
fn gear_wheel(p: &mut Pen, c: P, ro: f32, ri: f32, n: usize, ph: f32) {
    let pitch = 360.0 / n as f32;
    let mut v = vec![];
    for i in 0..n {
        let a = ph + i as f32 * pitch;
        v.push(pt(c, ri, a - 0.27 * pitch));
        v.push(pt(c, ro, a - 0.15 * pitch));
        v.push(pt(c, ro, a + 0.15 * pitch));
        v.push(pt(c, ri, a + 0.27 * pitch));
    }
    p.closed(&v);
}

/// Diagonal ground hatching below a horizontal line from x0 to x1 at height y.
fn hatch(p: &mut Pen, x0: f32, x1: f32, y: f32, step: f32, len: f32) {
    let mut x = x0;
    while x <= x1 + 0.01 {
        p.line([x, y], [x - len, y + len]);
        x += step;
    }
}

/// Curved arrow along a circular arc (clockwise when a1 > a0).
fn arc_arrow(p: &mut Pen, c: P, r: f32, a0: f32, a1: f32, len: f32) {
    p.arc(c, r, a0, a1);
    let tip = pt(c, r, a1);
    p.head(tip, if a1 > a0 { a1 + 90.0 } else { a1 - 90.0 }, len);
}

/// Spiral spring from radius r0 to r1 around `c`.
fn spiral(p: &mut Pen, c: P, r0: f32, r1: f32, turns: f32, a0: f32) {
    let n = (turns * 24.0) as usize;
    let v: Vec<P> = (0..=n)
        .map(|i| {
            let t = i as f32 / n as f32;
            pt(c, r0 + (r1 - r0) * t, a0 + 360.0 * turns * t)
        })
        .collect();
    p.poly(&v);
}

/// Horizontal spring (zigzag with lead-in lines) between x0 and x1 at height y.
fn spring(p: &mut Pen, x0: f32, x1: f32, y: f32, n: usize, h: f32) {
    let lead = 2.0;
    p.line([x0, y], [x0 + lead, y]);
    p.zigzag([x0 + lead, y], [x1 - lead, y], n, h);
    p.line([x1 - lead, y], [x1, y]);
}

/// Horizontal dashpot (cylinder + piston) between x0 and x1 at height y.
fn damper(p: &mut Pen, x0: f32, x1: f32, y: f32, h: f32) {
    let m = 0.5 * (x0 + x1);
    p.line([x0, y], [m - 1.0, y]);
    p.poly(&[[m + 4.0, y - h], [m - 1.0, y - h], [m - 1.0, y + h], [m + 4.0, y + h]]);
    p.line([x1, y], [m + 1.5, y]);
    p.line([m + 1.5, y - h + 1.2], [m + 1.5, y + h - 1.2]);
}

/// Parallelogram sheet (plane in perspective).
fn plane(p: &mut Pen, y0: f32, y1: f32) {
    p.closed(&[[2.5, y1], [7.5, y0], [21.5, y0], [16.5, y1]]);
}

/// Vertical wavy line from (x, y0) down to y1.
fn vwave(p: &mut Pen, x: f32, y0: f32, y1: f32, amp: f32, periods: f32) {
    let n = (periods * 24.0).ceil().max(12.0) as usize;
    let v: Vec<P> = (0..=n)
        .map(|i| {
            let t = i as f32 / n as f32;
            [x + amp * (2.0 * PI * periods * t).sin(), y0 + (y1 - y0) * t]
        })
        .collect();
    p.poly(&v);
}

/// Side view of a car scaled by `s` and moved to (ox, oy).
fn car_shape(p: &mut Pen, s: f32, ox: f32, oy: f32) {
    let t = |x: f32, y: f32| -> P { [ox + x * s, oy + y * s] };
    p.poly(&[t(4.4, 17.0), t(2.5, 17.0), t(2.5, 12.5), t(7.0, 11.0), t(10.0, 7.0), t(15.0, 7.0), t(18.0, 11.0), t(21.5, 12.5), t(21.5, 17.0), t(19.6, 17.0)]);
    p.line(t(9.6, 17.0), t(14.4, 17.0));
    p.circle(t(7.0, 17.0), 2.6 * s);
    p.circle(t(17.0, 17.0), 2.6 * s);
}

fn m_letter(p: &mut Pen, c: P, w: f32, h: f32) {
    p.poly(&[[c[0] - w, c[1] + h], [c[0] - w, c[1] - h], [c[0], c[1] + 0.2 * h], [c[0] + w, c[1] - h], [c[0] + w, c[1] + h]]);
}

/// Block riding on a rail (block bottom on the rail line).
fn block_on_rail(p: &mut Pen, x0: f32, x1: f32, y: f32, top: f32) {
    p.rect(x0, top, x1, y, 0.8);
    p.line([2.5, y], [21.5, y]);
}

/// Draws icon `name` if this module owns it.
pub fn draw(name: &str, p: &mut Pen) -> bool {
    match name {
        // ----- 0D power train -----
        "flywheel" => {
            p.line([2.0, 12.0], [22.0, 12.0]);
            p.rect(8.5, 5.0, 15.5, 19.0, 1.5);
        }
        "torsion_spring" => {
            spiral(p, [12.0, 12.0], 1.5, 8.5, 2.25, 0.0);
            p.line([12.0 + 1.5, 12.0], [12.0 + 1.5, 12.0]);
        }
        "gear_spring" => {
            gear_wheel(p, [8.0, 12.0], 6.0, 4.2, 6, 0.0);
            p.zigzag([14.0, 12.0], [19.0, 12.0], 3, 2.6);
            p.line([20.5, 5.0], [20.5, 19.0]);
            p.line([19.0, 12.0], [20.5, 12.0]);
        }

        "gear" => {
            gear_wheel(p, [12.0, 12.0], 9.5, 7.0, 6, 0.0);
            p.circle([12.0, 12.0], 2.6);
        }
        "gearbox" => {
            p.rect(3.0, 4.5, 21.0, 19.5, 2.0);
            p.circle([9.0, 10.0], 2.6);
            p.circle([15.0, 14.5], 2.6);
        }
        "clutch" => {
            p.line([2.0, 12.0], [9.5, 12.0]);
            p.line([9.5, 5.5], [9.5, 18.5]);
            p.line([14.5, 5.5], [14.5, 18.5]);
            p.line([14.5, 12.0], [22.0, 12.0]);
        }
        "freewheel" => {
            let c = [12.0, 12.0];
            let mut v = vec![];
            for i in 0..8 {
                let a = i as f32 * 45.0;
                v.push(pt(c, 9.5, a));
                v.push(pt(c, 6.8, a + 45.0));
            }
            p.closed(&v);
            p.circle(c, 1.6);
        }

        "brake_disc" => {
            let c = [12.0, 12.0];
            p.circle(c, 9.5);
            p.arc(c, 5.2, -60.0, 60.0);
            p.arc(c, 5.2, 120.0, 240.0);
            p.dot(c, 1.5);
        }


        "speed_motor" => {
            p.circle([12.0, 12.0], 9.0);
            p.line([12.0, 12.0], [16.8, 7.2]);
            p.dot([12.0, 12.0], 1.6);
        }
        "angle_motor" => {
            p.circle([12.0, 12.0], 9.0);
            p.line([12.0, 12.0], [18.5, 12.0]);
            p.line([12.0, 12.0], [16.6, 7.4]);
            p.arc([12.0, 12.0], 4.0, -45.0, 0.0);
        }
        "engine_piston" => {
            p.poly(&[[8.0, 14.0], [8.0, 3.5], [16.0, 3.5], [16.0, 14.0]]);
            p.rect(8.0, 8.0, 16.0, 11.0, 0.5);
            p.line([12.0, 11.0], [12.0, 15.5]);
            p.circle([12.0, 18.5], 3.0);
        }
        "planetary" => {
            let c = [12.0, 12.0];
            p.circle(c, 9.5);
            p.circle(c, 2.4);
            for a in [-90.0, 30.0, 150.0] {
                p.circle(pt(c, 5.6, a), 1.7);
            }
        }
        "torque_converter" => {
            p.circle([12.0, 12.0], 9.0);
            p.quad([11.0, 5.5], [5.0, 12.0], [11.0, 18.5]);
            p.quad([13.0, 5.5], [19.0, 12.0], [13.0, 18.5]);
        }
        "hydraulic_cylinder" => {
            p.rect(2.5, 13.0, 15.0, 20.0, 0.8);
            p.line([15.0, 16.5], [21.5, 16.5]);
            p.line([9.0, 13.0], [9.0, 20.0]);
            p.poly(&[[5.5, 13.0], [5.5, 5.5], [6.6, 5.5]]);
            p.circle([8.8, 5.5], 2.2);
            p.poly(&[[11.0, 5.5], [12.0, 5.5], [12.0, 13.0]]);
        }

        "shaft_body" => {
            p.line([2.0, 12.0], [10.0, 12.0]);
            p.rect(10.0, 5.5, 22.0, 18.5, 1.5);
            arc_arrow(p, [16.0, 12.0], 3.8, 20.0, 310.0, 2.2);
        }

        "shaft_body_trans" => {
            p.line([2.0, 12.0], [10.0, 12.0]);
            p.rect(10.0, 6.0, 22.0, 18.0, 1.5);
            p.arrow([13.0, 12.0], [19.5, 12.0], 2.4);
        }
        "shaft_ground" => {
            p.circle([12.0, 8.0], 3.5);
            p.line([12.0, 11.5], [12.0, 14.5]);
            p.line([5.0, 14.5], [19.0, 14.5]);
            hatch(p, 8.5, 20.0, 14.5, 3.5, 3.5);
        }
        "torque_source" => {
            arc_arrow(p, [12.0, 9.5], 6.0, 30.0, 300.0, 3.0);
            p.line([12.0, 15.5], [12.0, 18.0]);
            p.line([6.0, 18.0], [18.0, 18.0]);
            hatch(p, 9.0, 19.0, 18.0, 3.5, 3.0);
        }
        "applied_torque" => {
            arc_arrow(p, [12.0, 12.0], 7.5, 40.0, 320.0, 3.4);
            p.dot([12.0, 12.0], 1.8);
        }

        // ----- 1D / 2D parts -----
        "fe_line" => {
            p.quad([4.0, 17.5], [12.0, 3.0], [20.0, 17.5]);
            p.dot([4.0, 17.5], 2.0);
            p.dot([8.0, 10.2], 2.0);
            p.dot([16.0, 10.2], 2.0);
            p.dot([20.0, 17.5], 2.0);
        }
        "beam_sleeve" => {
            p.bezier([2.0, 16.5], [8.0, 16.5], [16.0, 7.5], [22.0, 7.5]);
            p.rect(8.5, 6.0, 15.5, 18.0, 1.5);
        }
        "slope_clamp" => {
            p.line([6.0, 4.5], [6.0, 19.5]);
            for y in [7.0, 11.0, 15.0, 19.0] {
                p.line([6.0, y - 2.0], [3.0, y + 1.0]);
            }
            p.line([6.0, 17.0], [21.5, 7.0]);
            p.thin(|p| p.line([6.0, 17.0], [16.0, 17.0]));
            p.arc([6.0, 17.0], 8.0, -34.0, 0.0);
        }

        "beam_stress" => {
            p.line([2.5, 4.5], [11.5, 4.5]);
            p.line([2.5, 19.5], [11.5, 19.5]);
            p.line([7.0, 4.5], [7.0, 19.5]);
            p.line([18.0, 3.5], [18.0, 20.5]);
            p.closed(&[[18.0, 4.5], [22.0, 4.5], [18.0, 12.0]]);
            p.closed(&[[18.0, 12.0], [18.0, 19.5], [14.0, 19.5]]);
        }

        "fe_shell" => {
            p.poly(&[[3.0, 10.0], [3.0, 18.5]]);
            p.poly(&[[21.0, 10.0], [21.0, 18.5]]);
            p.quad([3.0, 10.0], [12.0, 1.0], [21.0, 10.0]);
            p.quad([3.0, 18.5], [12.0, 9.5], [21.0, 18.5]);
            p.thin(|p| {
                p.quad([3.0, 14.2], [12.0, 5.2], [21.0, 14.2]);
                p.line([12.0, 5.2], [12.0, 14.0]);
            });
        }
        "pressure" => {
            p.line([4.0, 4.5], [20.0, 4.5]);
            for x in [6.0, 12.0, 18.0] {
                p.arrow([x, 4.5], [x, 15.0], 2.6);
            }
            p.line([2.5, 19.0], [21.5, 19.0]);
        }

        // ----- 3D bodies -----
        "body" => {
            p.rect(3.5, 6.0, 20.5, 18.0, 2.0);
            p.circle([12.0, 12.0], 2.8);
            p.line([12.0, 6.0], [12.0, 9.2]);
            p.line([12.0, 14.8], [12.0, 18.0]);
        }


        "particles" => {
            for (x, y) in [(7.0, 7.0), (16.5, 6.0), (12.5, 12.5), (5.5, 17.0), (18.5, 17.0)] {
                p.circle([x, y], 2.4);
            }
        }
        "granular" => {
            p.poly(&[[3.5, 4.5], [3.5, 20.0], [20.5, 20.0], [20.5, 4.5]]);
            for x in [7.4, 12.0, 16.6] {
                p.circle([x, 16.6], 2.2);
            }
            p.circle([9.7, 12.2], 2.2);
            p.circle([14.3, 12.2], 2.2);
        }
        "fe_solid" => {
            p.closed(&[[12.0, 2.5], [20.0, 7.2], [20.0, 16.8], [12.0, 21.5], [4.0, 16.8], [4.0, 7.2]]);
            p.poly(&[[4.0, 7.2], [12.0, 11.9], [20.0, 7.2]]);
            p.line([12.0, 11.9], [12.0, 21.5]);
            p.thin(|p| {
                p.line([8.0, 4.9], [16.0, 9.5]);
                p.line([16.0, 4.9], [8.0, 9.5]);
                p.line([8.0, 14.4], [8.0, 19.1]);
                p.line([16.0, 14.4], [16.0, 19.1]);
            });
        }
        "peri_solid" => {
            let v = [[5.5, 6.5], [13.5, 5.0], [19.5, 11.0], [10.0, 12.5], [5.5, 18.5], [15.5, 19.0]];
            for (a, b) in [(0, 1), (1, 2), (0, 3), (1, 3), (2, 3), (3, 4), (3, 5), (2, 5), (4, 5)] {
                p.thin(|p| p.line(v[a], v[b]));
            }
            for c in v {
                p.circle(c, 1.7);
            }
        }

        // ----- joints -----
        "revolute" => {
            p.circle([12.0, 12.0], 3.2);
            p.line([2.5, 19.5], [9.7, 14.3]);
            p.line([12.0, 8.8], [12.0, 2.5]);
        }


        "spherical" => {
            p.line([2.0, 12.0], [5.5, 12.0]);
            p.circle([9.0, 12.0], 3.5);
            p.arc([9.0, 12.0], 7.0, -55.0, 55.0);
            p.line([15.1, 12.0], [22.0, 12.0]);
            p.thin(|p| {
                p.line([14.0, 12.0], [16.0, 12.0]);
            });
        }
        "prismatic" => {
            block_on_rail(p, 8.0, 16.0, 17.0, 8.5);
            p.line([2.5, 14.0], [2.5, 20.0]);
            p.line([21.5, 14.0], [21.5, 20.0]);
        }
        "cylindrical" => {
            p.line([2.0, 12.0], [22.0, 12.0]);
            p.rect(5.0, 6.5, 13.0, 17.5, 1.0);
            p.arc([18.0, 12.0], 4.5, -80.0, 80.0);
            p.head(pt([18.0, 12.0], 4.5, 80.0), 170.0, 2.6);
        }

        "universal" => {
            p.line([2.0, 15.5], [8.8, 13.3]);
            p.circle([12.0, 12.0], 3.6);
            p.line([15.2, 10.8], [22.0, 8.5]);
            p.line([12.0, 5.0], [12.0, 19.0]);
        }


        "fixed_joint" => {
            p.rect(2.5, 7.0, 12.0, 17.0, 1.0);
            p.rect(12.0, 7.0, 21.5, 17.0, 1.0);
            p.dot([12.0, 10.5], 1.1);
            p.dot([12.0, 13.5], 1.1);
        }
        "planar" => {
            plane(p, 7.0, 18.0);
            p.arrow([8.0, 12.5], [17.0, 12.5], 2.4);
        }
        "parallel_axes" => {
            p.arrow([7.5, 19.5], [7.5, 4.5], 3.0);
            p.arrow([16.5, 19.5], [16.5, 4.5], 3.0);
        }
        "orthogonal_axes" => {
            p.arrow([5.0, 19.0], [5.0, 4.5], 3.0);
            p.arrow([5.0, 19.0], [20.0, 19.0], 3.0);
            p.poly(&[[5.0, 14.5], [9.5, 14.5], [9.5, 19.0]]);
        }
        "distance_z" => {
            p.line([4.0, 4.5], [20.0, 4.5]);
            p.line([4.0, 19.5], [20.0, 19.5]);
            p.arrow([12.0, 12.0], [12.0, 5.5], 3.0);
            p.arrow([12.0, 12.0], [12.0, 18.5], 3.0);
        }
        "point_line" => {
            p.line([3.0, 19.5], [21.0, 4.5]);
            p.circle([12.0, 12.0], 2.8);
        }
        "point_plane" => {
            plane(p, 12.0, 20.0);
            p.circle([12.0, 7.0], 2.8);
        }
        "oldham" => {
            p.line([2.0, 8.0], [6.5, 8.0]);
            p.line([6.5, 3.5], [6.5, 12.5]);
            p.rect(10.5, 5.5, 13.5, 18.5, 0.5);
            p.line([17.5, 11.5], [17.5, 20.5]);
            p.line([17.5, 16.0], [22.0, 16.0]);
        }
        "rev_prismatic" => {
            block_on_rail(p, 6.0, 18.0, 19.0, 14.0);
            p.circle([12.0, 10.5], 2.5);
            p.line([13.8, 8.7], [20.0, 3.5]);
        }
        "align" => {
            p.arrow([3.5, 11.0], [3.5, 3.5], 2.6);
            p.arrow([3.5, 11.0], [10.5, 11.0], 2.6);
            p.arrow([13.5, 20.5], [13.5, 13.0], 2.6);
            p.arrow([13.5, 20.5], [20.5, 20.5], 2.6);
        }
        "triad" => {
            p.arrow([9.0, 15.0], [9.0, 3.5], 3.0);
            p.arrow([9.0, 15.0], [20.5, 15.0], 3.0);
            p.arrow([9.0, 15.0], [3.5, 20.5], 3.0);
            p.dot([9.0, 15.0], 1.5);
        }
        "rev_sph" => {
            p.circle([5.0, 12.0], 2.5);
            p.line([7.5, 12.0], [15.5, 12.0]);
            p.circle([18.5, 12.0], 3.0);
            p.dot([18.5, 12.0], 1.0);
        }
        "rev_trans" => {
            p.circle([5.0, 7.5], 2.5);
            p.line([6.8, 9.3], [13.5, 15.0]);
            block_on_rail(p, 10.0, 21.0, 19.5, 14.5);
        }
        "rod" => {
            p.circle([4.5, 17.5], 2.3);
            p.circle([19.5, 6.5], 2.3);
            p.line([6.2, 16.0], [17.8, 8.0]);
        }
        "spring_damper" => {
            p.line([3.5, 4.5], [3.5, 19.5]);
            p.line([20.5, 4.5], [20.5, 19.5]);
            spring(p, 3.5, 20.5, 8.0, 4, 2.2);
            damper(p, 3.5, 20.5, 16.0, 2.4);
        }

        "rotary_spring" => {
            p.circle([12.0, 12.0], 9.0);
            spiral(p, [12.0, 12.0], 1.2, 6.0, 1.5, 0.0);
        }
        "bushing" => {
            p.circle([12.0, 12.0], 9.0);
            p.circle([12.0, 12.0], 3.2);
            for a in [45.0, 135.0, 225.0, 315.0] {
                p.line(pt([12.0, 12.0], 3.2, a), pt([12.0, 12.0], 9.0, a));
            }
        }
        "gear_pair" => {
            gear_wheel(p, [8.0, 8.5], 5.8, 3.9, 6, 0.0);
            gear_wheel(p, [16.5, 16.5], 5.8, 3.9, 6, 30.0);
        }
        "pulley" => {
            let (c1, r1, c2, r2) = ([7.0, 12.0], 5.0f32, [18.0, 12.0], 3.0f32);
            let phi = ((r1 - r2) / 11.0).asin();
            let n = [phi.sin(), -phi.cos()];
            p.line([c1[0] + r1 * n[0], c1[1] + r1 * n[1]], [c2[0] + r2 * n[0], c2[1] + r2 * n[1]]);
            p.line([c1[0] + r1 * n[0], c1[1] - r1 * n[1]], [c2[0] + r2 * n[0], c2[1] - r2 * n[1]]);
            p.circle(c1, r1);
            p.circle(c2, r2);
            p.dot(c1, 1.2);
            p.dot(c2, 1.0);
        }
        "screw" => {
            p.rect(2.5, 6.5, 6.5, 17.5, 1.0);
            p.line([6.5, 9.0], [21.5, 9.0]);
            p.line([6.5, 15.0], [21.5, 15.0]);
            for x in [10.0, 14.0, 18.0] {
                p.line([x, 9.0], [x + 2.0, 15.0]);
            }
        }

        "rack_pinion" => {
            gear_wheel(p, [12.0, 8.0], 5.8, 4.0, 6, 90.0);
            p.line([2.0, 20.0], [22.0, 20.0]);
            let mut x = 3.0;
            while x < 20.0 {
                p.poly(&[[x, 20.0], [x + 0.8, 16.5], [x + 3.2, 16.5], [x + 4.0, 20.0]]);
                x += 5.0;
            }
        }

        "motor_m" => {
            p.circle([12.0, 12.0], 9.0);
            m_letter(p, [12.0, 12.0], 3.4, 3.2);
        }
        "linear_motor" => {
            block_on_rail(p, 4.5, 13.5, 18.0, 10.0);
            p.arrow([15.5, 8.0], [21.5, 8.0], 2.6);
            p.line([2.5, 18.0], [21.5, 18.0]);
        }
        "joint_brake" => {
            p.circle([10.0, 12.0], 4.5);
            p.dot([10.0, 12.0], 1.3);
            p.line([2.0, 12.0], [5.5, 12.0]);
            p.rect(17.0, 7.0, 20.5, 17.0, 1.0);
        }
        "clearance" => {
            p.circle([12.0, 12.0], 9.0);
            p.circle([10.0, 14.0], 4.0);
        }
        "linear_actuator" => {
            p.circle([3.5, 12.0], 1.5);
            p.line([5.0, 12.0], [6.5, 12.0]);
            p.rect(6.5, 8.5, 15.0, 15.5, 0.8);
            p.line([15.0, 12.0], [19.0, 12.0]);
            p.circle([20.5, 12.0], 1.5);
            p.arrow([9.0, 19.5], [19.0, 19.5], 2.4);
            p.arrow([9.0, 19.5], [4.5, 19.5], 0.0);
        }
        "point_spline" => {
            p.bezier([2.5, 17.0], [8.0, 3.0], [14.0, 21.0], [21.5, 7.0]);
            p.circle([12.0, 12.0], 2.8);
        }
        "trajectory" => {
            p.bezier([3.0, 17.0], [7.0, 3.0], [13.0, 21.0], [20.0, 7.0]);
            p.head([20.0, 7.0], -45.0, 3.4);
            p.dot([3.0, 17.0], 2.0);
        }
        "driveline_motor" => {
            p.circle([12.0, 12.0], 6.5);
            m_letter(p, [12.0, 12.0], 2.6, 2.6);
            p.line([2.0, 12.0], [5.5, 12.0]);
            p.line([18.5, 12.0], [22.0, 12.0]);
        }
        "driveline_linear_motor" => {
            p.rect(7.5, 7.5, 16.5, 16.5, 1.0);
            m_letter(p, [12.0, 12.0], 2.2, 2.2);
            p.line([2.0, 12.0], [7.5, 12.0]);
            p.line([16.5, 12.0], [22.0, 12.0]);
            p.line([2.5, 19.5], [21.5, 19.5]);
        }
        "node_rigid" => {
            // rigid spider: reference block with straight legs to the nodes
            p.rect(9.5, 3.0, 14.5, 8.0, 0.5);
            p.line([2.5, 19.5], [21.5, 19.5]);
            for x in [4.5, 12.0, 19.5] {
                p.dot([x, 19.5], 1.6);
                p.line([12.0, 8.0], [x, 19.5]);
            }
        }
        "node_tie" => {
            p.poly(&[[2.5, 19.5], [7.5, 14.0], [12.0, 19.5], [16.5, 14.0], [21.5, 19.5]]);
            p.line([2.5, 19.5], [21.5, 19.5]);
            for (x, y1) in [(5.5, 16.0), (12.0, 18.0), (18.5, 16.0)] {
                p.dot([x, 4.5], 1.6);
                p.thin(|p| p.line([x, 6.5], [x, y1]));
            }
        }



        // ----- boundary conditions and loads -----
        "ground" => {
            p.line([12.0, 4.5], [12.0, 13.5]);
            p.line([4.0, 13.5], [20.0, 13.5]);
            hatch(p, 8.0, 20.0, 13.5, 4.0, 3.5);
        }
        "floor" => {
            p.circle([12.0, 10.5], 4.5);
            p.line([2.0, 15.0], [22.0, 15.0]);
            hatch(p, 6.0, 22.0, 15.0, 4.0, 3.5);
        }
        "heightfield" => {
            p.poly(&[[2.0, 15.0], [6.5, 10.5], [11.0, 13.5], [16.5, 8.0], [22.0, 15.0]]);
            p.line([2.0, 15.0], [22.0, 15.0]);
            hatch(p, 6.0, 22.0, 15.0, 4.0, 3.5);
        }
        "conveyor" => {
            p.rect(2.5, 11.5, 21.5, 19.5, 4.0);
            p.arrow([6.5, 6.0], [17.5, 6.0], 2.8);
            p.circle([6.5, 15.5], 1.2);
            p.circle([17.5, 15.5], 1.2);
        }
        "fixed_support" => {
            p.line([8.0, 3.5], [8.0, 20.5]);
            for y in [5.5, 9.5, 13.5, 17.5] {
                p.line([8.0, y], [4.0, y + 3.5]);
            }
            p.line([8.0, 12.0], [21.5, 12.0]);
        }
        "prescribed_motion" => {
            p.rect(2.5, 13.5, 9.5, 20.5, 1.0);
            p.bezier([6.0, 10.5], [8.0, 4.0], [14.0, 3.0], [20.0, 6.0]);
            p.head([20.0, 6.0], 25.0, 3.4);
        }
        "force" => {
            p.arrow([12.0, 3.0], [12.0, 14.0], 3.4);
            p.rect(4.5, 15.5, 19.5, 21.0, 1.0);
        }
        "thermometer_bc" => {
            p.arc([12.0, 6.5], 2.6, 180.0, 360.0);
            p.line([9.4, 6.5], [9.4, 14.2]);
            p.line([14.6, 6.5], [14.6, 14.2]);
            p.arc([12.0, 17.5], 4.2, -51.0, 231.0);
            p.line([12.0, 9.5], [12.0, 16.5]);
            p.dot([12.0, 17.5], 1.5);
        }
        "heat_flux" => {
            for x in [6.0, 12.0, 18.0] {
                vwave(p, x, 3.5, 14.0, 1.4, 1.5);
                p.head([x, 15.0], 90.0, 2.6);
            }
            p.line([2.5, 19.0], [21.5, 19.0]);
        }
        "convection_wall" => {
            for y in [6.5, 12.0] {
                p.wave(2.5, 19.0, y, 1.4, 1.5);
                p.head([21.5, y], 0.0, 2.6);
            }
            p.line([2.5, 19.0], [21.5, 19.0]);
            hatch(p, 7.0, 21.5, 19.0, 4.0, 2.0);
        }
        "radiation_sun" => {
            let c = [12.0, 12.0];
            p.circle(c, 3.6);
            for i in 0..8 {
                let a = i as f32 * 45.0;
                p.line(pt(c, 6.2, a), pt(c, 9.0, a));
            }
        }
        "flame" => {
            p.bezier([12.0, 21.5], [6.5, 21.5], [4.5, 15.0], [8.5, 10.5]);
            p.bezier([8.5, 10.5], [11.0, 8.0], [11.5, 5.0], [11.0, 2.5]);
            p.bezier([11.0, 2.5], [17.0, 5.0], [19.5, 12.0], [19.5, 15.0]);
            p.bezier([19.5, 15.0], [19.5, 19.0], [16.0, 21.5], [12.0, 21.5]);
            p.bezier([12.0, 18.5], [9.8, 18.5], [9.8, 15.5], [12.0, 13.0]);
            p.bezier([12.0, 13.0], [14.2, 15.5], [14.2, 18.5], [12.0, 18.5]);
        }
        "voltage_bolt" => {
            p.closed(&[[13.5, 2.5], [5.5, 13.5], [11.0, 13.5], [10.0, 21.5], [18.5, 10.0], [12.5, 10.0]]);
        }
        "space_charge" => {
            // charge cloud: dashed region with plus signs
            p.rect(3.5, 4.5, 20.5, 19.5, 3.0);
            p.line([8.0, 9.0], [8.0, 15.0]);
            p.line([5.0, 12.0], [11.0, 12.0]);
            p.line([16.0, 9.0], [16.0, 15.0]);
            p.line([13.0, 12.0], [19.0, 12.0]);
        }
        "surface_charge" => {
            // charged boundary: a surface line with plus signs above it
            p.line([3.0, 17.5], [21.0, 17.5]);
            p.line([4.0, 12.0], [4.0, 17.5]);
            p.line([8.0, 12.0], [8.0, 17.5]);
            p.line([12.0, 12.0], [12.0, 17.5]);
            p.line([16.0, 12.0], [16.0, 17.5]);
            p.line([20.0, 12.0], [20.0, 17.5]);
            p.line([4.0, 6.5], [4.0, 10.5]);
            p.line([2.0, 8.5], [6.0, 8.5]);
            p.line([14.0, 6.5], [14.0, 10.5]);
            p.line([12.0, 8.5], [16.0, 8.5]);
        }
        "dielectric_region" => {
            // capacitor plates with a dielectric slab between them
            p.line([3.0, 5.0], [21.0, 5.0]);
            p.line([3.0, 19.0], [21.0, 19.0]);
            p.rect(6.0, 8.5, 18.0, 15.5, 1.0);
            p.line([10.0, 8.5], [10.0, 15.5]);
            p.line([14.0, 8.5], [14.0, 15.5]);
        }
        "feeder" => {
            p.circle([12.0, 5.5], 2.2);
            p.rect(3.0, 8.0, 21.0, 11.0, 0.8);
            p.zigzag([7.0, 11.0], [7.0, 19.0], 3, 1.8);
            p.zigzag([17.0, 11.0], [17.0, 19.0], 3, 1.8);
            p.line([3.5, 20.0], [20.5, 20.0]);
        }
        "weight" => {
            p.closed(&[[5.5, 20.5], [8.5, 9.5], [15.5, 9.5], [18.5, 20.5]]);
            p.circle([12.0, 6.5], 2.7);
        }
        "added_mass" => {
            p.rect(8.0, 3.5, 16.0, 12.5, 1.0);
            p.wave(2.0, 22.0, 14.5, 1.3, 2.5);
            p.wave(2.0, 22.0, 19.5, 1.3, 2.5);
        }

        // ----- analysis and acoustics -----
        "point_probe" => {
            p.circle([12.0, 12.0], 5.5);
            p.dot([12.0, 12.0], 1.6);
            p.line([12.0, 2.5], [12.0, 6.5]);
            p.line([12.0, 17.5], [12.0, 21.5]);
            p.line([2.5, 12.0], [6.5, 12.0]);
            p.line([17.5, 12.0], [21.5, 12.0]);
        }
        "relative_probe" => {
            p.circle([4.5, 12.0], 2.3);
            p.circle([19.5, 12.0], 2.3);
            p.arrow([12.0, 12.0], [8.0, 12.0], 2.6);
            p.arrow([12.0, 12.0], [16.0, 12.0], 2.6);
        }
        "energy_probe" => {
            p.circle([12.0, 12.0], 9.5);
            p.poly(&[[15.0, 7.5], [9.5, 7.5], [9.5, 16.5], [15.0, 16.5]]);
            p.line([9.5, 12.0], [14.0, 12.0]);
        }
        "speaker_waves" => {
            p.closed(&[[3.0, 9.5], [7.0, 9.5], [12.0, 5.0], [12.0, 19.0], [7.0, 14.5], [3.0, 14.5]]);
            p.arc([12.0, 12.0], 5.5, -50.0, 50.0);
            p.arc([12.0, 12.0], 9.5, -50.0, 50.0);
        }
        "vibro_cavity" => {
            // air box with a vibrating wall (wavy top) and pressure waves inside
            p.poly(&[[3.0, 8.0], [3.0, 20.0], [21.0, 20.0], [21.0, 8.0]]);
            p.wave(3.0, 21.0, 6.0, 1.5, 2.0);
            p.arc([12.0, 20.0], 4.0, 200.0, 340.0);
            p.arc([12.0, 20.0], 7.5, 215.0, 325.0);
        }
        "ac_domain" => {
            p.rect(3.0, 4.0, 21.0, 20.0, 1.5);
            p.wave(5.5, 18.5, 9.5, 1.6, 1.5);
            p.wave(5.5, 18.5, 15.0, 1.6, 1.5);
        }
        "ac_obstacle" => {
            p.circle([16.0, 12.0], 4.5);
            p.arc([16.0, 12.0], 8.0, 140.0, 220.0);
            p.arc([16.0, 12.0], 11.5, 150.0, 210.0);
        }
        "ac_wall" => {
            p.rect(14.5, 3.5, 19.5, 20.5, 0.5);
            p.wave(2.0, 11.0, 12.0, 2.5, 1.5);
        }

        "ac_source" => {
            p.dot([12.0, 12.0], 1.8);
            p.circle([12.0, 12.0], 5.0);
            p.circle([12.0, 12.0], 9.0);
        }
        "plane_wave" => {
            for x in [4.5, 9.0, 13.5] {
                p.line([x, 5.0], [x, 19.0]);
            }
            p.arrow([16.5, 12.0], [22.0, 12.0], 3.0);
        }

        "microphone" => {
            p.rect(9.0, 2.5, 15.0, 12.5, 3.0);
            p.arc([12.0, 10.5], 6.5, 0.0, 180.0);
            p.line([12.0, 17.0], [12.0, 21.0]);
            p.line([8.0, 21.0], [16.0, 21.0]);
        }

        // ----- vehicles -----
        "car" => car_shape(p, 1.0, 0.0, 0.0),
        "vehicle_json" => {
            p.poly(&[[14.0, 3.0], [6.0, 3.0], [5.0, 4.0], [5.0, 20.0], [6.0, 21.0], [18.0, 21.0], [19.0, 20.0], [19.0, 8.0], [14.0, 3.0]]);
            p.poly(&[[14.0, 3.0], [14.0, 8.0], [19.0, 8.0]]);
            // braces
            p.poly(&[[10.5, 11.0], [9.0, 11.5], [9.0, 14.0], [8.0, 15.0], [9.0, 16.0], [9.0, 18.5], [10.5, 19.0]]);
            p.poly(&[[13.5, 11.0], [15.0, 11.5], [15.0, 14.0], [16.0, 15.0], [15.0, 16.0], [15.0, 18.5], [13.5, 19.0]]);
        }
        "car_custom" => {
            car_shape(p, 0.8, 1.0, 5.0);
            p.line([18.0, 2.0], [18.0, 8.0]);
            p.line([15.0, 5.0], [21.0, 5.0]);
        }
        "tank" => {
            p.rect(2.5, 13.5, 21.5, 20.0, 3.2);
            p.circle([6.0, 16.75], 1.2);
            p.circle([18.0, 16.75], 1.2);
            p.poly(&[[5.5, 13.5], [7.0, 9.5], [17.0, 9.5], [18.5, 13.5]]);
            p.rect(9.0, 6.0, 15.0, 9.5, 0.5);
            p.line([15.0, 7.7], [22.0, 7.7]);
        }
        "terrain" => {
            p.closed(&[[2.5, 19.0], [9.0, 7.5], [13.0, 14.0], [16.5, 9.5], [21.5, 19.0]]);
        }
        "steering_wheel" => {
            p.circle([12.0, 12.0], 9.5);
            p.circle([12.0, 12.0], 2.2);
            p.line([14.2, 12.0], [21.5, 12.0]);
            p.line([9.8, 12.0], [2.5, 12.0]);
            p.line([12.0, 14.2], [12.0, 21.5]);
        }
        "chassis" => {
            p.line([2.5, 8.0], [21.5, 8.0]);
            p.line([2.5, 16.0], [21.5, 16.0]);
            for x in [4.5, 12.0, 19.5] {
                p.line([x, 8.0], [x, 16.0]);
            }
        }
        "axle" => {
            p.rect(2.5, 5.5, 6.5, 18.5, 1.5);
            p.rect(17.5, 5.5, 21.5, 18.5, 1.5);
            p.line([6.5, 12.0], [17.5, 12.0]);
            p.circle([12.0, 12.0], 2.0);
        }
        "steering_rack" => {
            p.rect(2.5, 15.0, 21.5, 19.5, 1.5);
            p.circle([12.0, 9.0], 3.3);
            p.line([12.0, 5.7], [12.0, 3.0]);
            p.line([12.0, 12.3], [12.0, 15.0]);
        }
        "driveline" => {
            p.line([2.0, 12.0], [14.5, 12.0]);
            p.circle([18.0, 12.0], 3.5);
            p.line([18.0, 3.5], [18.0, 8.5]);
            p.line([18.0, 15.5], [18.0, 20.5]);
            p.rect(15.5, 2.0, 20.5, 5.0, 0.8);
            p.rect(15.5, 19.0, 20.5, 22.0, 0.8);
        }

        "engine_block" => {
            p.closed(&[[4.0, 10.0], [7.0, 10.0], [7.0, 6.5], [16.0, 6.5], [16.0, 10.0], [19.0, 10.0], [19.0, 12.0], [21.5, 12.0], [21.5, 17.0], [19.0, 17.0], [19.0, 19.0], [4.0, 19.0]]);
            p.line([10.0, 6.5], [10.0, 3.5]);
            p.line([13.0, 6.5], [13.0, 3.5]);
        }
        "shifter" => {
            p.line([6.5, 4.5], [6.5, 19.5]);
            p.line([17.5, 4.5], [17.5, 19.5]);
            p.line([6.5, 12.0], [17.5, 12.0]);
            p.dot([12.0, 12.0], 2.3);
        }
        // tire seen from the side: thick tread ring, rim and hub (no teeth, so it doesn't read as a gear)
        "tire" => {
            let c = [12.0, 12.0];
            p.circle(c, 9.2);
            p.circle(c, 5.6);
            p.dot(c, 1.6);
            p.thin(|p| {
                for a in [45.0, 135.0, 225.0, 315.0] {
                    p.line(pt(c, 6.4, a), pt(c, 8.4, a));
                }
            });
        }

        "stopwatch" => {
            p.circle([12.0, 13.5], 7.5);
            p.line([12.0, 6.0], [12.0, 3.5]);
            p.line([9.5, 3.0], [14.5, 3.0]);
            p.line([12.0, 13.5], [12.0, 9.5]);
            p.line([12.0, 13.5], [15.0, 15.0]);
        }
        _ => return false,
    }
    true
}
