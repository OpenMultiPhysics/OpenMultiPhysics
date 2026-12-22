//! Shared harness of the per-option vehicle tests (`options_*.rs`). It holds no test itself.
//!
//! An assembled vehicle (`vehicle_custom` wired to `veh_chassis`, `veh_axle`, `veh_steering`, `veh_driveline`,
//! `veh_engine`, `veh_transmission` and `veh_tire` components) is described by a [`Rig`]: the part files of a
//! Chrono::Vehicle JSON vehicle definition, one of which is replaced by the option under test. The numbers an option
//! has to reproduce are read from its own JSON file (lenient reader: the data files carry `//` comments and trailing
//! commas), so each row of a table needs only the kind, key and file of the option.
//!
//! Scenarios (all closed-form references from rigid-body mechanics and the template definitions):
//! * [`spin_down`]: the vehicle falls freely from 4.5 m with spinning wheels and the front brakes are applied. The
//!   undriven, airborne front wheel obeys I_tot dω/dt = −b T_max with b the pedal, T_max the brake torque of the
//!   brake file and I_tot = I_spindle,yy + I_axle + I_wheel,yy + I_tire,yy the polar inertia of the spindle assembly
//!   (the wheel and the tire add their inertia to the spindle body). The brake, wheel, tire and suspension files each
//!   enter this balance, and the spindle position and the tire size are checked at build time.
//! * [`settle_fz`]: the sum of the tire loads of a parked vehicle is its weight, so the difference of two runs that
//!   differ only in the chassis file is g times the difference of the chassis masses.

#![allow(dead_code)]

use crate::common::*;
use omp::model::SteppingMode;
use serde_json::Value as J;
use std::path::{Path, PathBuf};

pub const G: f64 = 9.81;

pub const DEFAULT_ENGINE: &str = "hmmwv/powertrain/HMMWV_EngineShafts.json";
pub const DEFAULT_TRANS: &str = "hmmwv/powertrain/HMMWV_AutomaticTransmissionShafts.json";
pub const DEFAULT_TIRE: &str = "hmmwv/tire/HMMWV_TMeasyTire.json";
pub const HMMWV_VEHICLE: &str = "hmmwv/vehicle/HMMWV_Vehicle.json";

// ---------------------------------------------------------------------------------------------------------------------
// lenient JSON reader
// ---------------------------------------------------------------------------------------------------------------------

pub fn data_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../chrono/data/vehicle")
}

/// Removes `//` and `/* */` comments outside of strings.
fn strip_comments(s: &str) -> String {
    let b: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    let mut in_str = false;
    while i < b.len() {
        let c = b[i];
        if in_str {
            out.push(c);
            if c == '\\' && i + 1 < b.len() {
                out.push(b[i + 1]);
                i += 2;
                continue;
            }
            if c == '"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if c == '"' {
            in_str = true;
            out.push(c);
            i += 1;
        } else if c == '/' && i + 1 < b.len() && b[i + 1] == '/' {
            while i < b.len() && b[i] != '\n' {
                i += 1;
            }
        } else if c == '/' && i + 1 < b.len() && b[i + 1] == '*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == '*' && b[i + 1] == '/') {
                i += 1;
            }
            i += 2;
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

/// Removes commas that are followed only by white space and a closing bracket (outside of strings).
fn strip_trailing_commas(s: &str) -> String {
    let b: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    let mut in_str = false;
    while i < b.len() {
        let c = b[i];
        if in_str {
            out.push(c);
            if c == '\\' && i + 1 < b.len() {
                out.push(b[i + 1]);
                i += 2;
                continue;
            }
            if c == '"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if c == '"' {
            in_str = true;
        }
        if c == ',' {
            let mut k = i + 1;
            while k < b.len() && b[k].is_whitespace() {
                k += 1;
            }
            if k < b.len() && (b[k] == ']' || b[k] == '}') {
                i += 1;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

/// A Chrono data file (path relative to `chrono/data/vehicle`), the first JSON value of it.
pub fn load(rel: &str) -> J {
    let p = data_root().join(rel);
    let raw = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let s = strip_trailing_commas(&strip_comments(&raw));
    serde_json::Deserializer::from_str(&s)
        .into_iter::<J>()
        .next()
        .unwrap_or_else(|| panic!("{rel}: empty file"))
        .unwrap_or_else(|e| panic!("{rel}: {e}"))
}

/// Number at JSON pointer `ptr` (for example `/Spindle/Inertia/1`).
pub fn num(j: &J, ptr: &str) -> f64 {
    j.pointer(ptr).and_then(J::as_f64).unwrap_or_else(|| panic!("number {ptr} missing"))
}

pub fn opt_num(j: &J, ptr: &str) -> Option<f64> {
    j.pointer(ptr).and_then(J::as_f64)
}

/// Template name of a part file.
pub fn template(j: &J) -> String {
    j.get("Template").and_then(J::as_str).unwrap_or("").to_string()
}

/// A table `[[x, y], ...]` at `ptr`.
pub fn table(j: &J, ptr: &str) -> Vec<[f64; 2]> {
    j.pointer(ptr)
        .and_then(J::as_array)
        .unwrap_or_else(|| panic!("table {ptr} missing"))
        .iter()
        .map(|p| [p[0].as_f64().expect("table x"), p[1].as_f64().expect("table y")])
        .collect()
}

/// Piecewise-linear interpolation, constant outside the table.
pub fn interp(t: &[[f64; 2]], x: f64) -> f64 {
    if x <= t[0][0] {
        return t[0][1];
    }
    for w in t.windows(2) {
        if x <= w[1][0] {
            let s = (x - w[0][0]) / (w[1][0] - w[0][0]);
            return w[0][1] + s * (w[1][1] - w[0][1]);
        }
    }
    t[t.len() - 1][1]
}

fn vec3(j: &J) -> [f64; 3] {
    let a = j.as_array().unwrap_or_else(|| panic!("vector expected, got {j}"));
    [a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0), a[2].as_f64().unwrap_or(0.0)]
}

/// Value of `KEY = number` in a tire property (`.tir`) file.
pub fn tir_value(rel: &str, key: &str) -> Option<f64> {
    let txt = std::fs::read_to_string(data_root().join(rel)).ok()?;
    for line in txt.lines() {
        let l = line.trim_start();
        if let Some(rest) = l.strip_prefix(key) {
            let rest = rest.trim_start();
            if let Some(v) = rest.strip_prefix('=') {
                let tok = v.trim_start().split_whitespace().next()?;
                return tok.parse::<f64>().ok();
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------------------------------------------------
// part-file quantities
// ---------------------------------------------------------------------------------------------------------------------

/// Unloaded radius and width of a tire file (None for the deformable tires, which have no rigid-tire design block).
pub fn tire_size(tire: &str) -> Option<(f64, f64)> {
    let j = load(tire);
    let (rp, wp) = match template(&j).as_str() {
        "TMeasyTire" | "TMsimpleTire" => ("/Design/Unloaded Radius [m]", "/Design/Width [m]"),
        "RigidTire" => ("/Radius", "/Width"),
        "FialaTire" => ("/Fiala Parameters/Unloaded Radius", "/Fiala Parameters/Width"),
        "Pac89Tire" => ("/Design Parameters/Unloaded Radius", "/Design Parameters/Width"),
        "MFTire" => ("/DIMENSION/UNLOADED_RADIUS", "/DIMENSION/WIDTH"),
        "PacejkaTire" => {
            let f = j.pointer("/Pacejka Parameter File").and_then(J::as_str)?;
            return Some((tir_value(f, "UNLOADED_RADIUS")?, tir_value(f, "WIDTH")?));
        }
        "Pac02Tire" => {
            if let Some(f) = j.pointer("/TIR Specification File").and_then(J::as_str) {
                return Some((tir_value(f, "UNLOADED_RADIUS")?, tir_value(f, "WIDTH")?));
            }
            ("/Dimension/Unloaded Radius", "/Dimension/Width")
        }
        _ => return None,
    };
    Some((num(&j, rp), num(&j, wp)))
}

/// Polar (spin axis y) inertia of a tire file [kg m^2].
pub fn tire_iyy(tire: &str) -> Option<f64> {
    let j = load(tire);
    opt_num(&j, "/Design/Inertia [kg.m2]/1").or_else(|| opt_num(&j, "/Inertia/1"))
}

/// Polar inertia of the spindle assembly: spindle body, axle shaft, wheel and tire.
pub fn spindle_assembly_inertia(susp: &str, wheel: &str, tire: &str) -> f64 {
    let s = load(susp);
    num(&s, "/Spindle/Inertia/1")
        + num(&s, "/Axle/Inertia")
        + num(&load(wheel), "/Inertia/1")
        + tire_iyy(tire).unwrap_or_else(|| panic!("tire {tire} has no inertia entry"))
}

// ---------------------------------------------------------------------------------------------------------------------
// the rig
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct AxleSpec {
    pub susp: String,
    pub loc: [f64; 3],
    pub steer: i64,
    pub wheel: String,
    pub brake: String,
}

#[derive(Clone, Debug)]
pub struct SteerSpec {
    pub file: String,
    pub loc: [f64; 3],
    pub rot: [f64; 3],
}

/// Part files of an assembled wheeled vehicle.
#[derive(Clone, Debug)]
pub struct Rig {
    pub name: String,
    pub chassis: String,
    pub axles: Vec<AxleSpec>,
    pub steers: Vec<SteerSpec>,
    pub driven: Vec<usize>,
    pub driveline: String,
    pub engine: String,
    pub trans: String,
    pub tire: String,
    pub wheelbase: f64,
    pub turn_radius: f64,
    pub max_steer: f64,
}

fn collect_files(dir: &Path, out: &mut Vec<String>) {
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                collect_files(&p, out);
            } else if let Some(n) = p.file_name().and_then(|n| n.to_str()) {
                if n.contains("TMeasy") && n.ends_with(".json") {
                    if let Ok(rel) = p.strip_prefix(data_root()) {
                        out.push(rel.to_string_lossy().replace('\\', "/"));
                    }
                }
            }
        }
    }
}

/// A TMeasy tire of the vehicle family `top` (first by name), the HMMWV tire when the family has none.
pub fn tire_for(top: &str) -> String {
    if top == "hmmwv" {
        return DEFAULT_TIRE.to_string();
    }
    let mut v = vec![];
    collect_files(&data_root().join(top), &mut v);
    v.sort();
    v.into_iter().next().unwrap_or_else(|| DEFAULT_TIRE.to_string())
}

impl Rig {
    /// The part files of a Chrono::Vehicle wheeled-vehicle JSON file (path relative to the data root). The
    /// engine and transmission are those of the HMMWV, the tire a TMeasy tire of the vehicle family.
    pub fn from_vehicle(rel: &str) -> Rig {
        let v = load(rel);
        let dir = Path::new(rel).parent().map(|p| p.to_string_lossy().to_string()).unwrap_or_default();
        let fix = |f: &str| -> String {
            if data_root().join(f).is_file() { f.to_string() } else { format!("{dir}/{f}") }
        };
        let s = |j: &J, what: &str| -> String { fix(j.as_str().unwrap_or_else(|| panic!("{rel}: {what} missing"))) };
        let axles = v["Axles"]
            .as_array()
            .unwrap_or_else(|| panic!("{rel}: no axles"))
            .iter()
            .map(|a| AxleSpec {
                susp: s(&a["Suspension Input File"], "suspension"),
                loc: vec3(&a["Suspension Location"]),
                steer: a.get("Steering Index").and_then(J::as_i64).unwrap_or(-1),
                wheel: s(a.get("Left Wheel Input File").unwrap_or(&a["Left Inside Wheel Input File"]), "wheel"),
                brake: s(&a["Left Brake Input File"], "brake"),
            })
            .collect::<Vec<_>>();
        let st: Vec<&J> = match (v.get("Steering Subsystems").and_then(J::as_array), v.get("Steering")) {
            (Some(a), _) => a.iter().collect(),
            (None, Some(o)) => vec![o],
            _ => vec![],
        };
        let steers: Vec<SteerSpec> = st
            .iter()
            .map(|o| {
                let q: Vec<f64> = o
                    .get("Orientation")
                    .and_then(J::as_array)
                    .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect())
                    .unwrap_or_else(|| vec![1.0, 0.0, 0.0, 0.0]);
                // Inverse of `euler_quat` (q = qz * qy * qx) -> [rx, ry, rz] degrees.
                let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
                let sinr_cosp = 2.0 * (w * x + y * z);
                let cosr_cosp = 1.0 - 2.0 * (x * x + y * y);
                let rx = sinr_cosp.atan2(cosr_cosp).to_degrees();
                let sinp = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0);
                let ry = sinp.asin().to_degrees();
                let siny_cosp = 2.0 * (w * z + x * y);
                let cosy_cosp = 1.0 - 2.0 * (y * y + z * z);
                let rz = siny_cosp.atan2(cosy_cosp).to_degrees();
                SteerSpec { file: s(&o["Input File"], "steering"), loc: vec3(&o["Location"]), rot: [rx, ry, rz] }
            })
            .collect();
        let driven: Vec<usize> = v
            .pointer("/Driveline/Suspension Indexes")
            .and_then(J::as_array)
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect())
            .unwrap_or_else(|| vec![axles.len() - 1]);
        let top = rel.split('/').next().unwrap_or("hmmwv");
        let mut rig = Rig {
            name: rel.to_string(),
            chassis: s(&v["Chassis"]["Input File"], "chassis"),
            axles,
            steers,
            driven,
            driveline: s(&v["Driveline"]["Input File"], "driveline"),
            engine: DEFAULT_ENGINE.to_string(),
            trans: DEFAULT_TRANS.to_string(),
            tire: tire_for(top),
            wheelbase: v["Wheelbase"].as_f64().unwrap_or(3.0),
            turn_radius: v["Minimum Turning Radius"].as_f64().unwrap_or(7.0),
            max_steer: v["Maximum Steering Angle (deg)"].as_f64().unwrap_or(30.0),
        };
        rig.drive_all_axles_of_xwd();
        rig
    }

    /// The simple XWD driveline reports the spindle torque of axle `a` from its list of driven axles by the axle
    /// index, so a vehicle with an undriven axle in front of a driven one reads past the end of that list (the truck
    /// vehicle, driven axles 1 and 2, aborts the process with SIGSEGV; see `xwd_driveline_on_a_partly_driven_vehicle`
    /// in `options_powertrain.rs`). The rig drives every axle with such a driveline.
    pub fn drive_all_axles_of_xwd(&mut self) {
        if template(&load(&self.driveline)) == "SimpleDrivelineXWD" {
            self.driven = (0..self.axles.len()).collect();
        }
    }

    pub fn hmmwv() -> Rig {
        Rig::from_vehicle(HMMWV_VEHICLE)
    }

    /// Removes the steering mechanisms (a suspension of another vehicle does not match their tie-rod points).
    pub fn unsteer(&mut self) {
        self.steers.clear();
        for a in &mut self.axles {
            a.steer = -1;
        }
    }

    /// Shifts the suspensions and the steering mechanisms along the chassis x axis.
    pub fn shift_x(&mut self, dx: f64) {
        for a in &mut self.axles {
            a.loc[0] += dx;
        }
        for s in &mut self.steers {
            s.loc[0] += dx;
        }
    }

    /// Replaces the driveline and sets the driven axles it needs (one axle for the 2WD template, the first and the
    /// last axle for the 4WD and simple templates, the axles of the vehicle for the XWD template).
    pub fn set_driveline(&mut self, file: &str) {
        let t = template(&load(file));
        let last = self.axles.len() - 1;
        let n_now = self.driven.len();
        match t.as_str() {
            "ShaftsDriveline2WD" => {
                if n_now != 1 {
                    self.driven = vec![last];
                }
            }
            "ShaftsDriveline4WD" | "SimpleDriveline" => {
                if n_now != 2 {
                    self.driven = vec![0, last];
                }
            }
            _ => {
                if n_now < 1 {
                    self.driven = vec![last];
                }
            }
        }
        self.driveline = file.to_string();
        self.drive_all_axles_of_xwd();
    }

    /// Replaces the part of a `(kind, key)` option.
    pub fn set(&mut self, kind: &str, key: &str, opt: &str) {
        match (kind, key) {
            ("veh_chassis", "file") => self.chassis = opt.to_string(),
            ("veh_axle", "suspension") => self.axles[0].susp = opt.to_string(),
            ("veh_axle", "wheel") => self.axles.iter_mut().for_each(|a| a.wheel = opt.to_string()),
            ("veh_axle", "brake") => self.axles.iter_mut().for_each(|a| a.brake = opt.to_string()),
            ("veh_steering", "file") => {
                assert!(!self.steers.is_empty(), "{}: vehicle has no steering mechanism to replace", self.name);
                self.steers[0].file = opt.to_string();
            }
            ("veh_driveline", "file") => self.set_driveline(opt),
            ("veh_engine", "file") => self.engine = opt.to_string(),
            ("veh_transmission", "file") => self.trans = opt.to_string(),
            ("veh_tire", "file") => self.tire = opt.to_string(),
            _ => panic!("no part for option {kind} / {key}"),
        }
    }

    /// Chassis-frame height of the front spindle: suspension location plus design position of the spindle [m].
    pub fn spindle_z(&self) -> f64 {
        let a = &self.axles[0];
        a.loc[2] + num(&load(&a.susp), "/Spindle/COM/2")
    }

    /// Initial chassis height that puts the tires 0.15 m above flat ground.
    pub fn z0(&self) -> f64 {
        let r = tire_size(&self.tire).map(|t| t.0).unwrap_or(0.47);
        r + 0.15 - self.spindle_z()
    }
}

/// Mass and x position of the centre of mass of a chassis file (chassis frame).
pub fn chassis_mass_com(file: &str) -> (f64, f64) {
    let j = load(file);
    let comps = j["Components"].as_array().unwrap_or_else(|| panic!("{file}: no components"));
    let (mut m, mut mx) = (0.0, 0.0);
    for c in comps {
        if c.get("Void").and_then(J::as_bool).unwrap_or(false) {
            continue;
        }
        let mm = c["Mass"].as_f64().unwrap_or(0.0);
        m += mm;
        mx += mm * c["Centroidal Frame"]["Location"][0].as_f64().unwrap_or(0.0);
    }
    (m, mx / m)
}

// ---------------------------------------------------------------------------------------------------------------------
// model and run
// ---------------------------------------------------------------------------------------------------------------------

pub struct Sim {
    pub z0: f64,
    pub speed: f64,
    pub dt: f64,
    pub t_end: f64,
    pub out_dt: f64,
}

pub struct Drive {
    pub throttle: FnSpec,
    pub steering: FnSpec,
    pub braking: FnSpec,
}

impl Drive {
    /// Throttle `th` (constant), steering 0, no brake.
    pub fn throttle(th: f64) -> Drive {
        Drive { throttle: FnSpec::Const { v: th }, steering: FnSpec::Const { v: 0.0 }, braking: FnSpec::Const { v: 0.0 } }
    }

    /// Throttle 0, steering 0, no brake.
    pub fn coast() -> Drive {
        Drive::throttle(0.0)
    }

    /// Throttle 0, steering 0, full brake.
    pub fn parked() -> Drive {
        Drive { throttle: FnSpec::Const { v: 0.0 }, steering: FnSpec::Const { v: 0.0 }, braking: FnSpec::Const { v: 1.0 } }
    }
}

/// The assembled vehicle on flat rigid ground (components `Veh`, `Road`, `Driver`).
pub fn project(rig: &Rig, sim: &Sim, drive: Drive) -> Project {
    let mut b = B::new("vehicle_option", "");
    let v = b.add(
        "vehicle_custom",
        "Veh",
        400.0,
        260.0,
        &[
            ("init_pos", v3(0.0, 0.0, sim.z0)),
            ("init_speed", n(sim.speed)),
            ("wheelbase", n(rig.wheelbase)),
            ("turn_radius", n(rig.turn_radius)),
            ("max_steer", n(rig.max_steer)),
        ],
    );
    let mut x = 100.0_f32;
    let c = b.add("veh_chassis", "Chassis", x, 80.0, &[("file", ch(&rig.chassis))]);
    b.con(c, "vehicle", v, "systems");
    for (k, a) in rig.axles.iter().enumerate() {
        x += 120.0;
        let id = b.add(
            "veh_axle",
            &format!("Axle {}", k + 1),
            x,
            80.0,
            &[
                ("index", i(k as i64)),
                ("suspension", ch(&a.susp)),
                ("location", v3(a.loc[0], a.loc[1], a.loc[2])),
                ("steering", i(a.steer)),
                ("driven", Value::Bool(rig.driven.contains(&k))),
                ("wheel", ch(&a.wheel)),
                ("brake", ch(&a.brake)),
            ],
        );
        b.con(id, "vehicle", v, "systems");
    }
    for (k, s) in rig.steers.iter().enumerate() {
        x += 120.0;
        let id = b.add(
            "veh_steering",
            &format!("Steering {}", k + 1),
            x,
            80.0,
            &[
                ("index", i(k as i64)),
                ("file", ch(&s.file)),
                ("location", v3(s.loc[0], s.loc[1], s.loc[2])),
                ("rot", v3(s.rot[0], s.rot[1], s.rot[2])),
            ],
        );
        b.con(id, "vehicle", v, "systems");
    }
    let mut x2 = 100.0_f32;
    for (kind, name, file) in [
        ("veh_driveline", "Driveline", &rig.driveline),
        ("veh_engine", "Engine", &rig.engine),
        ("veh_transmission", "Transmission", &rig.trans),
        ("veh_tire", "Tires", &rig.tire),
    ] {
        let id = b.add(kind, name, x2, 440.0, &[("file", ch(file))]);
        b.con(id, "vehicle", v, "systems");
        x2 += 140.0;
    }
    let t = b.add("vehicle_terrain", "Road", x2, 440.0, &[("type", ch("Flat rigid"))]);
    b.con(t, "vehicle", v, "systems");
    let d = b.add(
        "vehicle_driver",
        "Driver",
        x2 + 140.0,
        440.0,
        &[
            ("type", ch("Open-loop inputs")),
            ("throttle", f(drive.throttle)),
            ("steering", f(drive.steering)),
            ("braking", f(drive.braking)),
        ],
    );
    b.con(d, "vehicle", v, "systems");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.t_end = sim.t_end;
    p.study.dt = sim.dt;
    p.study.out_dt = sim.out_dt;
    p.study.solver_qr = true;
    p
}

/// Samples of channel `name` of the vehicle `Veh` with t in [t0, t1].
pub fn window(r: &CaseResult, name: &str, t0: f64, t1: f64) -> (Vec<f64>, Vec<f64>) {
    window_of(r, "Veh", name, t0, t1)
}

/// Samples of channel `name` of the component `comp` with t in [t0, t1].
pub fn window_of(r: &CaseResult, comp: &str, name: &str, t0: f64, t1: f64) -> (Vec<f64>, Vec<f64>) {
    let y = channel(r, comp, name);
    let mut ts = vec![];
    let mut ys = vec![];
    for (t, v) in r.time.iter().zip(&y) {
        if *t >= t0 - 1e-9 && *t <= t1 + 1e-9 {
            ts.push(*t);
            ys.push(*v);
        }
    }
    assert!(ts.len() >= 3, "channel {name}: only {} samples in [{t0}, {t1}]", ts.len());
    (ts, ys)
}

pub fn mean(y: &[f64]) -> f64 {
    y.iter().sum::<f64>() / y.len() as f64
}

/// Least-squares slope of y(t).
pub fn slope(t: &[f64], y: &[f64]) -> f64 {
    let (tm, ym) = (mean(t), mean(y));
    let num: f64 = t.iter().zip(y).map(|(a, b)| (a - tm) * (b - ym)).sum();
    let den: f64 = t.iter().map(|a| (a - tm) * (a - tm)).sum();
    num / den
}

// ---------------------------------------------------------------------------------------------------------------------
// airborne spin-down of the front wheels
// ---------------------------------------------------------------------------------------------------------------------

pub struct Spin {
    /// pedal level applied
    pub b: f64,
    /// maximum brake torque of the front brake file [N m]
    pub tmax: f64,
    /// polar inertia of the front spindle assembly [kg m^2]
    pub i_tot: f64,
    /// mean front wheel speed before the brake is applied [rad/s]
    pub w0: f64,
    /// observed and predicted deceleration of the front wheels [rad/s^2]
    pub decel: f64,
    pub decel_ref: f64,
    /// observed and predicted front brake torque [N m]
    pub torque: f64,
    pub torque_ref: f64,
    /// front-left wheel as built: spindle x, y in the chassis frame, tire radius and width
    pub x: f64,
    pub y: f64,
    pub radius: f64,
    pub width: f64,
}

/// Free fall with spinning wheels and front brakes applied (see the module description). The front axle must be
/// undriven (the HMMWV rig with its 2WD driveline is).
pub fn spin_down(rig: &Rig) -> Spin {
    let a = &rig.axles[0];
    let tmax = num(&load(&a.brake), "/Maximum Torque");
    let i_tot = spindle_assembly_inertia(&a.susp, &a.wheel, &rig.tire);
    let b = (25.0 * i_tot / tmax).min(0.9);
    let drive = Drive {
        throttle: FnSpec::Const { v: 0.0 },
        steering: FnSpec::Const { v: 0.0 },
        braking: FnSpec::Table { pts: vec![[0.0, 0.0], [0.15, 0.0], [0.25, b], [10.0, b]] },
    };
    let sim = Sim { z0: 4.5, speed: 18.0, dt: 2e-3, t_end: 0.7, out_dt: 0.01 };
    let r = run(&project(rig, &sim, drive), 0);
    let wl = |name: &str, t0: f64, t1: f64| -> (Vec<f64>, Vec<f64>) {
        let (t, l) = window(&r, &format!("wheel 1L {name}"), t0, t1);
        let (_, rr) = window(&r, &format!("wheel 1R {name}"), t0, t1);
        let m: Vec<f64> = l.iter().zip(&rr).map(|(a, b)| 0.5 * (a + b)).collect();
        (t, m)
    };
    let (t0s, w_early) = wl("angular speed", 0.05, 0.15);
    let _ = t0s;
    let w0 = mean(&w_early);
    let (t, w) = wl("angular speed", 0.30, 0.65);
    let decel = -slope(&t, &w) * w0.signum();
    let (_, tq) = wl("brake torque", 0.30, 0.65);
    let (_, bi) = window(&r, "braking input", 0.30, 0.65);
    let torque = mean(&tq).abs();
    let b_obs = mean(&bi);
    let viz = r.vehicles.first().expect("vehicle viz");
    let w1 = viz.wheels.iter().find(|w| w.axle == 0 && !w.right).expect("front left wheel");
    Spin {
        b,
        tmax,
        i_tot,
        w0: w0.abs(),
        decel,
        decel_ref: b_obs * tmax / i_tot,
        torque,
        torque_ref: b_obs * tmax,
        x: w1.x,
        y: w1.y,
        radius: w1.radius,
        width: w1.width,
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// parked weight
// ---------------------------------------------------------------------------------------------------------------------

/// Mean sum of the tire loads over 7-10 s of a vehicle parked with full brakes [N]. The vehicle is dropped 0.15 m onto
/// its tires; soft and heavy vehicles (bus, off-road truck) are still bouncing after 2 s (a run of the bus gave
/// 112 kN at 2 s, 140 kN at 4 s and 145 kN from 8 s on), so the window is late and 3 s long (the run takes about a
/// second of wall time).
pub fn settle_fz(rig: &Rig) -> f64 {
    let sim = Sim { z0: rig.z0(), speed: 0.0, dt: 2e-3, t_end: 10.0, out_dt: 0.05 };
    let r = run(&project(rig, &sim, Drive::parked()), 0);
    let fz = channel(&r, "Road", "vertical load (sum of tire Fz)");
    let (s, k) = r.time.iter().zip(&fz).filter(|(t, _)| **t >= 7.0 - 1e-9).fold((0.0, 0usize), |a, (_, f)| (a.0 + f, a.1 + 1));
    s / k.max(1) as f64
}

/// Asserts the brake torque and the deceleration of a [`spin_down`] against the brake and inertia of the rig files.
pub fn check_spin(tag: &str, s: &Spin) {
    measure(&format!("{tag} decel"), s.decel, s.decel_ref);
    measure(&format!("{tag} torque"), s.torque, s.torque_ref);
    assert!(s.w0 > 5.0, "{tag}: the front wheels do not spin at the start (w0 = {} rad/s)", s.w0);
    // the brake torque is the pedal times the maximum torque of the brake file
    // (the channel is the brake model's own b T_max: round-off only, 1.4e-15 observed over 150 rows)
    assert_rel_close(s.torque, s.torque_ref, 1e-9, &format!("{tag}: front brake torque vs b T_max (T_max = {} N m)", s.tmax));
    // I_tot dw/dt = -b T_max for the free, undriven front wheel. The slope of the sampled speed is exact for a constant
    // torque; the largest deviation observed over 150 rows is 1.5e-7 (end effects of the sampled slope), so 5e-7.
    assert_rel_close(s.decel, s.decel_ref, 5e-7, &format!("{tag}: front wheel deceleration vs b T_max / I_tot (I_tot = {} kg m^2)", s.i_tot));
}

/// Runs `f` on every row. A row that panics is recorded and the sweep goes on; at the end all failed rows are reported.
pub fn sweep<R>(what: &str, rows: &[R], label: impl Fn(&R) -> String, f: impl Fn(&R)) {
    let mut fails: Vec<String> = vec![];
    for r in rows {
        if let Err(e) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(r))) {
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            fails.push(format!("{}: {msg}", label(r)));
        }
    }
    assert!(fails.is_empty(), "{what}: {} of {} rows failed:\n{}", fails.len(), rows.len(), fails.join("\n"));
}
