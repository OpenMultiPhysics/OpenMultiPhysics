//! Flow visualization data of the gas network: the geometry of every pipe, volume, flow element,
//! cylinder and microphone laid out on the model map (canvas units, from the component positions
//! and their wiring), and per-frame states (cell fields of the pipes, volume states, flow element
//! openings, piston and valve positions) for the Flow view of the results.

use super::net::{End, FlowKind, Kin, Runtime};
use crate::library;
use crate::model::Project;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::PI;

/// Values stored per pipe cell in [`FlowFrame::pipes`].
pub const CELL_STRIDE: usize = 5;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FlowLayout {
    /// every pipe of the network (runtime order, aligned with [`FlowFrame::pipes`])
    pub pipes: Vec<PipeGeo>,
    /// every volume (aligned with [`FlowFrame::vols`])
    pub vols: Vec<VolGeo>,
    /// every flow element (aligned with [`FlowFrame::flows`])
    pub flows: Vec<FlowGeo>,
    pub cyls: Vec<CylGeo>,
    #[serde(default)]
    pub rotors: Vec<RotaryGeo>,
    pub mics: Vec<MicGeo>,
    /// connector lines between component interfaces and the node they meet at (canvas units)
    pub links: Vec<[[f32; 2]; 2]>,
    /// species reported as mole fractions in the frames
    pub species: Vec<String>,
    /// control signal wires (ECU, spark plugs, injectors, throttles) and ECU sensor taps
    #[serde(default)]
    pub signals: Vec<[[f32; 2]; 2]>,
    #[serde(default)]
    pub sensors: Vec<[[f32; 2]; 2]>,
    /// engine control units (aligned with `FlowFrame::ecus`)
    #[serde(default)]
    pub ecus: Vec<EcuGeo>,
    /// spark plugs: map position and cylinder index
    #[serde(default)]
    pub plugs: Vec<PlugGeo>,
    /// ambient pressure of the Gas Setup [Pa] (reference of the acoustic pressure)
    pub p_amb: f64,
    pub lo: [f32; 2],
    pub hi: [f32; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PipeGeo {
    pub comp: String,
    /// component kind (gas_pipe, gas_duct, gas_muffler, gas_helmholtz, gas_quarter_wave)
    pub kind: String,
    pub len: f64,
    pub n: usize,
    /// equivalent diameter at the n + 1 cell faces [m]
    pub d: Vec<f32>,
    /// centerline on the map from end a to end b (canvas units); closed loop for an annulus
    pub path: Vec<[f32; 2]>,
    pub periodic: bool,
    /// end a / b is a closed wall
    pub closed: [bool; 2],
    /// geometry to draw the component to scale (2D wall contour, or the area profile along the length)
    #[serde(default)]
    pub outline: Option<OutlineGeo>,
}

/// True geometry of a pipe-like component for the Flow view: the wall radius over the axial position.
/// The viewer draws the contour mirrored about the axis with equal scaling in x and r, fills it per
/// cell with the shown quantity and puts the marks at their true x.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OutlineGeo {
    /// wall polyline (x, r) in component-local metres, x from the inlet end (0 … length), r > 0
    pub wall: Vec<[f32; 2]>,
    /// round cross section (the area goes with r²); a planar duct of constant width has area ∝ r
    pub axisymmetric: bool,
    /// axial position of the smallest section (throat), if the contour has one inside its length
    pub throat: Option<f32>,
    /// fixed stations drawn as lines: (label, x)
    pub marks: Vec<(String, f32)>,
    /// stations that move with the flow, read from a result channel of the frame
    pub dyn_marks: Vec<DynMark>,
    /// (component, channel) of the back pressure [Pa]: enables the flow-separation marker
    /// (first supersonic cell whose pressure is below 0.4 of it, Summerfield criterion)
    pub back_pressure: Option<(String, String)>,
    /// the n + 1 cell faces along x [m]; empty: equally spaced over the length
    pub stations: Vec<f32>,
    /// place on the model map: box center and size (canvas units)
    pub frame: [f32; 4],
}

/// A station read from a result channel: drawn at `offset + value` metres while the value is positive.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DynMark {
    pub label: String,
    pub comp: String,
    pub channel: String,
    pub offset: f32,
}

/// Outline from the face areas of a pipe (equivalent diameters `d` at the n + 1 faces over `len`):
/// `None` when the area is constant (a straight pipe keeps its schematic glyph). `frame`: box center
/// and size on the map.
pub fn outline_from_faces(len: f64, d: &[f32], frame: [f32; 4]) -> Option<OutlineGeo> {
    let dmin = d.iter().copied().filter(|v| *v > 0.0).fold(f32::INFINITY, f32::min);
    let dmax = d.iter().copied().fold(0.0f32, f32::max);
    if d.len() < 3 || !dmin.is_finite() || dmax < 1.05 * dmin || len <= 0.0 {
        return None;
    }
    let n = d.len() - 1;
    let wall: Vec<[f32; 2]> =
        d.iter().enumerate().map(|(j, dj)| [(len * j as f64 / n as f64) as f32, 0.5 * dj]).collect();
    let imin = d.iter().position(|v| *v <= dmin).unwrap_or(0);
    let throat = (imin > 0 && imin < n).then(|| wall[imin][0]);
    let mut marks = vec![];
    if let Some(x) = throat {
        marks.push(("narrowest section".to_string(), x));
    }
    Some(OutlineGeo {
        wall,
        axisymmetric: true,
        throat,
        marks,
        dyn_marks: vec![],
        back_pressure: None,
        stations: vec![],
        frame,
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VolGeo {
    pub comp: String,
    /// component kind, "junction" (lumped pipe junction) or "ambient" (implicit ambient)
    pub kind: String,
    pub tag: String,
    pub v: f64,
    pub pos: [f32; 2],
    /// drawn as a vessel of its own (cylinders draw their own volume; the implicit ambient is not drawn)
    pub show: bool,
    pub fixed: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FlowGeo {
    pub comp: String,
    /// component kind; "cyl_valve" for cylinder valves (drawn by the cylinder)
    pub kind: String,
    pub pos: [f32; 2],
    /// interface positions of the two sides (b: none for injectors and sources)
    pub a: [f32; 2],
    pub b: Option<[f32; 2]>,
    /// characteristic diameter [m] (interface, throat, rotor)
    pub d: f64,
    /// nozzle exit / throat diameters [m]
    pub d2: f64,
    /// index into [`FlowFrame::shafts`] of turbomachinery
    pub shaft: Option<usize>,
    pub show: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CylGeo {
    pub comp: String,
    pub vol: usize,
    pub bore: f64,
    pub stroke: f64,
    pub rod: f64,
    /// clearance height V_c / A [m]
    pub clearance: f64,
    pub pos: [f32; 2],
    /// intake / exhaust port positions on the map
    pub interfaces: [[f32; 2]; 2],
    /// valve head diameter and maximum lift [m] (intake, exhaust)
    pub valve_d: [f64; 2],
    pub valve_lift: [f64; 2],
    /// the piston is a Chrono body (3D model) instead of the 0D crank kinematics
    pub piston_body: bool,
    /// cycle length [deg]: 720 four-stroke, 360 two-stroke
    #[serde(default = "default_cycle_deg")]
    pub period: f64,
}

fn default_cycle_deg() -> f64 {
    720.0
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RotaryGeo {
    pub comp: String,
    pub vols: [usize; 3],
    pub e: f64,
    pub r_gen: f64,
    pub width: f64,
    pub phase: f64,
    pub pos: [f32; 2],
    pub interfaces: [[f32; 2]; 2],
    pub vd: f64,
    /// geometric compression ratio (0 in result files written before it was recorded)
    #[serde(default)]
    pub rc: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EcuGeo {
    pub comp: String,
    pub pos: [f32; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlugGeo {
    pub comp: String,
    pub pos: [f32; 2],
    pub cyl: Option<usize>,
    #[serde(default)]
    pub rotor: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MicGeo {
    pub comp: String,
    pub pos: [f32; 2],
    /// where the radiating ends meet
    pub hub: Option<[f32; 2]>,
    pub r: f64,
}

/// State of the network at one result frame.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FlowFrame {
    pub t: f64,
    /// per pipe, per cell: pressure, temperature, velocity, density, speed of sound
    pub pipes: Vec<Vec<f32>>,
    /// per pipe, per cell: mole fractions of the reported species
    pub pipe_x: Vec<Vec<f32>>,
    /// per volume: pressure, temperature, density, equivalence ratio, heat release rate
    pub vols: Vec<[f32; 5]>,
    pub vol_x: Vec<Vec<f32>>,
    /// per flow element: mass flow a → b, opening 0..1, auxiliary (thrust, pressure ratio, q)
    pub flows: Vec<[f32; 3]>,
    /// per cylinder: crank angle [rad], piston from TDC [m], intake / exhaust lift [m], burned
    /// fraction, combustion heat release rate [W], cycle angle [deg]
    pub cyls: Vec<[f32; 7]>,
    /// per rotary rotor: eccentric+phase angle [rad], ch0..2 pressure [Pa], ch0 temp [K],
    /// total heat release [W], indicated torque [N·m], open fraction in/ex, blowby [kg/s]
    #[serde(default)]
    pub rotors: Vec<[f32; 10]>,
    /// shaft angles [rad]
    pub shafts: Vec<f32>,
    /// microphone sound pressure [Pa]
    pub mics: Vec<f32>,
    /// per ECU: speed [rpm], pedal [%], throttle command [%], MAP [bar], spark advance [deg],
    /// fuel per cycle [mg], pulse width [ms], λ, fuel trim [%], fuel cut (0 / 1)
    #[serde(default, deserialize_with = "nan_vecs32")]
    pub ecus: Vec<Vec<f32>>,
    /// per cylinder: spark advance [deg], degrees since the spark, knock integral, has a spark plug
    #[serde(default)]
    pub sparks: Vec<[f32; 4]>,
}

/// Values where JSON `null` (a NaN when saved) reads back as NaN.
fn nan_vecs32<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<Vec<f32>>, D::Error> {
    let v: Vec<Vec<Option<f32>>> = Deserialize::deserialize(d)?;
    Ok(v.into_iter().map(|c| c.into_iter().map(|x| x.unwrap_or(f32::NAN)).collect()).collect())
}

fn sub(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn unit(v: [f32; 2]) -> [f32; 2] {
    let l = (v[0] * v[0] + v[1] * v[1]).sqrt();
    if l > 1e-6 { [v[0] / l, v[1] / l] } else { [1.0, 0.0] }
}

fn centroid(p: &[[f32; 2]]) -> Option<[f32; 2]> {
    if p.is_empty() {
        return None;
    }
    let n = p.len() as f32;
    Some([p.iter().map(|x| x[0]).sum::<f32>() / n, p.iter().map(|x| x[1]).sum::<f32>() / n])
}

/// Quadratic curve from `a` to `b` bent toward `mid` (the component's place on the map; a
/// straight line when `mid` is on the chord). It stays inside the triangle a, mid, b.
fn curve(a: [f32; 2], mid: [f32; 2], b: [f32; 2]) -> Vec<[f32; 2]> {
    let chord = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
    let off = sub(mid, chord);
    if (off[0] * off[0] + off[1] * off[1]).sqrt() < 2.0 {
        return vec![a, b];
    }
    // a far-away component position must not loop the pipe: the bend is limited to a gentle arc
    let chord_len = (sub(b, a)[0].hypot(sub(b, a)[1])).max(1.0);
    let olen = (off[0] * off[0] + off[1] * off[1]).sqrt();
    let k = (0.3 * chord_len / olen).min(1.0);
    let c = [chord[0] + off[0] * k, chord[1] + off[1] * k];
    (0..=24)
        .map(|i| {
            let s = i as f32 / 24.0;
            let (u, w) = ((1.0 - s) * (1.0 - s), 2.0 * s * (1.0 - s));
            [u * a[0] + w * c[0] + s * s * b[0], u * a[1] + w * c[1] + s * s * b[1]]
        })
        .collect()
}

fn rot(v: [f32; 2]) -> [f32; 2] {
    [-v[1], v[0]]
}

/// Point at arc length `d` from the end of a polyline (`end` 0 = first point, 1 = last) with the
/// unit tangent pointing away from that end.
fn along_from_end(path: &[[f32; 2]], end: usize, d: f32) -> ([f32; 2], [f32; 2]) {
    let pts: Vec<[f32; 2]> = if end == 0 { path.to_vec() } else { path.iter().rev().copied().collect() };
    let mut left = d;
    for w in pts.windows(2) {
        let seg = sub(w[1], w[0]);
        let l = seg[0].hypot(seg[1]);
        if l >= left && l > 1e-6 {
            let t = left / l;
            return ([w[0][0] + seg[0] * t, w[0][1] + seg[1] * t], unit(seg));
        }
        left -= l;
    }
    let n = pts.len();
    (pts[n - 1], if n >= 2 { unit(sub(pts[n - 1], pts[n - 2])) } else { [1.0, 0.0] })
}

/// Role of a wired gas interface seen by the layout.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Role {
    Vol,
    End,
    Flow,
    Mic,
    Sensor,
}

/// Builds the map layout of the network. `nets` are the groups of wired gas interfaces, `role` the
/// role of each interface in the network, `vol_net` the node (net) of each node volume.
pub(super) fn layout(
    project: &Project,
    rt: &Runtime,
    nets: &[Vec<(u32, String)>],
    net_of: &HashMap<(u32, String), usize>,
    role: &dyn Fn(&(u32, String)) -> Option<Role>,
    vol_net: &HashMap<usize, usize>,
    signals: &[Vec<(u32, String)>],
    p_amb: f64,
) -> FlowLayout {
    let mut interfaces: HashMap<(u32, String), [f32; 2]> = HashMap::new();
    for c in project.components.iter().filter(|c| super::is_gas(&c.kind)) {
        for (p, pt, _) in library::interface_points(c) {
            interfaces.insert((c.id, p.name), pt);
        }
    }
    let comp = |name: &str| project.components.iter().find(|c| c.name == name && super::is_gas(&c.kind));
    let kind_of: HashMap<u32, &str> = project.components.iter().map(|c| (c.id, c.kind.as_str())).collect();
    let is_inj =
        |m: &(u32, String)| matches!(kind_of.get(&m.0).copied(), Some("gas_fuel_injector") | Some("gas_injector"));
    // node hubs: a volume interface, else the flow element interfaces (injectors excluded: they are drawn
    // onto the pipe they spray into), else the pipe ends, else the injector interfaces
    let hubs: Vec<Option<[f32; 2]>> = nets
        .iter()
        .map(|mem| {
            let of = |r: Role, inj: bool| -> Vec<[f32; 2]> {
                mem.iter()
                    .filter(|m| role(m) == Some(r) && is_inj(m) == inj)
                    .filter_map(|m| interfaces.get(m).copied())
                    .collect()
            };
            if mem.len() < 2 {
                return None;
            }
            let v = of(Role::Vol, false);
            if let Some(p) = v.first() {
                return Some(*p);
            }
            centroid(&of(Role::Flow, false))
                .or_else(|| centroid(&of(Role::End, false)))
                .or_else(|| centroid(&of(Role::Flow, true)))
        })
        .collect();
    let hub_of = |id: u32, interface: &str| -> Option<[f32; 2]> {
        net_of.get(&(id, interface.to_string())).and_then(|n| hubs[*n])
    };
    let interface_of = |id: u32, interface: &str| interfaces.get(&(id, interface.to_string())).copied();
    let mut out = FlowLayout {
        species: rt.report_species.iter().map(|k| rt.mech.species[*k].name.clone()).collect(),
        p_amb,
        ..Default::default()
    };
    let mut extra_pts: Vec<[f32; 2]> = vec![];

    // ------------------------------------------------------------------ pipes
    for p in &rt.pipes {
        let c = comp(&p.comp);
        let kind = c.map(|c| c.kind.clone()).unwrap_or_else(|| "gas_pipe".into());
        let pos = c.map(|c| c.pos).unwrap_or([0.0, 0.0]);
        let d: Vec<f32> = p.af.iter().map(|a| (4.0 * a / PI).sqrt() as f32).collect();
        let periodic = matches!(p.ends, [End::Pipe(a, 1), End::Pipe(b, 0)] if a == b && rt.pipes[a].comp == p.comp);
        let path = if periodic {
            let r = 0.42 * library::MAP_BOX[1];
            (0..=72)
                .map(|i| {
                    let a = 2.0 * std::f32::consts::PI * i as f32 / 72.0 - 0.5 * std::f32::consts::PI;
                    [pos[0] + r * a.cos(), pos[1] + r * a.sin()]
                })
                .collect()
        } else {
            match (c, kind.as_str()) {
                (Some(c), "gas_helmholtz") | (Some(c), "gas_quarter_wave") => {
                    let a = hub_of(c.id, "node").or_else(|| interface_of(c.id, "node")).unwrap_or(pos);
                    let dir = unit(sub(pos, a));
                    let reach = if kind == "gas_helmholtz" { 0.1 } else { 0.45 } * library::MAP_BOX[0];
                    vec![a, [pos[0] + dir[0] * reach, pos[1] + dir[1] * reach]]
                }
                (Some(c), _) => {
                    let (pa, pb) =
                        if kind == "gas_muffler" || kind == super::nozzle::KIND { ("in", "out") } else { ("a", "b") };
                    let a = hub_of(c.id, pa).or_else(|| interface_of(c.id, pa)).unwrap_or(pos);
                    let b = hub_of(c.id, pb).or_else(|| interface_of(c.id, pb)).unwrap_or(pos);
                    curve(a, pos, b)
                }
                _ => vec![[pos[0] - 30.0, pos[1]], [pos[0] + 30.0, pos[1]]],
            }
        };
        if periodic && let Some(c) = c {
            for interface in ["feed", "exit"] {
                if let (Some(h), Some(pp)) = (hub_of(c.id, interface), interface_of(c.id, interface)) {
                    let dir = unit(sub(pp, pos));
                    let r = 0.42 * library::MAP_BOX[1];
                    out.links.push([[pos[0] + dir[0] * r, pos[1] + dir[1] * r], h]);
                }
            }
        }
        // pipes with a varying area are drawn to scale from their face areas (components with a finer
        // contour of their own, like the rocket nozzle, replace this outline afterwards)
        let outline = match c {
            Some(c) if !periodic => {
                let sz = library::map_size(c);
                outline_from_faces(p.len, &d, [c.pos[0], c.pos[1], sz[0], sz[1]])
            }
            _ => None,
        };
        out.pipes.push(PipeGeo {
            comp: p.comp.clone(),
            kind,
            len: p.len,
            n: p.n,
            d,
            path,
            periodic,
            closed: [p.ends[0] == End::Wall, p.ends[1] == End::Wall],
            outline,
        });
    }

    // ------------------------------------------------------------------ volumes
    let cyl_vols: Vec<usize> = rt.cyls.iter().map(|c| c.vol).collect();
    let rotary_vols: Vec<usize> = rt.rotors.iter().flat_map(|r| r.vols).collect();
    for (vi, v) in rt.vols.iter().enumerate() {
        let c = comp(&v.comp);
        let (kind, pos, show) = if v.junction {
            // junction volumes sit at the hub of their node
            let h = vol_net.get(&vi).and_then(|n| hubs[*n]);
            ("junction".to_string(), h.unwrap_or([0.0, 0.0]), h.is_some())
        } else if let Some(c) = c {
            let pos = if v.tag == "cavity" {
                // Helmholtz cavity beyond the end of the neck
                let a = hub_of(c.id, "node").or_else(|| interface_of(c.id, "node")).unwrap_or(c.pos);
                let dir = unit(sub(c.pos, a));
                [c.pos[0] + dir[0] * 0.3 * library::MAP_BOX[0], c.pos[1] + dir[1] * 0.3 * library::MAP_BOX[0]]
            } else {
                c.pos
            };
            (c.kind.clone(), pos, !cyl_vols.contains(&vi) && !rotary_vols.contains(&vi))
        } else {
            ("ambient".to_string(), [0.0, 0.0], false)
        };
        out.vols.push(VolGeo {
            comp: v.comp.clone(),
            kind,
            tag: v.tag.clone(),
            v: v.v,
            pos,
            show,
            fixed: v.fixed.is_some(),
        });
    }

    // ------------------------------------------------------------------ cylinders
    for cy in &rt.cyls {
        let c = comp(&cy.comp);
        let pos = c.map(|c| c.pos).unwrap_or([0.0, 0.0]);
        let id = c.map(|c| c.id).unwrap_or(u32::MAX);
        let pi = interface_of(id, "intake").unwrap_or([pos[0] - 38.0, pos[1]]);
        let pe = interface_of(id, "exhaust").unwrap_or([pos[0] + 38.0, pos[1]]);
        for (interface, p) in [("intake", pi), ("exhaust", pe)] {
            if let Some(h) = hub_of(id, interface)
                && (p[0] - h[0]).hypot(p[1] - h[1]) > 0.5
            {
                out.links.push([p, h]);
            }
        }
        extra_pts.push([pos[0] - 40.0, pos[1] - 40.0]);
        extra_pts.push([pos[0] + 40.0, pos[1] + 140.0]);
        out.cyls.push(CylGeo {
            comp: cy.comp.clone(),
            vol: cy.vol,
            bore: cy.bore,
            stroke: cy.stroke,
            rod: cy.rod,
            clearance: cy.vc / cy.area.max(1e-12),
            pos,
            interfaces: [pi, pe],
            valve_d: [cy.valves[0].d, cy.valves[1].d],
            valve_lift: [cy.valves[0].lift, cy.valves[1].lift],
            piston_body: matches!(cy.kin, Kin::Piston { .. }),
            period: cy.period,
        });
    }

    // ------------------------------------------------------------------ rotary rotors
    for r in &rt.rotors {
        let c = comp(&r.comp);
        let pos = c.map(|c| c.pos).unwrap_or([0.0, 0.0]);
        let id = c.map(|c| c.id).unwrap_or(u32::MAX);
        let pi = interface_of(id, "intake").unwrap_or([pos[0] - 45.0, pos[1]]);
        let pe = interface_of(id, "exhaust").unwrap_or([pos[0] + 45.0, pos[1]]);
        for (interface, p) in [("intake", pi), ("exhaust", pe)] {
            if let Some(h) = hub_of(id, interface)
                && (p[0] - h[0]).hypot(p[1] - h[1]) > 0.5
            {
                out.links.push([p, h]);
            }
        }
        extra_pts.push([pos[0] - 45.0, pos[1] - 45.0]);
        extra_pts.push([pos[0] + 45.0, pos[1] + 45.0]);
        out.rotors.push(RotaryGeo {
            comp: r.comp.clone(),
            vols: r.vols,
            e: r.geom.e,
            r_gen: r.geom.r_gen,
            width: r.geom.width,
            phase: r.phase,
            pos,
            interfaces: [pi, pe],
            vd: r.geom.vd,
            rc: r.geom.rc,
        });
    }

    let mut moved: HashMap<u32, [f32; 2]> = HashMap::new();
    let cyl_pos: Vec<[f32; 2]> = out.cyls.iter().map(|c| c.pos).chain(out.rotors.iter().map(|r| r.pos)).collect();
    // the cylinder or rotary rotor wired to the 'cyl' signal interface of component `id`
    let inj_cyl = |id: u32| -> Option<usize> {
        signals
            .iter()
            .find(|m| m.contains(&(id, "cyl".to_string())))
            .and_then(|m| m.iter().find(|x| x.1 == "inj" || x.1 == "spark"))
            .and_then(|x| project.comp(x.0))
            .and_then(|cc| rt.cyls.iter().position(|y| y.comp == cc.name))
    };
    let inj_rotor = |id: u32| -> Option<usize> {
        signals
            .iter()
            .find(|m| m.contains(&(id, "cyl".to_string())))
            .and_then(|m| m.iter().find(|x| x.1 == "inj" || x.1 == "spark"))
            .and_then(|x| project.comp(x.0))
            .and_then(|cc| rt.rotors.iter().position(|y| y.comp == cc.name))
    };
    // ------------------------------------------------------------------ flow elements
    for f in &rt.flows {
        let c = comp(&f.comp);
        let kind = match &f.kind {
            FlowKind::CylValve { .. } => "cyl_valve".to_string(),
            FlowKind::RotaryPort { .. } => "rotary_port".to_string(),
            _ => c.map(|c| c.kind.clone()).unwrap_or_default(),
        };
        let pos = c.map(|c| c.pos).unwrap_or([0.0, 0.0]);
        let id = c.map(|c| c.id).unwrap_or(u32::MAX);
        let (pa, pb) = match kind.as_str() {
            "gas_nozzle" | "gas_compressor" | "gas_turbine" | "gas_combustor" => ("in", "out"),
            "gas_injector" | "gas_fuel_injector" | "gas_source" => ("node", ""),
            _ => ("a", "b"),
        };
        let a = interface_of(id, pa).unwrap_or([pos[0] - 20.0, pos[1]]);
        let b = if pb.is_empty() { None } else { Some(interface_of(id, pb).unwrap_or([pos[0] + 20.0, pos[1]])) };
        let (d, d2, shaft) = match &f.kind {
            FlowKind::Orifice { area, .. } | FlowKind::Valve { area, .. } => ((4.0 * area / PI).sqrt(), 0.0, None),
            FlowKind::Nozzle { at, ae, .. } => ((4.0 * at / PI).sqrt(), (4.0 * ae / PI).sqrt(), None),
            FlowKind::Compressor { r_tip, shaft, .. } => (2.0 * r_tip, 0.0, Some(*shaft)),
            FlowKind::Turbine { r_tip, shaft, .. } => (2.0 * r_tip, 0.0, Some(*shaft)),
            _ => (0.0, 0.0, None),
        };
        // the fuel injector of a combustor is drawn by the combustor
        let show = kind != "cyl_valve" && kind != "rotary_port" && kind != "gas_combustor" && c.is_some();
        // injectors are drawn onto the pipe they spray into (or beside their cylinder)
        let (mut pos, mut a) = (pos, a);
        let mut snapped = false;
        if matches!(kind.as_str(), "gas_fuel_injector" | "gas_injector") && c.is_some() {
            let centre = centroid(&cyl_pos).unwrap_or([0.0, 0.0]);
            let on_pipe = hub_of(id, "node").and_then(|h| {
                out.pipes.iter().filter(|p| !p.periodic && p.path.len() >= 2).find_map(|p| {
                    let close = |q: [f32; 2]| (q[0] - h[0]).hypot(q[1] - h[1]) < 2.0;
                    let end = if close(p.path[0]) {
                        0
                    } else if close(p.path[p.path.len() - 1]) {
                        1
                    } else {
                        return None;
                    };
                    let plen: f32 = p.path.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum();
                    let (q, t) = along_from_end(&p.path, end, (0.3 * plen).min(36.0));
                    let n = rot(t);
                    let n =
                        if n[0] * (q[0] - centre[0]) + n[1] * (q[1] - centre[1]) >= 0.0 { n } else { [-n[0], -n[1]] };
                    Some((q, n))
                })
            });
            if let Some((q, n)) = on_pipe {
                a = q;
                pos = [q[0] + n[0] * 24.0, q[1] + n[1] * 24.0];
                snapped = true;
            } else if let Some(cy) = inj_cyl(id).and_then(|ci| out.cyls.get(ci)) {
                // direct injection / unwired: on the cylinder wall under the intake valve
                a = [cy.pos[0] - 23.0, cy.pos[1] - 8.0];
                pos = [a[0] - 28.0, a[1] - 10.0];
                snapped = true;
            } else if let Some(ro) = inj_rotor(id).and_then(|ri| out.rotors.get(ri)) {
                a = [ro.pos[0] - 26.0, ro.pos[1] - 8.0];
                pos = [a[0] - 28.0, a[1] - 10.0];
                snapped = true;
            }
            if snapped {
                moved.insert(id, pos);
            }
        }
        // interfaces of a flow element meet their nodes through connector lines
        if !snapped {
            for (interface, p) in [(pa, Some(a)), (pb, b)] {
                if let (Some(p), Some(h)) = (p, if interface.is_empty() { None } else { hub_of(id, interface) })
                    && (p[0] - h[0]).hypot(p[1] - h[1]) > 0.5
                {
                    out.links.push([p, h]);
                }
            }
        }
        out.flows.push(FlowGeo { comp: f.comp.clone(), kind, pos, a, b, d, d2, shaft, show });
    }
    // volumes wired by an interface other than their hub interface (several interfaces of one volume)
    for (ni, mem) in nets.iter().enumerate() {
        let Some(h) = hubs[ni] else { continue };
        for m in mem.iter().filter(|m| role(m) == Some(Role::Vol)) {
            if let Some(p) = interfaces.get(m)
                && (p[0] - h[0]).hypot(p[1] - h[1]) > 0.5
            {
                out.links.push([*p, h]);
            }
        }
    }

    // ------------------------------------------------------------------ microphones
    for m in &rt.mics {
        let c = comp(&m.comp);
        let pos = c.map(|c| c.pos).unwrap_or([0.0, 0.0]);
        let hub = c.and_then(|c| hub_of(c.id, "node"));
        out.mics.push(MicGeo { comp: m.comp.clone(), pos, hub, r: m.r });
    }

    // ------------------------------------------------------------------ engine control
    for c in project.components.iter().filter(|c| c.kind == "gas_ecu") {
        out.ecus.push(EcuGeo { comp: c.name.clone(), pos: c.pos });
        extra_pts.push([c.pos[0] - 60.0, c.pos[1] - 50.0]);
        extra_pts.push([c.pos[0] + 60.0, c.pos[1] + 50.0]);
    }
    // spark plugs sit in the head of their cylinder or housing of their rotor
    for c in project.components.iter().filter(|c| c.kind == "gas_spark_plug") {
        let cyl = inj_cyl(c.id);
        let rotor = inj_rotor(c.id);
        let pos = match cyl.and_then(|ci| out.cyls.get(ci)) {
            Some(cy) => [cy.pos[0], cy.pos[1] - 27.0],
            None => match rotor.and_then(|ri| out.rotors.get(ri)) {
                Some(ro) => [ro.pos[0], ro.pos[1] - 27.0],
                None => c.pos,
            },
        };
        moved.insert(c.id, pos);
        out.plugs.push(PlugGeo { comp: c.name.clone(), pos, cyl, rotor });
        extra_pts.push(pos);
    }
    // control wires run from the ECU to each device it drives (nets without an ECU are internal)
    let pos_of =
        |m: &(u32, String)| -> Option<[f32; 2]> { moved.get(&m.0).copied().or_else(|| interfaces.get(m).copied()) };
    for mem in signals.iter().filter(|m| m.len() > 1) {
        let ecu = mem
            .iter()
            .find(|m| kind_of.get(&m.0).copied() == Some("gas_ecu"))
            .and_then(|m| project.comp(m.0))
            .map(|c| c.pos);
        if let Some(e) = ecu {
            for m in mem.iter().filter(|m| kind_of.get(&m.0).copied() != Some("gas_ecu")) {
                if let Some(p) = pos_of(m) {
                    out.signals.push([p, e]);
                }
            }
        }
    }
    for (ni, mem) in nets.iter().enumerate() {
        let Some(h) = hubs[ni] else { continue };
        for m in mem.iter().filter(|m| role(m) == Some(Role::Sensor)) {
            if let Some(p) = interfaces.get(m) {
                out.sensors.push([*p, h]);
            }
        }
    }

    // ------------------------------------------------------------------ bounds
    let mut lo = [f32::INFINITY; 2];
    let mut hi = [f32::NEG_INFINITY; 2];
    let mut grow = |p: [f32; 2], m: f32| {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k] - m);
            hi[k] = hi[k].max(p[k] + m);
        }
    };
    for p in &out.pipes {
        for q in &p.path {
            grow(*q, 16.0);
        }
    }
    for v in out.vols.iter().filter(|v| v.show) {
        grow(v.pos, 40.0);
    }
    for f in out.flows.iter().filter(|f| f.show) {
        grow(f.pos, 30.0);
    }
    for ro in &out.rotors {
        grow(ro.pos, 48.0);
    }
    for m in &out.mics {
        grow(m.pos, 30.0);
    }
    for p in &extra_pts {
        grow(*p, 0.0);
    }
    if !lo[0].is_finite() {
        lo = [-100.0, -100.0];
        hi = [100.0, 100.0];
    }
    out.lo = lo;
    out.hi = hi;
    out
}

impl Runtime {
    /// State of the network for the Flow view.
    pub fn flow_frame(&self) -> FlowFrame {
        let ns = self.ns;
        let mut f = FlowFrame { t: self.t, ..Default::default() };
        for p in &self.pipes {
            let mut v = Vec::with_capacity(p.n * CELL_STRIDE);
            let mut x = Vec::with_capacity(p.n * self.report_species.len());
            for (c, q) in p.prim.iter().enumerate().take(p.n) {
                v.extend([q.p as f32, q.t as f32, q.u as f32, q.rho as f32, q.c as f32]);
                if !self.report_species.is_empty() && p.y.len() >= (c + 1) * ns {
                    let y = &p.y[c * ns..(c + 1) * ns];
                    for k in &self.report_species {
                        x.push(self.x_frac(y, *k) as f32);
                    }
                }
            }
            f.pipes.push(v);
            f.pipe_x.push(x);
        }
        for v in &self.vols {
            f.vols.push([v.p as f32, v.t as f32, v.rho as f32, self.phi_of(&v.y).min(99.0) as f32, v.hrr as f32]);
            f.vol_x.push(self.report_species.iter().map(|k| self.x_frac(&v.y, *k) as f32).collect());
        }
        for fl in &self.flows {
            let t = self.t;
            let (open, aux) = match &fl.kind {
                FlowKind::Orifice { open, .. } => (open.eval(t).clamp(0.0, 1.0), 0.0),
                FlowKind::Valve { f: ff, cam, .. } => (
                    match cam {
                        Some((si, period)) => {
                            let th = self.shafts.get(*si).map(|s| s.th0).unwrap_or(0.0);
                            ff.eval((th.to_degrees() + 0.5 * period).rem_euclid(*period) - 0.5 * period)
                        }
                        None => ff.eval(t),
                    }
                    .clamp(0.0, 1.0),
                    0.0,
                ),
                FlowKind::CylValve { cyl, which } => {
                    let c = &self.cyls[*cyl];
                    let max = c.valves[*which].lift.max(1e-12);
                    ((c.lift[*which] / max).clamp(0.0, 1.0), c.lift[*which])
                }
                FlowKind::RotaryPort { rotor, which, .. } => {
                    let r = &self.rotors[*rotor];
                    let open_f: f64 = (0..3)
                        .map(|j| {
                            let a =
                                super::rotary::RotaryRotor::cycle_deg_1080(r.theta + r.phase + (j as f64) * 2.0 * PI);
                            r.ports[*which].open_frac(a)
                        })
                        .sum::<f64>()
                        .clamp(0.0, 1.0);
                    (open_f, r.ports[*which].area * open_f)
                }
                FlowKind::Nozzle { thrust, .. } => (1.0, *thrust),
                FlowKind::Compressor { pr, .. } | FlowKind::Turbine { pr, .. } => (1.0, *pr),
                FlowKind::Injector { .. } => (if fl.mdot_mean.abs() > 0.0 { 1.0 } else { 0.0 }, 0.0),
                FlowKind::Source { q } => (1.0, q.eval(t)),
                FlowKind::Throttle(th) => (th.frac, th.angle()),
                FlowKind::FuelInj(inj) => {
                    (if inj.inj_rate > 0.0 { 1.0 } else { 0.0 }, if inj.cut { 0.0 } else { inj.mass * 1e6 })
                }
                FlowKind::Catalyst(cat) => (1.0, cat.conv_co),
                FlowKind::FuelCellGas(fc) => (if fl.mdot_mean.abs() > 0.0 { 1.0 } else { 0.0 }, fc.total_h2),
            };
            f.flows.push([fl.mdot_mean as f32, open as f32, aux as f32]);
        }
        for c in &self.cyls {
            f.cyls.push([
                c.theta as f32,
                c.x as f32,
                c.lift[0] as f32,
                c.lift[1] as f32,
                c.xb as f32,
                c.q_rate as f32,
                c.cycle_deg(c.theta) as f32,
            ]);
        }
        for r in &self.rotors {
            let p0 = self.vols[r.vols[0]].p as f32;
            let p1 = self.vols[r.vols[1]].p as f32;
            let p2 = self.vols[r.vols[2]].p as f32;
            let t0 = self.vols[r.vols[0]].t as f32;
            let q_tot: f32 = r.ch.iter().map(|c| c.q_rate as f32).sum();
            let frac = |wh: usize| -> f32 {
                (0..3)
                    .map(|j| {
                        let a = super::rotary::RotaryRotor::cycle_deg_1080(r.theta + r.phase + (j as f64) * 2.0 * PI);
                        r.ports[wh].open_frac(a)
                    })
                    .sum::<f64>()
                    .clamp(0.0, 1.0) as f32
            };
            f.rotors.push([
                (r.theta + r.phase) as f32,
                p0,
                p1,
                p2,
                t0,
                q_tot,
                r.t_ind as f32,
                frac(0),
                frac(1),
                r.blowby_flow as f32,
            ]);
        }
        f.shafts = self.shafts.iter().map(|s| s.th0 as f32).collect();
        f.ecus = self
            .ecus
            .iter()
            .map(|e| {
                vec![
                    e.rpm as f32,
                    e.pedal_now as f32,
                    e.throttle_cmd as f32,
                    (e.map_p * 1e-5) as f32,
                    e.advance as f32,
                    (e.fuel_mass * 1e6) as f32,
                    e.pulse_ms as f32,
                    if e.lambda_meas.is_finite() { e.lambda_meas as f32 } else { 0.0 },
                    (e.trim * 100.0) as f32,
                    if e.rev_cut || e.decel_cut { 1.0 } else { 0.0 },
                ]
            })
            .collect();
        f.sparks = self
            .cyls
            .iter()
            .map(|c| match &c.spark {
                Some(sp) => [sp.advance as f32, sp.since.min(1e6) as f32, sp.knock as f32, 1.0],
                None => [0.0; 4],
            })
            .collect();
        f.mics = self.mics.iter().map(|m| m.p as f32).collect();
        f
    }
}
