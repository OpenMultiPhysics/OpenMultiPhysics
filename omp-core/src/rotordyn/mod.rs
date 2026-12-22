//! Lateral rotordynamics as an additional analysis of the model (`rotor_dynamics`): Campbell
//! diagram, damped critical speeds, whirl direction, logarithmic decrement and stability threshold
//! (oil whirl / whip onset), and the synchronous unbalance response (Bode plot) with the bearing
//! transmitted forces.
//!
//! The analysis runs after the study of the model and builds its rotor from the parts wired on the
//! map ([`extract`]): the shaft (`fe_line` beam part or rigid `body`), the bodies rigidly attached to
//! it, and its bearings (hydrodynamic journal bearings linearized at their static equilibrium for
//! every speed, rolling bearings at their Hertz tangent stiffness, bushings, joints). The finite
//! element model ([`fem`]) and the speed sweeps ([`sweep`]) are self-contained.
//!
//! References: Lund, J. W. (1974), *Stability and damped critical speeds of a flexible rotor in
//! fluid-film bearings*, J. Eng. Ind. 96:509; Nelson, H. D. (1980), *A finite rotating shaft element
//! using Timoshenko beam theory*, J. Mech. Des. 102:793; Friswell, M. I., Penny, J. E. T., Garvey,
//! S. D. & Lees, A. W. (2010), *Dynamics of Rotating Machines*, Cambridge University Press;
//! Childs, D. (1993), *Turbomachinery Rotordynamics*, Wiley; Genta, G. (2005), *Dynamics of
//! Rotating Systems*, Springer; Vance, J. M. (1988), *Rotordynamics of Turbomachinery*, Wiley.

pub mod extract;
pub mod fem;
pub mod sweep;
pub mod viz;

use crate::comp_def::{Cat, CompDef, Dim, Domain, ParamDef, Side, boolean, int, interface, num, text};
use crate::issue::Issue;
use crate::model::{Project, fmt_num};
use crate::params::P;
use crate::result::{Curve, CurveDomain};
use crate::rom::linalg::C64;
use crate::run::CaseResult;
use sweep::{SweepOptions, campbell, peak_and_af, unbalance_sweep, whirl_label};

/// Component kind of this module.
pub const KIND: &str = "rotor_dynamics";
/// Component kinds of this module.
pub const KINDS: &[&str] = &[KIND];

/// Whether `kind` is the rotordynamics analysis.
pub fn is_rotordyn(kind: &str) -> bool {
    kind == KIND
}

fn params() -> Vec<ParamDef> {
    vec![
        num("op_speed", "Operating speed", "Speeds", "rpm", 0.0)
            .help("Rotor speed of the separation margins, the mode shapes and the 'at operating speed' results. 0: the set-point of a constant-speed motor driving the shaft, or the initial spin of a rigid rotor body."),
        num("speed_min", "Lowest speed of the sweep", "Speeds", "rpm", 0.0)
            .help("0: 2 % of the highest speed (a journal bearing carries no load at standstill)."),
        num("speed_max", "Highest speed of the sweep", "Speeds", "rpm", 0.0).help("0: 1.5 times the operating speed."),
        int("n_speeds", "Speeds in the sweep", "Speeds", 81),
        int("n_modes", "Modes in the Campbell diagram", "Modes", 6)
            .help("Lowest damped natural frequencies shown and searched for critical speeds. The stability check tracks four more."),
        text("orders", "Excitation orders", "Modes", "1, 2")
            .help("Orders h of the excitation lines f = h·N/60 of the Campbell diagram; critical speeds are their crossings with the tracked modes (1 = synchronous unbalance)."),
        num("crit_logdec", "Largest log decrement of a critical speed", "Modes", "-", 1.0)
            .help("A crossing counts as a critical speed when the logarithmic decrement of the mode is below this value there (amplification factor about π/δ > 3); heavily damped modes give no resonance peak."),
        boolean("internal_damping", "Rotating shaft damping (Rayleigh β of the part)", "Modes", true)
            .help("The stiffness-proportional damping β of an FE Line shaft acts in the rotating shaft: it damps below the first critical speed and drives a forward whirl above it (circulatory term −Ω·β·K)."),
        text("unbalance", "Unbalances", "Unbalance", "")
            .help("One per line: 'm·e [kg·m]  phase [deg]  station', the station a disk body name or an axial position along the rotor [m] (from end A of the shaft, from the centre of mass of a rigid rotor). Empty: the heaviest disk with the eccentricity below."),
        num("unb_ecc", "Default unbalance eccentricity", "Unbalance", "m", 10e-6)
            .help("Mass eccentricity of the heaviest disk used when no unbalance is listed (m·e = m_disk · e)."),
        text("shaft_table", "Shaft segments (fallback)", "Station tables", "")
            .help("Used only when 'rotor' is not wired (the analysis then warns that it does not follow the map). One segment per line from end A: 'length [m]  d_out [m]  [d_in [m]]'."),
        text("disk_table", "Disks (fallback)", "Station tables", "")
            .help("One disk per line: 'z [m]  m [kg]  I_d [kg·m²]  I_p [kg·m²]  [name]'."),
        text("bearing_table", "Bearings (fallback)", "Station tables", "")
            .help("One bearing per line: 'z [m]  k_xx  k_yy  [k_xy  k_yx  [c_xx  c_yy  c_xy  c_yx]]  [name]' in N/m and N·s/m (y up)."),
        num("t_e", "Young's modulus (tables)", "Station tables", "Pa", 2.1e11),
        num("t_nu", "Poisson ratio (tables)", "Station tables", "-", 0.3),
        num("t_rho", "Density (tables)", "Station tables", "kg/m³", 7850.0),
    ]
}

/// Library entry.
pub fn defs() -> Vec<CompDef> {
    vec![CompDef {
        kind: KIND,
        name: "Rotordynamics (Campbell, stability, unbalance)",
        dim: Dim::D3,
        cat: Cat::Analysis,
        also: &[Dim::D1],
        icon: "⊛",
        chrono: "none (lateral rotor finite elements in Rust after the study)",
        description: "Lateral rotordynamics of the shaft wired to 'rotor' (an FE Line Part with beam elements, or a rigid body), run after the study: rotating Timoshenko shaft elements with gyroscopic moments, the bodies attached to the shaft as rigid disks, and its bearings: journal bearings linearized at their static equilibrium under the rotor weight for every speed (8 stiffness and damping coefficients), rolling bearings at their Hertz stiffness, bushings and joints. Results: Campbell diagram with forward / backward whirl, logarithmic decrement, damped critical speeds and separation margins, the stability threshold (oil whirl / whip onset), unbalance response and bearing forces over speed, mode shapes at the operating speed. Without a wired rotor the station tables are used.",
        interfaces: vec![interface("rotor", Domain::Mech, false, Side::Left)],
        params: params(),
    }]
}

/// Per-attribute help overrides (all help is inline).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Documentation note of the results.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    is_rotordyn(kind).then_some(
        "Results (Curves and metrics of the analysis): 'Campbell mode k (F|B|M)' damped natural frequency over speed with the excitation lines 'Excitation h×', 'Log decrement mode k', 'Unbalance response <station>' (major semi-axis of the orbit), 'Unbalance phase <station>' (x response behind the unbalance), 'Bearing force <bearing>' (transmitted force), the journal bearing eccentricity ratio and stiffness / damping coefficients over speed (x horizontal, y up, z along the shaft), and 'Mode k shape' at the operating speed over the axial position. Metrics: critical speeds with whirl direction, separation margin 100·|N_op − N_c|/N_op, stability threshold and whirl frequency ratio, log decrements at the operating speed, peak unbalance response and amplification factor.",
    )
}

/// Model checks: the rotor can be built from the map (or the tables) and the speed settings are valid.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    for c in p.components.iter().filter(|c| is_rotordyn(&c.kind)) {
        let pp = P { comp: c, project: p, case: 0 };
        let mut push = |error: bool, msg: String| out.push(Issue { error, comp: Some(c.id), conn: None, msg });
        match extract::extract(&pp) {
            Ok(ex) => {
                for w in ex.warnings {
                    push(false, w);
                }
                let op = pp.num("op_speed").unwrap_or(0.0);
                let smax = pp.num("speed_max").unwrap_or(0.0);
                if op <= 0.0 && ex.op_rpm.is_none() && smax <= 0.0 {
                    push(true, "give the operating speed or the highest speed of the sweep (no constant-speed motor drives the rotor)".into());
                }
            }
            Err(e) => push(true, e),
        }
        let (smin, smax) = (pp.num("speed_min").unwrap_or(0.0), pp.num("speed_max").unwrap_or(0.0));
        if smax > 0.0 && smin >= smax {
            push(true, "the lowest speed of the sweep must be below the highest".into());
        }
        if pp.int("n_speeds").map(|n| n < 5).unwrap_or(false) {
            push(true, "the sweep needs at least 5 speeds".into());
        }
        if pp.int("n_modes").map(|n| n < 1).unwrap_or(false) {
            push(true, "show at least one mode".into());
        }
        if parse_orders(&pp.text("orders")).is_err() {
            push(true, "excitation orders: give positive numbers separated by commas".into());
        }
    }
}

fn parse_orders(s: &str) -> Result<Vec<f64>, ()> {
    let v: Vec<f64> = s
        .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
        .filter(|t| !t.is_empty())
        .map(|t| t.trim_end_matches(['x', '×']).parse::<f64>().map_err(|_| ()))
        .collect::<Result<_, _>>()?;
    if v.iter().any(|h| !(*h > 0.0)) { Err(()) } else { Ok(v) }
}

/// Unbalances (station, m·e [kg m], phase [rad]) from the attribute text.
fn parse_unbalance(text: &str, ex: &extract::Extracted, default_ecc: f64) -> Result<Vec<(usize, f64, f64)>, String> {
    let m = &ex.model;
    let node_at = |z: f64| {
        m.z.iter().enumerate().min_by(|a, b| (a.1 - z).abs().total_cmp(&(b.1 - z).abs())).map(|x| x.0).unwrap_or(0)
    };
    let mut out = vec![];
    for line in text.lines().map(|l| l.split('#').next().unwrap_or("").trim()).filter(|l| !l.is_empty()) {
        let tok: Vec<&str> =
            line.split(|c: char| c.is_whitespace() || c == ',' || c == ';').filter(|t| !t.is_empty()).collect();
        if tok.len() < 3 {
            return Err(format!("unbalance '{line}': write 'm·e [kg·m]  phase [deg]  station'"));
        }
        let me: f64 = tok[0].parse().map_err(|_| format!("unbalance '{line}': m·e is not a number"))?;
        let ph: f64 = tok[1].parse().map_err(|_| format!("unbalance '{line}': the phase is not a number"))?;
        let st = tok[2..].join(" ");
        let node = if let Ok(z) = st.parse::<f64>() {
            node_at(z)
        } else if let Some(d) = m.disks.iter().find(|d| d.name == st) {
            d.node
        } else if let Some(b) = m.bearings.iter().find(|b| b.name == st) {
            b.node
        } else {
            return Err(format!("unbalance '{line}': '{st}' is neither a disk of the rotor nor a position"));
        };
        out.push((node, me, ph.to_radians()));
    }
    if out.is_empty()
        && let Some(d) = m.disks.iter().max_by(|a, b| a.m.total_cmp(&b.m))
    {
        out.push((d.node, d.m * default_ecc, 0.0));
    }
    Ok(out)
}

fn curve(
    res: &mut CaseResult,
    comp: &str,
    name: String,
    x_name: &str,
    x_unit: &str,
    unit: &str,
    x: Vec<f64>,
    y: Vec<f64>,
) {
    if x.is_empty() || x.len() != y.len() {
        return;
    }
    res.curves.retain(|c| !(c.comp == comp && c.name == name));
    res.curves.push(Curve {
        comp: comp.into(),
        name,
        x_name: x_name.into(),
        x_unit: x_unit.into(),
        unit: unit.into(),
        x,
        y,
        log_x: false,
        log_y: false,
        domain: CurveDomain::Other,
    });
}

fn metric(res: &mut CaseResult, comp: &str, name: String, v: f64, unit: &str) {
    if v.is_finite() {
        res.metrics.push((comp.into(), name, v, unit.into()));
    }
}

/// Speeds of the sweep [rpm] (including the operating speed).
fn speed_grid(p: &P, op: f64) -> Vec<f64> {
    let smax = match p.num("speed_max").unwrap_or(0.0) {
        s if s > 0.0 => s,
        _ => 1.5 * op,
    };
    let smin = match p.num("speed_min").unwrap_or(0.0) {
        s if s > 0.0 && s < smax => s,
        _ => 0.02 * smax,
    };
    let n = p.int("n_speeds").unwrap_or(81).clamp(5, 400) as usize;
    let mut v: Vec<f64> = (0..n).map(|k| smin + (smax - smin) * k as f64 / (n - 1) as f64).collect();
    if op > smin && op < smax && !v.iter().any(|s| (s - op).abs() < 1e-9 * smax) {
        v.push(op);
        v.sort_by(f64::total_cmp);
    }
    v
}

/// Runs every rotordynamics analysis of the model on a finished case; appends curves and metrics to
/// `res` and returns log lines.
pub fn finalize(project: &Project, case: usize, res: &mut CaseResult) -> Vec<String> {
    let mut log = vec![];
    if res.error.is_some() {
        return log;
    }
    for c in project.components.iter().filter(|c| is_rotordyn(&c.kind)) {
        let p = P { comp: c, project, case };
        match analyze(&p, res) {
            Ok(lines) => log.extend(lines),
            Err(e) => log.push(format!("warning: rotordynamics {}: {e}", c.name)),
        }
    }
    log
}

fn analyze(p: &P, res: &mut CaseResult) -> Result<Vec<String>, String> {
    let name = p.comp.name.as_str();
    let mut log = vec![];
    let mut ex = extract::extract(p)?;
    for w in &ex.warnings {
        log.push(format!("rotordynamics {name}: note: {w}"));
    }
    let loads = ex.model.static_loads()?;
    let op_attr = p.num("op_speed")?;
    let op = if op_attr > 0.0 {
        op_attr
    } else if let Some(o) = ex.op_rpm {
        o
    } else {
        let smax = p.num("speed_max")?;
        if smax <= 0.0 {
            return Err("no operating speed: give 'op_speed' or 'speed_max'".into());
        }
        log.push(format!(
            "rotordynamics {name}: note: no operating speed given or found; using 2/3 of the highest speed"
        ));
        smax / 1.5
    };
    let rpm = speed_grid(p, op);
    let n_modes = p.int("n_modes")?.max(1) as usize;
    let orders = parse_orders(&p.text("orders")).unwrap_or_else(|_| vec![1.0]);
    let opt = SweepOptions {
        rpm: rpm.clone(),
        n_modes,
        orders: orders.clone(),
        crit_log_dec_max: p.num("crit_logdec")?,
        op_rpm: op,
    };
    let cb = campbell(&ex.model, &opt)?;
    let k_op =
        rpm.iter().enumerate().min_by(|a, b| (a.1 - op).abs().total_cmp(&(b.1 - op).abs())).map(|x| x.0).unwrap_or(0);

    // ------------------------------------------------------------ model metrics
    let mass = ex.model.mass();
    metric(res, name, "rotor mass".into(), mass, "kg");
    metric(res, name, "rotor stations".into(), ex.model.z.len() as f64, "-");
    metric(res, name, "operating speed".into(), op, "rpm");
    for (b, l) in ex.model.bearings.iter().zip(&loads) {
        metric(res, name, format!("{} static load", b.name), l[0].hypot(l[1]), "N");
    }

    // ------------------------------------------------------------ Campbell, log dec, critical speeds
    let xs = || rpm.clone();
    for (k, b) in cb.branches.iter().enumerate().take(n_modes) {
        let lbl = b.label(k_op);
        curve(res, name, format!("Campbell mode {} ({lbl})", k + 1), "Rotor speed", "rpm", "Hz", xs(), b.freq.clone());
        curve(
            res,
            name,
            format!("Log decrement mode {} ({lbl})", k + 1),
            "Rotor speed",
            "rpm",
            "-",
            xs(),
            b.log_dec.clone(),
        );
        metric(res, name, format!("mode {} frequency at operating speed ({lbl})", k + 1), b.freq[k_op], "Hz");
        metric(res, name, format!("mode {} log decrement at operating speed", k + 1), b.log_dec[k_op], "-");
    }
    for h in &orders {
        curve(
            res,
            name,
            format!("Excitation {}×", fmt_num(*h)),
            "Rotor speed",
            "rpm",
            "Hz",
            xs(),
            rpm.iter().map(|n| h * n / 60.0).collect(),
        );
    }
    let min_ld = cb.branches.iter().map(|b| b.log_dec[k_op]).filter(|v| v.is_finite()).fold(f64::INFINITY, f64::min);
    metric(res, name, "min log decrement at operating speed".into(), min_ld, "-");
    let mut crit_txt = vec![];
    let mut sm_min = f64::INFINITY;
    for (i, cs) in cb.critical.iter().enumerate() {
        let tag = format!("{}{}", cs.branch + 1, whirl_label(cs.whirl));
        let ord = if cs.order == 1.0 { String::new() } else { format!(", {}×", fmt_num(cs.order)) };
        metric(res, name, format!("critical speed {} (mode {tag}{ord})", i + 1), cs.rpm, "rpm");
        if cs.order == 1.0 && op > 0.0 {
            sm_min = sm_min.min(100.0 * (op - cs.rpm).abs() / op);
        }
        crit_txt.push(format!("{:.0} rpm ({tag}{ord}, δ = {:.2})", cs.rpm, cs.log_dec));
    }
    if let Some(cs) = cb.critical.iter().find(|c| c.order == 1.0) {
        metric(res, name, "first critical speed".into(), cs.rpm, "rpm");
    }
    if sm_min.is_finite() {
        metric(res, name, "separation margin".into(), sm_min, "%");
    }
    let stab = match &cb.threshold {
        Some(t) => {
            metric(res, name, "stability threshold".into(), t.rpm, "rpm");
            metric(res, name, "whirl frequency ratio at threshold".into(), t.whirl_freq_ratio, "-");
            format!(
                "stability threshold {:.0} rpm (whirl {:.1} Hz, {:.2}× running speed){}",
                t.rpm,
                t.freq_hz,
                t.whirl_freq_ratio,
                if t.rpm <= op { " - UNSTABLE at the operating speed" } else { "" }
            )
        }
        None => format!("stable up to {:.0} rpm", rpm.last().copied().unwrap_or(0.0)),
    };

    // ------------------------------------------------------------ bearings over speed
    for (j, b) in ex.model.bearings.iter().enumerate() {
        if !b.speed_dependent() {
            let s = &cb.bearings[k_op][j];
            metric(res, name, format!("{} k_xx", b.name), s.k[0][0], "N/m");
            metric(res, name, format!("{} k_yy", b.name), s.k[1][1], "N/m");
            continue;
        }
        let col =
            |f: &dyn Fn(&fem::BearingState) -> f64| -> Vec<f64> { cb.bearings.iter().map(|v| f(&v[j])).collect() };
        curve(
            res,
            name,
            format!("{} eccentricity ratio", b.name),
            "Rotor speed",
            "rpm",
            "-",
            xs(),
            col(&|s: &fem::BearingState| s.eps),
        );
        for (lab, i, jj) in [("xx", 0, 0), ("xy", 0, 1), ("yx", 1, 0), ("yy", 1, 1)] {
            curve(
                res,
                name,
                format!("{} k_{lab}", b.name),
                "Rotor speed",
                "rpm",
                "N/m",
                xs(),
                col(&|s: &fem::BearingState| s.k[i][jj]),
            );
            curve(
                res,
                name,
                format!("{} c_{lab}", b.name),
                "Rotor speed",
                "rpm",
                "N·s/m",
                xs(),
                col(&|s: &fem::BearingState| s.c[i][jj]),
            );
        }
        let s = &cb.bearings[k_op][j];
        metric(res, name, format!("{} eccentricity ratio at operating speed", b.name), s.eps, "-");
        metric(res, name, format!("{} attitude angle at operating speed", b.name), s.attitude.to_degrees(), "deg");
        for (lab, i, jj) in [("xx", 0, 0), ("xy", 0, 1), ("yx", 1, 0), ("yy", 1, 1)] {
            metric(res, name, format!("{} k_{lab} at operating speed", b.name), s.k[i][jj], "N/m");
            metric(res, name, format!("{} c_{lab} at operating speed", b.name), s.c[i][jj], "N·s/m");
        }
    }

    // ------------------------------------------------------------ mode shapes at the operating speed
    let z = ex.model.z.clone();
    for (k, b) in cb.branches.iter().enumerate().take(n_modes) {
        if b.shape_op.len() != fem::NDOF * z.len() {
            continue;
        }
        // deflection in the plane of the largest displacement
        let (imax, _) = (0..z.len())
            .map(|s| (s, b.shape_op[fem::NDOF * s].norm()))
            .fold((0, 0.0), |a, x| if x.1 > a.1 { x } else { a });
        let rot = C64::from_polar(1.0, -b.shape_op[fem::NDOF * imax].arg());
        let w: Vec<f64> = (0..z.len()).map(|s| (b.shape_op[fem::NDOF * s] * rot).re).collect();
        let wm = w.iter().fold(0.0f64, |a, v| a.max(v.abs())).max(1e-300);
        curve(
            res,
            name,
            format!("Mode {} shape at operating speed ({}, {:.1} Hz)", k + 1, b.label(k_op), b.freq[k_op]),
            "Axial position",
            "m",
            "-",
            z.clone(),
            w.iter().map(|v| v / wm).collect(),
        );
    }

    // ------------------------------------------------------------ unbalance response
    let unb = parse_unbalance(&p.text("unbalance"), &ex, p.num("unb_ecc")?)?;
    let mut resp_txt = String::new();
    let mut resp_opt: Option<sweep::Response> = None;
    if !unb.is_empty() && !ex.stations.is_empty() {
        let st: Vec<usize> = ex.stations.iter().map(|s| s.1).collect();
        let r = unbalance_sweep(&ex.model, &rpm, &cb.bearings, &unb, &st)?;
        for (i, (sn, _)) in ex.stations.iter().enumerate() {
            curve(res, name, format!("Unbalance response {sn}"), "Rotor speed", "rpm", "m", xs(), r.amp[i].clone());
            curve(res, name, format!("Unbalance phase {sn}"), "Rotor speed", "rpm", "deg", xs(), r.phase[i].clone());
            metric(res, name, format!("unbalance response at operating speed {sn}"), r.amp[i][k_op], "m");
            if let Some((kp, af)) = peak_and_af(&rpm, &r.amp[i]) {
                metric(res, name, format!("peak unbalance response {sn}"), r.amp[i][kp], "m");
                metric(res, name, format!("peak response speed {sn}"), rpm[kp], "rpm");
                if let Some(af) = af {
                    metric(res, name, format!("amplification factor {sn}"), af, "-");
                }
                if i == 0 {
                    resp_txt = format!(
                        "; unbalance response at {sn}: peak {:.1} µm at {:.0} rpm{}, {:.1} µm at the operating speed",
                        r.amp[i][kp] * 1e6,
                        rpm[kp],
                        af.map(|a| format!(" (AF {a:.1})")).unwrap_or_default(),
                        r.amp[i][k_op] * 1e6
                    );
                }
            }
        }
        for (j, b) in ex.model.bearings.iter().enumerate() {
            curve(
                res,
                name,
                format!("Bearing force {}", b.name),
                "Rotor speed",
                "rpm",
                "N",
                xs(),
                r.bearing_force[j].clone(),
            );
            metric(res, name, format!("{} dynamic force at operating speed", b.name), r.bearing_force[j][k_op], "N");
        }
        resp_opt = Some(r);
    }
    viz::emit(p.comp.id, name, &ex.model, ex.frame, &cb, k_op, n_modes, &ex.stations, &rpm, resp_opt.as_ref(), res);
    log.push(format!(
        "rotordynamics {name}: {}, {} kg; critical speeds {}; {stab}; operating speed {:.0} rpm: min log dec {:.3}, separation margin {}{resp_txt}",
        ex.source,
        fmt_num(mass),
        if crit_txt.is_empty() { "none in the sweep".into() } else { crit_txt.join(", ") },
        op,
        min_ld,
        if sm_min.is_finite() { format!("{sm_min:.1} %") } else { "n/a".into() },
    ));
    Ok(log)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Component, Value};
    use std::collections::BTreeMap;

    fn comp(params: &[(&str, Value)]) -> Component {
        Component {
            id: 1,
            kind: KIND.into(),
            name: "Rotordynamics".into(),
            pos: [0.0, 0.0],
            params: params.iter().map(|(k, v)| (k.to_string(), v.clone())).collect(),
            note: String::new(),
            legacy_fe: None,
            interface_places: BTreeMap::new(),
            size: None,
            image: None,
            units: BTreeMap::new(),
            fn_exprs: BTreeMap::new(),
            sub: None,
            geom: None,
            mag_regions: None,
            material: None,
            table_links: BTreeMap::new(),
            cad_link: None,
        }
    }

    #[test]
    fn station_table_jeffcott_reports_critical_speed_and_unbalance_peak() {
        // 0.8 m shaft, d = 30 mm, 25 kg midspan disk, very stiff bearings: first critical
        // √(k/m) with k = 1 / (L³/48EI + L/(4κGA)) (Timoshenko), shaft mass 17/35 lumped
        let (l, d, m, e, nu, rho) = (0.8f64, 0.03f64, 25.0f64, 2.1e11f64, 0.3f64, 100.0f64);
        let mut proj = Project::default();
        proj.study.gravity = [0.0, 0.0, -9.81];
        let n = |v: f64| Value::Num(v);
        let t = |s: &str| Value::Text(s.into());
        proj.components.push(comp(&[
            ("op_speed", n(3000.0)),
            ("speed_min", n(200.0)),
            ("speed_max", n(3000.0)),
            ("n_speeds", Value::Int(141)),
            ("n_modes", Value::Int(4)),
            ("orders", t("1")),
            ("crit_logdec", n(1.0)),
            ("internal_damping", Value::Bool(false)),
            ("unbalance", t("1e-4 0 wheel")),
            ("unb_ecc", n(1e-5)),
            ("shaft_table", t("0.8 0.03")),
            ("disk_table", t("0.4 25 0.1 0.2 wheel")),
            ("bearing_table", t("0 1e11 1e11 0 0 50 50 0 0 A\n0.8 1e11 1e11 0 0 50 50 0 0 B")),
            ("t_e", n(e)),
            ("t_nu", n(nu)),
            ("t_rho", n(rho)),
        ]));
        let mut res = crate::run::empty_result(&proj, 0);
        let log = finalize(&proj, 0, &mut res);
        assert!(log.iter().any(|l| l.contains("critical speeds")), "{log:?}");
        let get = |k: &str| res.metrics.iter().find(|x| x.1 == k).map(|x| x.2).unwrap_or(f64::NAN);
        let i = std::f64::consts::PI / 64.0 * d.powi(4);
        let a = std::f64::consts::PI / 4.0 * d * d;
        let g = e / (2.0 * (1.0 + nu));
        let k = 1.0 / (l.powi(3) / (48.0 * e * i) + l / (4.0 * fem::kappa_cowper(nu, 0.0) * g * a));
        let wc = (k / (m + 17.0 / 35.0 * rho * a * l)).sqrt();
        let nc = wc * 30.0 / std::f64::consts::PI;
        let first = get("first critical speed");
        assert!((first / nc - 1.0).abs() < 2e-3, "{first} vs {nc}");
        let peak = get("peak response speed wheel");
        assert!((peak - nc).abs() < 25.0, "{peak} vs {nc}");
        assert!(res.curves.iter().any(|c| c.name.starts_with("Campbell mode 1")));
        assert!(res.curves.iter().any(|c| c.name == "Excitation 1×"));
        assert!(get("rotor mass") > 25.0);
        assert!(res.metrics.iter().any(|x| x.1 == "separation margin"));
    }

    #[test]
    fn orders_parse() {
        assert_eq!(parse_orders("1, 2x 0.5").unwrap(), vec![1.0, 2.0, 0.5]);
        assert!(parse_orders("1, -2").is_err());
    }
}
