//! Model-check rules for poorly constructed couplings, and a post-run check that everything
//! wired actually produced data for a result viewer.
//!
//! [`check`] is cheap (no meshing, no solving) and only reads the model: every finding is a
//! warning (`error: false`) attached to the component that should be changed, phrased like the
//! warnings of [`crate::validate`] (what is wrong, what it does to the results, the concrete fix).
//! The two exceptions are duplicate Case Setup parameter names with different values, which make
//! one of the values silently unreachable, and are reported as errors.
//!
//! [`result_coverage`] runs after a case: it lists wired components whose viewer data is missing
//! from the [`CaseResult`] (for example a circuit that is not in the Circuit view), as lines
//! starting with `warning: `.
//!
//! Rules (physics notes):
//! * A point source (`ac_source`) is a monopole of strength `Q` [m³/s] (or `p·4π·r₀` for the
//!   pressure-at-1-m form). It radiates like a vibrating structure only in the long-wavelength
//!   limit and has no directivity, baffling or scattering; the structure itself should be an
//!   `ac_obstacle` with a prescribed normal velocity (Trefftz / wave based method radiation).
//! * A Fourier window of length `T` resolves frequencies in steps of `1/T` and needs at least two
//!   periods of the lowest analysis frequency to be converged: `T ≥ 2/f_min`.
//! * A periodic signal of period `T_p` sampled at the output interval `Δt_o` shows
//!   `T_p/Δt_o` samples per period; fewer than four makes the plotted waveform alias.
//! * A lumped thermal node of capacity `C` behind a total resistance `R` to a fixed temperature
//!   has the time constant `τ = R·C`; for `t ≪ τ` the node temperature changes by
//!   `ΔT ≈ P·t/C + (T_∞ − T₀)·t/τ`.

use crate::issue::Issue;
use crate::library::{self, Cat, Domain};
use crate::model::{Component, FnSpec, Project, StudyKind, Value};
use crate::params::P;
use crate::run::CaseResult;
use std::collections::{HashMap, HashSet};

const MODE_MAP: &str = "Acoustic model built on the map";
const AMP_CHANNEL: &str = "Study output channel (Fourier transform)";
const AMP_CONST: &str = "Constant amplitude";
const BC_NORMAL_VELOCITY: &str = "Normal velocity (vibrating)";

/// All coupling warnings of the project (fast checks, nothing is meshed or solved).
pub fn check(p: &Project) -> Vec<Issue> {
    let mut lint = Lint::new(p);
    lint.wbm_point_source_for_structure();
    lint.wbm_fourier_window();
    lint.output_interval_vs_periodic_sources();
    lint.motion_zero_on_grounded_body();
    lint.actuator_without_housing();
    lint.cfd_flow_drivers();
    lint.solid_analysis_ignores_loads();
    lint.modal_ignores_loads();
    lint.case_setup_names();
    lint.choice_values();
    lint.engine_output_resolution();
    lint.plc_bindings();
    lint.body_com_from_asset();
    lint.heat_source_read_once();
    lint.thermal_time_constant();
    lint.cfd_objects_not_coupled();
    lint.out
}

/// Lines (starting with `warning: `) for wired components of the model that produced no data for
/// their dedicated result viewer in `r`.
pub fn result_coverage(p: &Project, r: &CaseResult) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    if r.error.is_some() {
        return out;
    }
    let lint = Lint::new(p);
    let kinds =
        |pred: &dyn Fn(&Component) -> bool| -> Vec<&Component> { p.components.iter().filter(|c| pred(c)).collect() };
    let names = |v: &[&Component]| -> String {
        let mut n: Vec<&str> = v.iter().take(4).map(|c| c.name.as_str()).collect();
        if v.len() > 4 {
            n.push("…");
        }
        n.join(", ")
    };
    let timed = matches!(r.kind, StudyKind::Transient);
    let timed_or_static = matches!(r.kind, StudyKind::Transient | StudyKind::Static);

    // Acoustics (WBM): pressure fields for the Fields viewer
    for c in kinds(&|c| c.kind == "wbm_acoustics") {
        if lint.flag(c, "store_fields") && !r.fields.iter().any(|f| f.comp == c.name && !f.freqs.is_empty()) {
            out.push(format!(
                "warning: {}: 'Store pressure fields' is on but the run stored no pressure field for it (Results → Fields shows nothing): the analysis produced no field at its frequencies (see the run log for solver or sweep warnings)",
                c.name
            ));
        }
    }
    // CFD flow frames for the CFD viewers
    if timed {
        let doms =
            kinds(&|c| c.kind == "cfd_domain" && !crate::validate::analysis_map::is_wired_to_any_analysis(p, c.id));
        if !doms.is_empty() && !crate::cfd::viz::has_frames(&r.cfd) {
            out.push(format!(
                "warning: CFD domain {}: no flow frames were recorded, so the CFD and 3D flow viewers are empty (check 'frame_px' / 'vol_cells' of the domain, the output interval and the run log)",
                names(&doms)
            ));
        }
    }
    // circuit schematic and plots
    if timed {
        let ckt: Vec<&Component> = kinds(&|c| {
            crate::circuit::is_circuit(&c.kind)
                && c.kind != "el_setup"
                && lint.nets.any_wired(c.id)
                && library::interfaces_of(c).iter().any(|i| matches!(i.domain, Domain::Electric))
        });
        if !ckt.is_empty() {
            match &r.circ {
                None => out.push(format!(
                    "warning: circuit components ({}) are wired but the run recorded no circuit visualization: the Circuit, Motor and Timing views are empty",
                    names(&ckt)
                )),
                Some(cv) => {
                    let in_layout: HashSet<&str> = cv.layout.comps.iter().map(|g| g.name.as_str()).collect();
                    let missing: Vec<&Component> =
                        ckt.iter().copied().filter(|c| !in_layout.contains(c.name.as_str())).collect();
                    if !missing.is_empty() {
                        out.push(format!(
                            "warning: wired circuit components ({}) are not in the Circuit view layout: they were not part of the solved circuit (an electrical interface may be unwired or the component may be disabled)",
                            names(&missing)
                        ));
                    }
                }
            }
        }
    }
    // magnetics
    if matches!(r.kind, StudyKind::Transient | StudyKind::Static | StudyKind::DcSweep | StudyKind::Frequency) {
        let mags = kinds(&|c| matches!(c.kind.as_str(), "mag_domain_2d" | "mag_domain_axi" | "mag_domain_3d"));
        if !mags.is_empty() && !crate::mag::viz::has_mag_frames(&r.mag) && !crate::mag::viz::has_mag3d_frames(&r.mag_3d)
        {
            out.push(format!(
                "warning: magnetic domain {}: the run recorded no field frames, so the Magnetics viewers are empty (field output may be switched off in the domain, or the study does not solve it)",
                names(&mags)
            ));
        }
    }
    // gas cylinders and rotary rotors: Engine view
    if timed {
        let eng = kinds(&|c| matches!(c.kind.as_str(), "gas_cylinder" | "gas_rotary_rotor"));
        if !eng.is_empty() && r.flow_frames.len() < 3 {
            out.push(format!(
                "warning: engine components ({}) produced fewer than 3 gas-network frames: the Engine and Flow views are empty; lower the output interval so that several frames fall inside the run",
                names(&eng)
            ));
        }
    }
    // rocket nozzle: Nozzle view (cell fields or curves)
    if timed {
        let nz = kinds(&|c| c.kind == "gas_rocket_nozzle");
        let has_fields = r.nozzle_fields.iter().any(|f| !f.frames.is_empty());
        let has_curves = r.curves.iter().any(|c| c.domain == crate::result::CurveDomain::Nozzle);
        if !nz.is_empty() && !has_fields && !has_curves {
            out.push(format!(
                "warning: rocket nozzle {}: neither cell fields nor nozzle curves were recorded, so the Nozzle view is empty (the 2D / 3D models store fields every 'field_every' frames; the end-of-run steady analysis needs 'steady' on)",
                names(&nz)
            ));
        }
    }
    // heat network
    if matches!(r.kind, StudyKind::Transient | StudyKind::Static) {
        let th = kinds(&|c| {
            matches!(c.kind.as_str(), "th_mass" | "th_conduction" | "th_convection") && lint.nets.any_wired(c.id)
        });
        if !th.is_empty() && r.therm.is_none() {
            out.push(format!(
                "warning: heat-network components ({}) are wired but the run recorded no thermal visualization: the Thermal view is empty",
                names(&th)
            ));
        }
    }
    // vehicles
    if timed {
        let veh = kinds(&|c| crate::vehicle::is_vehicle(&c.kind));
        if !veh.is_empty() && r.vehicles.is_empty() {
            out.push(format!(
                "warning: vehicle {}: the run recorded no vehicle data, so the Vehicle view is empty",
                names(&veh)
            ));
        }
    }
    // 2D PDE fields
    {
        let pde = kinds(&|c| c.kind == "pde_field_2d");
        if !pde.is_empty() && r.pde_fields.is_empty() {
            out.push(format!(
                "warning: PDE field {}: no node field was stored, so the PDE viewer is empty",
                names(&pde)
            ));
        }
    }
    // 3D scene of bodies and FE parts
    if timed_or_static {
        let parts = kinds(&|c| {
            library::def(&c.kind).is_some_and(|d| matches!(d.cat, Cat::Rigid | Cat::Flexible))
                && c.geom.is_some()
                && lint.nets.any_wired(c.id)
        });
        if !parts.is_empty() && r.visuals.is_empty() {
            out.push(format!(
                "warning: bodies / FE parts ({}) are wired but the run recorded no 3D visuals: the 3D view is empty",
                names(&parts)
            ));
        }
    }
    // analytic components wired to an FE part that emit no 3D frames
    if r.frames.is_empty() && r.visuals.is_empty() {
        for c in kinds(&|c| crate::soft::cavity_link::is_soft(&c.kind)) {
            let parts: Vec<String> = lint
                .nets
                .others(c.id, "part")
                .iter()
                .filter_map(|(cid, _)| p.comp(*cid))
                .filter(|o| o.geom.is_some())
                .map(|o| o.name.clone())
                .collect();
            if !parts.is_empty() {
                out.push(format!(
                    "warning: {}: wired to {} but its analysis emits no 3D frames, so the 3D view shows neither the part nor its deformed shape",
                    c.name,
                    parts.join(", ")
                ));
            }
        }
    }
    // Mechanics view: FE parts + mechanical transducers/loads/joints
    if timed_or_static {
        let fe_parts = kinds(&|c| matches!(c.kind.as_str(), "fe_line" | "fe_shell" | "fe_solid") && lint.nets.any_wired(c.id));
        let mech_xd = kinds(&|c| {
            library::def(&c.kind).is_some_and(|d| matches!(d.cat, Cat::Connection | Cat::Boundary))
                && lint.nets.any_wired(c.id)
        });
        if !fe_parts.is_empty()
            && !mech_xd.is_empty()
            && r.mech.is_none()
            && r.frames.is_empty()
            && r.visuals.is_empty()
            && r.pde_fields.is_empty()
        {
            out.push(format!(
                "warning: mechanics components ({}) produced no Mechanics, 3D frame, or PDE field data",
                names(&fe_parts)
            ));
        }
    }
    // CFD / FVM view: cfd_domain, fvm_flow_2d, fvm_twofluid_2d
    {
        let fvm_comps = kinds(&|c| matches!(c.kind.as_str(), "fvm_flow_2d" | "fvm_twofluid_2d"));
        if !fvm_comps.is_empty()
            && !crate::cfd::viz::has_frames(&r.cfd)
            && !r.pde_fields.iter().any(|f| fvm_comps.iter().any(|c| f.comp == c.name))
        {
            out.push(format!(
                "warning: FVM flow component ({}): no CFD frames or PDE fields were recorded, so the Flow/PDE viewers are empty",
                names(&fvm_comps)
            ));
        }
    }
    // Motor view: wired inverter + rotating electric machine
    if timed {
        let has_inv = p.components.iter().any(|c| {
            lint.nets.any_wired(c.id)
                && (c.kind.contains("inverter")
                    || c.kind.contains("hbridge")
                    || c.kind.contains("pwm")
                    || c.kind.contains("rectifier"))
                && crate::circuit::is_circuit(&c.kind)
        });
        let motors = kinds(&|c| {
            lint.nets.any_wired(c.id)
                && matches!(
                    c.kind.as_str(),
                    "el_dc_motor" | "el_bldc" | "el_pmsm" | "el_im" | "el_motor" | "el_synch_motor" | "el_stepper"
                )
        });
        if has_inv && !motors.is_empty() && r.circ.is_none() && !crate::mag::viz::has_mag_frames(&r.mag) {
            out.push(format!(
                "warning: wired inverter + rotating machine ({}) produced no circuit or magnetics visualization: the Motor view is empty",
                names(&motors)
            ));
        }
    }
    // Timing view: logic / PWM / PLC blocks
    if timed {
        let timing = kinds(&|c| {
            crate::plc::is_plc(&c.kind)
                || c.kind.starts_with("ctl_pwm")
                || c.kind.starts_with("ctl_logic")
                || c.kind == "el_pwm"
        });
        if !timing.is_empty()
            && r.circ.is_none()
            && !timing.iter().any(|c| r.channels.iter().any(|ch| ch.comp == c.name))
        {
            out.push(format!(
                "warning: timing/logic components ({}) produced neither circuit visualization nor result channels: the Timing view is empty",
                names(&timing)
            ));
        }
    }
    // 3D view: assemblies, weld_process, am_lpbf, rotor_dynamics, 3D topopt_*
    {
        let need_3d: Vec<&Component> = kinds(&|c| {
            matches!(
                c.kind.as_str(),
                "weld_process"
                    | "am_lpbf"
                    | "rotor_dynamics"
                    | "topopt_solid_adv"
                    | "topopt_implicit_housing"
                    | "topopt_fluid_cht"
                    | "topopt_ipm_motor"
            )
        });
        if !need_3d.is_empty() && r.visuals.is_empty() && r.frames.is_empty() && r.topopt.is_none() {
            out.push(format!(
                "warning: 3D analysis components ({}) recorded no 3D visuals, frames, or topopt mesh: the 3D view is empty",
                names(&need_3d)
            ));
        } else if !p.assemblies.is_empty() && r.visuals.is_empty() {
            out.push(format!(
                "warning: project has {} CAD assembly(ies) but the run recorded no 3D visuals: the 3D view is empty",
                p.assemblies.len()
            ));
        }
    }
    // Standalone components emitting zero channels / fields / curves / spectra / metrics / visuals
    for c in kinds(&|c| crate::validate::analysis_map::is_any_analysis_comp(&c.kind)) {
        let nm = c.name.as_str();
        let any_data = r.channels.iter().any(|x| x.comp == nm)
            || r.fields.iter().any(|x| x.comp == nm)
            || r.pde_fields.iter().any(|x| x.comp == nm)
            || r.curves.iter().any(|x| x.comp == nm)
            || r.spectra.iter().any(|x| x.comp == nm)
            || r.metrics.iter().any(|x| x.0 == nm)
            || r.visuals.iter().any(|x| match x {
                crate::assemble::Visual::Mesh { name, .. } => name == nm,
                _ => false,
            })
            || (crate::topopt::map_extract::is_any_topopt_comp(&c.kind) && r.topopt.is_some());
        if !any_data {
            out.push(format!(
                "warning: standalone component '{}' ({}) emitted no channels, fields, curves, spectra, metrics, or 3D visuals",
                c.name, c.kind
            ));
        }
    }
    out
}

// -------------------------------------------------------------------------------------------------
// shared helpers

/// Interface groups (connection nodes) built from the connections.
struct Nets {
    group: HashMap<(u32, String), usize>,
    members: Vec<Vec<(u32, String)>>,
}

impl Nets {
    fn new(p: &Project) -> Nets {
        // the wired interfaces, in order of first appearance in the connections
        let mut seen: HashSet<(u32, String)> = HashSet::new();
        let mut keys: Vec<(u32, String)> = vec![];
        for con in &p.connections {
            for end in [&con.a, &con.b] {
                let k = (end.comp, end.interface.clone());
                if seen.insert(k.clone()) {
                    keys.push(k);
                }
            }
        }
        let nets = crate::nets::Nets::from_keys(p, keys);
        Nets { group: nets.net_of, members: nets.members }
    }

    /// Other interfaces on the connection node of `(comp, iface)`.
    fn others(&self, comp: u32, iface: &str) -> Vec<(u32, String)> {
        let Some(g) = self.group.get(&(comp, iface.to_string())) else { return vec![] };
        self.members[*g].iter().filter(|(c, i)| !(*c == comp && i == iface)).cloned().collect()
    }

    fn wired(&self, comp: u32, iface: &str) -> bool {
        !self.others(comp, iface).is_empty()
    }

    fn any_wired(&self, comp: u32) -> bool {
        self.group.keys().any(|(c, _)| *c == comp)
    }

    fn group_of(&self, comp: u32, iface: &str) -> Option<usize> {
        self.group.get(&(comp, iface.to_string())).copied()
    }
}

struct Lint<'a> {
    p: &'a Project,
    case: usize,
    nets: Nets,
    /// component-level adjacency (any interface)
    adj: HashMap<u32, Vec<u32>>,
    by_name: HashMap<&'a str, &'a Component>,
    out: Vec<Issue>,
}

impl<'a> Lint<'a> {
    fn new(p: &'a Project) -> Lint<'a> {
        let mut adj: HashMap<u32, Vec<u32>> = HashMap::new();
        for con in &p.connections {
            adj.entry(con.a.comp).or_default().push(con.b.comp);
            adj.entry(con.b.comp).or_default().push(con.a.comp);
        }
        let case = p.cases.cases.iter().position(|c| c.active).unwrap_or(0);
        Lint {
            p,
            case,
            nets: Nets::new(p),
            adj,
            by_name: p.components.iter().map(|c| (c.name.as_str(), c)).collect(),
            out: vec![],
        }
    }

    fn warn(&mut self, comp: Option<u32>, msg: String) {
        self.out.push(Issue { error: false, comp, conn: None, msg });
    }

    fn error(&mut self, comp: Option<u32>, msg: String) {
        self.out.push(Issue { error: true, comp, conn: None, msg });
    }

    /// Stored attribute value, else the library default.
    fn raw(&self, c: &Component, key: &str) -> Option<Value> {
        c.params
            .get(key)
            .cloned()
            .or_else(|| library::def(&c.kind).and_then(|d| d.param(key)).map(|d| d.default.clone()))
    }

    fn num(&self, c: &Component, key: &str) -> Option<f64> {
        self.raw(c, key)?;
        P { comp: c, project: self.p, case: self.case }.num(key).ok().filter(|v| v.is_finite())
    }

    fn vec3(&self, c: &Component, key: &str) -> Option<[f64; 3]> {
        self.raw(c, key)?;
        P { comp: c, project: self.p, case: self.case }.vec3(key).ok()
    }

    fn txt(&self, c: &Component, key: &str) -> String {
        match self.raw(c, key) {
            Some(Value::Choice(s)) | Some(Value::Text(s)) => s,
            Some(Value::Param(name)) => {
                self.p.cases.choice_value(name.trim(), self.case).map(str::to_string).unwrap_or_default()
            }
            Some(v) => v.display(),
            None => String::new(),
        }
    }

    fn flag(&self, c: &Component, key: &str) -> bool {
        matches!(self.raw(c, key), Some(Value::Bool(true)))
    }

    fn func(&self, c: &Component, key: &str) -> Option<FnSpec> {
        match self.raw(c, key)? {
            // case-parameter references resolve to this case's value (a missing parameter: unknown, no warning)
            Value::Func(_) => Some(P { comp: c, project: self.p, case: self.case }.func(key)),
            Value::Num(v) => Some(FnSpec::Const { v }),
            Value::Param(_) => {
                P { comp: c, project: self.p, case: self.case }.num(key).ok().map(|v| FnSpec::Const { v })
            }
            _ => None,
        }
    }

    fn study(&self) -> StudyKind {
        self.p.study.kind
    }

    /// Acoustic components wired (directly or through other acoustic components) to the 'model'
    /// interface of the Acoustics (WBM) component `wbm`.
    fn acoustic_comps(&self, wbm: &Component) -> Vec<&'a Component> {
        let is_ac = |id: u32| self.p.comp(id).is_some_and(|c| c.kind.starts_with("ac_"));
        let mut seen: Vec<u32> = vec![];
        let mut stack: Vec<u32> = self.nets.others(wbm.id, "model").iter().map(|(c, _)| *c).collect();
        while let Some(id) = stack.pop() {
            if id == wbm.id || !is_ac(id) || seen.contains(&id) {
                continue;
            }
            seen.push(id);
            if let Some(n) = self.adj.get(&id) {
                stack.extend(n.iter().copied());
            }
        }
        seen.sort_unstable();
        seen.iter().filter_map(|id| self.p.comp(*id)).collect()
    }

    /// Whether `c` is a structure whose motion radiates sound (so a point source stands in for it).
    fn is_radiating_structure(&self, c: &Component) -> bool {
        match c.kind.as_str() {
            // a point mass has no surface to radiate from (it is often a signal generator)
            "body" => !self.flag(c, "fixed") && c.geom.is_some() && self.txt(c, "mass_mode") != "Point mass",
            "el_voice_coil" | "el_loudspeaker" | "shaft_body" | "shaft_body_trans" => true,
            k if k.starts_with("fe_") => library::def(k).is_some_and(|d| matches!(d.cat, Cat::Flexible | Cat::Rigid)),
            _ => false,
        }
    }

    // ---------------------------------------------------------------------------------------------
    // R1, R2: point source standing in for a structure, and the unit of its strength

    fn wbm_point_source_for_structure(&mut self) {
        if self.study() != StudyKind::Transient {
            return;
        }
        let p = self.p;
        let wbms: Vec<&Component> =
            p.components.iter().filter(|c| c.kind == "wbm_acoustics" && self.txt(c, "mode") == MODE_MAP).collect();
        for wbm in wbms {
            let ac = self.acoustic_comps(wbm);
            let vib_obstacles: Vec<&Component> = ac
                .iter()
                .copied()
                .filter(|a| {
                    matches!(a.kind.as_str(), "ac_obstacle" | "ac_wall") && self.txt(a, "bc") == BC_NORMAL_VELOCITY
                })
                .collect();
            let moving_structure = p.components.iter().any(|c| {
                c.geom.is_some()
                    && ((c.kind == "body" && !self.flag(c, "fixed") && self.txt(c, "mass_mode") != "Point mass")
                        || (c.kind.starts_with("fe_")
                            && library::def(&c.kind).is_some_and(|d| matches!(d.cat, Cat::Flexible))))
            });
            for s in ac.iter().copied().filter(|a| a.kind == "ac_source") {
                let from_channel = self.txt(s, "s_src") == AMP_CHANNEL;
                let channel = self.txt(s, "s_ch");
                let (comp_part, chan_part) = match channel.split_once('|') {
                    Some((a, b)) => (Some(a.trim().to_string()), b.trim().to_string()),
                    None => (None, channel.trim().to_string()),
                };
                let lc = chan_part.to_lowercase();
                // R2: the 'Pa at 1 m' form needs a pressure, not a motion, current or load
                if from_channel
                    && self.txt(s, "skind").starts_with("Amplitude")
                    && !lc.contains("pressure")
                    && ["velocity", "current", "torque", "force", "speed", "accel"].iter().any(|w| lc.contains(w))
                {
                    self.warn(
                        Some(s.id),
                        format!(
                            "'Strength given as' is 'Amplitude (Pa at 1 m)' but the strength channel '{channel}' is not a pressure: its values are used as pascals at 1 m, so the radiated level is wrong by the unit conversion. Use 'Volume velocity (m³/s)' with a volume-velocity channel (for a moving coil the driver's 'volume velocity' channel), or replace the point source by an Acoustic Obstacle with bc '{BC_NORMAL_VELOCITY}' and its own 'vn_ch'"
                        ),
                    );
                }
                // R1: the structure itself is in the model
                let named = comp_part.as_deref().and_then(|n| self.by_name.get(n).copied());
                let mut warned = false;
                if from_channel && let Some(st) = named.filter(|c| self.is_radiating_structure(c)) {
                    warned = true;
                    let twin = vib_obstacles
                        .iter()
                        .find(|o| self.txt(o, "vn_ch").split_once('|').is_some_and(|(n, _)| n.trim() == st.name));
                    let msg = match twin {
                        Some(o) => format!(
                            "this point source takes its strength from '{channel}' while Acoustic Obstacle '{}' already radiates the vibration of '{}': the same radiator is counted twice (a point source plus the surface). Remove the point source",
                            o.name, st.name
                        ),
                        None => format!(
                            "this point source stands in for '{}', which is in the model: a monopole has no geometry, baffling, directivity or scattering, so the field of a real {} is not reproduced. Bind an Acoustic Obstacle (ac_obstacle) to its geometry with bc '{BC_NORMAL_VELOCITY}', vn_src '{AMP_CHANNEL}' and vn_ch '{} | velocity …', or use Acoustics (WBM) mode 'Radiation of the connected body (rigid or FE solid)'",
                            st.name,
                            if st.kind == "el_voice_coil" { "driver" } else { "radiating structure" },
                            st.name
                        ),
                    };
                    self.warn(Some(s.id), msg);
                }
                // weaker form: a simulated moving structure exists but nothing radiates its motion
                if !warned && self.txt(s, "s_src") != AMP_CONST && vib_obstacles.is_empty() && moving_structure {
                    self.warn(
                        Some(s.id),
                        "this point source is driven by a simulated signal, and the model contains a moving body or FE part with geometry, but no Acoustic Obstacle / Wall with bc 'Normal velocity (vibrating)' radiates it: if that structure is the sound source, bind an Acoustic Obstacle to its geometry with 'vn_src' '".to_string()
                            + AMP_CHANNEL
                            + "' instead of a point source",
                    );
                }
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // R3: Fourier window of the transient WBM analysis

    fn wbm_fourier_window(&mut self) {
        if self.study() != StudyKind::Transient {
            return;
        }
        let p = self.p;
        for wbm in p.components.iter().filter(|c| c.kind == "wbm_acoustics") {
            let mode = self.txt(wbm, "mode");
            let map = mode == MODE_MAP;
            if !(map || mode.starts_with("Radiation")) {
                continue;
            }
            if map {
                if crate::wbm_link::solves_rotor_tones(p, wbm.id) {
                    continue;
                }
                let time_driven = self.acoustic_comps(wbm).iter().any(|a| {
                    let key = match a.kind.as_str() {
                        "ac_source" => "s_src",
                        "ac_plane_wave" => "a_src",
                        "ac_obstacle" | "ac_wall" if self.txt(a, "bc") == BC_NORMAL_VELOCITY => "vn_src",
                        _ => return false,
                    };
                    let v = self.txt(a, key);
                    !v.is_empty() && v != AMP_CONST
                });
                if !time_driven {
                    continue;
                }
            }
            let mut freqs: Vec<f64> = crate::wbm_link::analysis_freqs(p, self.case, wbm.id)
                .into_iter()
                .filter(|f| f.is_finite() && *f > 0.0)
                .collect();
            freqs.sort_by(|a, b| a.total_cmp(b));
            let Some(&f_min) = freqs.first() else { continue };
            let t_from = self.num(wbm, "t_from").unwrap_or(0.0);
            let t_end = p.study.t_end;
            let window = t_end - t_from;
            if window <= 0.0 {
                self.warn(
                    Some(wbm.id),
                    format!(
                        "the Fourier window is empty: 'Fourier transform from' ({} s) is not before the end time ({} s), so the vibration and excitations have no spectrum; set it below the end time",
                        crate::model::fmt_num(t_from),
                        crate::model::fmt_num(t_end)
                    ),
                );
                continue;
            }
            if window < 2.0 / f_min * (1.0 - 1e-9) {
                self.warn(
                    Some(wbm.id),
                    format!(
                        "the Fourier window ({} s, from {} s to the end time {} s) holds only {:.1} periods of the lowest analysis frequency {} Hz: the transformed amplitudes at the low end are not converged (leakage, and the start-up transient dominates). Lengthen the run or lower 'Fourier transform from' so the window is at least {} s, or raise 'Lowest frequency' to at least {} Hz",
                        crate::model::fmt_num(window),
                        crate::model::fmt_num(t_from),
                        crate::model::fmt_num(t_end),
                        window * f_min,
                        crate::model::fmt_num(f_min),
                        crate::model::fmt_num(2.0 / f_min),
                        crate::model::fmt_num(2.0 / window)
                    ),
                );
            }
            let min_df = freqs.windows(2).map(|w| w[1] - w[0]).filter(|d| *d > 1e-12).fold(f64::INFINITY, f64::min);
            let resolution = 1.0 / window;
            if min_df.is_finite() && min_df < resolution * (1.0 - 1e-9) {
                self.warn(
                    Some(wbm.id),
                    format!(
                        "the analysis frequencies are spaced {} Hz apart at the closest, finer than the Fourier resolution 1/T = {} Hz of the {} s window: neighbouring frequencies are not independent, so the spectrum shows spurious structure. Reduce 'Number of frequencies' or the frequency range, or lengthen the window",
                        crate::model::fmt_num(min_df),
                        crate::model::fmt_num(resolution),
                        crate::model::fmt_num(window)
                    ),
                );
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // R4: output interval against the fastest periodic source

    fn output_interval_vs_periodic_sources(&mut self) {
        let st = &self.p.study;
        if st.kind != StudyKind::Transient {
            return;
        }
        let dt_out = if st.out_dt > 0.0 { st.out_dt } else { st.dt };
        if !dt_out.is_finite() || dt_out <= 0.0 {
            return;
        }
        let p = self.p;
        for c in &p.components {
            // (frequency, what, already reported below 2 samples per period by the run-setup check)
            let found: Option<(f64, String, bool)> = match c.kind.as_str() {
                "el_vsource" | "el_isource" => match self.txt(c, "wave").as_str() {
                    "Sine" => self.num(c, "freq").map(|f| (f, "sine source".to_string(), false)),
                    "Pulse" => {
                        self.num(c, "period").filter(|t| *t > 0.0).map(|t| (1.0 / t, "pulse source".to_string(), true))
                    }
                    _ => None,
                },
                "el_pwm" => self.num(c, "fsw").map(|f| (f, "PWM switching".to_string(), true)),
                "el_half_bridge" | "el_hbridge" | "el_inverter3" if self.txt(c, "model").starts_with("Switching") => {
                    self.num(c, "fsw").map(|f| (f, "switching".to_string(), true))
                }
                "el_clock" => self.num(c, "freq").map(|f| (f, "clock".to_string(), true)),
                "force" => {
                    let mut best: Option<f64> = None;
                    for key in ["fn", "fx", "fy", "fz"] {
                        if let Some(FnSpec::Sine { freq, amp, .. }) = self.func(c, key)
                            && freq > 0.0
                            && amp != 0.0
                        {
                            best = Some(best.map_or(freq, |b: f64| b.max(freq)));
                        }
                    }
                    best.map(|f| (f, "sine force".to_string(), false))
                }
                "torque_source" | "applied_torque" => match self.func(c, "torque") {
                    Some(FnSpec::Sine { freq, amp, .. }) if freq > 0.0 && amp != 0.0 => {
                        Some((freq, "sine torque".to_string(), false))
                    }
                    _ => None,
                },
                _ => None,
            };
            let Some((f, what, covered)) = found else { continue };
            if !f.is_finite() || f <= 0.0 {
                continue;
            }
            let period = 1.0 / f;
            let per = period / dt_out;
            if per >= 4.0 || (covered && per < 2.0 - 1e-9) {
                continue;
            }
            self.warn(
                Some(c.id),
                format!(
                    "{what} at {} Hz (period {} s) is sampled only {:.1} times per period by the output interval {} s: the recorded waveform aliases in the Circuit, Timing and Plots views (shape and amplitude look wrong although the solution is fine). Set Run Setup → 'Output interval' to at most {} s (10 samples per period)",
                    crate::model::fmt_num(f),
                    crate::model::fmt_sci(period),
                    per,
                    crate::model::fmt_sci(dt_out),
                    crate::model::fmt_sci(period / 10.0)
                ),
            );
        }
    }

    // ---------------------------------------------------------------------------------------------
    // R5: sensor or radiator on a body that is only welded to ground

    fn motion_zero_on_grounded_body(&mut self) {
        let p = self.p;
        let bodies: Vec<&Component> =
            p.components.iter().filter(|c| c.kind == "body" && !self.flag(c, "fixed")).collect();
        for body in bodies {
            let Some(joints) = self.rigidly_grounded_by(body) else { continue };
            let joint_list = joints.join(", ");
            for (cid, iface) in self.nets.others(body.id, "frame") {
                let Some(o) = p.comp(cid) else { continue };
                let is_sensor = o.kind == "point_probe"
                    || o.kind.starts_with("sens_")
                    || o.kind.starts_with("sensor_")
                    || o.kind == "relative_probe";
                let is_radiation =
                    o.kind == "wbm_acoustics" && iface == "body" && self.txt(o, "mode").starts_with("Radiation");
                if is_sensor || is_radiation {
                    let what = if is_radiation { "the WBM radiation analysis uses" } else { "this sensor records" };
                    self.warn(
                        Some(o.id),
                        format!(
                            "{what} the motion of rigid body '{}', which is held only by Fixed Joint(s) to ground ({joint_list}): its position, velocity and acceleration are identically zero{}. Wire it to the moving part instead (for a loudspeaker the cone body), or replace the Fixed Joint by a prismatic / revolute joint with a spring",
                            body.name,
                            if is_radiation { ", so no sound is radiated" } else { "" }
                        ),
                    );
                }
            }
            // an Acoustic Obstacle driven by this body's velocity
            let driven: Vec<&Component> = p
                .components
                .iter()
                .filter(|a| {
                    matches!(a.kind.as_str(), "ac_obstacle" | "ac_wall")
                        && self.txt(a, "bc") == BC_NORMAL_VELOCITY
                        && self.txt(a, "vn_src") == AMP_CHANNEL
                })
                .collect();
            for a in driven {
                let ch = self.txt(a, "vn_ch");
                if ch.split_once('|').is_some_and(|(n, _)| n.trim() == body.name) {
                    self.warn(
                        Some(a.id),
                        format!(
                            "its normal velocity comes from '{ch}', but rigid body '{}' is held only by Fixed Joint(s) to ground ({joint_list}): the velocity is identically zero, so nothing is radiated. Drive it from the moving part instead, or release the joint",
                            body.name
                        ),
                    );
                }
            }
        }
    }

    /// The names of the Fixed Joints that hold `body` to ground, when that is everything holding it
    /// (None when it is free, moved by a joint / spring / motor, or the chain is not decidable).
    fn rigidly_grounded_by(&self, body: &Component) -> Option<Vec<String>> {
        let p = self.p;
        let ground_like = |c: &Component| {
            matches!(c.kind.as_str(), "ground" | "floor")
                || (matches!(c.kind.as_str(), "body" | "heightfield") && self.flag(c, "fixed"))
        };
        let mut joints: Vec<String> = vec![];
        for (cid, iface) in self.nets.others(body.id, "frame") {
            let o = p.comp(cid)?;
            match o.kind.as_str() {
                "fixed_joint" => {
                    let far = if iface == "A" { "B" } else { "A" };
                    let others = self.nets.others(o.id, far);
                    let grounded = others.iter().all(|(oid, _)| p.comp(*oid).is_some_and(ground_like));
                    if !grounded {
                        return None;
                    }
                    joints.push(o.name.clone());
                }
                "fixed_support" => joints.push(o.name.clone()),
                _ if ground_like(o) => joints.push(o.name.clone()),
                // sensors, loads and analyses do not move or hold the body
                "point_probe" | "relative_probe" | "energy_probe" | "force" | "pressure" | "wbm_acoustics"
                | "cfd_body" | "added_inertia" => {}
                k if k.starts_with("sens_") || k.starts_with("sensor_") => {}
                _ => return None,
            }
        }
        (!joints.is_empty()).then_some(joints)
    }

    // ---------------------------------------------------------------------------------------------
    // R6: voice coil / solenoid reaction goes to ground

    fn actuator_without_housing(&mut self) {
        let p = self.p;
        for c in p.components.iter().filter(|c| matches!(c.kind.as_str(), "el_voice_coil" | "el_solenoid")) {
            if self.nets.wired(c.id, "shaft") && !self.nets.wired(c.id, "housing") {
                self.warn(
                    Some(c.id),
                    "its 'shaft' is wired but 'housing' is open: the equal-and-opposite reaction force −Bl·i (or the magnetic pull) goes to the ground, so a chassis, magnet frame or enclosure does not recoil and its vibration (and anything radiated from it) is missing. Wire 'housing' to the body that carries the magnet / stator if its motion matters, or to a Ground to state that it is fixed".into(),
                );
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // R7: CFD domain with nothing that drives the flow

    fn cfd_flow_drivers(&mut self) {
        if self.study() != StudyKind::Transient {
            return;
        }
        let p = self.p;
        let any = |kinds: &[&str]| p.components.iter().any(|c| kinds.contains(&c.kind.as_str()));
        let project_drivers = any(&["cfd_inlet", "cfd_rotor", "cfd_liquid", "cfd_particles"]);
        let moving_body_driver = p.components.iter().any(|c| {
            if c.kind != "cfd_body" {
                return false;
            }
            if self.txt(c, "source") == "Porous / fan blockage" {
                return self.num(c, "fan_dp0").is_some_and(|v| v != 0.0);
            }
            self.nets
                .others(c.id, "body")
                .iter()
                .any(|(bid, _)| p.comp(*bid).is_some_and(|b| b.kind != "body" || !self.flag(b, "fixed")))
        });
        for d in p.components.iter().filter(|c| c.kind == "cfd_domain") {
            if crate::validate::analysis_map::is_wired_to_any_analysis(p, d.id) {
                continue;
            }
            let u_nonzero = match self.func(d, "u_inf") {
                Some(FnSpec::Const { v }) => v != 0.0,
                Some(_) => true,
                None => false,
            };
            let bc_driven = ["bc_x", "bc_y", "bc_z"].iter().any(|k| self.txt(d, k).starts_with("Parabolic"));
            // a Chrono particle cloud with two-way coupling pushes the fluid with its drag reaction
            let two_way_cloud = self.nets.others(d.id, "objects").iter().any(|(cid, _)| {
                p.comp(*cid).is_some_and(|c| c.kind == "particle_cloud" && self.flag(c, "cfd_two_way"))
            });
            let driven = u_nonzero
                || bc_driven
                || two_way_cloud
                || project_drivers
                || moving_body_driver
                || self.nets.wired(d.id, "follow")
                || self.flag(d, "thermal")
                || self.flag(d, "free_surface");
            if !driven {
                self.warn(
                    Some(d.id),
                    "nothing drives the flow: the free stream 'u_inf' is 0, no Inlet, Rotor, Liquid Region, particle set or fan is wired, no wired body moves and 'thermal' is off, so the fluid stays at rest and the CFD views show a uniform zero-velocity field. Set 'u_inf' (or wire an Inlet / Rotor / moving body) if flow is intended".into(),
                );
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // R8: dedicated solid analysis reads only the material of its parts

    fn solid_analysis_ignores_loads(&mut self) {
        let p = self.p;
        for a in p.components.iter().filter(|c| crate::pde::solid::model::is_solid(&c.kind)) {
            let mut seen: HashSet<u32> = HashSet::new();
            for l in crate::validate::analysis_map::connected_subgraph(p, a.id, "part") {
                if matches!(l.kind.as_str(), "force" | "pressure" | "fixed_support" | "prescribed_motion")
                    && seen.insert(l.id)
                {
                    self.warn(
                        Some(l.id),
                        format!(
                            "is wired to the part of '{}', but a solid analysis reads only the material (and the connected temperature) of its parts: the value of this {} has no effect. Set the loads and supports in the attributes of '{}' instead",
                            a.name,
                            library::def(&l.kind).map_or(l.kind.as_str(), |d| d.name),
                            a.name
                        ),
                    );
                }
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // R9: loads in a modal study

    fn modal_ignores_loads(&mut self) {
        if self.study() != StudyKind::Modal || self.p.study.modal_preload {
            return;
        }
        let p = self.p;
        let loads: Vec<&Component> = p
            .components
            .iter()
            .filter(|c| {
                matches!(c.kind.as_str(), "force" | "pressure" | "torque_source" | "applied_torque")
                    && self.nets.any_wired(c.id)
            })
            .collect();
        for c in loads {
            self.warn(
                Some(c.id),
                "is ignored by the Modal study: modes are properties of the unloaded structure (no static pre-load is run, 'Pre-load' is off). Switch the study to Frequency or Transient to see the response to this load, or enable the modal pre-load if the load stiffens the structure".into(),
            );
        }
    }

    // ---------------------------------------------------------------------------------------------
    // R10: Case Setup names, choice values

    fn case_setup_names(&mut self) {
        let cs = &self.p.cases;
        let mut seen: HashMap<&str, usize> = HashMap::new();
        let mut reported: HashSet<&str> = HashSet::new();
        let mut msgs: Vec<(bool, String)> = vec![];
        for (i, cp) in cs.params.iter().enumerate() {
            if let Some(&j) = seen.get(cp.name.as_str()) {
                if reported.insert(cp.name.as_str()) {
                    let differs = cs.params[j].values != cp.values;
                    msgs.push((
                        differs,
                        format!(
                            "Case Setup: the parameter name '{}' is used twice{}: attributes using [{}] read only the first, so the other values never take effect. Rename or delete one",
                            cp.name,
                            if differs { " with different values" } else { "" },
                            cp.name
                        ),
                    ));
                }
            } else {
                seen.insert(cp.name.as_str(), i);
            }
        }
        for cp in &cs.choice_params {
            if (seen.contains_key(cp.name.as_str())
                || cs.choice_params.iter().filter(|o| o.name == cp.name).count() > 1)
                && reported.insert(cp.name.as_str())
            {
                msgs.push((
                    true,
                    format!(
                        "Case Setup: the parameter name '{}' is used by more than one parameter (numeric and dropdown): the attributes using [{}] cannot tell them apart. Rename one",
                        cp.name, cp.name
                    ),
                ));
            }
        }
        for (is_err, m) in msgs {
            if is_err {
                self.error(None, m);
            } else {
                self.warn(None, m);
            }
        }
    }

    fn choice_values(&mut self) {
        let p = self.p;
        for c in &p.components {
            let Some(def) = library::def(&c.kind) else { continue };
            for (k, v) in &c.params {
                let Value::Choice(s) = v else { continue };
                let Some(pd) = def.param(k) else { continue };
                let crate::comp_types::ParamKind::Choice(opts) = &pd.kind else { continue };
                if !opts.iter().any(|o| *o == s.as_str()) {
                    let shown: Vec<&str> = opts.iter().take(6).copied().collect();
                    self.error(
                        Some(c.id),
                        format!(
                            "attribute '{k}' is '{s}', which is not one of its options ({}{}): a file from an older version, or a typo. Pick one of the options",
                            shown.join(" | "),
                            if opts.len() > 6 { " | …" } else { "" }
                        ),
                    );
                }
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // R12: output samples per engine cycle

    fn engine_output_resolution(&mut self) {
        let st = &self.p.study;
        if st.kind != StudyKind::Transient || !(st.out_dt > 0.0) {
            return;
        }
        let out_dt = st.out_dt;
        let p = self.p;
        for c in p.components.iter().filter(|c| c.kind == "gas_cylinder") {
            if self.nets.wired(c.id, "crank") || self.nets.wired(c.id, "piston") {
                continue; // the speed comes from the wired shaft / body
            }
            let Some(rpm) = self.num(c, "rpm").filter(|r| *r > 0.0) else { continue };
            let strokes = if self.txt(c, "strokes").starts_with('2') { 60.0 } else { 120.0 };
            let cycle = strokes / rpm;
            let samples = cycle / out_dt;
            if samples < 90.0 {
                self.warn(
                    Some(c.id),
                    format!(
                        "the output interval {} s gives only {:.0} samples per engine cycle ({} s at {} rpm): the Engine view's p–V diagram, heat-release and burn plots and the per-cycle statistics are coarse. Set 'Output interval' to at most {} s (1° crank angle)",
                        crate::model::fmt_sci(out_dt),
                        samples,
                        crate::model::fmt_sci(cycle),
                        crate::model::fmt_num(rpm),
                        crate::model::fmt_sci(cycle / 360.0)
                    ),
                );
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // R14: PLC I/O bindings

    fn plc_bindings(&mut self) {
        let p = self.p;
        for c in p.components.iter().filter(|c| c.kind == "ctl_plc") {
            let Ok(list) = crate::plc::parse_io_map_param(c) else { continue };
            let mut missing: Vec<String> = vec![];
            let mut half: Vec<String> = vec![];
            let mut n_out = 0usize;
            let mut n_out_unbound = 0usize;
            for b in &list {
                let is_out = matches!(b.dir, crate::plc::ir::IoDir::Do | crate::plc::ir::IoDir::Ao);
                if b.target_component.trim().is_empty() != b.target_channel.trim().is_empty() {
                    half.push(b.tag.clone());
                }
                if is_out {
                    n_out += 1;
                    if b.target_component.trim().is_empty() {
                        n_out_unbound += 1;
                    }
                }
                let t = b.target_component.trim();
                if !t.is_empty() && !self.by_name.contains_key(t) {
                    missing.push(format!("{} → '{t}'", b.tag));
                }
            }
            if !missing.is_empty() {
                missing.truncate(4);
                self.warn(
                    Some(c.id),
                    format!(
                        "I/O bindings point at components that are not in the model ({}): the tags read their default and drive nothing. Fix 'target_component' in the I/O bindings",
                        missing.join(", ")
                    ),
                );
            }
            if !half.is_empty() {
                half.truncate(6);
                self.warn(
                    Some(c.id),
                    format!(
                        "I/O tags {} name only one of 'target_component' and 'target_channel': an input reads its default and an output drives nothing. Give both, or clear both for an internal tag",
                        half.join(", ")
                    ),
                );
            }
            let has_plant = p.components.iter().any(|o| {
                o.id != c.id
                    && !o.kind.starts_with("ctl_")
                    && !matches!(o.kind.as_str(), "gas_setup" | "hyd_settings" | "el_setup")
            });
            if n_out > 0 && n_out_unbound == n_out && has_plant {
                self.warn(
                    Some(c.id),
                    "none of its DO / AO outputs is bound to a component: the program runs but nothing in the model reads its outputs (the PLC Monitor still shows them). Set 'target_component' and 'target_channel' of the output tags to the actuators they should drive".into(),
                );
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // R18: heat-flow functions on analyses that read the source once

    fn heat_source_read_once(&mut self) {
        let p = self.p;
        for a in p.components.iter().filter(|c| {
            matches!(c.kind.as_str(), "fvm_flow_2d" | "fvm_twofluid_2d" | "mhd_blanket_duct" | "th_point_kinetics")
        }) {
            let ids = self.adj.get(&a.id).cloned().unwrap_or_default();
            for hs in ids.iter().filter_map(|id| p.comp(*id)).filter(|c| c.kind == "th_heat_source") {
                if matches!(self.func(hs, "P"), None | Some(FnSpec::Const { .. })) {
                    continue;
                }
                self.warn(
                    Some(hs.id),
                    format!(
                        "its heat flow 'P' is a function of time, but '{}' reads it once at t = 0 and holds that value for the whole run",
                        a.name
                    ),
                );
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // R17: 'Given mass and inertia' takes the center of mass from the asset centroid

    fn body_com_from_asset(&mut self) {
        let p = self.p;
        let env = crate::geom::eval::case_env(&p.cases, self.case);
        for c in p.components.iter().filter(|c| c.kind == "body") {
            if self.flag(c, "fixed") {
                continue;
            }
            let mode = self.txt(c, "mass_mode");
            if mode == "From density" && c.geom.is_some() && c.params.contains_key("mass") {
                let default = library::def("body").and_then(|d| d.param("mass")).map(|d| d.default.clone());
                if c.params.get("mass") != default.as_ref() {
                    self.warn(
                        Some(c.id),
                        format!(
                            "'Mass' is set ({}) but 'Mass properties' is 'From density': the mass comes from the density of the material and the volume of the bound Geometry Asset, and the attribute is not used. Choose 'Given mass (scaled inertia)' to impose it",
                            c.params["mass"].display()
                        ),
                    );
                }
                continue;
            }
            if mode != "Given mass and inertia" {
                continue;
            }
            let Some(gr) = c.geom.as_ref() else { continue };
            let Some(asset) = p.geometry(gr.asset_id) else { continue };
            if asset.dim != crate::geom::GeomDim::D3 {
                continue;
            }
            let Some((lo, hi)) = crate::topopt::map_extract::geom_asset_bounds_3d(asset, &env) else { continue };
            let ctr = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
            let size = (0..3).map(|k| (hi[k] - lo[k]).abs()).fold(0.0f64, f64::max);
            let off = (ctr[0] * ctr[0] + ctr[1] * ctr[1] + ctr[2] * ctr[2]).sqrt();
            if !(size.is_finite() && off.is_finite()) || off <= 1e-3 || off <= 0.05 * size {
                continue;
            }
            self.warn(
                Some(c.id),
                format!(
                    "mass mode 'Given mass and inertia' puts the center of mass at the centroid of Geometry Asset '{}', which is about ({:.3}, {:.3}, {:.3}) m from the body's reference frame origin (centre of its bounding box), and the given inertia acts about that point. If the given mass properties belong to another point (values exported from CAD, a ballasted, hollow or multi-material part), choose 'Given mass, COM and inertia' and enter the center of mass",
                    asset.name, ctr[0], ctr[1], ctr[2]
                ),
            );
        }
    }

    // ---------------------------------------------------------------------------------------------
    // R16: thermal time constant against the run length

    fn thermal_time_constant(&mut self) {
        let st = &self.p.study;
        if st.kind != StudyKind::Transient || !(st.t_end > 0.0) {
            return;
        }
        let t_end = st.t_end;
        let p = self.p;
        let supported = ["th_mass", "th_temperature", "th_heat_source", "th_conduction", "th_convection"];
        // taint: a node with a member that this model cannot evaluate (radiation, flow, devices, FE ...)
        let tainted: HashSet<usize> = self
            .nets
            .members
            .iter()
            .enumerate()
            .filter(|(_, m)| {
                m.iter().any(|(cid, iface)| {
                    p.comp(*cid).is_some_and(|c| {
                        !supported.contains(&c.kind.as_str())
                            && library::interfaces_of(c).iter().any(|i| i.name == *iface && i.domain == Domain::Heat)
                    })
                })
            })
            .map(|(g, _)| g)
            .collect();
        // conductances between nodes; sinks (fixed temperatures) get negative virtual ids
        struct Edge {
            a: i64,
            b: i64,
            g: f64,
        }
        let mut edges: Vec<Edge> = vec![];
        let mut sink_t: HashMap<i64, f64> = HashMap::new();
        let mut next_sink: i64 = -1;
        let mut cap: HashMap<i64, f64> = HashMap::new();
        let mut t0: HashMap<i64, f64> = HashMap::new();
        let mut power: HashMap<i64, f64> = HashMap::new();
        let node =
            |nets: &Nets, c: &Component, iface: &str| -> Option<i64> { nets.group_of(c.id, iface).map(|g| g as i64) };
        for c in &p.components {
            match c.kind.as_str() {
                "th_temperature" => {
                    if let Some(n) = node(&self.nets, c, "node") {
                        let t = self.func(c, "T").map(|f| f.eval(0.0)).unwrap_or(293.15);
                        sink_t.insert(n, t);
                    }
                }
                "th_mass" => {
                    if let Some(n) = node(&self.nets, c, "node") {
                        let capacity = if self.txt(c, "mode") == "Mass × specific heat" {
                            self.num(c, "m").unwrap_or(0.0) * self.num(c, "cp").unwrap_or(0.0)
                        } else {
                            self.num(c, "c").unwrap_or(0.0)
                        };
                        *cap.entry(n).or_insert(0.0) += capacity.max(0.0);
                        t0.entry(n).or_insert(self.num(c, "T0").unwrap_or(293.15));
                    }
                }
                "th_heat_source" => {
                    if let Some(n) = node(&self.nets, c, "node")
                        && let Some(f) = self.func(c, "P")
                    {
                        let pk = (0..=8).map(|i| f.eval(t_end * i as f64 / 8.0).abs()).fold(0.0, f64::max);
                        *power.entry(n).or_insert(0.0) += pk;
                    }
                }
                "th_conduction" => {
                    let (Some(a), Some(b)) = (node(&self.nets, c, "a"), node(&self.nets, c, "b")) else { continue };
                    let g = match self.txt(c, "mode").as_str() {
                        "Geometry (k·A / L)" => {
                            self.num(c, "k").unwrap_or(0.0) * self.num(c, "area").unwrap_or(0.0)
                                / self.num(c, "length").unwrap_or(1e-12).max(1e-12)
                        }
                        "Thermal conductance" => self.num(c, "g").unwrap_or(0.0),
                        _ => 1.0 / self.num(c, "r").unwrap_or(1.0).max(1e-12),
                    };
                    edges.push(Edge { a, b, g });
                }
                "th_convection" => {
                    let Some(a) = node(&self.nets, c, "surface") else { continue };
                    let g = self.num(c, "h").unwrap_or(0.0) * self.num(c, "area").unwrap_or(0.0);
                    let b = match node(&self.nets, c, "fluid") {
                        Some(b) => b,
                        None => {
                            let s = next_sink;
                            next_sink -= 1;
                            sink_t.insert(s, self.func(c, "Tf").map(|f| f.eval(0.0)).unwrap_or(293.15));
                            s
                        }
                    };
                    edges.push(Edge { a, b, g });
                }
                _ => {}
            }
        }
        let is_sink = |n: i64| sink_t.contains_key(&n);
        // neighbours of each node, so the region search below costs O(region) per target, not O(edges) per node
        let mut adj: HashMap<i64, Vec<i64>> = HashMap::new();
        for e in &edges {
            adj.entry(e.a).or_default().push(e.b);
            adj.entry(e.b).or_default().push(e.a);
        }
        let mut targets: Vec<i64> = cap.keys().copied().filter(|n| !is_sink(*n)).collect();
        targets.sort_unstable();
        for g0 in targets {
            let c_tot = cap[&g0];
            if c_tot <= 0.0 {
                continue;
            }
            // region: nodes reachable over the conductances, not expanding past sinks; regions of more than 40 nodes
            // are not estimated, so the search stops there (large networks stay cheap to check)
            let mut region: Vec<i64> = vec![g0];
            let mut seen: HashSet<i64> = HashSet::from([g0]);
            let mut ok = true;
            let mut i = 0;
            while i < region.len() {
                let n = region[i];
                i += 1;
                if n >= 0 && tainted.contains(&(n as usize)) {
                    ok = false;
                    break;
                }
                if is_sink(n) {
                    continue;
                }
                for &y in adj.get(&n).map(Vec::as_slice).unwrap_or(&[]) {
                    if seen.insert(y) {
                        region.push(y);
                    }
                }
                if region.len() > 40 {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let free: Vec<i64> = region.iter().copied().filter(|n| !is_sink(*n)).collect();
            let sinks: Vec<i64> = region.iter().copied().filter(|n| is_sink(*n)).collect();
            if sinks.is_empty() {
                continue;
            }
            // heat sources elsewhere in the region would raise other nodes: only the target's own count
            if free.iter().any(|n| *n != g0 && power.get(n).is_some_and(|v| *v > 0.0)) {
                continue;
            }
            let idx = |n: i64| free.iter().position(|x| *x == n);
            let m = free.len();
            let mut a = vec![vec![0.0f64; m]; m];
            for e in &edges {
                let (ia, ib) = (idx(e.a), idx(e.b));
                if (ia.is_none() && ib.is_none()) || e.a == e.b {
                    continue;
                }
                if let Some(ia) = ia {
                    a[ia][ia] += e.g;
                    if let Some(ib) = ib {
                        a[ia][ib] -= e.g;
                    }
                }
                if let Some(ib) = ib {
                    a[ib][ib] += e.g;
                    if let Some(ia) = ia {
                        a[ib][ia] -= e.g;
                    }
                }
            }
            let mut rhs = vec![0.0f64; m];
            let Some(i0) = idx(g0) else { continue };
            rhs[i0] = 1.0;
            let Some(sol) = solve_dense(a, rhs) else { continue };
            let r_eff = sol[i0];
            if !(r_eff.is_finite() && r_eff > 0.0) {
                continue;
            }
            let tau = r_eff * c_tot;
            let p_w = power.get(&g0).copied().unwrap_or(0.0);
            let temp0 = t0.get(&g0).copied().unwrap_or(293.15);
            let dt_sink = sinks.iter().map(|s| (sink_t[s] - temp0).abs()).fold(0.0, f64::max);
            let rise_p = p_w * t_end / c_tot;
            let rise_init = dt_sink * t_end / tau;
            if t_end < 0.05 * tau && rise_p + rise_init < 0.5 && (p_w > 0.0 || dt_sink > 0.0) {
                // the mass(es) of this node: report on the first
                let Some(mass) = p
                    .components
                    .iter()
                    .find(|c| c.kind == "th_mass" && self.nets.group_of(c.id, "node").map(|g| g as i64) == Some(g0))
                else {
                    continue;
                };
                self.warn(
                    Some(mass.id),
                    format!(
                        "its node (C = {} J/K) reaches a fixed temperature only through R ≈ {} K/W, a time constant R·C ≈ {} s that is {:.0}× the run length {} s: with {} W of heat input it rises by about {:.2} K, so its temperature channel and the Thermal view barely change in this run. Lengthen the run (End time of at least {} s shows the response), or reduce C or R, or raise the source power if the response is the point",
                        crate::model::fmt_sci(c_tot),
                        crate::model::fmt_sci(r_eff),
                        crate::model::fmt_sci(tau),
                        tau / t_end,
                        crate::model::fmt_num(t_end),
                        crate::model::fmt_num(p_w),
                        rise_p + rise_init,
                        crate::model::fmt_num((tau).ceil())
                    ),
                );
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // R17: body inside a CFD domain that is not coupled to the flow

    fn cfd_objects_not_coupled(&mut self) {
        let p = self.p;
        let env = crate::validate::analysis_map::param_env(p, self.case);
        for d in p.components.iter().filter(|c| c.kind == "cfd_domain") {
            let has_driver = self
                .nets
                .others(d.id, "objects")
                .iter()
                .any(|(cid, _)| p.comp(*cid).is_some_and(|c| matches!(c.kind.as_str(), "cfd_rotor" | "cfd_inlet")));
            if !has_driver || self.nets.wired(d.id, "follow") {
                continue;
            }
            let Some(asset) = d.geom.as_ref().and_then(|g| p.geometry(g.asset_id)) else { continue };
            let Ok(Some(crate::geom::eval::EvaluatedPrimitive::Box { center, size, .. })) =
                asset.single_primitive(&env)
            else {
                continue;
            };
            let two_d = self.txt(d, "dim").starts_with("2D");
            let bodies: Vec<&Component> = p
                .components
                .iter()
                .filter(|c| {
                    c.kind == "body"
                        && c.geom.is_some()
                        && self.txt(c, "mass_mode") != "Point mass"
                        && self.nets.any_wired(c.id)
                })
                .collect();
            for b in bodies {
                let Some(pos) = self.vec3(b, "pos") else { continue };
                let inside = (0..if two_d { 2 } else { 3 }).all(|k| (pos[k] - center[k]).abs() < 0.5 * size[k] - 1e-9);
                if !inside {
                    continue;
                }
                // a vessel or enclosure about as large as the domain: the domain walls stand for it
                let encloses = crate::validate::analysis_map::part_bbox_dims(p, self.case, b).is_some_and(|dims| {
                    (0..3).filter(|&k| dims[k] >= 0.8 * size[k]).count() >= if two_d { 1 } else { 2 }
                });
                if encloses {
                    continue;
                }
                let coupled = self.nets.others(b.id, "frame").iter().any(|(cid, _)| {
                    p.comp(*cid).is_some_and(|c| matches!(c.kind.as_str(), "cfd_body" | "cfd_rotor" | "cfd_domain"))
                });
                if !coupled {
                    self.warn(
                        Some(b.id),
                        format!(
                            "stands inside the box of CFD domain '{}' (which has a rotor or inlet), but no CFD Immersed Body / Rotor is wired to it: the flow does not see this body, so it is neither an obstacle nor loaded by the fluid. Wire a cfd_body to its 'frame' (and to the domain's 'objects') if it should interact with the flow",
                            d.name
                        ),
                    );
                }
            }
        }
    }
}

/// Solves `a·x = b` by Gaussian elimination with partial pivoting (None for a singular matrix).
fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let piv = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[piv][col].abs() < 1e-300 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for row in col + 1..n {
            let f = a[row][col] / a[col][col];
            if f != 0.0 {
                for k in col..n {
                    let v = a[col][k];
                    a[row][k] -= f * v;
                }
                b[row] -= f * b[col];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|k| a[i][k] * x[k]).sum();
        x[i] = (b[i] - s) / a[i][i];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Value;

    fn set(p: &mut Project, id: u32, key: &str, v: Value) {
        p.comp_mut(id).unwrap().params.insert(key.into(), v);
    }

    fn has(issues: &[Issue], comp: u32, needle: &str) -> bool {
        issues.iter().any(|i| i.comp == Some(comp) && !i.error && i.msg.contains(needle))
    }

    #[test]
    fn point_source_for_a_body_in_the_model() {
        let mut p = Project::default();
        p.study.kind = StudyKind::Transient;
        let body = p.add("body", [0.0, 0.0]);
        let wbm = p.add("wbm_acoustics", [100.0, 0.0]);
        let dom = p.add("ac_domain", [200.0, 0.0]);
        let src = p.add("ac_source", [300.0, 0.0]);
        set(&mut p, wbm, "mode", Value::Choice(MODE_MAP.into()));
        let name = p.comp(body).unwrap().name.clone();
        set(&mut p, src, "s_src", Value::Choice(AMP_CHANNEL.into()));
        set(&mut p, src, "s_ch", Value::Text(format!("{name} | velocity z")));
        p.connect((wbm, "model"), (dom, "boundaries"));
        p.connect((src, "domain"), (dom, "boundaries"));
        let issues = check(&p);
        assert!(has(&issues, src, "stands in for"), "{issues:?}");
        // the 'Pa at 1 m' form with a velocity channel is a unit mismatch
        assert!(has(&issues, src, "is not a pressure"), "{issues:?}");
        // volume velocity form: no unit warning
        set(&mut p, src, "skind", Value::Choice("Volume velocity (m³/s)".into()));
        assert!(!has(&check(&p), src, "is not a pressure"));
    }

    #[test]
    fn sine_source_is_undersampled_by_the_output_interval() {
        let mut p = Project::default();
        p.study.kind = StudyKind::Transient;
        p.study.dt = 1e-4;
        p.study.t_end = 0.1;
        let v = p.add("el_vsource", [0.0, 0.0]);
        set(&mut p, v, "wave", Value::Choice("Sine".into()));
        set(&mut p, v, "freq", Value::Num(1000.0));
        p.study.out_dt = 0.5e-3; // 2 samples per period
        assert!(has(&check(&p), v, "sampled only 2.0 times"));
        p.study.out_dt = 1e-4; // 10 samples per period
        assert!(!has(&check(&p), v, "sampled only"));
    }

    #[test]
    fn voice_coil_shaft_without_housing() {
        let mut p = Project::default();
        let vc = p.add("el_voice_coil", [0.0, 0.0]);
        let sh = p.add("shaft", [100.0, 0.0]);
        p.connect((vc, "shaft"), (sh, "shaft"));
        assert!(has(&check(&p), vc, "'housing' is open"));
        let gnd = p.add("ground", [200.0, 0.0]);
        p.connect((vc, "housing"), (gnd, "frame"));
        assert!(!has(&check(&p), vc, "'housing' is open"));
    }

    #[test]
    fn modal_study_ignores_a_load() {
        let mut p = Project::default();
        p.study.kind = StudyKind::Modal;
        p.study.modal_preload = false;
        let b = p.add("body", [0.0, 0.0]);
        let f = p.add("force", [100.0, 0.0]);
        p.connect((f, "to"), (b, "frame"));
        assert!(has(&check(&p), f, "ignored by the Modal study"));
        p.study.kind = StudyKind::Transient;
        assert!(!has(&check(&p), f, "ignored by the Modal study"));
    }

    #[test]
    fn case_setup_duplicates_and_bad_choice() {
        let mut p = Project::default();
        p.cases.params.push(crate::model::CaseParam {
            name: "L".into(),
            unit: String::new(),
            description: String::new(),
            values: vec![1.0],
        });
        p.cases.params.push(crate::model::CaseParam {
            name: "L".into(),
            unit: String::new(),
            description: String::new(),
            values: vec![2.0],
        });
        let issues = check(&p);
        assert!(
            issues.iter().any(|i| i.error && i.comp.is_none() && i.msg.contains("'L' is used twice")),
            "{issues:?}"
        );
        let w = p.add("wbm_acoustics", [0.0, 0.0]);
        set(&mut p, w, "window", Value::Choice("Blackman".into()));
        assert!(check(&p).iter().any(|i| i.comp == Some(w) && i.error && i.msg.contains("not one of its options")));
    }
}

#[cfg(test)]
mod net_tests {
    use super::*;
    use crate::nets::random_wired_project;

    const KINDS: &[&str] = &["body", "revolute", "el_resistor", "el_ground", "th_mass", "th_conduction", "gas_volume"];

    /// Former construction of the connection nodes, verbatim.
    fn legacy_nets(p: &Project) -> Nets {
        let mut idx: HashMap<(u32, String), usize> = HashMap::new();
        let mut keys: Vec<(u32, String)> = vec![];
        let mut id_of = |k: (u32, String), keys: &mut Vec<(u32, String)>| -> usize {
            *idx.entry(k.clone()).or_insert_with(|| {
                keys.push(k);
                keys.len() - 1
            })
        };
        let mut edges: Vec<(usize, usize)> = vec![];
        for con in &p.connections {
            let a = id_of((con.a.comp, con.a.interface.clone()), &mut keys);
            let b = id_of((con.b.comp, con.b.interface.clone()), &mut keys);
            edges.push((a, b));
        }
        let mut parent: Vec<usize> = (0..keys.len()).collect();
        fn find(p: &mut [usize], i: usize) -> usize {
            let mut r = i;
            while p[r] != r {
                r = p[r];
            }
            let mut j = i;
            while p[j] != r {
                let n = p[j];
                p[j] = r;
                j = n;
            }
            r
        }
        for (a, b) in edges {
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            parent[ra] = rb;
        }
        let mut gid: HashMap<usize, usize> = HashMap::new();
        let mut members: Vec<Vec<(u32, String)>> = vec![];
        let mut group = HashMap::new();
        for (i, k) in keys.iter().enumerate() {
            let r = find(&mut parent, i);
            let g = *gid.entry(r).or_insert_with(|| {
                members.push(vec![]);
                members.len() - 1
            });
            members[g].push(k.clone());
            group.insert(k.clone(), g);
        }
        Nets { group, members }
    }

    #[test]
    fn connection_nodes_match_the_former_construction_on_generated_graphs() {
        for seed in 0..300u64 {
            let p = random_wired_project(seed, KINDS);
            let (now, before) = (Nets::new(&p), legacy_nets(&p));
            assert_eq!(now.group, before.group, "seed {seed}");
            assert_eq!(now.members, before.members, "seed {seed}");
            assert!(!before.members.is_empty() || p.connections.is_empty(), "seed {seed}");
        }
    }
}
