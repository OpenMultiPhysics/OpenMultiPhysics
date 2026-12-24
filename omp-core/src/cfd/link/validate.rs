use super::coupling_math::{MachRegimeInfo, TAU_FLOOR_2D, comp_lattice_scaling, subgrid_model};
use super::helpers::{
    connected_comp_ifaces, connected_domain, domain_bounds, fmt, inlet_spec, mech_group_comps, parse_device_ids,
    parse_device_weights, per_device_weight_shares,
};
use crate::cfd::defs::{
    BCS, BODY_SOURCES, COMPRESSIBILITY_MODES, COUPLINGS, DEP_CM_MODES, DIMS, EROSION_MODES, EVAP_MODES, FACES,
    FSI_MODES, HEAT_MODES, INLET, INLET_MODES, LIQUID, LIQUID_SOURCES, PARTICLE_MODES, PARTICLE_REGIONS, PARTICLES,
    PRECISIONS, PROBE_MODES, RHEOLOGIES, ROTOR_MODELS, SUBGRID_MODES, compressibility_is_auto, compressibility_is_forced_comp,
    compressibility_is_forced_incomp, detailed, fluid_props, is_cfd, is_dim3,
};
use crate::cfd::geom::{V3, norm, scale, sub, unit};
use crate::cfd::helper::{self, DeviceInfo};
use crate::cfd::react::{self, REACTIONS};
use crate::issue::Issue;
use crate::model::{Project, StudyKind};
use crate::params::P;

/// Compute devices seen by an installed CFD helper with runtime/backend metadata (asked once per process).
pub fn device_info_list() -> &'static Option<Vec<DeviceInfo>> {
    static INFOS: std::sync::OnceLock<Option<Vec<DeviceInfo>>> = std::sync::OnceLock::new();
    INFOS.get_or_init(|| helper::device_infos().ok())
}

pub(super) fn gravity_confined(dp: &P, dim3: bool, g_dom: V3) -> bool {
    let closed = |key: &str| {
        let bc = dp.choice(key);
        bc == BCS[2] || bc == BCS[4]
    };
    (g_dom[0].abs() <= 1e-12 || closed("bc_x"))
        && (g_dom[1].abs() <= 1e-12 || closed("bc_y"))
        && (!dim3 || g_dom[2].abs() <= 1e-12 || closed("bc_z"))
}

/// Computes peak free-stream speed magnitude and unit direction for `cfd_domain` `c` in `case`.
fn domain_u_inf_peak(project: &Project, dp: &P, dim3: bool) -> (f64, V3) {
    let dir = match dp.vec3("dir") {
        Ok(d) => {
            if dim3 {
                unit(d)
            } else {
                unit([d[0], d[1], 0.0])
            }
        }
        Err(_) => [1.0, 0.0, 0.0],
    };
    let u_inf = dp.func("u_inf");
    let ns = 400;
    let mut peak = 0.0_f64;
    for i in 0..=ns {
        let u = u_inf.eval(project.study.t_end * i as f64 / ns as f64).abs();
        if u > peak {
            peak = u;
        }
    }
    (peak, dir)
}

/// Evaluates Mach-regime metadata for `cfd_domain` `dp` using explicit `u_ref` or peak `u_inf`.
fn domain_mach_info(_project: &Project, dp: &P, _dim3: bool, u_inf_peak: f64) -> MachRegimeInfo {
    let fluid = dp.choice("fluid");
    let comp_mode = dp.choice("compressibility");
    let gamma = dp.num("gamma").unwrap_or(1.4);
    let t0_k = dp.num("T0").unwrap_or(293.15);
    let cp = fluid_props(&fluid).map(|p| p[3]).or_else(|| dp.num("cp").ok()).unwrap_or(1005.0);
    let u_ref = dp.num("u_ref").ok().filter(|v| *v > 0.0).unwrap_or(u_inf_peak);
    let free_surface = dp.boolean("free_surface");
    let non_newtonian = dp.choice("rheology") == RHEOLOGIES[1];
    MachRegimeInfo::evaluate(&fluid, &comp_mode, gamma, t0_k, cp, u_ref, free_surface, non_newtonian)
}

/// Device bytes per cell estimate of `cfd_domain` `dp`, accounting for lattice (`D2Q9`/`D3Q19`/`D3Q27`),
/// DDF precision (`FP32`/`FP16S`), compressible ideal gas (`+36 B/cell`, no thermal `gi` DDFs, locked `FP32`),
/// thermal lattice, free-surface VOF, and transported scalars.
fn domain_bytes_per_cell(dp: &P, dim3: bool, comp: bool, auto_q27: bool) -> f64 {
    let q = if !dim3 {
        9.0
    } else if dp.choice("dim") == DIMS[2] || dp.choice("lattice") == "D3Q27" || auto_q27 {
        27.0
    } else {
        19.0
    };
    let bpe = if comp {
        4.0
    } else {
        match dp.choice("precision").as_str() {
            p if p == PRECISIONS[1] => 4.0,
            p if p == PRECISIONS[2] => 2.0,
            _ => {
                if dim3 {
                    2.0
                } else {
                    4.0
                }
            }
        }
    };
    let thermal = !comp && dp.boolean("thermal");
    let fs = dp.boolean("free_surface");
    // 29 B/cell base overhead (flags, rho, u, f_field) preserves 65 B (2D D2Q9 FP32) and 67 B (3D D3Q19 FP16S)
    29.0 + q * bpe
        + if comp {
            36.0
        } else if thermal {
            32.0
        } else {
            0.0
        }
        + if fs { 28.0 } else { 0.0 }
        + scalar_bytes(dp)
}

/// Device memory in bytes that the lattices of the CFD domains of case `case` need (the estimate of the model check):
/// the total of the domains that leave the device to the program (attribute −1 and empty `devices`), and `(device id, bytes)`
/// for domains that name `device` or multi-GPU `devices` (weighted by explicit `device_weights` when given, else by slot count).
/// Used to spread parallel cases over several devices (`run::CasePlan`).
pub(crate) fn lattice_demand(project: &Project, case: usize) -> (f64, Vec<(i32, f64)>) {
    // strong coupling (any domain): every lattice keeps a saved copy
    let any_strong = project
        .components
        .iter()
        .any(|c| c.kind == "cfd_domain" && P { comp: c, project, case }.int("fsi_iter").unwrap_or(1) > 1);
    let mut auto = 0.0;
    let mut explicit = vec![];
    for c in project.components.iter().filter(|c| c.kind == "cfd_domain") {
        let dp = P { comp: c, project, case };
        let dim3 = is_dim3(&dp.choice("dim"));
        let (Ok((_, size)), Ok(cells)) = (domain_bounds(project, case, c, dim3), dp.int("cells")) else { continue };
        let longest = if dim3 { size[0].max(size[1]).max(size[2]) } else { size[0].max(size[1]) };
        let dx = longest / cells.max(8) as f64;
        let n = |s: f64| (s / dx).round().max(4.0);
        let count = n(size[0]) * n(size[1]) * if dim3 { n(size[2]) } else { 1.0 };
        let copies = if any_strong { 2.0 } else { 1.0 };
        let (u_inf_peak, _) = domain_u_inf_peak(project, &dp, dim3);
        let mi = domain_mach_info(project, &dp, dim3, u_inf_peak);
        let auto_q27 =
            mi.use_compressible && dim3 && compressibility_is_auto(&dp.choice("compressibility")) && mi.ma_ref >= 1.20;
        let bytes = copies * count * domain_bytes_per_cell(&dp, dim3, mi.use_compressible, auto_q27);
        if !bytes.is_finite() {
            continue;
        }
        if let Ok(dev_ids) = parse_device_ids(&dp.text("devices"))
            && !dev_ids.is_empty()
        {
            let parsed_w = parse_device_weights(&dp.text("device_weights"), Some(dev_ids.len())).ok();
            for (id, share) in per_device_weight_shares(&dev_ids, parsed_w.as_ref()) {
                explicit.push((id, bytes * share));
            }
            continue;
        }
        match dp.int("device") {
            Ok(d) if d >= 0 => explicit.push((d, bytes)),
            _ => auto += bytes,
        }
    }
    (auto, explicit)
}

/// Device bytes per cell of the transported scalars of a domain (species and the passive temperature, with the
/// source map and the cell masses), 0 without them.
fn scalar_bytes(dp: &P) -> f64 {
    let mut names: Vec<String> =
        dp.text("species").split([',', ';', ' ']).map(|s| s.trim().to_uppercase()).filter(|s| !s.is_empty()).collect();
    if REACTIONS[1..].contains(&dp.choice("reaction").as_str()) {
        // the reactions transport their fuels, O2 and (at most) CO2 and H2O too
        names.extend(
            dp.text("r_fuels").split([',', ';', ' ']).map(|s| s.trim().to_uppercase()).filter(|s| !s.is_empty()),
        );
        names.extend(["O2", "CO2", "H2O"].map(String::from));
        names.sort();
        names.dedup();
    }
    let ns = names.len();
    let nt = usize::from(!dp.boolean("thermal") && dp.boolean("passive_t"));
    if ns + nt == 0 { 0.0 } else { (8 * (ns + nt) + 6) as f64 }
}

/// Whether the body interface of component `id` is wired to a shell part.
fn peers_are_shell(p: &Project, id: u32) -> bool {
    p.connections.iter().any(|x| {
        let other = if x.a.comp == id && x.a.interface == "body" {
            x.b.comp
        } else if x.b.comp == id && x.b.interface == "body" {
            x.a.comp
        } else {
            return false;
        };
        p.comp(other).is_some_and(|c| c.kind == "fe_shell")
    })
}

pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    let err =
        |out: &mut Vec<Issue>, c: u32, m: String| out.push(Issue { error: true, comp: Some(c), conn: None, msg: m });
    let warn =
        |out: &mut Vec<Issue>, c: u32, m: String| out.push(Issue { error: false, comp: Some(c), conn: None, msg: m });
    let comps: Vec<&crate::model::Component> = p.components.iter().filter(|c| is_cfd(&c.kind)).collect();
    if comps.is_empty() {
        return;
    }
    let wired = |id: u32, interface: &str| {
        p.connections
            .iter()
            .any(|c| (c.a.comp == id && c.a.interface == interface) || (c.b.comp == id && c.b.interface == interface))
    };
    // strong coupling (any domain): every lattice keeps a saved copy on the device
    let any_strong = comps
        .iter()
        .any(|c| c.kind == "cfd_domain" && P { comp: c, project: p, case: 0 }.int("fsi_iter").unwrap_or(1) > 1);
    let get = |c: &crate::model::Component, k: &str| -> String {
        match c.params.get(k) {
            Some(crate::model::Value::Choice(s)) | Some(crate::model::Value::Text(s)) => s.clone(),
            Some(crate::model::Value::Bool(b)) => b.to_string(),
            _ => match crate::library::def(&c.kind).and_then(|d| d.param(k)).map(|x| x.default.clone()) {
                Some(crate::model::Value::Choice(s)) | Some(crate::model::Value::Text(s)) => s,
                Some(crate::model::Value::Bool(b)) => b.to_string(),
                _ => String::new(),
            },
        }
    };
    for c in &comps {
        if c.kind == "cfd_domain" {
            let topopt_driven = crate::validate::analysis_map::is_wired_to_any_analysis(p, c.id);
            if p.study.kind != StudyKind::Transient && !topopt_driven {
                warn(out, c.id, "CFD runs in the Transient study only: the domain is ignored in this study".into());
            }
            let dim3 = is_dim3(&get(c, "dim"));
            let thermal = get(c, "thermal") == "true";
            let free_surface = get(c, "free_surface") == "true";
            let (dev_ids, devs_ok) = match parse_device_ids(&get(c, "devices")) {
                Ok(v) => (v, true),
                Err(e) => {
                    err(out, c.id, e);
                    (vec![], false)
                }
            };
            let expected_devs = devs_ok.then_some(if dev_ids.is_empty() { 1 } else { dev_ids.len() });
            let parsed_weights = match parse_device_weights(&get(c, "device_weights"), expected_devs) {
                Ok(w) => Some(w),
                Err(e) => {
                    err(out, c.id, e);
                    None
                }
            };
            if free_surface {
                if thermal {
                    err(
                        out,
                        c.id,
                        "'Free surface (VOF)' cannot be combined with 'Heat transfer and buoyancy' (thermal=1)".into(),
                    );
                }
                if get(c, "passive_t") == "true" {
                    err(out, c.id, "'Free surface (VOF)' cannot be combined with 'Passive temperature field'".into());
                }
                if !get(c, "species").trim().is_empty() {
                    err(out, c.id, "'Free surface (VOF)' cannot be combined with 'Transported species'".into());
                }
                if get(c, "reaction") != REACTIONS[0] {
                    err(out, c.id, "'Free surface (VOF)' cannot be combined with 'Reactions in the flow'".into());
                }
                if (P { comp: c, project: p, case: 0 }).int("fsi_iter").unwrap_or(1) > 1 {
                    err(out, c.id, "'Free surface (VOF)' cannot be combined with strong fluid–structure coupling ('Coupling iterations' > 1)".into());
                }
                if get(c, "fsi") == FSI_MODES[2] {
                    err(out, c.id, "'Free surface (VOF)' cannot be combined with 'Detailed for every object' (immersed boundary markers)".into());
                }
                let ca = (P { comp: c, project: p, case: 0 }).num("contact_angle").unwrap_or(90.0);
                if !(0.0..=180.0).contains(&ca) {
                    err(out, c.id, "VOF wall contact angle θ_w must lie in [0°, 180°]".into());
                }
            }
            let dp_chk = P { comp: c, project: p, case: 0 };
            if get(c, "rheology") == RHEOLOGIES[1] {
                let nu0 = dp_chk.num("nu_zero").unwrap_or(0.0);
                let nui = dp_chk.num("nu_inf").unwrap_or(0.0);
                let lam = dp_chk.num("cy_lambda").unwrap_or(-1.0);
                let n_cy = dp_chk.num("cy_n").unwrap_or(-1.0);
                let a_cy = dp_chk.num("cy_a").unwrap_or(0.0);
                if nu0 <= 0.0 || nui <= 0.0 || lam < 0.0 || n_cy < 0.0 || a_cy <= 0.0 {
                    err(out, c.id, "Carreau-Yasuda rheology requires ν₀ > 0, ν_∞ > 0, λ >= 0, n >= 0, a > 0".into());
                }
            }
            let freeze_t = dp_chk.num("frozen_flow_after").unwrap_or(0.0);
            if freeze_t < 0.0 {
                err(out, c.id, "'Freeze flow after time' must be >= 0".into());
            } else if freeze_t > 0.0 && free_surface {
                err(out, c.id, "frozen-flow acceleration cannot be combined with 'Free surface (VOF)'".into());
            } else if freeze_t > 0.0
                && !thermal
                && get(c, "passive_t") != "true"
                && get(c, "species").trim().is_empty()
                && get(c, "reaction") == REACTIONS[0]
            {
                warn(out, c.id, "'Freeze flow after time' > 0 without thermal, passive temperature, species, or reactions freezes all advancing fields".into());
            }
            let mhd_sigma = dp_chk.num("mhd_sigma").unwrap_or(0.0);
            let mhd_wall_c = dp_chk.num("mhd_wall_c").unwrap_or(-1.0);
            let mhd_b = dp_chk.vec3("mhd_b_vec").unwrap_or([0.0; 3]);
            if mhd_sigma < 0.0 {
                err(out, c.id, "MHD electrical conductivity σ must be >= 0".into());
            }
            if mhd_wall_c < 0.0 && (mhd_wall_c + 1.0).abs() > 1e-5 {
                err(out, c.id, "MHD wall conductance ratio c_w must be >= 0 (or −1 for fixed E)".into());
            }
            if free_surface && mhd_sigma > 0.0 && (norm(mhd_b) > 0.0 || wired(c.id, "mag")) {
                err(out, c.id, "MHD cannot be combined with 'Free surface (VOF)'".into());
            }
            if wired(c.id, "mag") {
                if mhd_sigma <= 0.0 {
                    warn(out, c.id, "'mag' interface is wired, but MHD electrical conductivity σ = 0 S/m: set mhd_sigma > 0 to activate Lorentz forcing".into());
                }
                if let Some(peer) = crate::cfd::defs::wired_peer_comp(p, c.id, "mag")
                    && !p.comp(peer).is_some_and(|mc| matches!(mc.kind.as_str(), "mag_domain_2d" | "mag_domain_axi" | "mag_domain_3d"))
                {
                    err(out, c.id, "'mag' interface must wire to the 'domain' interface of a 2D/3D Magnetic Domain".into());
                }
            }
            if !topopt_driven && helper::locate_lbm().is_none() {
                warn(
                    out,
                    c.id,
                    "the omp-lbm CFD helper is not installed (cargo build --release -p lbm --bin omp-lbm); the run will fail".into(),
                );
            } else if !topopt_driven && p.study.kind == StudyKind::Transient {
                match device_info_list() {
                    None => {}
                    Some(devs) if devs.is_empty() => warn(
                        out,
                        c.id,
                        "no compute device found: the CFD run will fail. Install a GPU driver (CUDA / Vulkan / Metal / DX12), or a CPU runtime (lavapipe / WARP); 'omp-cli cfd-devices' lists what omp-lbm finds".into(),
                    ),
                    Some(devs) => {
                        if !dev_ids.is_empty() {
                            let mut runtimes: Vec<&str> = Vec::new();
                            for &did in &dev_ids {
                                match devs.iter().find(|d| d.id == did) {
                                    Some(di) if !di.runtime.is_empty() => runtimes.push(di.runtime.as_str()),
                                    None => warn(out, c.id, format!("device id {did} in 'Devices' was not found in 'omp-cli cfd-devices'")),
                                    _ => {}
                                }
                            }
                            runtimes.sort_unstable();
                            runtimes.dedup();
                            if runtimes.len() > 1 {
                                err(out, c.id, format!("'Devices' mixes compute runtimes ({}): all sub-domains of a domain must use one runtime", runtimes.join(", ")));
                            }
                        }
                        // lattice memory: DDFs, density, velocity, flags and force field (+ temperature, free surface, scalars)
                        let dp = P { comp: c, project: p, case: 0 };
                        let (u_inf_peak_mem, _) = domain_u_inf_peak(p, &dp, dim3);
                        let mi_mem = domain_mach_info(p, &dp, dim3, u_inf_peak_mem);
                        let auto_q27 = mi_mem.use_compressible
                            && dim3
                            && compressibility_is_auto(&get(c, "compressibility"))
                            && mi_mem.ma_ref >= 1.20;
                        if let (Ok((_, size)), Ok(cells)) = (domain_bounds(p, 0, c, dim3), dp.int("cells")) {
                            let longest = if dim3 { size[0].max(size[1]).max(size[2]) } else { size[0].max(size[1]) };
                            let dx = longest / cells.max(8) as f64;
                            let n = |s: f64| (s / dx).round().max(4.0);
                            let count = n(size[0]) * n(size[1]) * if dim3 { n(size[2]) } else { 1.0 };
                            // strong coupling keeps a second copy of the lattice on the device
                            let copies = if any_strong { 2.0 } else { 1.0 };
                            let bytes =
                                copies * count * domain_bytes_per_cell(&dp, dim3, mi_mem.use_compressible, auto_q27);
                            if !dev_ids.is_empty() {
                                for (did, share) in per_device_weight_shares(&dev_ids, parsed_weights.as_ref()) {
                                    let per_dev = bytes * share;
                                    if let Some(d) = devs.iter().find(|d| d.id == did)
                                        && per_dev > 0.9 * d.mem_mb as f64 * 1048576.0
                                    {
                                        warn(
                                            out,
                                            c.id,
                                            format!(
                                                "the sub-domains on device {} ({}) need about {} MB of {} M cells total, more than its {} MB VRAM",
                                                d.id,
                                                d.name,
                                                fmt((per_dev / 1048576.0).round()),
                                                fmt(count / 1e6),
                                                d.mem_mb
                                            ),
                                        );
                                    }
                                }
                            } else {
                                let want = dp.int("device").unwrap_or(-1);
                                let dev = devs.iter().find(|d| d.id == want as i32).or_else(|| devs.iter().max_by_key(|d| d.mem_mb));
                                if let Some(d) = dev
                                    && bytes > 0.9 * d.mem_mb as f64 * 1048576.0
                                {
                                    warn(
                                        out,
                                        c.id,
                                        format!(
                                            "the lattice of {} M cells needs about {} MB, more than the {} MB of '{}': reduce 'Cells along the longest side' (memory grows with its cube in 3D) or the box size (strong coupling, 'Coupling iterations' > 1, doubles it)",
                                            fmt(count / 1e6),
                                            fmt((bytes / 1048576.0).round()),
                                            d.mem_mb,
                                            d.name
                                        ),
                                    );
                                }
                            }
                        }
                    }
                }
            }
            // the free stream against faces that do not let it through, and a free stream that reverses
            let dp = P { comp: c, project: p, case: 0 };
            let mut u_inf_peak = 0.0_f64;
            if let Ok(dir) = dp.vec3("dir") {
                let dir = if dim3 { unit(dir) } else { unit([dir[0], dir[1], 0.0]) };
                let u_inf = dp.func("u_inf");
                let ns = 400;
                let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                for i in 0..=ns {
                    let u = u_inf.eval(p.study.t_end * i as f64 / ns as f64);
                    lo = lo.min(u);
                    hi = hi.max(u);
                }
                u_inf_peak = lo.abs().max(hi.abs());
                if u_inf_peak > 1e-12 {
                    for (k, key, axis) in [(0, "bc_x", "x"), (1, "bc_y", "y"), (2, "bc_z", "z")] {
                        if (k == 2 && !dim3) || dir[k].abs() < 1e-6 {
                            continue;
                        }
                        if get(c, key) == BCS[2] || get(c, key) == BCS[4] {
                            let kind = if get(c, key) == BCS[2] { "no-slip" } else { "free-slip" };
                            warn(
                                out,
                                c.id,
                                format!(
                                    "the free-stream direction has a component along {axis} ({}) but the {axis} faces are {kind} walls: the flow cannot enter or leave through them and piles up against them. Use far-field faces along the flow, or a direction along the walls",
                                    fmt(dir[k])
                                ),
                            );
                        }
                    }
                    if lo < -1e-9 && hi > 1e-9 {
                        warn(
                            out,
                            c.id,
                            format!(
                                "the free-stream speed U∞(t) reverses (from {} to {} m/s): inflow and outflow faces swap and the wakes of the bodies sweep back over them. Bodies, and flexible parts clamped behind them, that were laid out for one flow direction can buckle or fold onto solids, which ends the run with a diverged lattice. The lattice is also sized by the largest |U∞| (reference speed)",
                                fmt(lo),
                                fmt(hi)
                            ),
                        );
                    }
                }
            }
            let comp_mode = get(c, "compressibility");
            let fluid_name = get(c, "fluid");
            let is_water = fluid_name == "Water (20 °C)";
            let is_non_newt = get(c, "rheology") == RHEOLOGIES[1];
            let gamma_raw = dp.num("gamma").unwrap_or(1.4);
            let p_amb_raw = dp.num("p_amb").unwrap_or(101_325.0);
            if !free_surface && !is_water && !(1.02..=1.67).contains(&gamma_raw) {
                err(
                    out,
                    c.id,
                    format!(
                        "specific heat ratio γ = {} must lie in [1.02, 1.67]",
                        fmt(gamma_raw)
                    ),
                );
            }
            if compressibility_is_forced_comp(&comp_mode) {
                if is_water {
                    err(
                        out,
                        c.id,
                        "compressible ideal-gas mode cannot be combined with 'Water (20 °C)' (select a gas preset or 'Custom')".into(),
                    );
                }
                if free_surface {
                    err(
                        out,
                        c.id,
                        "compressible ideal-gas mode cannot be combined with 'Free surface (VOF)'".into(),
                    );
                }
                if is_non_newt {
                    err(
                        out,
                        c.id,
                        "compressible ideal-gas mode cannot be combined with non-Newtonian Carreau-Yasuda rheology".into(),
                    );
                }
            }
            let members: Vec<&crate::model::Component> = p
                .components
                .iter()
                .filter(|m| is_cfd(&m.kind) && m.kind != "cfd_domain" && connected_domain(p, m.id).contains(&c.id))
                .collect();
            let bodies: Vec<&crate::model::Component> = members
                .iter()
                .copied()
                .filter(|m| m.kind == "cfd_body" && get(m, "source") != BODY_SOURCES[2])
                .collect();
            let u_ref_given = dp.num("u_ref").ok().filter(|v| *v > 0.0);
            let u_ref_est = u_ref_given.unwrap_or(u_inf_peak);
            let mi = domain_mach_info(p, &dp, dim3, u_inf_peak);
            if !dp.boolean("precise_walls") {
                warn(
                    out,
                    c.id,
                    "Precise walls are off: voxelized walls are a staircase (first order; about 3 % drag error at 20 cells per diameter)".into(),
                );
            }
            if !dp.boolean("regime_blend") {
                warn(
                    out,
                    c.id,
                    "Smooth speed-regime transition is off: the solver switches abruptly at Ma 0.30 and 2D lattices near tau = 1/2 are not stabilized".into(),
                );
            }
            if !dp.boolean("refine") {
                warn(
                    out,
                    c.id,
                    "Grid refinement is off: small objects and probes are resolved on the base cells only, so a finer resolution there needs a finer lattice everywhere".into(),
                );
            }
            // a channel (velocity inlet at one face, pressure outlet at the other) reflects sound at both ends: an impulsive
            // start excites its lowest acoustic mode, a quarter-wave resonator
            let channel: Vec<&str> = [("x", "bc_x"), ("y", "bc_y"), ("z", "bc_z")]
                .iter()
                .take(if dim3 { 3 } else { 2 })
                .filter(|(_, k)| dp.choice(k) == BCS[3])
                .map(|(a, _)| *a)
                .collect();
            if !channel.is_empty()
                && dp.num("t_ramp").is_ok_and(|v| v == 0.0)
                && u_inf_peak > 0.0
                && !(mi.use_compressible && mi.ma_ref >= 1.20)
            {
                warn(
                    out,
                    c.id,
                    format!(
                        "Startup ramp is off on a domain with an inlet / outlet channel along {}: the impulsive start excites the lowest acoustic mode of the channel, a quarter-wave resonator with the period 4·L/c_s (four acoustic transits, 4·√3 × cells along the axis × LBM Δt; the run log gives the ramp), and the flow rings for many periods. Set 'Startup ramp time' to −1 (automatic: two periods, eight transits, which leaves a few percent of the mode; a ramp of one period leaves about half) or to at least two periods, or average the outputs over a multiple of the period",
                        channel.join(", ")
                    ),
                );
            }
            // free-slip faces (symmetry planes) are not available with every lattice kind
            let slip: Vec<&str> = [("x", "bc_x"), ("y", "bc_y"), ("z", "bc_z")]
                .iter()
                .take(if dim3 { 3 } else { 2 })
                .filter(|(_, k)| dp.choice(k) == BCS[4])
                .map(|(a, _)| *a)
                .collect();
            if !slip.is_empty() {
                let faces = format!("the {} faces are '{}'", slip.join(", "), BCS[4]);
                if free_surface {
                    err(out, c.id, format!("{faces}, which the free-surface lattice does not support: set 'Free surface (VOF)' off, or the faces to '{}'", BCS[2]));
                }
                if mi.use_compressible {
                    err(out, c.id, format!("{faces}, which the compressible lattice does not support: set 'Compressibility' to incompressible, or the faces to '{}'", BCS[2]));
                }
                if dev_ids.len() > 1 {
                    err(out, c.id, format!("{faces}, which a lattice split over several devices does not support: set 'Devices (comma-separated ids, empty: single device)' to one device, or the faces to '{}'", BCS[2]));
                }
                for m in members.iter().filter(|m| m.kind == PARTICLES && get(m, "mode") != PARTICLE_MODES[2]) {
                    err(
                        out,
                        m.id,
                        format!("{} has free-slip faces, which lattice particle sets do not support: set the faces of the domain to something else, or remove the particle set", c.name),
                    );
                }
            }
            for (key, what) in [
                ("refine_target", "Refinement target (cells across an object)"),
                ("refine_margin", "Refinement box margin"),
                ("refine_budget", "Refinement budget"),
            ] {
                if dp.num(key).is_ok_and(|v| v < 0.0 || !v.is_finite()) {
                    err(out, c.id, format!("{what} must be a finite number, zero or more"));
                }
            }
            if !free_surface && !is_water && (mi.use_compressible || compressibility_is_forced_comp(&comp_mode)) && p_amb_raw <= 0.0 {
                err(out, c.id, "ambient static pressure p_amb must be > 0 Pa in compressible mode".into());
            } else if mi.use_compressible && fluid_name == "Custom" && p_amb_raw > 0.0 {
                if let Ok(rho_c) = dp.num("rho")
                    && rho_c > 0.0
                {
                    let p_eos = rho_c * mi.r_gas * mi.t0_k;
                    let rel_err = ((p_eos - p_amb_raw) / p_amb_raw).abs();
                    if rel_err > 0.01 {
                        warn(
                            out,
                            c.id,
                            format!(
                                "custom gas density ρ = {} kg/m³ gives ideal-gas EOS pressure ρ·R·T₀ = {} Pa vs. p_amb = {} Pa ({} % difference): p_eos = ρ·R·T₀ will be used for gauge pressure so it stays consistent with momentum exchange",
                                fmt(rho_c),
                                fmt(p_eos),
                                fmt(p_amb_raw),
                                fmt(100.0 * rel_err)
                            ),
                        );
                    }
                }
            }
            if (is_water || free_surface) && u_ref_est >= 50.0 {
                let rho_l = fluid_props(&fluid_name).map(|v| v[0]).or_else(|| dp.num("rho").ok()).unwrap_or(998.2);
                let q_dyn = 0.5 * rho_l * u_ref_est * u_ref_est;
                warn(
                    out,
                    c.id,
                    format!(
                        "high-speed liquid flow (U_ref = {} m/s, dynamic pressure ½ρU² ≈ {} MPa, liquid Ma ≈ {}): cavitation and water compressibility are not modeled by incompressible LBM",
                        fmt(u_ref_est),
                        fmt(q_dyn / 1e6),
                        fmt(u_ref_est / 1482.0)
                    ),
                );
            }
            if !is_water && !free_surface && !is_non_newt && mi.ma_ref >= 0.30 {
                if compressibility_is_forced_incomp(&comp_mode) {
                    warn(
                        out,
                        c.id,
                        format!(
                            "forced incompressible mode at Ma_ref = {} (c₀ = {} m/s): compressibility error grows as Ma² ≈ {} % and shocks, choking, and stagnation heating are omitted. Select '{}' or '{}'",
                            fmt(mi.ma_ref),
                            fmt(mi.c0),
                            fmt(100.0 * mi.ma_ref * mi.ma_ref),
                            COMPRESSIBILITY_MODES[0],
                            COMPRESSIBILITY_MODES[2]
                        ),
                    );
                }
                if get(c, "precision") == PRECISIONS[2] {
                    warn(
                        out,
                        c.id,
                        format!(
                            "precision 'FP16S' selected at Ma_ref = {}: shifted half-precision clamps near ±2.0 and cannot represent shock density jumps up to ~6×; FP32 is enforced automatically in compressible mode",
                            fmt(mi.ma_ref)
                        ),
                    );
                }
                if dim3 && get(c, "dim") == DIMS[1] && mi.ma_ref >= 0.70 {
                    warn(
                        out,
                        c.id,
                        format!(
                            "3D D3Q19 lattice at Ma_ref = {}: D3Q19 lacks the corner velocities (±1,±1,±1) needed for isotropic 3rd-order moments; recommend D3Q27 (Automatic mode upgrades D3Q19 to D3Q27 at Ma ≥ 1.20 when VRAM permits)",
                            fmt(mi.ma_ref)
                        ),
                    );
                }
                if mi.ma_ref >= 0.75 && mi.ma_ref < 1.20 && !bodies.is_empty() {
                    let dir_v = dp.vec3("dir").map(|d| if dim3 { unit(d) } else { unit([d[0], d[1], 0.0]) }).unwrap_or([1.0, 0.0, 0.0]);
                    let tight_lat = [(0, "bc_x", "x"), (1, "bc_y", "y"), (2, "bc_z", "z")]
                        .into_iter()
                        .filter(|&(k, key, _)| !(k == 2 && !dim3) && dir_v[k].abs() < 0.5 && get(c, key) != BCS[0])
                        .map(|(_, _, ax)| ax)
                        .collect::<Vec<_>>();
                    if !tight_lat.is_empty() {
                        warn(
                            out,
                            c.id,
                            format!(
                                "transonic flow (Ma_ref = {}) with non-far-field lateral boundaries ({}) around immersed bodies: blockage may cause tunnel choking and normal-shock reflection",
                                fmt(mi.ma_ref),
                                tight_lat.join(", ")
                            ),
                        );
                    }
                }
                if mi.ma_ref >= 1.20 && !bodies.is_empty() {
                    let dir_v = dp.vec3("dir").map(|d| if dim3 { unit(d) } else { unit([d[0], d[1], 0.0]) }).unwrap_or([1.0, 0.0, 0.0]);
                    let refl = [(0, "bc_x", "x"), (1, "bc_y", "y"), (2, "bc_z", "z")]
                        .into_iter()
                        .filter(|&(k, key, _)| !(k == 2 && !dim3) && dir_v[k].abs() > 0.25 && matches!(get(c, key).as_str(), b if b == BCS[1] || b == BCS[2]))
                        .map(|(_, _, ax)| ax)
                        .collect::<Vec<_>>();
                    if !refl.is_empty() {
                        warn(
                            out,
                            c.id,
                            format!(
                                "supersonic flow (Ma_ref = {}) with 'No-slip walls' or 'Periodic' on downstream axis ({}) and immersed bodies: bow shocks will reflect or wrap around; recommend '{}'",
                                fmt(mi.ma_ref),
                                refl.join(", "),
                                BCS[0]
                            ),
                        );
                    }
                }
                if mi.ma_ref >= 5.00 || mi.t0_stag_k >= 1000.0 {
                    warn(
                        out,
                        c.id,
                        format!(
                            "high-enthalpy / hypersonic flow (Ma_ref = {}, stagnation T₀,stag ≈ {} K): calorically perfect ideal gas (γ = const) omits real-gas vibrational excitation (> 800 K) and O₂/N₂ dissociation or radiation (> 2000 K)",
                            fmt(mi.ma_ref),
                            fmt(mi.t0_stag_k)
                        ),
                    );
                }
                if mi.ma_ref >= 3.00 {
                    let has_adiabatic = bodies.iter().any(|b| get(b, "heat") == HEAT_MODES[0]);
                    if has_adiabatic {
                        warn(
                            out,
                            c.id,
                            format!(
                                "high-Mach flow (Ma_ref = {}) with adiabatic immersed bodies: surface temperature approaches recovery temperature T_aw (use 'Forced convection correlation (local flow speed)' if wall heat-transfer coupling is needed)",
                                fmt(mi.ma_ref)
                            ),
                        );
                    }
                    if let (Ok((_, size)), Ok(cells)) = (domain_bounds(p, 0, c, dim3), dp.int("cells")) {
                        let longest = if dim3 { size[0].max(size[1]).max(size[2]) } else { size[0].max(size[1]) };
                        let dx = longest / cells.max(8) as f64;
                        let env0 = crate::geom::eval::case_env(&p.cases, 0);
                        for b in &bodies {
                            let mut min_dim = f64::INFINITY;
                            if let Some(gr) = &b.geom
                                && let Some(asset) = p.geometry(gr.asset_id)
                                && let Ok(prev) = crate::geom::eval::eval_preview(asset, &env0, Some(&p.geometries))
                            {
                                let pts = if !prev.verts.is_empty() { &prev.verts } else { &prev.edge_pts };
                                if !pts.is_empty() {
                                    let (mut blo, mut bhi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                                    for q in pts {
                                        for k in 0..3 {
                                            blo[k] = blo[k].min(q[k]);
                                            bhi[k] = bhi[k].max(q[k]);
                                        }
                                    }
                                    let nd = if dim3 { 3 } else { 2 };
                                    min_dim = (0..nd).map(|k| bhi[k] - blo[k]).fold(f64::INFINITY, f64::min);
                                }
                            } else {
                                for rb in mech_group_comps(p, b.id, "body").into_iter().filter(|x| x.kind == "body") {
                                    if let Some(gr) = &rb.geom
                                        && let Some(asset) = p.geometry(gr.asset_id)
                                        && let Ok(prev) = crate::geom::eval::eval_preview(asset, &env0, Some(&p.geometries))
                                    {
                                        let pts = if !prev.verts.is_empty() { &prev.verts } else { &prev.edge_pts };
                                        if !pts.is_empty() {
                                            let (mut blo, mut bhi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                                            for q in pts {
                                                for k in 0..3 {
                                                    blo[k] = blo[k].min(q[k]);
                                                    bhi[k] = bhi[k].max(q[k]);
                                                }
                                            }
                                            let nd = if dim3 { 3 } else { 2 };
                                            min_dim = min_dim.min((0..nd).map(|k| bhi[k] - blo[k]).fold(f64::INFINITY, f64::min));
                                        }
                                    }
                                }
                            }
                            if min_dim.is_finite() && min_dim > 0.0 && dx > 0.0 && min_dim / dx < 16.0 {
                                warn(
                                    out,
                                    b.id,
                                    format!(
                                        "coarse body resolution ({} cells across smallest dimension at Ma_ref = {}): thin shock-layer stand-off (δ/R ≈ 0.08–0.14) requires at least 16 cells across body thickness or diameter",
                                        fmt(min_dim / dx),
                                        fmt(mi.ma_ref)
                                    ),
                                );
                            }
                        }
                    }
                }
            }
            if p.study.kind == StudyKind::Transient {
                let u_lat_raw = dp.num("u_lat").unwrap_or(0.1);
                if !mi.use_compressible && u_lat_raw > 0.15 + 1e-12 {
                    let ma = u_lat_raw * 3.0_f64.sqrt();
                    warn(
                        out,
                        c.id,
                        format!(
                            "lattice velocity u_lat = {} (lattice Mach number ≈ {}) exceeds 0.15: incompressible LBM suffers artificial compressibility errors scaling as Ma² (and instability above ~0.25). Lower 'Lattice velocity of the reference speed' to ≤ 0.10–0.15",
                            fmt(u_lat_raw),
                            fmt(ma)
                        ),
                    );
                }
                let has_other_speed_src = members.iter().any(|m| matches!(m.kind.as_str(), "cfd_rotor" | "cfd_inlet"))
                    || (thermal && dp.boolean("buoyancy"));
                let u_ref_known =
                    u_ref_given.or_else(|| (!has_other_speed_src && u_inf_peak > 1e-12).then_some(u_inf_peak));
                if let (Some(u_ref), Ok((_, size)), Ok(cells)) =
                    (u_ref_known, domain_bounds(p, 0, c, dim3), dp.int("cells"))
                {
                    let longest = if dim3 { size[0].max(size[1]).max(size[2]) } else { size[0].max(size[1]) };
                    let dx = longest / cells.max(8) as f64;
                    let props = fluid_props(&dp.choice("fluid")).or_else(|| {
                        Some([
                            dp.num("rho").ok()?,
                            dp.num("nu").ok()?,
                            dp.num("k").ok()?,
                            dp.num("cp").ok()?,
                            dp.num("beta").ok()?,
                        ])
                    });
                    if let Some([rho, nu, k, cp, _]) = props
                        && rho > 0.0
                        && nu > 0.0
                        && dx > 0.0
                    {
                        let (u_lat, dt_lbm, theta0_lbm) = if mi.use_compressible {
                            let sc = comp_lattice_scaling(mi.gamma, mi.ma_ref, dim3, dx, mi.c0);
                            (sc.u_ref_lat, sc.dt, sc.theta0)
                        } else {
                            let ul = u_lat_raw.clamp(1e-4, 0.3);
                            (ul, ul * dx / u_ref, 1.0 / 3.0)
                        };
                        let nu_lat = nu * dt_lbm / (dx * dx);
                        let tau = if mi.use_compressible { nu_lat / theta0_lbm.max(1e-12) + 0.5 } else { 3.0 * nu_lat + 0.5 };
                        if !mi.use_compressible && tau > 1.2 {
                            warn(
                                out,
                                c.id,
                                format!(
                                    "lattice relaxation time τ = {} is large: single-relaxation-time bounce-back walls shift into the fluid and underestimate wall shear and drag (about −13 % at τ = 1.5); use a smaller lattice velocity (τ ≈ 0.93 is best)",
                                    fmt(tau)
                                ),
                            );
                        }
                        let subgrid = dp.choice("subgrid");
                        let stabilized = !dim3
                            && subgrid_model(
                                &subgrid,
                                dim3,
                                mi.use_compressible,
                                false,
                                dp.boolean("regime_blend"),
                                tau,
                                u_lat / nu_lat,
                            );
                        if subgrid == SUBGRID_MODES[2] && !mi.use_compressible && tau - 0.5 < TAU_FLOOR_2D {
                            warn(
                                out,
                                c.id,
                                format!(
                                    "Subgrid model is off and the relaxation time τ = {} is within 0.005 of 1/2 (cell Reynolds number {}): the lattice is unstable without the model; use Automatic or On, more cells or a smaller reference speed",
                                    fmt(tau),
                                    fmt(u_lat / nu_lat)
                                ),
                            );
                        }
                        if !mi.use_compressible && !dim3 && tau - 0.5 < 0.01 {
                            let what = if stabilized {
                                "the subgrid model is switched on as a numerical stabilizer (not a turbulence model); more cells or a smaller reference speed give a better resolved flow"
                            } else {
                                "the 2D lattice (no subgrid model) may oscillate or diverge; use more cells or a smaller reference speed"
                            };
                            warn(
                                out,
                                c.id,
                                format!(
                                    "lattice relaxation time τ = {} is close to 0.5 (cell Reynolds number {}): {what}",
                                    fmt(tau),
                                    fmt(u_lat / nu_lat)
                                ),
                            );
                        }
                        if !mi.use_compressible && !dim3 && thermal && k > 0.0 && cp > 0.0 {
                            let alpha_lat = (k / (rho * cp)) * dt_lbm / (dx * dx);
                            if 4.0 * alpha_lat < 0.005 {
                                warn(
                                    out,
                                    c.id,
                                    format!(
                                        "thermal relaxation time τ_T = {} is close to 0.5 (lattice thermal diffusivity {}, no subgrid model in 2D): the temperature field may oscillate or diverge; use more cells or a smaller reference speed",
                                        fmt(4.0 * alpha_lat + 0.5),
                                        fmt(alpha_lat)
                                    ),
                                );
                            }
                        }
                    }
                }
            }
            let n_sp = get(c, "species").split([',', ';', ' ']).filter(|s| !s.trim().is_empty()).count();
            if n_sp > 16 {
                err(out, c.id, format!("at most 16 transported species ({n_sp} listed)"));
            } else if n_sp > 0 {
                let mech = crate::gas::link::setup(p, 0).and_then(|s| crate::gas::thermo::load(&s.file, &s.phase));
                if let Ok(m) = mech {
                    for nm in get(c, "species").split([',', ';', ' ']).map(str::trim).filter(|s| !s.is_empty()) {
                        if m.index(nm).is_none() {
                            err(
                                out,
                                c.id,
                                format!(
                                    "transported species '{nm}' is not in the mechanism {} of the Gas Setup",
                                    m.file
                                ),
                            );
                        }
                    }
                }
            }
            // reactions in the flow: a fuel, O2 and the products in the mechanism, at most 16 species in all
            if REACTIONS[1..].contains(&get(c, "reaction").as_str()) {
                match crate::gas::link::setup(p, 0).and_then(|s| crate::gas::thermo::load(&s.file, &s.phase)) {
                    Ok(m) => {
                        let mut idx: Vec<usize> =
                            get(c, "species").split([',', ';', ' ']).filter_map(|n| m.index(n.trim())).collect();
                        match react::fuels(&m, &get(c, "r_fuels"), &idx).and_then(|f| react::species_needed(&m, &f)) {
                            Ok(need) => {
                                idx.extend(need.iter().filter_map(|n| m.index(n)));
                                idx.sort_unstable();
                                idx.dedup();
                                if idx.len() > 16 {
                                    err(
                                        out,
                                        c.id,
                                        format!(
                                            "the transported species and those of the reactions are {} species, at most 16 can be transported",
                                            idx.len()
                                        ),
                                    );
                                }
                            }
                            Err(e) => err(out, c.id, e),
                        }
                    }
                    Err(e) => err(out, c.id, format!("reactions in the flow need the mechanism of the Gas Setup: {e}")),
                }
                // without a temperature field the kinetics run at T0 (isothermal; the run log says so): a valid choice
            }
            if !p.connections.iter().any(|x| {
                (x.a.comp == c.id && x.a.interface == "objects") || (x.b.comp == c.id && x.b.interface == "objects")
            }) {
                warn(out, c.id, "no bodies, rotors or probes are wired to the objects interface".into());
            }
            let follow_bodies: Vec<&crate::model::Component> =
                mech_group_comps(p, c.id, "follow").into_iter().filter(|x| x.kind == "body").collect();
            if follow_bodies.len() > 1 {
                let names = follow_bodies.iter().map(|b| b.name.as_str()).collect::<Vec<_>>().join(", ");
                warn(
                    out,
                    c.id,
                    format!(
                        "multiple rigid bodies ({names}) are wired to 'follow': wiring them together rigidly welds them into one assembly"
                    ),
                );
            }
            continue;
        }
        let doms = connected_domain(p, c.id);
        match doms.as_slice() {
            [] => {
                err(out, c.id, "wire its domain interface to the objects interface of a CFD Fluid Domain".into());
                continue;
            }
            [_] => {
                if c.kind == INLET && connected_comp_ifaces(p, c.id, "domain").len() > 1 {
                    err(out, c.id, "wire 'domain' to a single opening face on one CFD Fluid Domain".into());
                }
            }
            _ => {
                if c.kind == INLET {
                    err(out, c.id, "wire 'domain' to a single opening face on one CFD Fluid Domain".into());
                } else {
                    err(out, c.id, "is wired to more than one CFD Fluid Domain".into());
                }
            }
        }
        let Some(d) = p.comp(doms[0]) else { continue };
        let dim3 = is_dim3(&get(d, "dim"));
        let domain_fs = get(d, "free_surface") == "true";
        match c.kind.as_str() {
            k if k == INLET => {
                let mp = P { comp: c, project: p, case: 0 };
                let wave = get(c, "mode") == INLET_MODES[1];
                if wave {
                    if !domain_fs {
                        err(out, c.id, format!("wave-maker mode needs 'Free surface (VOF)' enabled on {}", d.name));
                    }
                    if wired(c.id, "gas") {
                        err(out, c.id, "wave-maker inlet cannot connect its 'gas' interface".into());
                    }
                    if wired(c.id, "liquid") {
                        err(out, c.id, "wave-maker inlet cannot connect its 'liquid' interface".into());
                    }
                    let amp = mp.num("wave_amp").unwrap_or(0.0);
                    let period = mp.num("wave_period").unwrap_or(0.0);
                    let depth_m = mp.num("wave_depth").unwrap_or(0.0);
                    let gamma = mp.num("jonswap_gamma").unwrap_or(0.0);
                    let n_comp = mp.int("wave_components").unwrap_or(1);
                    if amp <= 0.0 || period <= 0.0 || depth_m < 0.0 || gamma < 0.0 || n_comp < 1 {
                        err(out, c.id, "wave maker requires wave_amp > 0, wave_period > 0, wave_depth >= 0, jonswap_gamma >= 0, wave_components >= 1".into());
                    }
                    if let Ok((center, size)) = domain_bounds(p, 0, d, dim3) {
                        let lo = sub(center, scale(size, 0.5));
                        if let Ok(sp) = inlet_spec(p, 0, d, c, lo, size, dim3)
                            && !dim3
                            && sp.fi >= 4
                        {
                            err(
                                out,
                                c.id,
                                "a 2D CFD domain has no z faces: put the wave maker on an x or y face".into(),
                            );
                        }
                    }
                } else {
                    if wired(c.id, "gas") && wired(c.id, "liquid") {
                        err(out, c.id, "connect either 'gas' or 'liquid' on a CFD Inlet, not both".into());
                    }
                    if mp.num("p_amb").unwrap_or(101_325.0) <= 0.0 {
                        err(out, c.id, "ambient pressure p_amb must be positive".into());
                    }
                    if domain_fs {
                        err(
                            out,
                            c.id,
                            format!(
                                "{} has 'Free surface (VOF)' enabled, which does not support mass inlets (select 'Wave maker' mode for VOF waves or use an SPH domain for liquid jets)",
                                d.name
                            ),
                        );
                    }
                    if let Ok((center, size)) = domain_bounds(p, 0, d, dim3) {
                        let lo = sub(center, scale(size, 0.5));
                        if let Ok(sp) = inlet_spec(p, 0, d, c, lo, size, dim3) {
                            if !dim3 && sp.fi >= 4 {
                                err(
                                    out,
                                    c.id,
                                    "a 2D CFD domain has no z faces: put the inlet on an x or y face".into(),
                                );
                            } else if get(d, ["bc_x", "bc_y", "bc_z"][sp.fi / 2]) != BCS[2] {
                                warn(
                                    out,
                                    c.id,
                                    format!(
                                        "the {} of {} is not a no-slip wall: part of the gas leaves through it at once (set that face to '{}')",
                                        sp.label, d.name, BCS[2]
                                    ),
                                );
                            }
                        }
                    }
                    if get(d, "thermal") != "true" && get(d, "passive_t") != "true" {
                        warn(
                            out,
                            c.id,
                            format!(
                                "{} carries no temperature field: the enthalpy of the gas is not carried (switch on 'Heat transfer and buoyancy' or 'Passive temperature field')",
                                d.name
                            ),
                        );
                    }
                }
            }
            "cfd_rotor" if !dim3 => err(out, c.id, "a rotor needs a 3D CFD domain".into()),
            "cfd_rotor" => {
                if (P { comp: c, project: p, case: 0 }).num("refine_travel").is_ok_and(|v| !v.is_finite()) {
                    err(out, c.id, "Refinement travel must be a finite number (−1: automatic)".into());
                }
                if domain_fs {
                    err(
                        out,
                        c.id,
                        format!("{} has 'Free surface (VOF)' enabled, which does not support rotors", d.name),
                    );
                }
                let mount_bodies: Vec<&crate::model::Component> =
                    mech_group_comps(p, c.id, "mount").into_iter().filter(|x| x.kind == "body").collect();
                if mount_bodies.len() > 1 {
                    let names = mount_bodies.iter().map(|b| b.name.as_str()).collect::<Vec<_>>().join(", ");
                    warn(
                        out,
                        c.id,
                        format!(
                            "multiple rigid bodies ({names}) are wired to 'mount': wiring them together rigidly welds them into one assembly"
                        ),
                    );
                }
                // re-voxelized (staircase) blades: meaningless loads on coarse lattices (the propeller example with 30 cells
                // across the diameter: torque ≈ 20× the actuator-disk / blade-element value)
                if get(c, "model") == ROTOR_MODELS[1] && get(d, "fsi") != FSI_MODES[2] {
                    let (dp, mp) = (P { comp: d, project: p, case: 0 }, P { comp: c, project: p, case: 0 });
                    if let (Ok((_, size)), Ok(cells), Ok(dia), Ok(cr), Ok(ct)) = (
                        domain_bounds(p, 0, d, dim3),
                        dp.int("cells"),
                        mp.num("diameter"),
                        mp.num("chord_root"),
                        mp.num("chord_tip"),
                    ) {
                        let longest = size[0].max(size[1]).max(size[2]);
                        let dx = longest / cells.max(8) as f64;
                        let (nd, nc) = (dia / dx, cr.min(ct) / dx);
                        let k = (100.0 / nd).max(10.0 / nc);
                        if k > 1.0 {
                            let need = (cells.max(8) as f64 * k).ceil();
                            let n = |s: f64| (s / longest * need).round().max(4.0);
                            let mb = n(size[0]) * n(size[1]) * n(size[2]) * 67.0 / 1048576.0;
                            warn(
                                out,
                                c.id,
                                format!(
                                    "resolved (re-voxelized) blades with {} cells across the diameter and {} across the chord: the staircase blades are far too thick and their loads meaningless (with 30 cells across, the torque came out ≈ 20 times the blade-element value). They need ≥ 100 cells across the diameter and ≥ 10 across the chord: ≥ {} cells along the longest side of the box (≈ {} MB, about {} times the run time, which grows with the 4th power of the cells). Use the actuator disk (coarse lattices: thrust, torque and slipstream from blade element theory) or the immersed-boundary blades (≥ 4–8 cells across the chord, no thickening of thin blades) instead",
                                    fmt(nd),
                                    fmt(nc),
                                    need,
                                    fmt(mb.round()),
                                    fmt(k.powi(4).round())
                                ),
                            );
                        }
                    }
                }
            }
            "cfd_probe" if get(c, "mode") == PROBE_MODES[1] => {
                let mp = P { comp: c, project: p, case: 0 };
                if !dim3 {
                    err(out, c.id, format!("the FW-H surface needs a 3D domain ({} is 2D)", d.name));
                }
                if wired(d.id, "follow") {
                    err(out, c.id, format!("the FW-H surface needs a fixed box: {} follows a body", d.name));
                }
                let radius = mp.num("fwh_radius").unwrap_or(0.0);
                if !(radius > 0.0) {
                    err(out, c.id, "the FW-H surface radius must be positive".into());
                }
                let pos = mp.vec3("pos").unwrap_or([0.0; 3]);
                match crate::cfd::post::parse_observers(&mp.text("fwh_observers")) {
                    Err(e) => err(out, c.id, format!("FW-H observers: {e}")),
                    Ok(obs) => {
                        for (i, x) in obs.iter().enumerate() {
                            if norm(sub(*x, pos)) <= 1.05 * radius {
                                err(
                                    out,
                                    c.id,
                                    format!(
                                        "FW-H observer {} lies inside the surface (radius {} m about the position)",
                                        i + 1,
                                        fmt(radius)
                                    ),
                                );
                            }
                        }
                    }
                }
                if let (Ok((ctr, size)), Ok(cells)) =
                    (domain_bounds(p, 0, d, dim3), P { comp: d, project: p, case: 0 }.int("cells"))
                {
                    let longest = size[0].max(size[1]).max(size[2]);
                    let dx = longest / cells.max(8) as f64;
                    for a in 0..3 {
                        if pos[a] - radius < ctr[a] - 0.5 * size[a] + 3.0 * dx
                            || pos[a] + radius > ctr[a] + 0.5 * size[a] - 3.0 * dx
                        {
                            err(
                                out,
                                c.id,
                                format!(
                                    "the FW-H surface must lie inside the box of {}, at least 3 cells from its faces",
                                    d.name
                                ),
                            );
                            break;
                        }
                    }
                }
                if mp.int("fwh_panels").unwrap_or(8) < 4 {
                    warn(out, c.id, "fewer than 4 panels along the meridian: the surface is clamped to 4".into());
                }
                let dp_fwh = P { comp: d, project: p, case: 0 };
                let (u_inf_peak_fwh, _) = domain_u_inf_peak(p, &dp_fwh, dim3);
                let mi_fwh = domain_mach_info(p, &dp_fwh, dim3, u_inf_peak_fwh);
                if mi_fwh.ma_ref >= 0.30 {
                    warn(
                        out,
                        c.id,
                        format!(
                            "{} is at Ma_ref = {}: quiescent Farassat 1A FW-H omits convective Doppler amplification (1 − M_r)⁻¹ and off-body shock quadrupole sources; far-field noise levels will be significantly inaccurate",
                            d.name,
                            fmt(mi_fwh.ma_ref)
                        ),
                    );
                } else if u_inf_peak_fwh > 1e-9 {
                    warn(
                        out,
                        c.id,
                        format!(
                            "{} has a free stream: the FW-H formulation assumes a medium at rest (the mean flux through the surface is removed, the convection of the sound is not modelled): use it at low Mach numbers",
                            d.name
                        ),
                    );
                }
                if mp.num("fwh_c0").unwrap_or(0.0) < 0.0 {
                    err(out, c.id, "the FW-H speed of sound must not be negative (0: lattice)".into());
                }
                if mp.num("tau").unwrap_or(0.0) <= 0.0 {
                    warn(out, c.id, "'Mean-pressure time constant' is 0: the steady and hydrostatic part of the surface data radiates (set it to several periods of the lowest frequency)".into());
                }
            }
            "cfd_body" => {
                if (P { comp: c, project: p, case: 0 }).num("refine_travel").is_ok_and(|v| !v.is_finite()) {
                    err(out, c.id, "Refinement travel must be a finite number (−1: automatic)".into());
                }
                if get(c, "vof_loads") == "true" {
                    if !domain_fs {
                        err(
                            out,
                            c.id,
                            format!("'VOF wall pressure → FE loads' needs 'Free surface (VOF)' on {}", d.name),
                        );
                    }
                    if !wired(c.id, "body") {
                        err(
                            out,
                            c.id,
                            "'VOF wall pressure → FE loads' needs an FE solid wired to the 'body' interface".into(),
                        );
                    }
                    if !dim3 {
                        err(out, c.id, "'VOF wall pressure → FE loads' needs a 3D domain".into());
                    }
                    if detailed(&get(d, "fsi"), get(c, "coupling") == COUPLINGS[1]) {
                        err(out, c.id, "'VOF wall pressure → FE loads' replaces the loads of the simplified coupling: set the coupling to 'Simplified' (also in the domain's 'Fluid–structure coupling')".into());
                    }
                }
                if get(c, "source") == BODY_SOURCES[2] {
                    let mp = P { comp: c, project: p, case: 0 };
                    if let Ok(sz) = mp.vec3("porous_size")
                        && (sz[0] <= 0.0 || sz[1] <= 0.0 || (dim3 && sz[2] <= 0.0))
                    {
                        err(out, c.id, "porous / fan blockage size must be positive along every active axis".into());
                    }
                    if mp.num("porous_k").unwrap_or(0.0) < 0.0
                        || mp.num("forchheimer_c2").unwrap_or(0.0) < 0.0
                        || mp.num("fan_slope").unwrap_or(0.0) < 0.0
                    {
                        err(out, c.id, "porous K, forchheimer_c2, and fan_slope must be >= 0".into());
                    }
                    let mut ignored = Vec::new();
                    if wired(c.id, "body") {
                        ignored.push("'body'");
                    }
                    if wired(c.id, "heat") {
                        ignored.push("'heat'");
                    }
                    if c.geom.is_some() {
                        ignored.push("bound Geometry Asset");
                    }
                    if !ignored.is_empty() {
                        warn(
                            out,
                            c.id,
                            format!(
                                "{} {} ignored while 'Geometry from' is '{}' (the blockage uses only its own box position and size)",
                                ignored.join(", "),
                                if ignored.len() == 1 { "is" } else { "are" },
                                BODY_SOURCES[2]
                            ),
                        );
                    }
                    continue;
                }
                let use_own =
                    get(c, "source") == BODY_SOURCES[1] || (!c.params.contains_key("source") && c.geom.is_some());
                if !use_own && !wired(c.id, "body") {
                    err(out, c.id, "'Wired body' needs a rigid body or FE part wired to the 'body' interface".into());
                }
                if !use_own && c.geom.is_some() {
                    warn(
                        out,
                        c.id,
                        "a Geometry Asset is bound to this component, but 'Geometry from' is 'Wired body' — the bound asset is ignored (switch 'Geometry from' to 'Geometry asset' to use it, or unbind it)".into(),
                    );
                }
                if use_own && c.geom.is_none() {
                    err(out, c.id, "'Geometry asset' needs a Geometry Asset bound to this component".into());
                }
                if get(c, "heat") == HEAT_MODES[2] && get(d, "thermal") != "true" {
                    err(
                        out,
                        c.id,
                        format!("resolved heat transfer needs 'Heat transfer and buoyancy' on in {}", d.name),
                    );
                }
                if get(c, "heat") == HEAT_MODES[0] && wired(c.id, "heat") {
                    warn(out, c.id, "the heat interface is wired but heat transfer is 'Adiabatic'".into());
                }
                if get(c, "heat") == HEAT_MODES[1] && get(d, "thermal") != "true" && get(d, "passive_t") != "true" {
                    warn(
                        out,
                        c.id,
                        format!(
                            "the heat of {} leaves with the free stream at the fluid temperature T0 of {}: its fluid has no temperature field, so the fluid stays at T0 and bodies downstream see no warming; switch on 'Heat transfer and buoyancy' or 'Passive temperature field' there",
                            c.name, d.name
                        ),
                    );
                }
                // a fixed geometry (body unwired, box not following a body) that reaches out of the box
                if !wired(c.id, "body")
                    && !wired(d.id, "follow")
                    && let Some(gr) = &c.geom
                    && let Some(asset) = p.geometry(gr.asset_id)
                    && let Ok((center, size)) = domain_bounds(p, 0, d, dim3)
                {
                    let env0 = crate::geom::eval::case_env(&p.cases, 0);
                    if let Ok(prev) = crate::geom::eval::eval_preview(asset, &env0, Some(&p.geometries)) {
                        let pts = if !prev.verts.is_empty() { &prev.verts } else { &prev.edge_pts };
                        if !pts.is_empty() {
                            let mut blo = [f64::INFINITY; 3];
                            let mut bhi = [f64::NEG_INFINITY; 3];
                            for q in pts {
                                for k in 0..3 {
                                    blo[k] = blo[k].min(q[k]);
                                    bhi[k] = bhi[k].max(q[k]);
                                }
                            }
                            let nd = if dim3 { 3 } else { 2 };
                            let over = (0..nd)
                                .map(|k| {
                                    (bhi[k] - (center[k] + 0.5 * size[k])).max((center[k] - 0.5 * size[k]) - blo[k])
                                })
                                .fold(0.0f64, f64::max);
                            if over > 1e-9 {
                                warn(
                                    out,
                                    c.id,
                                    format!(
                                        "the shape reaches {} m out of the box of {}: the part outside is cut off; on a far-field face the body stays solid up to the face, a wall stays a wall, and the force counts only the cells inside the box (not those in the face layers)",
                                        fmt(over),
                                        d.name
                                    ),
                                );
                            }
                        }
                    }
                }
                let det = detailed(&get(d, "fsi"), get(c, "coupling") == COUPLINGS[1]);
                if domain_fs && det {
                    err(
                        out,
                        c.id,
                        format!(
                            "{} has 'Free surface (VOF)' enabled, which does not support the detailed immersed-boundary coupling",
                            d.name
                        ),
                    );
                }
                if det && get(c, "wall_model") == "true" && peers_are_shell(p, c.id) {
                    warn(
                        out,
                        c.id,
                        "the log-law wall model needs a closed surface: it is not applied to shells".into(),
                    );
                }
                if det && get(c, "heat") == HEAT_MODES[2] {
                    err(out, c.id, "resolved heat transfer needs the simplified coupling (a voxelized wall): use the convection correlation with the detailed coupling".into());
                }
                // rigid bodies and flexible FE parts attached to the 'body' interface
                let peers = mech_group_comps(p, c.id, "body");
                let rigid_bodies: Vec<&crate::model::Component> =
                    peers.iter().copied().filter(|x| x.kind == "body").collect();
                let fe_parts: Vec<&crate::model::Component> = peers
                    .iter()
                    .copied()
                    .filter(|x| matches!(x.kind.as_str(), "fe_line" | "fe_shell" | "fe_solid"))
                    .collect();
                if rigid_bodies.len() > 1 {
                    let names = rigid_bodies.iter().map(|b| b.name.as_str()).collect::<Vec<_>>().join(", ");
                    warn(
                        out,
                        c.id,
                        format!(
                            "more than one rigid body ({names}) is directly attached to 'body': there is no way to select a single body's geometry — they are rigidly welded together into one assembly and their geometries are combined in the fluid. If they should move separately or only one should interact with the flow, connect them with a Fixed Joint and wire only the fluid-facing rigid body to 'body'"
                        ),
                    );
                }
                if fe_parts.len() > 1 {
                    let fnames = fe_parts.iter().map(|f| f.name.as_str()).collect::<Vec<_>>().join(", ");
                    err(
                        out,
                        c.id,
                        format!(
                            "more than one FE part ({fnames}) is attached to 'body': a CFD Immersed Body couples to a single FE part (use one CFD Immersed Body per FE part)"
                        ),
                    );
                }
                if !rigid_bodies.is_empty() && !fe_parts.is_empty() {
                    let rnames = rigid_bodies.iter().map(|b| b.name.as_str()).collect::<Vec<_>>().join(", ");
                    let fnames = fe_parts.iter().map(|f| f.name.as_str()).collect::<Vec<_>>().join(", ");
                    warn(
                        out,
                        c.id,
                        format!(
                            "both rigid bodies ({rnames}) and FE parts ({fnames}) are attached to 'body': they are rigidly welded together and the FE surface takes precedence over the rigid body geometry in the flow"
                        ),
                    );
                }
                for fe in fe_parts {
                    // under VOF a flexible part is loaded only through 'VOF wall pressure → FE loads' (an FE solid, checked above)
                    if domain_fs && !(get(c, "vof_loads") == "true" && fe.kind == "fe_solid") {
                        err(
                            out,
                            c.id,
                            format!(
                                "{} has 'Free surface (VOF)' enabled, which does not support flexible FE parts ({}) unless 'VOF wall pressure → FE loads' is on for an FE solid",
                                d.name, fe.name
                            ),
                        );
                    }
                    if !dim3 && matches!(fe.kind.as_str(), "fe_shell" | "fe_solid") {
                        warn(
                            out,
                            c.id,
                            format!(
                                "2D CFD domain: {} is coupled through its cross-section with the plane z = box center z (it must cross that plane)",
                                fe.name
                            ),
                        );
                    }
                    if fe.kind == "fe_solid" && get(fe, "physics") != crate::comp_types::PHYSICS_3D[0] {
                        err(
                            out,
                            c.id,
                            format!("{}: CFD fluid loads need the 'Elastic (corotational / ANCF)' physics", fe.name),
                        );
                    }
                    if get(c, "source") == BODY_SOURCES[1] {
                        warn(
                            out,
                            c.id,
                            format!("the geometry is the surface of {} ('Geometry asset' is ignored)", fe.name),
                        );
                    }
                    // 'VOF wall pressure → FE loads' needs the simplified coupling and already gives element-wise loads
                    if !det && get(c, "vof_loads") != "true" {
                        warn(
                            out,
                            c.id,
                            format!(
                                "{} is coupled with the simplified coupling (rigid voxelized shape, resultant loads): choose the detailed coupling for element-wise fluid loads",
                                fe.name
                            ),
                        );
                    }
                }
            }
            k if k == LIQUID => {
                if !domain_fs {
                    err(out, c.id, format!("{} does not have 'Free surface (VOF)' switched on", d.name));
                }
                let mp = P { comp: c, project: p, case: 0 };
                let src = get(c, "source");
                if src == LIQUID_SOURCES[0] {
                    if let Ok(sz) = mp.vec3("size")
                        && (sz[0] <= 0.0 || sz[1] <= 0.0 || (dim3 && sz[2] <= 0.0))
                    {
                        err(out, c.id, "liquid box size must be positive along every active axis".into());
                    }
                } else if src == LIQUID_SOURCES[1] {
                    if mp.num("radius").unwrap_or(0.0) <= 0.0 {
                        err(out, c.id, "liquid sphere / circle radius must be positive".into());
                    }
                } else if c.geom.is_none() {
                    err(out, c.id, "'Geometry asset' needs a Geometry Asset bound to this component".into());
                }
            }
            k if k == PARTICLES => {
                let mp = P { comp: c, project: p, case: 0 };
                let coupled = get(c, "mode") == PARTICLE_MODES[1];
                if get(c, "mode") == PARTICLE_MODES[2] {
                    if wired(d.id, "follow") {
                        err(out, c.id, format!("droplets need a fixed box: {} follows a body", d.name));
                    }
                    if get(c, "erosion") == EROSION_MODES[1] {
                        let face = FACES.iter().position(|f| *f == get(c, "erosion_wall")).unwrap_or(2);
                        if !dim3 && face >= 4 {
                            err(
                                out,
                                c.id,
                                "a 2D domain has no z faces: choose an x or y face as the eroding wall".into(),
                            );
                        }
                        for key in ["flow_stress", "fin_psi", "fin_k"] {
                            if mp.num(key).unwrap_or(0.0) <= 0.0 {
                                err(out, c.id, format!("the Finnie parameter '{key}' must be positive"));
                            }
                        }
                    }
                    if get(c, "evaporation") != EVAP_MODES[0] {
                        if domain_fs && get(c, "spray_two_way") == "true" {
                            err(
                                out,
                                c.id,
                                format!(
                                    "two-way evaporating droplets need a single-phase domain: {} has 'Free surface (VOF)' enabled",
                                    d.name
                                ),
                            );
                        }
                        for key in ["h_lv", "m_vap", "t_boil", "d_vap", "p_gas", "t_drop"] {
                            if mp.num(key).unwrap_or(0.0) <= 0.0 {
                                err(out, c.id, format!("the evaporation parameter '{key}' must be positive"));
                            }
                        }
                        let t_d = mp.num("t_drop").unwrap_or(300.0);
                        let t_b = mp.num("t_boil").unwrap_or(373.15);
                        if t_d >= t_b {
                            warn(
                                out,
                                c.id,
                                format!(
                                    "the droplet temperature {} K is not below the boiling temperature {} K: the saturation pressure exceeds the reference pressure",
                                    fmt(t_d),
                                    fmt(t_b)
                                ),
                            );
                        }
                        if get(d, "thermal") != "true" && get(d, "passive_t") != "true" {
                            warn(
                                out,
                                c.id,
                                format!(
                                    "{} has no temperature field: the gas stays at its T0 for the evaporation",
                                    d.name
                                ),
                            );
                        }
                    }
                    if mp.num("weight").unwrap_or(1.0) < 0.0 {
                        err(out, c.id, "droplets per parcel must not be negative".into());
                    }
                }
                if mp.int("count").unwrap_or(0) <= 0 {
                    err(out, c.id, "particle count must be positive".into());
                }
                if mp.num("rho_p").unwrap_or(0.0) <= 0.0 {
                    err(out, c.id, "particle density ρ_p must be positive".into());
                }
                let d_phys = mp.num("diameter").unwrap_or(0.0);
                if d_phys <= 0.0 {
                    err(out, c.id, "particle diameter must be positive".into());
                }
                let rest = mp.num("restitution").unwrap_or(0.8);
                if !(0.0..=1.0).contains(&rest) {
                    err(out, c.id, "wall restitution e must lie in [0, 1]".into());
                }
                if mp.int("stride").unwrap_or(1) < 1 {
                    err(out, c.id, "output decimation stride must be >= 1".into());
                }
                let reg = get(c, "region");
                if reg == PARTICLE_REGIONS[0] {
                    if let Ok(sz) = mp.vec3("size")
                        && (sz[0] < 0.0 || sz[1] < 0.0 || (dim3 && sz[2] < 0.0))
                    {
                        err(out, c.id, "particle box size must be non-negative".into());
                    }
                } else if reg == PARTICLE_REGIONS[2] && c.geom.is_none() {
                    err(out, c.id, "'Geometry asset' needs a Geometry Asset bound to this component".into());
                }
                if coupled {
                    let dp = P { comp: d, project: p, case: 0 };
                    if d_phys > 0.0
                        && let (Ok((_, size)), Ok(cells)) = (domain_bounds(p, 0, d, dim3), dp.int("cells"))
                    {
                        let longest = if dim3 { size[0].max(size[1]).max(size[2]) } else { size[0].max(size[1]) };
                        let dx = longest / cells.max(8) as f64;
                        if dx > 0.0 && d_phys / dx > 0.5 {
                            warn(
                                out,
                                c.id,
                                format!(
                                    "particle diameter ({} m = {} cells) exceeds 0.5 cells: point-particle Schiller–Naumann drag accuracy degrades; consider 'CFD Immersed Body' for resolved particles",
                                    fmt(d_phys),
                                    fmt(d_phys / dx)
                                ),
                            );
                        }
                    }
                    if !domain_fs && get(d, "thermal") != "true" && get(d, "gravity") == "true" {
                        let g_dom = p.study.gravity;
                        if norm(g_dom) > 0.0 && !gravity_confined(&dp, dim3, g_dom) {
                            warn(
                                out,
                                c.id,
                                format!(
                                    "{} has gravity along an open or periodic face: two-way coupled particle weight/buoyancy is suppressed so the open domain does not drain (set 'No-slip walls' along the gravity axis, or disable gravity)",
                                    d.name
                                ),
                            );
                        }
                    }
                }
                if wired(c.id, "electro") {
                    if get(c, "dep") != "true" {
                        warn(out, c.id, "'electro' interface is wired, but 'Dielectrophoresis (DEP)' is disabled on this particle set".into());
                    }
                    if let Some(peer) = crate::cfd::defs::wired_peer_comp(p, c.id, "electro")
                        && !p.comp(peer).is_some_and(|fc| {
                            fc.kind == "fe_solid"
                                && fc.params.get("physics").is_some_and(|v| match v {
                                    crate::model::Value::Choice(s) | crate::model::Value::Text(s) => {
                                        s.contains("electro")
                                    }
                                    _ => false,
                                })
                        })
                    {
                        err(out, c.id, "'electro' interface must wire to an electrostatic FE Solid Part".into());
                    }
                }
                if get(c, "dep") == "true" {
                    if get(c, "mode") == PARTICLE_MODES[2] {
                        err(out, c.id, "dielectrophoresis (DEP) is supported on Passive or Two-way coupled particles, not Droplets".into());
                    }
                    if mp.num("dep_eps_r_m").unwrap_or(0.0) <= 0.0 {
                        err(out, c.id, "DEP medium relative permittivity ε_r,m must be positive".into());
                    }
                    if get(c, "dep_cm_mode") == DEP_CM_MODES[1] {
                        if mp.num("dep_sigma_m").unwrap_or(-1.0) < 0.0
                            || mp.num("dep_eps_r_p").unwrap_or(0.0) <= 0.0
                            || mp.num("dep_sigma_p").unwrap_or(-1.0) < 0.0
                            || mp.num("dep_freq").unwrap_or(0.0) <= 0.0
                        {
                            err(
                                out,
                                c.id,
                                "DEP Clausius–Mossotti model requires ε_r > 0, σ >= 0, and frequency f > 0".into(),
                            );
                        }
                    }
                }
            }
            _ => {}
        }
    }
    // Chrono DEM particle clouds optionally wired to a CFD Fluid Domain (unwired DEM-only clouds are valid)
    for c in p.components.iter().filter(|c| c.kind == "particle_cloud") {
        let doms = connected_domain(p, c.id);
        if doms.is_empty() {
            continue;
        }
        if doms.len() > 1 {
            err(out, c.id, "is wired to more than one CFD Fluid Domain".into());
        }
        if let Some(d) = p.comp(doms[0]) {
            if !is_dim3(&get(d, "dim")) {
                err(out, c.id, "Particle Cloud is 3D and requires a 3D CFD Fluid Domain".into());
            }
            if any_strong {
                err(
                    out,
                    c.id,
                    "the strong fluid–structure coupling ('Coupling iterations' > 1 in a CFD domain) does not support CFD-coupled Particle Clouds yet: set 'Coupling iterations' to 1 in every CFD domain".into(),
                );
            }
        }
    }
    // strong fluid–structure coupling (Aitken / IQN-ILS sub-iterations): one sub-iteration loop runs every CFD domain of
    // the model, so what it does not support yet is an error anywhere once a domain asks for it
    if any_strong {
        let no = "the strong fluid–structure coupling ('Coupling iterations' > 1 in a CFD domain) does not support";
        let fix = "set 'Coupling iterations' to 1 in every CFD domain";
        for c in &comps {
            match c.kind.as_str() {
                "cfd_domain" => {
                    if wired(c.id, "follow") {
                        err(out, c.id, format!("{no} a box that follows a body yet: {fix}"));
                    }
                    let passive = get(c, "passive_t") == "true" && get(c, "thermal") != "true";
                    if !get(c, "species").trim().is_empty() || passive || get(c, "reaction") != REACTIONS[0] {
                        err(
                            out,
                            c.id,
                            format!("{no} transported species, a passive temperature or reactions yet: {fix}"),
                        );
                    }
                }
                k if k == INLET => err(out, c.id, format!("{no} inlets yet: {fix}")),
                "cfd_rotor" => err(out, c.id, format!("{no} rotors yet: {fix}")),
                "cfd_probe" if get(c, "mode") == PROBE_MODES[1] => {
                    err(out, c.id, format!("{no} an FW-H surface yet: {fix}"))
                }
                k if k == PARTICLES && get(c, "mode") == PARTICLE_MODES[2] => {
                    err(out, c.id, format!("{no} droplets yet: {fix}"))
                }
                "cfd_body" => {
                    if get(c, "vof_loads") == "true" {
                        err(out, c.id, format!("{no} 'VOF wall pressure → FE loads' yet: {fix}"));
                    }
                    if get(c, "heat") != HEAT_MODES[0] {
                        err(
                            out,
                            c.id,
                            format!("{no} heat transfer of bodies yet: set 'Heat transfer' to 'Adiabatic' or {fix}"),
                        );
                    }
                    let det = connected_domain(p, c.id)
                        .first()
                        .and_then(|d| p.comp(*d))
                        .is_some_and(|d| detailed(&get(d, "fsi"), get(c, "coupling") == COUPLINGS[1]));
                    if wired(c.id, "body") && !det {
                        err(
                            out,
                            c.id,
                            format!(
                                "{no} the simplified coupling of a body or FE part (a re-voxelized solid): choose the detailed coupling (here or with the domain's 'Fluid–structure coupling'), or {fix}"
                            ),
                        );
                    }
                }
                _ => {}
            }
        }
    }
}
