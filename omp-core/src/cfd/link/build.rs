use super::coupling_math::{
    CELL_RE_RESOLVED, auto_ramp, MachRegimeInfo, RegimeSpeed, comp_lattice_scaling, compressible_kernel, helper_init_viscosity,
    nearest_regime_switch, regime_switch_close, regime_switch_sides, resolve_init_fp_with_comp, subgrid_model,
};
use super::helpers::{
    asset_to_cfd_geom, asset_to_cfd_geom_dx, connected_domain, domain_bounds, fmt, inlet_spec, mech_group_comps, parse_device_ids,
    shape_sphere,
    parse_device_weights, probe_dp_hydro, seed_particle_positions, species_set, temperature_range, yaw,
};
use super::refine::{CandKind, RefineCand, RefineChoice, RefineSettings, SolidBox, Sweep, hello_level, plan_following, plan_refinement, swept_box};
use super::validate::gravity_confined;
use super::{
    Actuator, CASE_DEVICE, CfdCloud, CfdRt, Corr, DepLive, Dom, HeatMode, IbmObj, Inlet, LATTICE_SOUND_SPEED, MhdLive,
    NO_HELPER, Obj, PartSet, ProbeComp, RT_FAST_BUILD, Reacting, Rotor, Src, Strong, T_CMD, T_INIT, poly_props,
};
use crate::assemble::{Ctx, Probe};
use crate::biomed::dep::{DepMedium, DepParticle, EPS0, clausius_mossotti};
use crate::cfd::defs::{
    ABL_MODES, BCS, BODY_SOURCES, COUPLINGS, DEP_CM_MODES, DIMS, EROSION_MODES, EVAP_MODES, FACES, FLUIDS, FSI_MODES,
    HEAT_MODES, INLET, INLET_MODES, LIQUID, LIQUID_SOURCES, PARTICLE_MODES, PARTICLES, PRECISIONS, PROBE_MODES,
    PROBE_SAMPLING, RHEOLOGIES, ROTOR_MODELS, SUBGRID_MODES, WALL_MODES, compressibility_is_auto,
    compressibility_is_forced_comp, compressibility_is_forced_incomp, detailed, fluid_props, is_cfd, is_dim3,
    precise_wall, precise_wall_vetoed,
};
use crate::cfd::fsi::{self, Flex, FlexKind, mass_props};
use crate::cfd::geom::{self, Tri, V3, add, cross, dot, norm, qaxis, qconj, qmul, qrot, scale, sub, unit};
use crate::cfd::helper::Helper;
use crate::cfd::params as cfd_params;
use crate::cfd::react::{self, REACTIONS};
use crate::cfd::viz::{DomainViz, ExtraMeta, ObjKind, ObjViz, PartSetViz, ProbeViz, SubdomainViz, SurfViz};
use crate::cfd::{acoustic, coupling, post, spray};
use crate::chrono::FrameRef;
use crate::math::euler_quat;
use crate::model::{FnSpec, Project, StudyKind};
use crate::params::P;
use crate::scene::NodeSet;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;

/// Builds the CFD domains (Transient study); None without CFD components.
pub(crate) fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    shaft_interfaces: &HashMap<(u32, String), i32>,
    mech_interfaces: &HashMap<(u32, String), FrameRef>,
    set_interfaces: &HashMap<(u32, String), Arc<NodeSet>>,
    thermal: &mut Option<crate::thermal_net::Runtime>,
) -> Result<Option<CfdRt>, String> {
    let doms: Vec<&crate::model::Component> = project.components.iter().filter(|c| c.kind == "cfd_domain").collect();
    if doms.is_empty() || NO_HELPER.with(|c| c.get()) {
        return Ok(None);
    }
    if project.study.kind != StudyKind::Transient {
        cx.log.push("CFD: the fluid domains take part in the Transient study only (ignored)".into());
        return Ok(None);
    }
    // Starting `omp-lbm` (process, shader/kernel compilation, lattice allocation, voxelization) takes seconds and creates no Chrono
    // collision shape: the other cases may assemble meanwhile. The rest of this function only reads and loads bodies, shafts and
    // nodes of this case's own system.
    let _assembly_open = crate::exec::assembly_lock::release();
    let st = &project.study;
    let g = st.gravity;
    let gs = cx.ground_shaft_id();
    let rt_fast_build = RT_FAST_BUILD.with(|c| c.get());
    let mut rt = CfdRt {
        domains: vec![],
        out: vec![],
        want_field: false,
        g,
        t_end: st.t_end,
        means: vec![],
        comb: Default::default(),
        strong: None,
        saved_fn: HashMap::new(),
        async_pending: None,
        rt_fast_mode: rt_fast_build,
        async_diag_logged: std::sync::atomic::AtomicBool::new(false),
    };
    // strong coupling: one sub-iteration loop runs every domain of the model, so the largest 'Coupling iterations' and
    // the smallest tolerance of the domains that ask for it apply to all of them (and so do its limits)
    let mut fsi_iter = 1usize;
    let mut fsi_tol = f64::INFINITY;
    for d in &doms {
        let dp = P { comp: d, project, case };
        let it = dp.int("fsi_iter")?.clamp(1, 50) as usize;
        if it > 1 {
            fsi_iter = fsi_iter.max(it);
            fsi_tol = fsi_tol.min(dp.num("fsi_tol")?.clamp(1e-8, 0.5));
        }
    }
    let fsi_tol = if fsi_tol.is_finite() { fsi_tol } else { 1e-3 };
    for d in doms {
        let dp = P { comp: d, project, case };
        let dom_p = cfd_params::CfdDomainParams::try_read(&dp)?;
        let name = d.name.clone();
        let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
        let dim_choice = &dom_p.dim;
        let dim3 = is_dim3(dim_choice);
        let (center_in, size) = domain_bounds(project, case, d, dim3).map_err(ctx)?;
        if size[0] <= 0.0 || size[1] <= 0.0 || (dim3 && size[2] <= 0.0) {
            return Err(ctx("the box size must be positive".into()));
        }
        let cells = dom_p.cells.max(8) as f64;
        let longest = if dim3 { size[0].max(size[1]).max(size[2]) } else { size[0].max(size[1]) };
        let dx = longest / cells;
        let n = [
            (size[0] / dx).round().max(4.0) as usize,
            (size[1] / dx).round().max(4.0) as usize,
            if dim3 { (size[2] / dx).round().max(4.0) as usize } else { 1 },
        ];
        let span = if dim3 {
            1.0
        } else if size[2] > 0.0 {
            size[2]
        } else {
            1.0
        };
        let [mut rho, nu_phys, k, cp, beta] = match fluid_props(&dom_p.fluid) {
            Some(v) => v,
            None => [dom_p.rho, dom_p.nu, dom_p.k, dom_p.cp, dom_p.beta],
        };
        let rheo_cy = dom_p.rheology == RHEOLOGIES[1];
        let (nu_zero, nu_inf, cy_lambda, cy_n, cy_a) = if rheo_cy {
            (dom_p.nu_zero, dom_p.nu_inf, dom_p.cy_lambda, dom_p.cy_n, dom_p.cy_a)
        } else {
            (nu_phys, nu_phys, 0.0, 1.0, 2.0)
        };
        if rheo_cy && (nu_zero <= 0.0 || nu_inf <= 0.0 || cy_lambda < 0.0 || cy_n < 0.0 || cy_a <= 0.0) {
            return Err(ctx("Carreau-Yasuda rheology requires ν₀ > 0, ν_∞ > 0, λ >= 0, n >= 0, a > 0".into()));
        }
        let nu = if rheo_cy { nu_zero } else { nu_phys };
        if rho <= 0.0 || nu <= 0.0 {
            return Err(ctx("density and viscosity must be positive".into()));
        }
        let thermal_on = dom_p.thermal;
        let free_surface = dom_p.free_surface;
        let sigma_phys = if free_surface { dom_p.surface_tension.max(0.0) } else { 0.0 };
        let contact_angle_deg = if free_surface { dom_p.contact_angle.clamp(0.0, 180.0) } else { 90.0 };
        let frozen_flow_after = dom_p.frozen_flow_after;
        if frozen_flow_after < 0.0 {
            return Err(ctx("'Freeze flow after time' must be >= 0".into()));
        }
        if free_surface && frozen_flow_after > 0.0 {
            return Err(ctx("cannot enable frozen-flow mode with 'Free surface (VOF)'".into()));
        }
        let dev_ids = parse_device_ids(&dom_p.devices).map_err(ctx)?;
        let expected_dev_count = if dev_ids.is_empty() { 1 } else { dev_ids.len() };
        let dev_weights = parse_device_weights(&dom_p.device_weights, Some(expected_dev_count)).map_err(ctx)?;
        let dev_weights_arg = dev_weights.to_init_arg();
        let mut lattice_opt = if !dim3 {
            "D2Q9"
        } else if dim_choice.as_str() == DIMS[2] || dp.choice("lattice") == "D3Q27" {
            "D3Q27"
        } else {
            "D3Q19"
        };
        let is_water = dom_p.fluid == FLUIDS[1];
        if !free_surface && !is_water && !(1.02..=1.67).contains(&dom_p.gamma) {
            return Err(ctx(format!("specific heat ratio γ = {} must lie in [1.02, 1.67]", fmt(dom_p.gamma))));
        }
        if compressibility_is_forced_comp(&dom_p.compressibility) {
            if is_water {
                return Err(ctx("compressible ideal-gas mode cannot be combined with 'Water (20 °C)'".into()));
            }
            if free_surface {
                return Err(ctx("compressible ideal-gas mode cannot be combined with 'Free surface (VOF)'".into()));
            }
            if rheo_cy {
                return Err(ctx(
                    "compressible ideal-gas mode cannot be combined with Carreau-Yasuda non-Newtonian rheology".into(),
                ));
            }
        }
        // passive temperature (a transported scalar of the helper): lattice temperature 1 + (T − T0) / 1 K
        let passive = !thermal_on && dom_p.passive_t;
        let t0 = dom_p.t0;
        // gravity acting on this fluid
        let g_dom = if dom_p.gravity { g } else { [0.0; 3] };
        let buoy = thermal_on && dom_p.buoyancy && norm(g_dom) > 0.0;
        let u_inf = dom_p.u_inf.clone();
        let dir = unit(dom_p.dir);
        let dir = if dim3 { dir } else { unit([dir[0], dir[1], 0.0]) };
        // objects wired to this domain (including Chrono DEM particle clouds)
        let members: Vec<&crate::model::Component> = project
            .components
            .iter()
            .filter(|c| {
                (is_cfd(&c.kind) || c.kind == "particle_cloud")
                    && c.kind != "cfd_domain"
                    && connected_domain(project, c.id).contains(&d.id)
            })
            .collect();
        let any_coupled_particles = members
            .iter()
            .any(|c| c.kind == PARTICLES && P { comp: c, project, case }.choice("mode") == PARTICLE_MODES[1]);
        // temperature scale of the thermal lattice (excess lattice temperature θ = (T − T0)/t_span; omp-lbm stores
        // thermal DDFs in FP32, so the scale only sets the O(1) nondimensionalization and Boussinesq β_lat = β·t_span;
        // heat interfaces wired to the network are re-attached below)
        let mut pre_ext: HashMap<u32, Option<usize>> = HashMap::new();
        let (t_span, dt_buoy) = if thermal_on {
            let given = dom_p.t_span;
            let (dt_max, from, unknown) =
                temperature_range(project, case, &dp, &members, thermal, &mut pre_ext, t0, cp, st.t_end)
                    .map_err(ctx)?;
            let floor = if unknown { 50.0 } else { 0.0 };
            if given > 0.0 {
                let ts = given.max(1e-3);
                (ts, dt_max.max(ts))
            } else {
                // automatic: the largest known temperature difference (at least 50 K when unknown sources take part)
                let known = dt_max > 0.0 || unknown;
                let ts = if known { dt_max.max(floor) } else { 50.0 };
                cx.log.push(if dt_max > 0.0 {
                    format!(
                        "{name}: temperature scale {} K (automatic: {from} reaches {} K from T0{})",
                        fmt(ts),
                        fmt(dt_max),
                        if unknown { "; at least 50 K, the temperatures of thermal nodes and gas networks are known at the start only" } else { "" }
                    )
                } else if unknown {
                    format!("{name}: temperature scale {} K (automatic: thermal nodes or gas networks start at T0; using 50 K scale)", fmt(ts))
                } else {
                    format!("{name}: temperature scale 50 K (automatic: no heated body, inlet or reaction sets a temperature before the run)")
                });
                (ts.max(1e-3), if dt_max > 0.0 { dt_max } else { 50.0 })
            }
        } else if passive {
            (1.0, 1.0)
        } else {
            (50.0, 50.0)
        };
        // fluid–structure coupling: the domain's choice for all objects, or each object's own
        let fsi_mode = dom_p.fsi.clone();
        let rotor_model = |mp: &P| -> String {
            let own = mp.choice("model");
            if fsi_mode == FSI_MODES[2] {
                ROTOR_MODELS[2].to_string()
            } else if fsi_mode == FSI_MODES[1] && own == ROTOR_MODELS[2] {
                ROTOR_MODELS[0].to_string()
            } else {
                own
            }
        };
        let body_detailed = |mp: &P| detailed(&fsi_mode, mp.choice("coupling") == COUPLINGS[1]);
        // speed regime: the objects' speeds enter the Mach number that selects the solver unless they opt out
        // ('Smooth speed-regime transition' off: every object counts, as before)
        let regime_blend = dom_p.regime_blend;
        let sets_regime = |mp: &P| !regime_blend || mp.boolean("sets_regime");
        let mut reg = RegimeSpeed::default();
        // peak free-stream speed (also used to compute Ma_inf for supersonic outflow / startup ramp)
        let u_free_peak = {
            let ns = 2000;
            let mut u_free = 0.0_f64;
            for i in 0..=ns {
                u_free = u_free.max(u_inf.eval(st.t_end * i as f64 / ns as f64).abs());
            }
            u_free
        };
        // reference speed
        let mut u_ref = dom_p.u_ref;
        let mut why = "given";
        if u_ref <= 0.0 {
            why = "automatic";
            let ns = 2000;
            let u_free = u_free_peak;
            u_ref = u_ref.max(u_free);
            reg.add("the free stream", u_free, true);
            for m in members.iter().filter(|c| c.kind == "cfd_rotor") {
                let mp = P { comp: m, project, case };
                let r = 0.5 * mp.num("diameter")?;
                let shaft_wired = project.connections.iter().any(|k| {
                    (k.a.comp == m.id && k.a.interface == "shaft") || (k.b.comp == m.id && k.b.interface == "shaft")
                });
                let mut rpm = mp.num("rpm_max")?.abs();
                if !shaft_wired {
                    let f = mp.func("rpm");
                    for i in 0..=ns {
                        rpm = rpm.max(f.eval(st.t_end * i as f64 / ns as f64).abs());
                    }
                }
                let u_rotor = if rotor_model(&mp) != ROTOR_MODELS[0] {
                    // resolved blades: the tip speed with the axial inflow
                    (rpm * PI / 30.0 * r).hypot(u_free)
                } else {
                    // actuator disk: the slipstream (≈ twice the induced velocity of a hovering rotor, C_T ≈ 0.1)
                    u_free + 0.6 * rpm / 60.0 * 2.0 * r
                };
                u_ref = u_ref.max(u_rotor);
                reg.add(&m.name, u_rotor, sets_regime(&mp));
            }
            for m in members
                .iter()
                .filter(|c| c.kind == "cfd_body" && P { comp: c, project, case }.choice("source") != BODY_SOURCES[2])
            {
                let mp = P { comp: m, project, case };
                let u_body = mp.num("u_max")?.abs();
                u_ref = u_ref.max(u_body);
                reg.add(&m.name, u_body, sets_regime(&mp));
            }
            // the jets of inlets with their own mass flow, ṁ/(ρ·A) at the opening (inlets fed by the gas network: their flow
            // is not known before the run)
            let dom_lo = sub(center_in, scale([n[0] as f64 * dx, n[1] as f64 * dx, n[2] as f64 * dx], 0.5));
            let dom_bsize = [n[0] as f64 * dx, n[1] as f64 * dx, n[2] as f64 * dx];
            for m in members.iter().filter(|c| {
                c.kind == INLET
                    && P { comp: c, project, case }.choice("mode") != INLET_MODES[1]
                    && !crate::cfd::defs::inlet_gas_wired(project, c.id)
            }) {
                let mp = P { comp: m, project, case };
                let area = inlet_spec(project, case, d, m, dom_lo, dom_bsize, dim3)
                    .map(|sp| sp.area(dom_bsize, dim3, span))
                    .unwrap_or(dx * dx);
                // the opening has at least one cell
                let area = area.max(dx * dx * if dim3 { 1.0 } else { span / dx });
                let f = mp.func("flow");
                let mut md: f64 = 0.0;
                for i in 0..=ns {
                    md = md.max(f.eval(st.t_end * i as f64 / ns as f64).abs());
                }
                u_ref = u_ref.max(md / (rho * area));
                reg.add(&m.name, md / (rho * area), sets_regime(&mp));
            }
            for m in members
                .iter()
                .filter(|c| c.kind == INLET && P { comp: c, project, case }.choice("mode") == INLET_MODES[1])
            {
                let mp = P { comp: m, project, case };
                let amp = mp.num("wave_amp")?.abs();
                let period = mp.num("wave_period")?;
                if amp > 0.0 && period > 0.0 {
                    u_ref = u_ref.max(2.0 * PI * amp / period);
                    reg.add(&m.name, 2.0 * PI * amp / period, true);
                }
            }
            if let Some(m) = members.iter().find(|c| {
                c.kind == INLET
                    && P { comp: c, project, case }.choice("mode") != INLET_MODES[1]
                    && crate::cfd::defs::inlet_gas_wired(project, c.id)
            }) {
                cx.log.push(format!("{name}: the jet speed of {} (fed by the gas network) is not known before the run and is not in the automatic reference speed: set 'Reference speed' to the fastest jet you expect (the run warns when the lattice velocity exceeds 0.3)", m.name));
            }
            if buoy {
                u_ref = u_ref.max((norm(g_dom) * beta * dt_buoy * longest).sqrt());
                reg.add("buoyancy", (norm(g_dom) * beta * dt_buoy * longest).sqrt(), true);
            }
            if free_surface && norm(g_dom) > 0.0 {
                u_ref = u_ref.max((norm(g_dom) * longest).sqrt());
                reg.add("gravity of the free surface", (norm(g_dom) * longest).sqrt(), true);
            }
            if u_ref <= 0.0 {
                u_ref = 1.0;
                reg.add("the default speed", 1.0, true);
                cx.log.push(format!("{name}: no free stream, rotor, inlet or buoyancy sets the flow speed: reference speed 1 m/s (set 'Reference speed' for the flow you expect)"));
            }
        } else {
            reg.add("the given reference speed", u_ref, true);
        }
        let mach_all = MachRegimeInfo::evaluate(
            &dom_p.fluid,
            &dom_p.compressibility,
            dom_p.gamma,
            t0,
            cp,
            u_ref,
            free_surface,
            rheo_cy,
        );
        // the solver regime follows the speeds of the objects that set it; the lattice scaling keeps the whole reference
        // speed. Without exclusions both Mach numbers are the same.
        let mach_reg = if reg.speed < u_ref {
            MachRegimeInfo::evaluate(
                &dom_p.fluid,
                &dom_p.compressibility,
                dom_p.gamma,
                t0,
                cp,
                reg.speed,
                free_surface,
                rheo_cy,
            )
        } else {
            mach_all
        };
        let mut mach_info = mach_all;
        mach_info.use_compressible = mach_reg.use_compressible;
        mach_info.regime = mach_reg.regime;
        let use_comp = mach_info.use_compressible;
        let ma_inf = if mach_info.c0 > 0.0 { u_free_peak / mach_info.c0 } else { 0.0 };
        let p_amb = dom_p.p_amb;
        if use_comp && p_amb <= 0.0 {
            return Err(ctx("ambient static pressure p_amb must be > 0 Pa in compressible mode".into()));
        }
        if use_comp && dom_p.fluid == FLUIDS[0] {
            // Consistent ideal-gas density for the Air preset (1.2037 kg/m³ at 101325 Pa, 293.15 K)
            rho = p_amb / (mach_info.r_gas * mach_info.t0_k);
        } else if use_comp && dom_p.fluid == FLUIDS[2] && p_amb > 0.0 {
            let p_eos = rho * mach_info.r_gas * mach_info.t0_k;
            let rel_err = ((p_eos - p_amb) / p_amb).abs();
            if rel_err > 0.01 {
                cx.log.push(format!(
                    "{name}: warning: custom gas density ρ = {} kg/m³ gives ideal-gas EOS pressure ρ·R·T₀ = {} Pa vs. p_amb = {} Pa ({} % difference); using p_eos = ρ·R·T₀ for gauge pressure so pressure stays consistent with momentum exchange",
                    fmt(rho),
                    fmt(p_eos),
                    fmt(p_amb),
                    fmt(100.0 * rel_err)
                ));
            }
        }
        let thermal_on_lbm = thermal_on && !use_comp;
        if use_comp && thermal_on {
            cx.log.push(format!(
                "{name}: note: compressible ideal-gas mode (comp=1) solves total energy internally; separate thermal DDFs (thermal=1) are disabled (thermal=0)"
            ));
        }
        if (is_water || free_surface) && u_ref >= 50.0 {
            let q_dyn = 0.5 * rho * u_ref * u_ref;
            cx.log.push(format!(
                "{name}: warning: high-speed liquid flow (U_ref = {} m/s, dynamic pressure ½ρU² ≈ {} MPa, liquid Ma ≈ {}): cavitation and water compressibility are not modeled",
                fmt(u_ref),
                fmt(q_dyn / 1e6),
                fmt(u_ref / 1482.0)
            ));
        }
        if !is_water && !free_surface && !rheo_cy && mach_info.ma_ref >= 0.30 && compressibility_is_forced_incomp(&dom_p.compressibility) {
            cx.log.push(format!(
                "{name}: warning: forced incompressible mode at Ma_ref = {} (c₀ = {} m/s, Ma² ≈ {} %): shocks, choking, and stagnation heating are omitted",
                fmt(mach_info.ma_ref),
                fmt(mach_info.c0),
                fmt(100.0 * mach_info.ma_ref * mach_info.ma_ref)
            ));
        }
        if use_comp && (mach_info.ma_ref >= 5.00 || mach_info.t0_stag_k >= 1000.0) {
            cx.log.push(format!(
                "{name}: warning: high-enthalpy / hypersonic flow (Ma_ref = {}, stagnation T₀,stag ≈ {} K): calorically perfect ideal gas (γ = const) omits real-gas vibrational excitation (> 800 K) and O₂/N₂ dissociation or radiation (> 2000 K)",
                fmt(mach_info.ma_ref),
                fmt(mach_info.t0_stag_k)
            ));
        }
        if use_comp && dom_p.precision == PRECISIONS[2] {
            cx.log.push(format!(
                "{name}: warning: precision 'FP16S' overridden to 'FP32' in compressible mode (shock density jumps up to ~6× exceed FP16S range ±2.0)"
            ));
        }
        let fp_opt = resolve_init_fp_with_comp(&dom_p.precision, dim3, rt_fast_build, use_comp);
        let mut auto_upgraded_q27 = false;
        if use_comp && dim3 && lattice_opt == "D3Q19" && mach_info.ma_ref >= 1.20 && compressibility_is_auto(&dom_p.compressibility) {
            let copies = if fsi_iter > 1 { 2.0 } else { 1.0 };
            let count = (n[0] * n[1] * n[2]) as f64;
            let est_bytes = copies * count * (29.0 + 27.0 * 4.0 + 36.0);
            let target_vram_mb = super::validate::device_info_list().as_ref().and_then(|devs| {
                let want = dom_p.device as i32;
                let dev = if !dev_ids.is_empty() {
                    devs.iter().filter(|d| dev_ids.contains(&d.id)).map(|d| d.mem_mb).min()
                } else {
                    devs.iter().find(|d| d.id == want).or_else(|| devs.iter().max_by_key(|d| d.mem_mb)).map(|d| d.mem_mb)
                };
                dev
            });
            let fits = target_vram_mb.map_or(true, |mb| est_bytes <= 0.85 * mb as f64 * 1_048_576.0);
            if fits {
                lattice_opt = "D3Q27";
                auto_upgraded_q27 = true;
                cx.log.push(format!(
                    "{name}: compressible {} auto-upgraded 3D lattice D3Q19 → D3Q27 (estimated {} MB)",
                    mach_info.regime.label(),
                    fmt((est_bytes / 1_048_576.0).round())
                ));
            } else if let Some(mb) = target_vram_mb {
                cx.log.push(format!(
                    "{name}: warning: keeping D3Q19 at Ma_ref = {} because D3Q27 FP32 needs ~{} MB (> 85% of {} MB VRAM)",
                    fmt(mach_info.ma_ref),
                    fmt((est_bytes / 1_048_576.0).round()),
                    mb
                ));
            }
        }
        let (u_lat, dt, theta0) = if use_comp {
            let sc = comp_lattice_scaling(mach_info.gamma, mach_info.ma_ref, dim3, dx, mach_info.c0);
            if (dom_p.u_lat - sc.u_ref_lat).abs() > 1e-4 {
                cx.log.push(format!(
                    "{name}: compressible {} overrides u_lat {} → {} (c₀,lat = {}, θ₀ = {}, Δt = {} s)",
                    mach_info.regime.label(),
                    fmt(dom_p.u_lat),
                    fmt(sc.u_ref_lat),
                    fmt(sc.c0_lat),
                    fmt(sc.theta0),
                    fmt(sc.dt)
                ));
            }
            (sc.u_ref_lat, sc.dt, sc.theta0)
        } else {
            let ul = dom_p.u_lat.clamp(1e-4, 0.3);
            (ul, ul * dx / u_ref, 1.0 / 3.0)
        };
        let nu_lat = nu * dt / (dx * dx);
        let tau = if use_comp { nu_lat / theta0.max(1e-12) + 0.5 } else { 3.0 * nu_lat + 0.5 };
        // the viscosity argument of `INIT` in the helper's convention (τ₀ = 3·ν + ½, compressible μ₀ = (τ₀ − ½)·θ₀)
        let nu_init = helper_init_viscosity(nu_lat, theta0, use_comp);
        // 2D stability floor: the subgrid model (on by default in 3D) near τ = ½
        // subgrid model: by the cell Reynolds number U_ref·Δx/ν (= u_lat/ν_lat), or forced by the domain
        let cell_re = u_lat / nu_lat;
        let sg_keep_on = free_surface || thermal_on_lbm || rheo_cy;
        let les_on = subgrid_model(&dom_p.subgrid, dim3, use_comp, sg_keep_on, regime_blend, tau, cell_re);
        let stab_2d = !dim3 && les_on && dom_p.subgrid == SUBGRID_MODES[0];
        let alpha = k / (rho * cp);
        let (alpha_lat, beta_lat) = if thermal_on_lbm { (alpha * dt / (dx * dx), beta * t_span) } else { (0.0, 0.0) };
        // `omp-lbm` relaxes its D2Q5/D3Q7 temperature DDFs with τ_T = 2·α + 1/2, where c_s² = 1/4 gives
        // diffusivity c_s²·(τ_T − 1/2) = α/2: pass twice the diffusivity (τ_T = 4·α_lat + 1/2)
        let alpha_fx = 2.0 * alpha_lat;
        let g_confined = gravity_confined(&dp, dim3, g_dom);
        let follow_attached =
            mech_interfaces.get(&(d.id, "follow".to_string())).and_then(|f| f.body_id()).is_some_and(|b| b >= 0);
        let buoy_lbm = thermal_on_lbm && dom_p.buoyancy && norm(g_dom) > 0.0;
        let need_vol_g = buoy_lbm
            || (free_surface && norm(g_dom) > 0.0)
            || (!free_surface
                && !thermal_on_lbm
                && !use_comp
                && g_confined
                && (any_coupled_particles || follow_attached)
                && norm(g_dom) > 0.0);
        if !free_surface && !thermal_on_lbm && !use_comp && any_coupled_particles && norm(g_dom) > 0.0 && !g_confined {
            cx.log.push(format!(
                "{name}: warning: coupled particles have gravity along an open/periodic axis: fluid body gravity is suppressed so the open domain does not drain (particle settling weight omitted unless bounded by 'No-slip walls' along gravity)"
            ));
        }
        let f_lat = if need_vol_g { scale(g_dom, dt * dt / dx) } else { [0.0; 3] };
        let f_lat = if dim3 { f_lat } else { [f_lat[0], f_lat[1], 0.0] };
        // stability of the single-relaxation-time lattice: the 2D lattice has no subgrid model, so τ or τ_T close to 0.5
        // (high cell Reynolds / Péclet number) can oscillate or diverge; in 3D, Smagorinsky–Lilly LES adds both eddy
        // viscosity ν_sgs and subgrid thermal diffusivity α_sgs = ν_sgs / Pr_t (plus a local DMP limiter for high Pe).
        // the bounce-back walls of the single-relaxation-time lattice sit half-way between the nodes only near τ ≈ 0.93;
        // with a larger τ (slow, viscous flows) the effective wall moves into the fluid (Stokes drag of a sphere with 8
        // cells across: +1 % at τ = 0.7, −4 % at 0.93, −13 % at 1.5)
        if !use_comp && tau > 1.2 {
            cx.log.push(format!("{name}: warning: relaxation time τ = {} is large: the walls of the single-relaxation-time lattice lose accuracy (wall shear and drag too low, about −13 % at τ = 1.5); use a smaller lattice velocity (τ ≈ 0.93 is best)", fmt(tau)));
        }
        if stab_2d {
            cx.log.push(format!("{name}: warning: relaxation time τ = {} is close to 0.5 (cell Reynolds number {}): the subgrid model (les=1) is switched on in the 2D lattice as a numerical stabilizer near τ = 1/2, not as a turbulence model", fmt(tau), fmt(u_lat / nu_lat)));
        } else if !use_comp && !dim3 && tau - 0.5 < 0.01 {
            cx.log.push(format!("{name}: warning: relaxation time τ = {} is close to 0.5 (cell Reynolds number {}): the 2D lattice (no subgrid model) may become unstable; use more cells or a smaller reference speed", fmt(tau), fmt(u_lat / nu_lat)));
        }
        cx.log.push(format!(
            "{name}: subgrid model {} ({}), cell Reynolds number {}",
            if les_on { "on" } else { "off" },
            if dom_p.subgrid != SUBGRID_MODES[0] {
                "'Subgrid model' forces it".to_string()
            } else if !dim3 {
                if les_on { "stabilizer near τ = 1/2".to_string() } else { "2D lattice, no stabilizer needed".to_string() }
            } else if les_on && (use_comp || sg_keep_on) {
                "kept on with heat transfer, a free surface, a non-Newtonian fluid or the compressible lattice".to_string()
            } else if les_on {
                format!("cell Reynolds number above {}: the flow is not resolved", CELL_RE_RESOLVED)
            } else {
                format!("cell Reynolds number at most {}: the flow is resolved", CELL_RE_RESOLVED)
            },
            fmt(cell_re)
        ));
        if !les_on && !use_comp && tau - 0.5 < 0.005 {
            cx.log.push(format!("{name}: warning: the subgrid model is off and τ − 1/2 = {} < 0.005: the lattice is unstable without it; use 'Subgrid model' Automatic or On, more cells or a smaller reference speed", fmt(tau - 0.5)));
        }
        if !dim3 && thermal_on_lbm && 4.0 * alpha_lat < 0.005 {
            cx.log.push(format!(
                "{name}: warning: thermal relaxation time τ_T = {} is close to 0.5 (thermal diffusivity {} in lattice units, no subgrid model in 2D): the temperature field may oscillate or diverge; use more cells or a smaller reference speed",
                fmt(4.0 * alpha_lat + 0.5),
                fmt(alpha_lat)
            ));
        }
        // speed regime: which solver the reference Mach number selects, and how close it is to a switch
        let regime_switchable = !mach_info.is_water
            && !free_surface
            && !rheo_cy
            && compressibility_is_auto(&dom_p.compressibility);
        if regime_blend {
            let ma_reg = mach_reg.ma_ref;
            let (edge, margin) = nearest_regime_switch(ma_reg);
            let solver = if use_comp {
                format!("compressible ({})", compressible_kernel(theta0))
            } else {
                "incompressible LBM".to_string()
            };
            let who = if reg.who.is_empty() { "the free stream" } else { reg.who.as_str() };
            cx.log.push(format!(
                "{name}: flow regime: {solver}, Ma_ref = {} (set by {who}), threshold {}, margin {}{}",
                fmt(ma_reg),
                fmt(edge),
                fmt(margin),
                if regime_switchable { "" } else { " (the fluid or 'Compressibility' fixes the solver: no switch)" }
            ));
            if regime_switchable && let Some(e) = regime_switch_close(ma_reg) {
                let (below, above) = regime_switch_sides(e);
                cx.log.push(format!(
                    "{name}: warning: the reference Mach number {} is within 0.03 of the regime switch at Ma {}: below it the solver is {below}, above it {above}; a small change of the speed changes the solver (set 'Reference speed' or 'Compressibility' to fix it)",
                    fmt(ma_reg),
                    fmt(e)
                ));
            }
            if regime_switchable && mach_info.c0 > 0.0 {
                for (obj, v) in &reg.excluded {
                    let ma_own = v / mach_info.c0;
                    if ma_own > 0.3 {
                        cx.log.push(format!(
                            "{name}: warning: {obj} reaches Ma {} (speed {} m/s) but 'Sets the speed regime' is off, so it is left out of the Mach number that selects the solver (Ma {}): the {} solver runs although this object flows at Ma above 0.30",
                            fmt(ma_own),
                            fmt(*v),
                            fmt(ma_reg),
                            if use_comp { "compressible" } else { "incompressible" }
                        ));
                    }
                }
            }
        }
        let follow = mech_interfaces.get(&(d.id, "follow".to_string())).and_then(|f| f.body_id()).filter(|b| *b >= 0);
        let (center, follow) = match follow {
            Some(b) => {
                let s = cx.sim.body_get(b);
                (add([s[0], s[1], s[2]], center_in), Some((b, center_in)))
            }
            None => (center_in, None),
        };
        let lo = sub(center, scale([n[0] as f64 * dx, n[1] as f64 * dx, n[2] as f64 * dx], 0.5));
        // ---- helper and lattice
        let (mut h, ver) = Helper::spawn_lbm().map_err(ctx)?;
        if use_comp && !ver.contains("comp=1") {
            return Err(ctx(format!(
                "omp-lbm does not support compressible ideal-gas mode (comp=1) ({ver}); rebuild omp-lbm"
            )));
        }
        if lattice_opt == "D3Q27" && !ver.contains("D3Q27") {
            if auto_upgraded_q27 {
                lattice_opt = "D3Q19";
                cx.log.push(format!("{name}: warning: omp-lbm lacks D3Q27 ({ver}); falling back to D3Q19"));
            } else {
                return Err(ctx(format!("omp-lbm does not support D3Q27 ({ver})")));
            }
        }
        if free_surface && !ver.contains("fs=1") {
            return Err(ctx(format!("omp-lbm does not support free-surface VOF (fs=1) ({ver})")));
        }
        if free_surface && (contact_angle_deg - 90.0).abs() > 1e-6 && !ver.contains("contact=1") {
            return Err(ctx(format!("omp-lbm does not support VOF contact angle (contact=1) ({ver})")));
        }
        if rheo_cy && !ver.contains("rheo=1") {
            return Err(ctx(format!("omp-lbm does not support Carreau-Yasuda rheology (rheo=1) ({ver})")));
        }
        if frozen_flow_after > 0.0 && !ver.contains("frozen=1") {
            return Err(ctx(format!("omp-lbm does not support frozen-flow mode (frozen=1) ({ver})")));
        }
        if members.iter().any(|c| c.kind == PARTICLES) && !ver.contains("part=1") {
            return Err(ctx(format!("omp-lbm does not support Lagrangian particles (part=1) ({ver})")));
        }
        if dev_ids.len() > 1 && !ver.contains("mgpu=1") {
            return Err(ctx(format!("omp-lbm does not support multi-GPU / sub-domain splitting (mgpu=1) ({ver})")));
        }
        if dev_weights_arg.is_some() && !ver.contains("wdecomp=1") {
            return Err(ctx(format!(
                "omp-lbm does not support weighted multi-GPU domain decomposition (wdecomp=1) ({ver})"
            )));
        }
        // a device named in the domain wins; otherwise the one assigned to this case (parallel cases), else omp-lbm's choice
        let device = match dom_p.device as i32 {
            d if d >= 0 => d,
            d => CASE_DEVICE.with(|c| c.get()).unwrap_or(d),
        };
        let mut init_cmd = format!(
            "INIT {} {} {} {:e} {:e} {:e} {:e} {:e} {:e} {} lattice={lattice_opt} fp={fp_opt} thermal={}",
            n[0],
            n[1],
            n[2],
            nu_init,
            f_lat[0],
            f_lat[1],
            f_lat[2],
            alpha_fx,
            beta_lat,
            device,
            usize::from(thermal_on_lbm)
        );
        if use_comp {
            let pr = (nu * rho * cp / k).clamp(0.05, 50.0);
            let suth = if dom_p.sutherland && !mach_info.is_water { 110.4 / mach_info.t0_k } else { 0.0 };
            init_cmd.push_str(&format!(
                " comp=1 gamma={:e} pr={:e} theta0={:e} suth={:e}",
                mach_info.gamma, pr, theta0, suth
            ));
        }
        if free_surface {
            init_cmd.push_str(" fs=1");
        }
        // the helper's default is the subgrid model on in 3D and off in 2D
        if les_on != dim3 {
            init_cmd.push_str(&format!(" les={}", u8::from(les_on)));
        }
        // precise walls (interpolated bounce-back): `omp-lbm` with `ibb=2` takes it on `INIT` on one or several
        // sub-domains and switches single objects with `IBB OBJ`; a helper without that flag knows `IBB 1` on a single
        // sub-domain only (sent after `START`, once the sub-domains are known). Free surface and the compressible lattice
        // keep staircase walls (the helper falls back by itself: say so once).
        let ibb2 = ver.contains("ibb=2");
        let ibb_legacy = !ibb2 && ver.contains("comp=1");
        let mut ibb_on = false;
        let mut ibb_after_start = false;
        if dom_p.precise_walls {
            let blocked = if free_surface {
                Some("a free surface")
            } else if use_comp {
                Some("the compressible lattice")
            } else {
                None
            };
            if let Some(why) = blocked {
                cx.log.push(format!("{name}: precise walls are not available with {why}: voxel staircase walls"));
            } else if ibb2 {
                init_cmd.push_str(" ibb=1");
                ibb_on = true;
            } else if ibb_legacy && dev_ids.len() <= 1 {
                ibb_on = true;
                ibb_after_start = true;
            } else if ibb_legacy {
                cx.log.push(format!("{name}: precise walls need a newer omp-lbm on several devices ({ver}): voxel staircase walls"));
            } else {
                cx.log.push(format!("{name}: omp-lbm has no precise walls ({ver}): voxel staircase walls"));
            }
        }
        if !dev_ids.is_empty() {
            let s = dev_ids.iter().map(|id| id.to_string()).collect::<Vec<_>>().join(",");
            init_cmd.push_str(&format!(" devices={s}"));
        }
        if let Some(ref w_arg) = dev_weights_arg {
            init_cmd.push_str(&format!(" weights={w_arg}"));
        }
        let init = h.call(&init_cmd, None, T_INIT).map_err(ctx)?;
        let ok = init.first("OK").map(|f| f.join(" ")).unwrap_or_default();
        let init_dev_id = init.first("OK").and_then(|f| f.get(3).and_then(|x| x.parse::<usize>().ok())).unwrap_or(0);
        h.set_gpu_slot(init_dev_id, n[0].saturating_mul(n[1]).saturating_mul(n[2]));
        let any_ibm = members.iter().any(|m| {
            let mp = P { comp: m, project, case };
            match m.kind.as_str() {
                "cfd_body" => body_detailed(&mp),
                "cfd_rotor" => rotor_model(&mp) == ROTOR_MODELS[2],
                _ => false,
            }
        });
        // omp-lbm measures the fluid enclosed by closed marker surfaces (IBMP) and saves / restores its lattice
        // (strong coupling)
        let ibmp = ver.contains("ibmp=1");
        let can_save = ver.contains("save=1");
        // strong coupling: sub-iterations of the fluid and the structure per study step (1: staggered)
        if fsi_iter > 1 && !can_save {
            return Err(ctx(
                "'Coupling iterations' > 1 requires omp-lbm with lattice SAVE/RESTORE support (save=1)".into()
            ));
        }
        if any_ibm && !ver.contains("ibm=2") {
            return Err(ctx("omp-lbm does not report immersed boundary support (ibm=2)".into()));
        }
        // resolved heat transfer: the heat of the thermal shells summed over every LBM step, the ramp of the wall temperature
        let any_resolved = members
            .iter()
            .any(|m| m.kind == "cfd_body" && P { comp: m, project, case }.choice("heat") == HEAT_MODES[2]);
        if any_resolved && thermal_on_lbm && !ver.contains("heat=2") {
            return Err(ctx("omp-lbm does not report resolved thermal boundary support (heat=2)".into()));
        }
        if any_ibm {
            let iters = dom_p.ibm_iters.clamp(1, 8);
            let hp = dom_p.ibm_probe.clamp(0.5, 8.0);
            h.call(&format!("IBMCFG {iters} {hp:e}"), None, T_CMD).map_err(ctx)?;
            cx.log.push(format!("{name}: immersed boundary: {iters} forcing pass(es) per LBM step, pressure / wall-model probes {} cells from the surfaces", fmt(hp)));
        }
        let okf: Vec<&str> = ok.split_whitespace().collect();
        let dev_name = if okf.len() > 7 { okf[7..].join(" ") } else { "?".into() };
        if use_comp {
            cx.log.push(format!(
                "{name}: compressible ideal-gas mode (comp=1, {}): Ma_ref = {}, c₀ = {} m/s, γ = {}, T₀ = {} K, T₀,stag ≈ {} K, p₀ = {} Pa, ρ₀ = {} kg/m³, θ₀ = {}, suth = {}",
                mach_info.regime.label(),
                fmt(mach_info.ma_ref),
                fmt(mach_info.c0),
                fmt(mach_info.gamma),
                fmt(mach_info.t0_k),
                fmt(mach_info.t0_stag_k),
                fmt(p_amb),
                fmt(rho),
                fmt(theta0),
                if dom_p.sutherland && !mach_info.is_water { fmt(110.4 / mach_info.t0_k) } else { "0".into() }
            ));
        }
        cx.log.push(format!(
            "{name}: omp-lbm {lattice_opt} ({fp_opt}) lattice {}×{}×{} = {} cells, Δx = {} m, LBM Δt = {} s (reference speed {} m/s {why}, lattice velocity {}), τ = {}, Re per cell = {}, device {} ({})",
            n[0],
            n[1],
            n[2],
            n[0] * n[1] * n[2],
            fmt(dx),
            fmt(dt),
            fmt(u_ref),
            fmt(u_lat),
            fmt(tau),
            fmt(u_ref * dx / nu),
            dev_name,
            ver
        ));
        let mut v_frame = [0.0; 3];
        if let Some((b, _)) = follow {
            let s = cx.sim.body_get(b);
            v_frame = [s[7], s[8], s[9]];
        }
        let ff0 = scale(sub(scale(dir, u_inf.eval(0.0)), v_frame), dt / dx);
        let ff0 = if dim3 { ff0 } else { [ff0[0], ff0[1], 0.0] };
        let mut has_ff = false;
        if [dom_p.bc_x.as_str(), dom_p.bc_y.as_str(), if dim3 { dom_p.bc_z.as_str() } else { "" }].contains(&BCS[4])
            && !ver.contains("slip=1")
        {
            return Err(ctx(format!(
                "this omp-lbm has no free-slip faces (slip=1 is missing in {ver}): rebuild omp-lbm, or set the faces that are '{}' to '{}'",
                BCS[4], BCS[2]
            )));
        }
        let bc_axes: &[(&str, usize, &str)] = if dim3 {
            &[("x", 0, dom_p.bc_x.as_str()), ("y", 1, dom_p.bc_y.as_str()), ("z", 2, dom_p.bc_z.as_str())]
        } else {
            &[("x", 0, dom_p.bc_x.as_str()), ("y", 1, dom_p.bc_y.as_str())]
        };
        for &(ax, ax_idx, bc) in bc_axes {
            let inlet_side = if dir[ax_idx] >= 0.0 { "0" } else { "1" };
            for side in ["0", "1"] {
                let face = format!("{ax}{side}");
                let n_out_sign = if side == "0" { -1.0 } else { 1.0 };
                let dot_out = dir[ax_idx] * n_out_sign;
                let line = if bc == BCS[0] {
                    if use_comp && ma_inf >= 1.0 && dot_out > 0.25 {
                        format!("BOUNDARY {face} supersonic_outflow {:e} {:e} {:e} 1 1", ff0[0], ff0[1], ff0[2])
                    } else {
                        has_ff = true;
                        format!("BOUNDARY {face} farfield {:e} {:e} {:e} 1 1", ff0[0], ff0[1], ff0[2])
                    }
                } else if bc == BCS[2] {
                    format!("BOUNDARY {face} wall 0 0 0 1 1")
                } else if bc == BCS[4] {
                    // symmetry plane: no flow through the face, no shear (the velocity arguments are ignored)
                    format!("BOUNDARY {face} slip 0 0 0 1 1")
                } else if bc == BCS[3] {
                    if side == inlet_side {
                        has_ff = true;
                        format!("BOUNDARY {face} parabolic {:e} {:e} {:e} 1 1", ff0[0], ff0[1], ff0[2])
                    } else if use_comp && ma_inf >= 1.0 {
                        format!("BOUNDARY {face} supersonic_outflow {:e} {:e} {:e} 1 1", ff0[0], ff0[1], ff0[2])
                    } else {
                        format!("BOUNDARY {face} outlet 0 0 0 1 1")
                    }
                } else {
                    continue;
                };
                h.call(&line, None, T_CMD).map_err(ctx)?;
            }
        }
        // Moving ground floor (`WALL_VEL`) on bottom wall (`z0` in 3D, `y0` in 2D) at free-stream velocity.
        let moving_floor = dom_p.moving_floor;
        if moving_floor {
            if !ver.contains("abl=1") {
                return Err(ctx(format!(
                    "moving ground floor requires omp-lbm with abl=1 support ({ver}); rebuild omp-lbm"
                )));
            }
            let floor_face = if dim3 { "z0" } else { "y0" };
            let floor_bc = if dim3 { dom_p.bc_z.as_str() } else { dom_p.bc_y.as_str() };
            if floor_bc != BCS[2] {
                h.call(
                    &format!("BOUNDARY {floor_face} wall {:e} {:e} {:e} 1 1", ff0[0], ff0[1], ff0[2]),
                    None,
                    T_CMD,
                )
                .map_err(ctx)?;
            }
            h.call(&format!("WALL_VEL {floor_face} {:e} {:e} {:e}", ff0[0], ff0[1], ff0[2]), None, T_CMD)
                .map_err(ctx)?;
            cx.log.push(format!(
                "{name}: moving ground floor active on {floor_face} at U∞ = ({}, {}, {}) m/s",
                fmt(ff0[0] * dx / dt),
                fmt(ff0[1] * dx / dt),
                fmt(ff0[2] * dx / dt),
            ));
        }
        // Atmospheric Boundary Layer (ABL) inlet velocity profile (`ABL_INLET`) on `x0`.
        let abl_mode_code: u32 = if dom_p.abl_mode == ABL_MODES[1] {
            1
        } else if dom_p.abl_mode == ABL_MODES[2] {
            2
        } else {
            0
        };
        let abl_active = abl_mode_code != 0;
        if abl_active {
            if !ver.contains("abl=1") {
                return Err(ctx(format!(
                    "ABL inlet profile requires omp-lbm with abl=1 support ({ver}); rebuild omp-lbm"
                )));
            }
            if !(dom_p.abl_z_ref.is_finite() && dom_p.abl_z_ref > 0.0) {
                return Err(ctx("ABL reference height z_ref must be > 0 m".into()));
            }
            if abl_mode_code == 1 && !(dom_p.abl_z0.is_finite() && dom_p.abl_z0 > 0.0) {
                return Err(ctx("ABL roughness length z₀ must be > 0 m".into()));
            }
            if abl_mode_code == 2 && !(dom_p.abl_alpha.is_finite() && dom_p.abl_alpha >= 0.0) {
                return Err(ctx("ABL power-law exponent α must be >= 0".into()));
            }
            let axis_v = if dim3 { 2_u32 } else { 1_u32 };
            let z_ref_cells = (dom_p.abl_z_ref / dx).max(1.0e-3);
            let param = if abl_mode_code == 1 { (dom_p.abl_z0 / dx).max(1.0e-6) } else { dom_p.abl_alpha };
            let u_ref_abl = if ff0[0].abs() > 0.0 { ff0[0] } else { norm(ff0) };
            h.call(
                &format!("ABL_INLET {abl_mode_code} {:e} {:e} {:e} {axis_v}", u_ref_abl, z_ref_cells, param),
                None,
                T_CMD,
            )
            .map_err(ctx)?;
            cx.log.push(if abl_mode_code == 1 {
                format!(
                    "{name}: log-law ABL inlet on x0 (U_ref = {} m/s at z_ref = {} m, z₀ = {} m, κ = 0.41)",
                    fmt(u_ref_abl * dx / dt),
                    fmt(dom_p.abl_z_ref),
                    fmt(dom_p.abl_z0),
                )
            } else {
                format!(
                    "{name}: power-law ABL inlet on x0 (U_ref = {} m/s at z_ref = {} m, α = {})",
                    fmt(u_ref_abl * dx / dt),
                    fmt(dom_p.abl_z_ref),
                    fmt(dom_p.abl_alpha),
                )
            });
        }
        if dom_p.init_flow {
            if use_comp {
                h.call(&format!("INITFLOW {:e} {:e} {:e} 1 1", ff0[0], ff0[1], ff0[2]), None, T_CMD).map_err(ctx)?;
            } else {
                h.call(&format!("INITFLOW {:e} {:e} {:e} 1", ff0[0], ff0[1], ff0[2]), None, T_CMD).map_err(ctx)?;
            }
        }
        // ---- startup: the far field, the initial flow and the speeds of rotors with a
        // prescribed speed rise smoothly from rest over the ramp instead of at once (an impulsive start sends a pressure wave
        // of about ρ·c·U through the box, which the far-field faces reflect), and a fluid that carries its weight on the
        // lattice starts in hydrostatic equilibrium
        let t_ramp_in = dom_p.t_ramp;
        // axes that are a channel (velocity inlet at one face, pressure outlet at the other): a quarter-wave resonator
        let channel_axes: [bool; 3] = {
            let mut c = [false; 3];
            for &(_, k, bc) in bc_axes {
                c[k] = bc == BCS[3];
            }
            c
        };
        let axis_name = |a: usize| ["x", "y", "z"][a];
        let mut auto_rule = String::new();
        let ramp_steps: u64 = if t_ramp_in < 0.0 {
            if use_comp && ma_inf >= 1.20 {
                cx.log.push(format!(
                    "{name}: automatic startup ramp disabled (0 steps) for supersonic/hypersonic flow (Ma∞ = {}) to avoid choking",
                    fmt(ma_inf)
                ));
                0
            } else {
                // automatic: one acoustic transit of the longest side, L/c = √3·N·Δt, or two periods of the lowest acoustic mode of a
                // channel axis (eight transits, the period being four), the longer one, at most a tenth of the run
                let cap = (0.1 * st.t_end / dt).floor().max(0.0);
                let ar = auto_ramp(n, channel_axes, cap);
                match ar.channel_axis {
                    Some(a) => {
                        auto_rule = format!(
                            "channel: two periods of the lowest acoustic mode of the {} axis (eight acoustic transits, 8·L/c_s)",
                            axis_name(a)
                        );
                        if ar.steps < ar.uncapped {
                            cx.log.push(format!(
                                "{name}: warning: the startup ramp is capped at a tenth of the run ({} s); the channel rule (two periods of the lowest acoustic mode of the {} axis, eight acoustic transits) gives {} s, so that mode is only partly suppressed and the flow rings after the ramp: lengthen the run or average the outputs over a multiple of its period (four transits)",
                                fmt(ar.steps as f64 * dt),
                                axis_name(a),
                                fmt(ar.uncapped as f64 * dt)
                            ));
                        }
                    }
                    None => auto_rule = "one acoustic transit of the box".into(),
                }
                ar.steps
            }
        } else {
            (t_ramp_in / dt).round().max(0.0) as u64
        };
        let hydro = !thermal_on_lbm && !use_comp && norm(f_lat) > 0.0;
        // drops and bubbles start at their Young–Laplace pressure σ·κ
        let laplace = free_surface && sigma_phys > 0.0;
        // what the ramp acts on: the far field and initial flow (unless U∞(0) is zero: a free stream that starts from
        // rest is the user's own ramp), fan zones (both in the lattice), rotors with a prescribed speed and gas inlets
        // with their own flow that does not start from zero (both here)
        let ff_ramp = has_ff && norm(ff0) > 0.0;
        let rotors = members.iter().any(|c| c.kind == "cfd_rotor");
        let fans = members.iter().any(|c| {
            let cp = P { comp: c, project, case };
            c.kind == "cfd_body" && cp.choice("source") == BODY_SOURCES[2] && cp.num("fan_dp0").is_ok_and(|v| v != 0.0)
        });
        let own_inlets = members.iter().any(|c| {
            let cp = P { comp: c, project, case };
            c.kind == INLET
                && cp.choice("mode") != INLET_MODES[1]
                && !crate::cfd::defs::inlet_gas_wired(project, c.id)
                && !crate::cfd::defs::inlet_liquid_wired(project, c.id)
                && cp.func("flow").eval(0.0) > 0.0
        });
        // nothing to ramp in the lattice: ramp=0, so STEP is not split into the ramp's update intervals
        let lattice_ramp = if ff_ramp || fans { ramp_steps } else { 0 };
        let ramp_t =
            if ramp_steps > 0 && (ff_ramp || rotors || fans || own_inlets) { ramp_steps as f64 * dt } else { 0.0 };
        if ramp_t > 0.0 {
            cx.log.push(format!(
                "{name}: startup ramp {} s ({ramp_steps} LBM steps{}): {} rise smoothly from rest",
                fmt(ramp_t),
                if t_ramp_in < 0.0 { format!(", automatic, {auto_rule}") } else { String::new() },
                [
                    (ff_ramp, "the far field and the initial flow"),
                    (rotors, "the speeds of rotors with a prescribed speed"),
                    (fans, "the fan pressure rise of fan zones"),
                    (own_inlets, "the own mass flow of gas inlets"),
                ]
                .iter()
                .filter(|(on, _)| *on)
                .map(|(_, what)| *what)
                .collect::<Vec<_>>()
                .join(", ")
            ));
            // a ramp of the user that is shorter than two periods of the lowest acoustic mode of a channel axis
            if t_ramp_in > 0.0
                && let Some((a, period)) = (0..3)
                    .filter(|&a| channel_axes[a])
                    .map(|a| (a, 8.0 * 3.0_f64.sqrt() * n[a] as f64 * dt))
                    .max_by(|x, y| x.1.total_cmp(&y.1))
                && ramp_t < period
            {
                cx.log.push(format!(
                    "{name}: note: the startup ramp ({} s) is shorter than two periods of the lowest acoustic mode of the {} axis of the channel ({} s, eight acoustic transits): a ramp of one period leaves about half of the mode, two periods a few percent; average the outputs over a multiple of its period (four transits) or lengthen the ramp",
                    fmt(ramp_t),
                    axis_name(a),
                    fmt(period)
                ));
            }
            if rotors && st.dt > 0.0 && ramp_t < 16.0 * st.dt {
                cx.log.push(format!(
                    "{name}: note: the rotor speeds follow the startup ramp once per Run Setup step ({} s), which resolves the {} s ramp coarsely; a smaller step or a longer 'Startup ramp time' spins them up more smoothly",
                    fmt(st.dt),
                    fmt(ramp_t)
                ));
            }
        }
        if lattice_ramp > 0 || hydro || laplace {
            if ver.contains("startup=1") {
                h.call(
                    &format!(
                        "STARTUP ramp={lattice_ramp} farfield={} hydro={} laplace={}",
                        u8::from(ff_ramp),
                        u8::from(hydro),
                        u8::from(laplace)
                    ),
                    None,
                    T_CMD,
                )
                .map_err(ctx)?;
                if hydro {
                    cx.log.push(format!("{name}: the fluid starts in hydrostatic equilibrium under its weight"));
                }
                if laplace {
                    cx.log.push(format!(
                        "{name}: drops and bubbles start at the Young–Laplace pressure σ·κ of their surface"
                    ));
                }
            } else {
                cx.log.push(format!("{name}: warning: omp-lbm has no STARTUP command (startup=1): the far field, the initial flow and fan zones start at once, without the hydrostatic or capillary initial pressure ({ver})"));
            }
        }
        // ---- transported scalars: species mass fractions (mechanism of the Gas Setup) and the passive temperature
        let mut sp_names: Vec<String> =
            dom_p.species.split([',', ';', ' ']).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        let has_inlets = members.iter().any(|c| {
            c.kind == INLET
                && P { comp: c, project, case }.choice("mode") != INLET_MODES[1]
                && !crate::cfd::defs::inlet_liquid_wired(project, c.id)
        });
        // reactions in the flow: their fuels, O2 and products are transported too
        let reaction = &dom_p.reaction;
        let react_on = REACTIONS[1..].contains(&reaction.as_str());
        let react_fuels: Vec<usize> = if react_on {
            let s0 = species_set(project, case, &dp, &sp_names).map_err(ctx)?;
            let fuels = react::fuels(&s0.mech, &dom_p.r_fuels, &s0.idx).map_err(ctx)?;
            let added: Vec<String> = react::species_needed(&s0.mech, &fuels)
                .map_err(ctx)?
                .into_iter()
                .filter(|n| !s0.names.contains(n))
                .collect();
            if !added.is_empty() {
                cx.log.push(format!("{name}: the reactions in the flow transport {} as well", added.join(", ")));
                sp_names.extend(added);
            }
            fuels
        } else {
            vec![]
        };
        let sp = if sp_names.is_empty() && !has_inlets {
            None
        } else {
            Some(species_set(project, case, &dp, &sp_names).map_err(ctx)?)
        };
        let n_sp = sp.as_ref().map_or(0, |s| s.names.len());
        let age_of_air = dom_p.age_of_air;
        let age_idx = age_of_air.then_some(n_sp);
        let n_sp_total = n_sp + usize::from(age_of_air);
        let sc_t = dom_p.sc_t;
        if sc_t < 0.0 || !sc_t.is_finite() {
            return Err(ctx("turbulent Schmidt number Sc_t must be >= 0".into()));
        }
        if n_sp_total > 16 {
            return Err(ctx(format!(
                "at most 16 transported scalars ({n_sp} species{} = {n_sp_total})",
                if age_of_air { " + 1 age of air" } else { "" }
            )));
        }
        if (n_sp_total > 0 || passive || has_inlets) && !ver.contains("species=1") {
            return Err(ctx("omp-lbm does not report transported species support (species=1)".into()));
        }
        if (age_of_air || sc_t > 0.0) && !ver.contains("sct=1") {
            return Err(ctx(format!(
                "Local Mean Age / turbulent Schmidt number requires omp-lbm with sct=1 support ({ver}); rebuild omp-lbm"
            )));
        }
        if n_sp_total > 0 || passive {
            // diffusivities: the species ν/Sc, the temperature k/(ρ·c_p) (lattice units)
            let d_y = nu_lat / dom_p.sc.max(1e-3);
            let d_t = if passive { alpha * dt / (dx * dx) } else { 0.0 };
            let r = h
                .call(&format!("SCALARS {n_sp_total} {} {:e} {:e}", passive as i32, d_y, d_t), None, T_CMD)
                .map_err(ctx)?;
            let bpc = r.first("SCALARS").and_then(|f| f.get(2).and_then(|x| x.parse::<f64>().ok())).unwrap_or(0.0);
            let mut y_init = match sp.as_ref().filter(|s| !s.names.is_empty()) {
                Some(s) => s.pick(&s.y_amb),
                None => Vec::new(),
            };
            if age_of_air {
                y_init.push(0.0);
            }
            if !y_init.is_empty() {
                h.call(
                    &format!("SPINIT {}", y_init.iter().map(|v| format!("{v:e}")).collect::<Vec<_>>().join(" ")),
                    None,
                    T_CMD,
                )
                .map_err(ctx)?;
            }
            if let Some(a_idx) = age_idx {
                h.call(&format!("SCALAR_SOURCE {a_idx} {:e}", dt), None, T_CMD).map_err(ctx)?;
            }
            if sc_t > 0.0 {
                h.call(&format!("SC_T {:e}", sc_t), None, T_CMD).map_err(ctx)?;
            }
            cx.log.push(format!(
                "{name}: transported scalars on the lattice flow (bounded finite volumes, {} bytes per cell): {}{}{}{}{}{}",
                fmt(bpc),
                match sp.as_ref() {
                    Some(s) if !s.names.is_empty() => format!(
                        "species {} (rest: {}), D = ν/Sc = {} m²/s",
                        s.names.join(", "),
                        s.rest,
                        fmt(nu / dom_p.sc.max(1e-3))
                    ),
                    _ => String::new(),
                },
                if n_sp > 0 && age_of_air { "; " } else { "" },
                if age_of_air { "local mean age of fluid τ [s] (source = 1 s/s)" } else { "" },
                if (n_sp > 0 || age_of_air) && passive { "; " } else { "" },
                if passive {
                    format!("passive temperature, α = {} m²/s (no buoyancy)", fmt(alpha))
                } else {
                    String::new()
                },
                if sc_t > 0.0 {
                    format!("; turbulent Schmidt number Sc_t = {} (D_t = ν_sgs / Sc_t)", fmt(sc_t))
                } else {
                    String::new()
                }
            ));
        }
        // ---- reactions of the transported species (global one-step per fuel, per cell after every transport update)
        let mut reacting: Option<Reacting> = None;
        if react_on {
            if !ver.contains("react=1") {
                return Err(ctx("omp-lbm does not report reaction chemistry support (react=1)".into()));
            }
            let s = sp.as_ref().ok_or_else(|| ctx("reactions in the flow need transported species".into()))?;
            let su = crate::gas::link::setup(project, case).map_err(ctx)?;
            let mut rate =
                react::Rate { mult: dom_p.r_scale.max(0.0), ea: Some(dom_p.r_ea * 1e3).filter(|e| *e > 0.0) };
            let mut how = format!(
                "Westbrook–Dryer rates{}",
                if rate.mult != 1.0 || rate.ea.is_some() {
                    format!(
                        " (× {}{})",
                        fmt(rate.mult),
                        rate.ea.map(|e| format!(", Ea = {} kJ/mol", fmt(e / 1e6))).unwrap_or_default()
                    )
                } else {
                    String::new()
                }
            );
            if reaction.as_str() == REACTIONS[2] {
                // the multiplier and activation energy that give Cantera's constant-volume ignition delays of the fuels at
                // the calibration equivalence ratio in the oxidizer of the Gas Setup
                let fuel_spec =
                    react_fuels.iter().map(|k| format!("{}:1", s.mech.species[*k].name)).collect::<Vec<_>>().join(", ");
                let (t1, t2, pc, phi) = (dom_p.cal_t1, dom_p.cal_t2, dom_p.cal_p, dom_p.cal_phi);
                let cal = s.mech.fuel_air(&fuel_spec, &su.oxidizer, phi.max(1e-3)).and_then(|y| {
                    crate::gas::chem::Chem::new(s.mech.clone(), true).and_then(|mut c| c.calibrate(&y, pc, t1, t2))
                });
                match cal {
                    Ok((mult, ea, tau1, tau2)) => {
                        rate = react::Rate { mult, ea: Some(ea) };
                        how = format!(
                            "one-step rates calibrated to Cantera ignition delays {} s at {t1} K and {} s at {t2} K ({} Pa, φ = {}): rate × {}, Ea = {} kJ/mol",
                            fmt(tau1),
                            fmt(tau2),
                            fmt(pc),
                            fmt(phi),
                            fmt(mult),
                            fmt(ea / 1e6)
                        );
                    }
                    Err(e) => cx.log.push(format!(
                        "{name}: warning: calibration of the reactions not possible ({e}): Westbrook–Dryer rates used"
                    )),
                }
            }
            let heat = thermal_on_lbm || passive;
            let tab = react::Table::build(
                &s.mech,
                &s.idx,
                &react_fuels,
                &s.y_amb,
                s.w_rest,
                rate,
                t0,
                cp,
                t_span,
                heat,
                su.p_amb,
                dt,
                dom_p.r_dtmax.max(0.1),
            )
            .map_err(ctx)?;
            let (line, pay) = tab.command();
            h.call(&line, Some(&pay), T_CMD).map_err(ctx)?;
            let y_amb = s.pick(&s.y_amb);
            let rates: Vec<String> = tab
                .steps
                .iter()
                .enumerate()
                .map(|(q, st)| {
                    format!(
                        "{} (q = {} MJ/kg, k(T0) = {} 1/s)",
                        st.fuel,
                        fmt(st.q / 1e6),
                        fmt(tab.rate_constant(q, &y_amb, t0))
                    )
                })
                .collect();
            cx.log.push(format!(
                "{name}: reactions in the flow: {} + O2 → products (CO2, H2O, N2), {how}, at {} Pa; {}",
                rates.join(", "),
                fmt(su.p_amb),
                if heat { "the heat of reaction goes into the fluid temperature".to_string() } else { "no temperature field: isothermal kinetics at the fluid temperature (the heat release is reported only)".to_string() }
            ));
            // the lattice has a constant density: the burning gas does not expand
            let dta = tab.dt_ad(&y_amb);
            if dta > 0.3 * t0 {
                cx.log.push(format!("{name}: warning: the ambient mixture releases heat for a temperature rise of {} K ({} % of T0): the constant-density lattice does not expand the burning gas (velocities too low by up to the density ratio {}); the model is meant for low heat release (dilute fuel) or volumetric reaction zones", fmt(dta), fmt((100.0 * dta / t0).round()), fmt(1.0 + dta / t0)));
            }
            let nr = tab.steps.len();
            reacting = Some(Reacting {
                tab,
                burned: vec![0.0; nr],
                fed: vec![0.0; nr],
                q: 0.0,
                sub: 0.0,
                warned: dta > 0.3 * t0,
            });
        }
        let mut dom = Dom {
            comp: name.clone(),
            helper: h,
            dim3,
            thermal: thermal_on_lbm,
            n,
            dx,
            dt,
            rho,
            nu,
            k,
            cp,
            beta,
            t0,
            t_span,
            span,
            center,
            follow,
            lo,
            v_frame,
            u_inf: u_inf.clone(),
            dir,
            has_ff,
            ramp_t,
            last_ff: ff0,
            steps: 0,
            revox: dom_p.revox.max(1) as i32,
            objs: vec![],
            probes: vec![],
            samples: vec![],
            sampled: vec![],
            plane: (2, 0, 1),
            vol: None,
            viz: DomainViz::default(),
            umax: 0.0,
            mlups: 0.0,
            gpu_busy_secs: 0.0,
            u_rel: sub(scale(dir, u_inf.eval(0.0)), v_frame),
            warnings: vec![],
            fast_warned: false,
            gforce: false,
            f_vol_base: f_lat,
            last_gf: f_lat,
            wall_force: false,
            follow_loads: None,
            follow_f: [0.0; 3],
            follow_tq: [0.0; 3],
            follow_mass: 0.0,
            follow_f_app: [0.0; 3],
            follow_tq_app: [0.0; 3],
            follow_has_app: false,
            passive,
            sp,
            age_idx,
            moving_floor,
            _abl_active: abl_active,
            inlets: vec![],
            sampled_y: vec![],
            sc_out: vec![],
            sc_sub: 0.0,
            sc_in: vec![],
            react: reacting,
            zero_checked: false,
            zero_seen: vec![],
            zero_from: None,
            step_dt: 0.0,
            heat_fluid: None,
            backflow_warned: false,
            fsi_iter,
            fsi_tol,
            cpl_iters: 0.0,
            cpl_res: 0.0,
            saved: None,
            free_surface,
            fs_mass: 0.0,
            fs_vol: 0.0,
            fs_iface: 0.0,
            fs_iface_area: 0.0,
            t_fluid_min: t0,
            t_fluid_max: t0,
            total_mass: if free_surface {
                0.0
            } else {
                // Match VolFrame / 2D-plane fluid-cell mass by excluding 1-cell solid boundary
                // layers on no-slip wall faces so t = 0 has no artificial step drop on frame 1.
                // (a free-slip face carries the same solid layer at rest)
                let layer = |bc: &str| bc == BCS[2] || bc == BCS[4];
                let fx = if layer(&dom_p.bc_x) { n[0].saturating_sub(2) } else { n[0] };
                let fy = if layer(&dom_p.bc_y) { n[1].saturating_sub(2) } else { n[1] };
                let fz = if dim3 {
                    if layer(&dom_p.bc_z) { n[2].saturating_sub(2) } else { n[2] }
                } else {
                    1
                };
                rho * (fx as f64 * dx) * (fy as f64 * dx) * if dim3 { fz as f64 * dx } else { span }
            },
            record_stats: dom_p.record_stats,
            record_vorticity: dom_p.record_vorticity,
            rheo_cy,
            rheo_params: (nu_zero, nu_inf, cy_lambda, cy_n, cy_a),
            stats_plane: None,
            stats_vol: None,
            mean_u_rms: 0.0,
            max_nu_eff: nu,
            max_vort: 0.0,
            frozen_flow_after,
            frozen_active: false,
            can_freeze: ver.contains("frozen=1"),
            has_pstats: ver.contains("pstats=1"),
            buoyancy_active: buoy_lbm,
            auto_frozen: false,
            auto_freeze_logged: false,
            auto_freeze_streak: 0,
            auto_freeze_prev: None,
            part_sets: vec![],
            fwh: vec![],
            sprays: vec![],
            g_dom,
            clouds: vec![],
            last_vol_vel: None,
            async_flight: None,
            step_calls: 0,
            t_end: st.t_end,
            batch_dt_acc: 0.0,
            batch_steps_skipped: 0,
            last_rotor_omega: vec![],
            rt_fast_mode: rt_fast_build,
            mhd_live: None,
            dep_lives: vec![],
            compressible: use_comp,
            c0_phys: mach_info.c0,
            theta0,
            theta_stag: mach_info.theta_stag,
            t0_stag_k: mach_info.t0_stag_k,
            ma_ref: mach_info.ma_ref,
            ma_regime: mach_reg.ma_ref,
            ibb_on: false,
            ibb_links: 0.0,
            ibb_fallbacks: 0.0,
            ref_on: false,
            ref_levels: 0.0,
            ref_cells: 0.0,
            ref_off_noted: false,
            ref_follow: None,
            ref_follow_stopped: false,
            ref_follow_shifts: 0.0,
            ref_follow_read: false,
            ma_max: 0.0,
            rho_min: rho,
            rho_max: rho,
        };
        if let Some((b, _)) = follow {
            if thermal_on_lbm {
                cx.log.push(format!("{name}: warning: with heat transfer on, the fluid does not get the fictitious force of the box's acceleration (the volume force of the thermal lattice is the gravity of its buoyancy): forces on bodies are approximate while the followed body accelerates"));
            } else if ver.contains("gforce=1") {
                dom.gforce = true;
            } else {
                cx.log.push(format!("{name}: warning: omp-lbm has no GFORCE command: the fluid does not get the fictitious force of the box's acceleration"));
            }
            let any_wall = dp.choice("bc_x") == BCS[2]
                || dp.choice("bc_y") == BCS[2]
                || (dim3 && dp.choice("bc_z") == BCS[2]);
            if any_wall {
                let mut f = [0i32; 6];
                for (k, slot) in f.iter_mut().enumerate() {
                    let fid = cx.sim.function(0, &[0.0])?;
                    let mut e = [0.0; 3];
                    e[k % 3] = 1.0;
                    cx.sim.body_load(b, k >= 3, [0.0; 3], e, true, fid)?;
                    *slot = fid;
                }
                dom.helper.call("WALL_FORCE 1", None, T_CMD).map_err(ctx)?;
                dom.wall_force = true;
                dom.follow_mass = cx.sim.body_get_ext(b)[10].max(0.0);
                dom.follow_loads = Some(f);
            }
        }
        // ---- objects (and their geometry for the 3D view of the results, in the order of `dom.objs`)
        let mut next_id: u8 = 0;
        let mut next_part_id: u16 = 0;
        let mut next_porous_id: u16 = 0;
        let mut shapes: Vec<ObjViz> = vec![];
        let mut probes3: Vec<ProbeViz> = vec![];
        let mut surfs: Vec<SurfViz> = vec![];
        let mut part_set_viz: Vec<PartSetViz> = vec![];
        if rheo_cy {
            // Convert physical Carreau-Yasuda parameters to lattice units:
            // ν_lat = ν · Δt / Δx², γ̇_lat = γ̇ · Δt => λ_lat = λ / Δt (λ·γ̇ is dimensionless).
            let nu0_lat = nu_zero * dt / (dx * dx);
            let nu_inf_lat = nu_inf * dt / (dx * dx);
            let lambda_lat = cy_lambda / dt;
            dom.helper
                .call(
                    &format!("RHEOLOGY {:e} {:e} {:e} {:e} {:e}", nu0_lat, nu_inf_lat, lambda_lat, cy_n, cy_a),
                    None,
                    T_CMD,
                )
                .map_err(ctx)?;
            cx.log.push(format!(
                "{name}: Carreau-Yasuda rheology (ν₀ = {} m²/s, ν_∞ = {} m²/s, λ = {} s, n = {}, a = {})",
                fmt(nu_zero),
                fmt(nu_inf),
                fmt(cy_lambda),
                fmt(cy_n),
                fmt(cy_a),
            ));
        }
        if frozen_flow_after > 0.0 {
            cx.log.push(format!("{name}: frozen-flow CHT acceleration armed after t = {} s", fmt(frozen_flow_after),));
        }
        if free_surface {
            let sigma_lat = sigma_phys * dt * dt / (rho * dx * dx * dx);
            dom.helper.call(&format!("SURFTENS {:e}", sigma_lat), None, T_CMD).map_err(ctx)?;
            if ver.contains("contact=1") {
                dom.helper.call(&format!("CONTACT_ANGLE {:e}", contact_angle_deg), None, T_CMD).map_err(ctx)?;
            }
            cx.log.push(format!(
                "{name}: free-surface VOF enabled (σ = {} N/m, lattice σ_lat = {:e}, θ_w = {}°{})",
                fmt(sigma_phys),
                sigma_lat,
                fmt(contact_angle_deg),
                if norm(g_dom) > 0.0 { format!(", g_lat = {:e}", norm(f_lat)) } else { String::new() }
            ));
        }
        let (mhd_b, mhd_sigma, mhd_e, mhd_wall_c) =
            (dom_p.mhd_b_vec, dom_p.mhd_sigma, dom_p.mhd_e_vec, dom_p.mhd_wall_c);
        if mhd_sigma < 0.0 {
            return Err(ctx("MHD electrical conductivity σ must be >= 0".into()));
        }
        if mhd_wall_c < 0.0 && (mhd_wall_c + 1.0).abs() > 1e-5 {
            return Err(ctx("MHD wall conductance ratio c_w must be >= 0 (or −1 for fixed E)".into()));
        }
        if let Some(mag_comp_id) = crate::cfd::defs::wired_peer_comp(project, d.id, "mag") {
            if mhd_sigma > 0.0 {
                if !ver.contains("mhd=1") {
                    return Err(ctx("omp-lbm does not report MHD support (mhd=1)".into()));
                }
                if free_surface {
                    return Err(ctx("MHD is not supported with 'Free surface (VOF)'".into()));
                }
                let sigma_lat = mhd_sigma * dt / rho;
                let e_lat = scale(mhd_e, dt / dx);
                let size_box = [n[0] as f64 * dx, n[1] as f64 * dx, if dim3 { n[2] as f64 * dx } else { span }];
                let mut sample_pts = Vec::new();
                let ks: &[f64] = if dim3 { &[0.25, 0.5, 0.75] } else { &[0.5] };
                for &fz in ks {
                    for &fy in &[0.25, 0.5, 0.75] {
                        for &fx in &[0.25, 0.5, 0.75] {
                            sample_pts.push([
                                dom.lo[0] + fx * size_box[0],
                                dom.lo[1] + fy * size_box[1],
                                dom.lo[2] + fz * size_box[2],
                            ]);
                        }
                    }
                }
                dom.mhd_live = Some(MhdLive {
                    mag_comp_id,
                    sample_pts,
                    sigma_lat,
                    e_lat,
                    wall_c: mhd_wall_c,
                    last_b: mhd_b,
                    sent_once: false,
                });
                cx.log.push(format!(
                    "{name}: MHD Lorentz J×B wired to live magnetic domain (σ = {} S/m, σ_lat = {:e})",
                    fmt(mhd_sigma),
                    sigma_lat
                ));
            } else {
                cx.log.push(format!(
                    "{name}: warning: 'mag' interface is wired, but mhd_sigma = 0 S/m (MHD Lorentz forcing disabled)"
                ));
            }
        }
        if mhd_sigma > 0.0 && norm(mhd_b) > 0.0 {
            if !ver.contains("mhd=1") {
                return Err(ctx("omp-lbm does not report MHD support (mhd=1)".into()));
            }
            if free_surface {
                return Err(ctx("MHD is not supported with 'Free surface (VOF)'".into()));
            }
            let sigma_lat = mhd_sigma * dt / rho;
            let e_lat = scale(mhd_e, dt / dx);
            dom.helper
                .call(
                    &format!(
                        "MHD {:e} {:e} {:e} {:e} Ex={:e} Ey={:e} Ez={:e} wc={:e}",
                        mhd_b[0], mhd_b[1], mhd_b[2], sigma_lat, e_lat[0], e_lat[1], e_lat[2], mhd_wall_c
                    ),
                    None,
                    T_CMD,
                )
                .map_err(ctx)?;
            let ha_per_m = norm(mhd_b) * (mhd_sigma / (rho * nu)).sqrt();
            let cw_desc = if mhd_wall_c >= 0.0 {
                format!("induced E, c_w = {}", fmt(mhd_wall_c))
            } else {
                format!("fixed E = ({}, {}, {}) V/m", fmt(mhd_e[0]), fmt(mhd_e[1]), fmt(mhd_e[2]))
            };
            cx.log.push(format!(
                "{name}: MHD Lorentz J×B active (B = ({}, {}, {}) T, σ = {} S/m, Ha/L = {:.2} m⁻¹, σ_lat = {:e}, {cw_desc})",
                fmt(mhd_b[0]), fmt(mhd_b[1]), fmt(mhd_b[2]), fmt(mhd_sigma), ha_per_m, sigma_lat
            ));
        }
        let mut solid_polys_2d: Vec<Vec<[f64; 2]>> = vec![];
        // grid refinement: what may get a box (base cells from the lattice origin) and the solids a box must keep clear of
        let mut ref_cands: Vec<RefineCand> = vec![];
        let mut ref_solids: Vec<SolidBox> = vec![];
        // objects that may move or turn: their travel [m] and whether it is the automatic one
        let mut ref_travel: HashMap<String, (f64, bool)> = HashMap::new();
        // helper object id of each solid that may get a box (the level of the helper follows an object by its id)
        let mut ref_ids: HashMap<String, u8> = HashMap::new();
        for m in &members {
            let mp = P { comp: m, project, case };
            let mname = m.name.clone();
            let mctx = |e: String| if e.starts_with(&mname) { e } else { format!("{mname}: {e}") };
            match m.kind.as_str() {
                k if k == LIQUID => {
                    if !free_surface {
                        return Err(mctx(format!("'{}' requires 'Free surface (VOF)' enabled on {name}", mname)));
                    }
                    let lp = cfd_params::CfdLiquidParams::try_read(&mp)?;
                    if lp.source == LIQUID_SOURCES[0] {
                        let (c, sz) = (lp.center, lp.size);
                        if sz[0] <= 0.0 || sz[1] <= 0.0 || (dim3 && sz[2] <= 0.0) {
                            return Err(mctx("liquid box size must be positive".into()));
                        }
                        let lo_w = sub(c, scale(sz, 0.5));
                        let hi_w = add(c, scale(sz, 0.5));
                        let x0 = (lo_w[0] - dom.lo[0]) / dx;
                        let y0 = (lo_w[1] - dom.lo[1]) / dx;
                        let z0 = if dim3 { (lo_w[2] - dom.lo[2]) / dx } else { 0.0 };
                        let x1 = (hi_w[0] - dom.lo[0]) / dx;
                        let y1 = (hi_w[1] - dom.lo[1]) / dx;
                        let z1 = if dim3 { (hi_w[2] - dom.lo[2]) / dx } else { 1.0 };
                        dom.helper
                            .call(&format!("FILL box {x0:e} {y0:e} {z0:e} {x1:e} {y1:e} {z1:e}"), None, T_CMD)
                            .map_err(mctx)?;
                        cx.log.push(format!(
                            "{mname}: VOF liquid box [{:.3}..{:.3}]×[{:.3}..{:.3}]×[{:.3}..{:.3}] m",
                            lo_w[0], hi_w[0], lo_w[1], hi_w[1], lo_w[2], hi_w[2]
                        ));
                    } else if lp.source == LIQUID_SOURCES[1] {
                        let (c, rad) = (lp.center, lp.radius);
                        if rad <= 0.0 {
                            return Err(mctx("liquid sphere/circle radius must be positive".into()));
                        }
                        if dim3 {
                            let mesh = geom::sphere_mesh(rad, geom::round_segments(rad, dx, geom::SPHERE_SEGMENTS_MAX).div_ceil(2));
                            let flat: Vec<f32> = mesh
                                .iter()
                                .flat_map(|t| {
                                    t.iter().flat_map(|p| {
                                        let w = add(c, *p);
                                        let cl = scale(sub(w, dom.lo), 1.0 / dx);
                                        [cl[0] as f32, cl[1] as f32, cl[2] as f32]
                                    })
                                })
                                .collect();
                            dom.helper.send("FILL mesh", None).map_err(mctx)?;
                            dom.helper.call(&format!("MESH {}", mesh.len()), Some(&flat), T_CMD).map_err(mctx)?;
                        } else {
                            let poly = geom::circle(rad, geom::round_segments(rad, dx, geom::ROUND_SEGMENTS_MAX));
                            let flat: Vec<f32> = poly
                                .iter()
                                .flat_map(|p| {
                                    [((c[0] + p[0] - dom.lo[0]) / dx) as f32, ((c[1] + p[1] - dom.lo[1]) / dx) as f32]
                                })
                                .collect();
                            dom.helper.send("FILL poly", None).map_err(mctx)?;
                            dom.helper.call(&format!("POLY {}", poly.len()), Some(&flat), T_CMD).map_err(mctx)?;
                        }
                        cx.log.push(format!(
                            "{mname}: VOF liquid {} at ({}, {}, {}) m, R = {} m",
                            if dim3 { "sphere" } else { "circle" },
                            fmt(c[0]),
                            fmt(c[1]),
                            fmt(c[2]),
                            fmt(rad)
                        ));
                    } else {
                        let Some(gr) = &m.geom else {
                            return Err(mctx("bind a Geometry Asset to define the liquid region".into()));
                        };
                        let asset = project
                            .geometry(gr.asset_id)
                            .ok_or_else(|| mctx(format!("Geometry Asset #{} not found", gr.asset_id)))?;
                        let (mesh, poly, _) = asset_to_cfd_geom_dx(project, case, asset, dim3, None, Some(dx)).map_err(mctx)?;
                        if dim3 {
                            if mesh.is_empty() {
                                return Err(mctx("liquid Geometry Asset produced an empty mesh".into()));
                            }
                            let flat: Vec<f32> = mesh
                                .iter()
                                .flat_map(|t| {
                                    t.iter().flat_map(|p| {
                                        let cl = scale(sub(*p, dom.lo), 1.0 / dx);
                                        [cl[0] as f32, cl[1] as f32, cl[2] as f32]
                                    })
                                })
                                .collect();
                            dom.helper.send("FILL mesh", None).map_err(mctx)?;
                            dom.helper.call(&format!("MESH {}", mesh.len()), Some(&flat), T_CMD).map_err(mctx)?;
                            cx.log.push(format!("{mname}: VOF liquid mesh ({} triangles)", mesh.len()));
                        } else {
                            if poly.len() < 3 {
                                return Err(mctx("liquid Geometry Asset produced an empty 2D polygon".into()));
                            }
                            let flat: Vec<f32> = poly
                                .iter()
                                .flat_map(|p| [((p[0] - dom.lo[0]) / dx) as f32, ((p[1] - dom.lo[1]) / dx) as f32])
                                .collect();
                            dom.helper.send("FILL poly", None).map_err(mctx)?;
                            dom.helper.call(&format!("POLY {}", poly.len()), Some(&flat), T_CMD).map_err(mctx)?;
                            cx.log.push(format!("{mname}: VOF liquid polygon ({} vertices)", poly.len()));
                        }
                    }
                }
                k if k == PARTICLES && mp.choice("mode") == PARTICLE_MODES[2] => {
                    // droplet parcels advanced on the host (cfd/spray.rs) with the gas velocity of the lattice
                    if dom.follow.is_some() {
                        return Err(mctx(format!("droplets need a fixed box: {name} follows a body")));
                    }
                    let pp = cfd_params::CfdParticlesParams::try_read(&mp)?;
                    let (rho_l, d0) = (pp.rho_p, pp.diameter);
                    if !(rho_l > 0.0 && d0 > 0.0) {
                        return Err(mctx("droplet density and diameter must be positive".into()));
                    }
                    let mut v0 = pp.v0;
                    if !dim3 {
                        v0[2] = 0.0;
                    }
                    let pts_w = seed_particle_positions(project, case, m, dim3, center[2], None).map_err(mctx)?;
                    let evap = match pp.evaporation.as_str() {
                        e if e == EVAP_MODES[1] => spray::Evaporation::Isothermal(pp.t_drop),
                        e if e == EVAP_MODES[2] => spray::Evaporation::Lumped,
                        _ => spray::Evaporation::Off,
                    };
                    let t_drop = pp.t_drop;
                    let liquid = spray::Liquid {
                        rho: rho_l,
                        cp: pp.cp_l,
                        l_v: pp.h_lv,
                        m_v: pp.m_vap,
                        t_boil: pp.t_boil,
                        p_ref: 101_325.0,
                        d_v: pp.d_vap,
                    };
                    let p_gas = pp.p_gas;
                    if !(liquid.cp > 0.0
                        && liquid.l_v > 0.0
                        && liquid.m_v > 0.0
                        && liquid.t_boil > 0.0
                        && liquid.d_v > 0.0
                        && p_gas > 0.0
                        && t_drop > 0.0)
                    {
                        return Err(mctx("the liquid properties (c_p, latent heat, molar mass, boiling temperature, diffusivity), the gas pressure and the droplet temperature must be positive".into()));
                    }
                    let gas = spray::Gas {
                        rho: dom.rho,
                        mu: dom.rho * nu_phys,
                        k: dom.k,
                        cp: dom.cp,
                        t: dom.t0,
                        p: p_gas,
                        m_g: 0.028_96,
                        y_inf: pp.y_inf.clamp(0.0, 0.999),
                    };
                    let erosion = if pp.erosion == EROSION_MODES[1] {
                        let face = FACES.iter().position(|f| *f == pp.erosion_wall).unwrap_or(2);
                        if !dim3 && face >= 4 {
                            return Err(mctx(
                                "a 2D domain has no z faces: choose an x or y face as the eroding wall".into(),
                            ));
                        }
                        let (fs_, psi, kf) = (pp.flow_stress, pp.fin_psi, pp.fin_k);
                        if !(fs_ > 0.0 && psi > 0.0 && kf > 0.0) {
                            return Err(mctx("the Finnie flow stress, ψ and K must be positive".into()));
                        }
                        Some((face, fs_, psi, kf))
                    } else {
                        None
                    };
                    // droplets are reflected or deposited at closed faces; a free-slip face is a closed face
                    let closed = |bc: &str| bc == BCS[2] || bc == BCS[4];
                    let noslip = [closed(&dom_p.bc_x), closed(&dom_p.bc_y), closed(&dom_p.bc_z)];
                    let size_b = [n[0] as f64 * dx, n[1] as f64 * dx, if dim3 { n[2] as f64 * dx } else { span }];
                    let sp_idx = dom.sprays.len();
                    let two_way_spray = pp.spray_two_way;
                    if two_way_spray && free_surface && !matches!(evap, spray::Evaporation::Off) {
                        return Err(mctx(format!(
                            "two-way evaporating droplets need a single-phase domain: {name} has 'Free surface (VOF)' enabled"
                        )));
                    }
                    let sp = post::SprayParams {
                        liquid,
                        gas,
                        evaporation: evap,
                        gravity: if dim3 { g_dom } else { [g_dom[0], g_dom[1], 0.0] },
                        lo: dom.lo,
                        size: size_b,
                        dim3,
                        weight: pp.weight.max(0.0),
                        noslip,
                        erosion,
                        rest: pp.restitution.clamp(0.0, 1.0),
                        d_min: 0.01 * d0,
                        two_way: two_way_spray,
                        vforce_id: 2000 + sp_idx as i64,
                        src_base: 40_000 + (sp_idx as i64) * 512,
                    };
                    let rt = post::SprayRt::new(&mname, &pts_w, v0, d0, t_drop, sp);
                    let mode_tag = if two_way_spray { "two-way" } else { "one-way" };
                    cx.log.push(format!(
                        "{mname}: {} droplet parcels (d = {} m, ρ_l = {} kg/m³, evaporation: {}, erosion: {}), {mode_tag} with the gas of {name}",
                        pts_w.len(), fmt(d0), fmt(rho_l), pp.evaporation, pp.erosion
                    ));
                    dom.sprays.push(rt);
                }
                k if k == PARTICLES => {
                    if next_part_id > 255 {
                        return Err(mctx("too many particle sets in one CFD domain (256)".into()));
                    }
                    let id = next_part_id;
                    next_part_id += 1;
                    let pp = cfd_params::CfdParticlesParams::try_read(&mp)?;
                    let coupled = pp.mode == PARTICLE_MODES[1];
                    let (rho_p_phys, d_phys) = (pp.rho_p, pp.diameter);
                    if rho_p_phys <= 0.0 || d_phys <= 0.0 {
                        return Err(mctx("particle density and diameter must be positive".into()));
                    }
                    let rest = pp.restitution.clamp(0.0, 1.0);
                    let stride = pp.stride.max(1) as usize;
                    let mut v0 = pp.v0;
                    if !dim3 {
                        v0[2] = 0.0;
                    }
                    let pts_w = seed_particle_positions(project, case, m, dim3, center[2], None).map_err(mctx)?;
                    let count = pts_w.len();
                    let mut pay = Vec::with_capacity(3 * count);
                    for p in &pts_w {
                        let cl = dom.to_lat(*p);
                        pay.extend_from_slice(&[cl[0] as f32, cl[1] as f32, cl[2] as f32]);
                    }
                    let rho_p_lat = rho_p_phys / rho;
                    let d_lat = d_phys / dx;
                    let mut u0 = scale(sub(v0, v_frame), dt / dx);
                    if !dim3 {
                        u0[2] = 0.0;
                    }
                    let mode_tok = if coupled { "coupled" } else { "passive" };
                    let cmd = format!(
                        "PSEED {id} {count} {mode_tok} {:e} d={:e} vx={:e} vy={:e} vz={:e} e={:e} stride={stride}",
                        rho_p_lat, d_lat, u0[0], u0[1], u0[2], rest
                    );
                    dom.helper.call(&cmd, Some(&pay), T_CMD).map_err(mctx)?;
                    if coupled && d_lat > 0.5 {
                        cx.log.push(format!("{mname}: warning: particle diameter d = {} m ({} cells > 0.5 cells): point-particle drag accuracy degrades above ~0.5 cells; consider CFD Immersed Body for large particles", fmt(d_phys), fmt(d_lat)));
                    }
                    let m_p = rho_p_phys * (PI / 6.0) * d_phys.powi(3);
                    let mut sum_pos = [0.0; 3];
                    for pt in &pts_w {
                        for a in 0..3 {
                            sum_pos[a] += pt[a];
                        }
                    }
                    let mean_pos = scale(sum_pos, 1.0 / count as f64);
                    let v2_0 = dot(v0, v0);
                    let spd0 = v2_0.sqrt();
                    cx.log.push(format!(
                        "{mname}: seeded {count} {mode_tok} particles (id {id}, ρ_p = {} kg/m³, d = {} m = {} cells, e = {}, stride = {stride})",
                        fmt(rho_p_phys), fmt(d_phys), fmt(d_lat), fmt(rest)
                    ));
                    if pp.dep {
                        if !ver.contains("dep=1") {
                            return Err(mctx("omp-lbm does not report DEP support (dep=1)".into()));
                        }
                        let eps_r_m = pp.dep_eps_r_m;
                        if eps_r_m <= 0.0 {
                            return Err(mctx("DEP medium relative permittivity ε_r,m must be positive".into()));
                        }
                        let r_p = 0.5 * d_phys;
                        let re_cm = if pp.dep_cm_mode == DEP_CM_MODES[0] {
                            pp.dep_cm_re
                        } else {
                            let (sigma_m, eps_r_p, sigma_p, freq) =
                                (pp.dep_sigma_m, pp.dep_eps_r_p, pp.dep_sigma_p, pp.dep_freq);
                            if sigma_m < 0.0 || eps_r_p <= 0.0 || sigma_p < 0.0 || freq <= 0.0 {
                                return Err(mctx("DEP dielectric parameters require ε_r > 0, σ >= 0, f > 0".into()));
                            }
                            let med = DepMedium {
                                rel_perm: eps_r_m,
                                sigma_s_m: sigma_m,
                                viscosity_pa_s: rho * nu,
                                density_kg_m3: rho,
                            };
                            let part = DepParticle::Homogeneous {
                                radius_m: r_p,
                                rel_perm: eps_r_p,
                                sigma_s_m: sigma_p,
                                density_kg_m3: rho_p_phys,
                            };
                            clausius_mossotti(&part, &med, freq).re
                        };
                        let grad = pp.dep_grad_e2;
                        let gz = if dim3 { grad[2] } else { 0.0 };
                        let eps_m = eps_r_m * EPS0;
                        let alpha_phys = 2.0 * PI * r_p.powi(3) * eps_m * re_cm;
                        let alpha_lat = alpha_phys * dt * dt / (rho * dx.powi(4));
                        if let Some(electro_comp_id) = crate::cfd::defs::wired_peer_comp(project, m.id, "electro") {
                            let grid_dims = [n[0].min(32), n[1].min(32), if dim3 { n[2].min(32) } else { 1 }];
                            let size_box =
                                [n[0] as f64 * dx, n[1] as f64 * dx, if dim3 { n[2] as f64 * dx } else { span }];
                            dom.dep_lives.push(DepLive {
                                part_id: id,
                                electro_comp_id,
                                alpha_lat,
                                dims: grid_dims,
                                lo: dom.lo,
                                size: size_box,
                                dim3,
                                last_sig: None,
                            });
                            cx.log.push(format!(
                                "{mname}: live DEP enabled from electrostatic FE part (id {id}, Re[f_CM] = {}, ε_r,m = {}, α = {:e} N·m³/V², grid {}×{}×{})",
                                fmt(re_cm), fmt(eps_r_m), alpha_phys, grid_dims[0], grid_dims[1], grid_dims[2]
                            ));
                        } else {
                            dom.helper
                                .call(
                                    &format!("DEP_FIELD {id} {alpha_lat:e} uniform {:e} {:e} {gz:e}", grad[0], grad[1]),
                                    None,
                                    T_CMD,
                                )
                                .map_err(mctx)?;
                            let f_dep_mag = (alpha_phys * (grad[0] * grad[0] + grad[1] * grad[1] + gz * gz).sqrt()).abs();
                            let v_dep = f_dep_mag / (6.0 * PI * (rho * nu) * r_p);
                            cx.log.push(format!(
                                "{mname}: DEP enabled (Re[f_CM] = {}, ε_r,m = {}, α = {:e} N·m³/V², Stokes drift v_DEP = {:e} m/s)",
                                fmt(re_cm), fmt(eps_r_m), alpha_phys, v_dep
                            ));
                        }
                    }
                    dom.part_sets.push(PartSet {
                        comp: mname.clone(),
                        id,
                        coupled,
                        m_p,
                        active_count: count as f64,
                        mean_pos,
                        mean_vel: v0,
                        mean_speed: spd0,
                        max_speed: spd0,
                        kinetic_energy: 0.5 * m_p * v2_0 * (count as f64),
                    });
                    part_set_viz.push(PartSetViz {
                        comp: mname,
                        id,
                        coupled,
                        diameter: d_phys,
                        density: rho_p_phys,
                        is_liquid: false,
                    });
                }
                k if k == INLET => {
                    let ip = cfd_params::CfdInletParams::try_read(&mp)?;
                    if ip.mode == INLET_MODES[1] {
                        if !free_surface {
                            return Err(mctx(format!(
                                "wave-maker mode requires 'Free surface (VOF)' enabled on {name}"
                            )));
                        }
                        if crate::cfd::defs::inlet_gas_wired(project, m.id) {
                            return Err(mctx("wave-maker inlet cannot connect its 'gas' interface".into()));
                        }
                        if !ver.contains("wave=1") {
                            return Err(mctx("omp-lbm does not report wave-maker support (wave=1)".into()));
                        }
                        let bsize = [n[0] as f64 * dx, n[1] as f64 * dx, n[2] as f64 * dx];
                        let lo_asset = sub(center_in, scale(bsize, 0.5));
                        let spec = inlet_spec(project, case, d, m, lo_asset, bsize, dim3).map_err(mctx)?;
                        let fi = spec.fi;
                        if !dim3 && fi >= 4 {
                            return Err(mctx(
                                "a 2D domain has no z faces: put the wave maker on an x or y face".into(),
                            ));
                        }
                        let (amp, period, depth_m, gamma, n_comp) = (
                            ip.wave_amp,
                            ip.wave_period,
                            ip.wave_depth,
                            ip.jonswap_gamma.max(0.0),
                            ip.wave_components.clamp(1, 256),
                        );
                        if amp <= 0.0 || period <= 0.0 || depth_m < 0.0 {
                            return Err(mctx(
                                "wave maker requires wave_amp > 0, wave_period > 0, and wave_depth >= 0".into(),
                            ));
                        }
                        let v_ax = if !dim3 {
                            if g_dom[0].abs() > g_dom[1].abs() { 0 } else { 1 }
                        } else if g_dom[0].abs() >= g_dom[1].abs() && g_dom[0].abs() >= g_dom[2].abs() {
                            0
                        } else if g_dom[1].abs() >= g_dom[2].abs() {
                            1
                        } else {
                            2
                        };
                        let depth_lat = if depth_m > 0.0 { depth_m / dx } else { 0.5 * (n[v_ax] as f64) };
                        let face_str = ["x0", "x1", "y0", "y1", "z0", "z1"][fi];
                        dom.helper
                            .call(
                                &format!(
                                    "WAVE {face_str} {:e} {:e} {:e} {:e} {n_comp}",
                                    amp / dx,
                                    period / dt,
                                    depth_lat,
                                    gamma,
                                ),
                                None,
                                T_CMD,
                            )
                            .map_err(mctx)?;
                        cx.log.push(format!(
                            "{mname}: VOF wave maker on {face_str} ({}): a = {} m, T = {} s{}",
                            if gamma > 0.0 && n_comp > 1 {
                                format!("JONSWAP γ = {}, {n_comp} components", fmt(gamma))
                            } else {
                                "regular Airy".into()
                            },
                            fmt(amp),
                            fmt(period),
                            if depth_m > 0.0 {
                                format!(", d = {} m", fmt(depth_m))
                            } else {
                                ", d from initial fill".into()
                            },
                        ));
                        continue;
                    }
                    // the opening: cells of the face inside the shape, `depth` layers of source cells behind it
                    // evaluate in unshifted domain-asset coordinates (undoing `follow` body shift)
                    let bsize = [n[0] as f64 * dx, n[1] as f64 * dx, n[2] as f64 * dx];
                    let lo_asset = sub(center_in, scale(bsize, 0.5));
                    let spec = inlet_spec(project, case, d, m, lo_asset, bsize, dim3).map_err(mctx)?;
                    let fi = spec.fi;
                    let a = fi / 2;
                    if !dim3 && a == 2 {
                        return Err(mctx("a 2D domain has no z faces: put the inlet on an x or y face".into()));
                    }
                    let hi_side = fi % 2 == 1;
                    let (b0, b1) = match a {
                        0 => (1, 2),
                        1 => (0, 2),
                        _ => (0, 1),
                    };
                    let depth = ip.depth.clamp(1, 4) as usize;
                    if depth + 2 > n[a] {
                        return Err(mctx("the box is too thin for the source layers behind the opening".into()));
                    }
                    let face_coord = if hi_side { lo_asset[a] + bsize[a] } else { lo_asset[a] };
                    let n1 = if dim3 { n[b1] } else { 1 };
                    let mut cells_f: Vec<(usize, usize)> = vec![];
                    for j1 in 0..n1 {
                        for j0 in 0..n[b0] {
                            let u = lo_asset[b0] + (j0 as f64 + 0.5) * dx;
                            let v = lo_asset[b1] + (j1 as f64 + 0.5) * dx;
                            let mut p3 = [0.0; 3];
                            p3[a] = face_coord;
                            p3[b0] = u;
                            p3[b1] = v;
                            if spec.contains_uv(u, v, p3, dim3) {
                                cells_f.push((j0, j1));
                            }
                        }
                    }
                    if cells_f.is_empty() {
                        let (cu, cv) = spec.center_uv(lo_asset, bsize);
                        let j0 = (((cu - lo_asset[b0]) / dx).floor().max(0.0) as usize).min(n[b0] - 1);
                        let j1 = if dim3 {
                            (((cv - lo_asset[b1]) / dx).floor().max(0.0) as usize).min(n[b1] - 1)
                        } else {
                            0
                        };
                        cells_f.push((j0, j1));
                        cx.log.push(format!(
                            "{mname}: warning: the opening is smaller than a cell ({} m): one cell is used",
                            fmt(dx)
                        ));
                    }
                    let face = &spec.label;
                    let at = |l: usize| if hi_side { (n[a] - 1 - l) as f64 + 0.5 } else { l as f64 + 0.5 };
                    let mut points: Vec<f32> = Vec::with_capacity(3 * depth * cells_f.len());
                    let mut mid = [0.0; 3];
                    for l in 1..=depth {
                        for (j0, j1) in &cells_f {
                            let mut p = [0.0; 3];
                            p[a] = at(l);
                            p[b0] = *j0 as f64 + 0.5;
                            p[b1] = if dim3 { *j1 as f64 + 0.5 } else { 0.5 };
                            points.extend([p[0] as f32, p[1] as f32, p[2] as f32]);
                            if l == depth {
                                mid = add(mid, scale(p, 1.0 / cells_f.len() as f64));
                            }
                        }
                    }
                    let mut normal = [0.0; 3];
                    normal[a] = if hi_side { -1.0 } else { 1.0 };
                    let per_layer = cells_f.len();
                    let area = per_layer as f64 * dx * dx * if dim3 { 1.0 } else { span / dx };
                    let gas = crate::cfd::defs::inlet_gas_wired(project, m.id);
                    let liquid = crate::cfd::defs::inlet_liquid_wired(project, m.id);
                    let y_own = match dom.sp.as_ref() {
                        Some(s) => {
                            if ip.x_in.trim().is_empty() {
                                s.y_amb.clone()
                            } else {
                                s.mech.y_of_x(&ip.x_in).map_err(mctx)?
                            }
                        }
                        None => vec![],
                    };
                    let src = dom.inlets.len() as u32;
                    let flow = ip.flow;
                    let ramp = !gas && !liquid && flow.eval(0.0) > 0.0;
                    let p_amb = if gas {
                        crate::gas::link::setup(project, case).map(|s| s.p_amb).unwrap_or(ip.p_amb.max(1.0))
                    } else {
                        ip.p_amb.max(1.0)
                    };
                    dom.inlets.push(Inlet {
                        comp: mname.clone(),
                        comp_id: m.id,
                        src,
                        points,
                        per_layer,
                        area,
                        normal,
                        momentum: ip.momentum,
                        gas,
                        liquid,
                        vi: None,
                        gas_sp_map: None,
                        flow,
                        ramp,
                        t_fn: ip.t,
                        y_own,
                        probe: add(mid, scale(normal, 1.5)),
                        sample: 0,
                        p_amb,
                        pending: (0.0, 0.0),
                        mdot: 0.0,
                        q_sens: 0.0,
                        t_gas: t0,
                        t_eq: t0,
                        u_jet: 0.0,
                        y_now: vec![],
                        backflow: 0.0,
                    });
                    cx.log.push(format!(
                        "{mname}: opening of {per_layer} cells ({} m²) in the {face}, {depth} layer(s) of source cells{}",
                        fmt(area),
                        if gas {
                            ", fed by the gas network"
                        } else if liquid {
                            ", fed by the liquid hydraulic network"
                        } else {
                            ""
                        }
                    ));
                    if !thermal_on_lbm && !passive && !use_comp {
                        cx.log.push(format!("{mname}: warning: {name} carries no temperature field ('Heat transfer and buoyancy' or 'Passive temperature field'): the enthalpy of the gas is not carried"));
                    }
                }
                "cfd_probe" => {
                    let prp = cfd_params::CfdProbeParams::try_read(&mp)?;
                    let pos = prp.pos;
                    probes3.push(ProbeViz { comp: mname.clone(), id: m.id, rel: sub(pos, lo) });
                    if prp.mode == PROBE_MODES[1] {
                        // FW-H surface: a sphere of panels around `pos`, observers outside
                        if !dim3 {
                            return Err(mctx("the FW-H surface needs a 3D domain".into()));
                        }
                        if dom.follow.is_some() {
                            return Err(mctx(format!("the FW-H surface needs a fixed box: {name} follows a body")));
                        }
                        let radius = prp.fwh_radius;
                        if !(radius > 0.0) {
                            return Err(mctx("the surface radius must be positive".into()));
                        }
                        let hi =
                            [dom.lo[0] + n[0] as f64 * dx, dom.lo[1] + n[1] as f64 * dx, dom.lo[2] + n[2] as f64 * dx];
                        for a in 0..3 {
                            if pos[a] - radius < dom.lo[a] + 3.0 * dx || pos[a] + radius > hi[a] - 3.0 * dx {
                                return Err(mctx(format!(
                                    "the FW-H surface (radius {} m about the position) must lie inside the box of {name}, at least 3 cells from its faces",
                                    fmt(radius)
                                )));
                            }
                        }
                        let nth = prp.fwh_panels.clamp(4, 32) as usize;
                        let obs = post::parse_observers(&prp.fwh_observers).map_err(mctx)?;
                        for (i, x) in obs.iter().enumerate() {
                            if norm(sub(*x, pos)) <= 1.05 * radius {
                                return Err(mctx(format!(
                                    "observer {} lies inside the FW-H surface (radius {} m about the position)",
                                    i + 1,
                                    fmt(radius)
                                )));
                            }
                        }
                        let c_lat = LATTICE_SOUND_SPEED * dx / dt;
                        let c0_in = prp.fwh_c0;
                        let c0 = if c0_in > 0.0 { c0_in } else { c_lat };
                        let tau = prp.tau.max(0.0);
                        let panels = crate::cfd::fwh::sphere_panels(pos, radius, nth, 2 * nth);
                        cx.log.push(format!(
                            "{mname}: FW-H surface of {} panels, radius {} m, {} observer(s), c0 = {} m/s ({}), running mean of the data over {} s; the observers hear nothing before the largest travel time {} s",
                            panels.len(), fmt(radius), obs.len(), fmt(c0), if c0_in > 0.0 { "given".to_string() } else { format!("lattice, physical sound speed would be {} m/s", fmt(c_lat)) }, fmt(tau),
                            fmt(obs.iter().map(|x| panels.iter().map(|p| norm(sub(*x, p.pos))).fold(0.0, f64::max)).fold(0.0, f64::max) / c0)
                        ));
                        if c0_in > 0.0 && c0_in < 2.0 * c_lat {
                            cx.log.push(format!("{mname}: warning: the given c0 = {} m/s is close to the lattice sound speed {} m/s: with the lattice near field the acoustics the lattice resolves travels at the lattice speed", fmt(c0_in), fmt(c_lat)));
                        }
                        if mach_info.ma_ref >= 0.30 {
                            cx.log.push(format!(
                                "{mname}: warning: {name} is at Ma_ref = {}: quiescent Farassat 1A FW-H omits Doppler amplification (1 − M_r)⁻¹ and off-body shock quadrupole sources",
                                fmt(mach_info.ma_ref)
                            ));
                        }
                        dom.fwh.push(post::FwhRt::new(&mname, panels, obs, rho, c0, tau));
                    } else {
                        dom.probes.push(ProbeComp {
                            comp: mname.clone(),
                            rel: sub(pos, center),
                            idx: 0,
                            tau: prp.tau.max(1e-6),
                            p_mean: None,
                            vals: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, dom.t0],
                            reference: None,
                            dp_hydro: 0.0,
                            diff: [0.0; 2],
                        });
                        let pc = [
                            (pos[0] - dom.lo[0]) / dx,
                            (pos[1] - dom.lo[1]) / dx,
                            if dim3 { (pos[2] - dom.lo[2]) / dx } else { 0.5 },
                        ];
                        ref_cands.push(RefineCand {
                            name: mname.clone(),
                            kind: CandKind::Probe,
                            choice: RefineChoice::parse(&mp.choice("refine")),
                            lo: pc,
                            hi: pc,
                            size: 0.0,
                            swept: None,
                            follow: None,
                        });
                    }
                }
                "cfd_body" | "cfd_rotor" => {
                    let rotor_kind = m.kind == "cfd_rotor";
                    if !rotor_kind && mp.choice("source") == BODY_SOURCES[2] {
                        if next_porous_id >= 255 {
                            return Err(mctx("at most 255 porous / fan blockage boxes per CFD domain".into()));
                        }
                        if !ver.contains("porous=1") {
                            return Err(mctx(
                                "omp-lbm does not report porous / fan blockage support (porous=1)".into(),
                            ));
                        }
                        let bp = cfd_params::CfdBodyParams::try_read(&mp)?;
                        let pid = next_porous_id;
                        next_porous_id += 1;
                        let (c, sz) = (bp.porous_center, bp.porous_size);
                        if sz[0] <= 0.0 || sz[1] <= 0.0 || (dim3 && sz[2] <= 0.0) {
                            return Err(mctx("porous box size must be positive along every active axis".into()));
                        }
                        let (k_perm, c2_phys, dp0, fdir, k_fan) =
                            (bp.porous_k, bp.forchheimer_c2, bp.fan_dp0, bp.fan_dir, bp.fan_slope);
                        if k_perm < 0.0 || c2_phys < 0.0 || k_fan < 0.0 {
                            return Err(mctx("porous K, forchheimer_c2, and fan_slope must be >= 0".into()));
                        }
                        let f3 = if dim3 { fdir } else { [fdir[0], fdir[1], 0.0] };
                        let f_hat = if norm(f3) > 1e-12 { unit(f3) } else { [1.0, 0.0, 0.0] };
                        // Exact ray traverse length through the box along fan direction:
                        // L_fan = min_{k: |f_k| > 1e-9} (size_k / |f_k|) so ∫ Δp/L_fan ds = Δp0.
                        let nd = if dim3 { 3 } else { 2 };
                        let mut l_fan = f64::INFINITY;
                        for ax in 0..nd {
                            if f_hat[ax].abs() > 1e-9 {
                                l_fan = l_fan.min(sz[ax] / f_hat[ax].abs());
                            }
                        }
                        let l_fan = l_fan.max(dx);
                        // Lattice unit conversions:
                        // - Darcy:      a_D,lat = (dt^2/dx)*(nu/K)*(dx/dt)*u_lat = (nu*dt/K)*u_lat => c1 = nu*dt/K
                        // - Forchheimer: a_F,lat = (dt^2/dx)*C2*(dx/dt)^2*|u_lat|*u_lat => c2 = C2*dx
                        // - Fan curve:  f_fan_lat = (dp0/(rho*L_fan))*(dt^2/dx)*f_hat, kf = (k_fan/(rho*L_fan))*dx
                        let c1_lat = if k_perm > 0.0 { nu * dt / k_perm } else { 0.0 };
                        let c2_lat = c2_phys * dx;
                        let f_fan_lat = scale(f_hat, (dp0 / (rho * l_fan)) * dt * dt / dx);
                        let kf_lat = k_fan * dx / (rho * l_fan);
                        let x0 = (c[0] - 0.5 * sz[0] - dom.lo[0]) / dx;
                        let x1 = (c[0] + 0.5 * sz[0] - dom.lo[0]) / dx;
                        let y0 = (c[1] - 0.5 * sz[1] - dom.lo[1]) / dx;
                        let y1 = (c[1] + 0.5 * sz[1] - dom.lo[1]) / dx;
                        let (z0, z1) = if dim3 {
                            ((c[2] - 0.5 * sz[2] - dom.lo[2]) / dx, (c[2] + 0.5 * sz[2] - dom.lo[2]) / dx)
                        } else {
                            (0.0, 1.0)
                        };
                        dom.helper
                            .call(
                                &format!(
                                    "POROUS {pid} {x0:e} {y0:e} {z0:e} {x1:e} {y1:e} {z1:e} {c1_lat:e} {c2_lat:e} {:e} {:e} {:e} {kf_lat:e}",
                                    f_fan_lat[0], f_fan_lat[1], f_fan_lat[2],
                                ),
                                None,
                                T_CMD,
                            )
                            .map_err(mctx)?;
                        cx.log.push(format!(
                            "{mname}: porous / fan zone #{pid} (K = {} m², C₂ = {} 1/m, Δp₀ = {} Pa, k_fan = {} Pa·s²/m², L_fan = {} m, c1 = {:e})",
                            fmt(k_perm),
                            fmt(c2_phys),
                            fmt(dp0),
                            fmt(k_fan),
                            fmt(l_fan),
                            c1_lat,
                        ));
                        continue;
                    }
                    if next_id == 255 {
                        return Err(mctx("too many objects in one CFD domain (255)".into()));
                    }
                    let id = next_id;
                    next_id += 1;
                    let interface = if rotor_kind { "mount" } else { "body" };
                    let src = match mech_interfaces
                        .get(&(m.id, interface.to_string()))
                        .and_then(|f| f.body_id())
                        .filter(|b| *b >= 0)
                    {
                        Some(b) => Src::Body(b),
                        None => Src::Fixed,
                    };
                    let off = if rotor_kind { mp.vec3("pos")? } else { [0.0; 3] };
                    let (body_pos, body_q) = match src {
                        Src::Body(b) => {
                            let s = cx.sim.body_get(b);
                            ([s[0], s[1], s[2]], [s[3], s[4], s[5], s[6]])
                        }
                        Src::Fixed => ([0.0; 3], [1.0, 0.0, 0.0, 0.0]),
                    };
                    // an FE part's connection area wired to the body interface: a flexible body
                    let flex_set =
                        if rotor_kind { None } else { set_interfaces.get(&(m.id, "body".to_string())).cloned() };
                    let mut obj = Obj {
                        comp: mname.clone(),
                        id,
                        src,
                        flex: None,
                        ibm: None,
                        vof: None,
                        relax: if rotor_kind { 1.0 } else { mp.num("relax")?.clamp(0.01, 1.0) },
                        apply: rotor_kind || mp.boolean("loads"),
                        m_add: 0.0,
                        r_add: 0.0,
                        r_imp: 0.0,
                        r0: 0.0,
                        m_s: 0.0,
                        d_imp: 0.0,
                        v_pred: [0.0; 3],
                        bond_f_ext: [0.0; 3],
                        bond_tq_ext: [0.0; 3],
                        bond_v_prev: [0.0; 3],
                        bond_w_prev: [0.0; 3],
                        bond_v_lbm: [0.0; 3],
                        bond_w_lbm: [0.0; 3],
                        bond_valid: false,
                        guess: None,
                        f_app: [0.0; 3],
                        tq_app: [0.0; 3],
                        f_sent: [0.0; 3],
                        amp_m: 0.0,
                        amp_a: [0.0; 3],
                        amp_v: None,
                        g: [0.0; 3],
                        disp: None,
                        f_buoy: [0.0; 3],
                        p_buoy: [0.0; 3],
                        off,
                        q_off: [1.0, 0.0, 0.0, 0.0],
                        loads: None,
                        rotor: None,
                        a_ref: 0.0,
                        area: 0.0,
                        l_char: 0.0,
                        corr: Corr::Plate,
                        reach: 0.0,
                        shape_c: [0.0; 3],
                        reach_c: 0.0,
                        heat: HeatMode::None,
                        heat_ext: None,
                        t_wall_fn: FnSpec::Const { v: t0 },
                        samples: (0, 0),
                        flow_dir: {
                            let u0 = dom.u_rel;
                            if norm(u0) > 1e-9 { unit(u0) } else { dir }
                        },
                        c: [0.0; 3],
                        q: [1.0, 0.0, 0.0, 0.0],
                        v: [0.0; 3],
                        w: [0.0; 3],
                        body_pos,
                        body_q,
                        f: [0.0; 3],
                        tq: [0.0; 3],
                        q_heat: 0.0,
                        h: 0.0,
                        u_app: 0.0,
                        t_wall: t0,
                        drag: 0.0,
                        lift: 0.0,
                        lift_hist: vec![],
                        u_sum: 0.0,
                        heat_pending: 0.0,
                        q_fluid: 0.0,
                        cpl_g: 0.0,
                        cpl_tf: t0,
                        cpl_q: 0.0,
                        cpl_dt: 0.0,
                        t_app: t0,
                        t_prev: f64::NAN,
                        tw_ramp: (t0, t0),
                        shell_cells: 0,
                        cap: 0.0,
                        stiff_warned: false,
                        rest: None,
                        pose_sent: None,
                        cht_field: None,
                    };
                    // geometry in object-local coordinates [m]
                    let mut mesh: Vec<Tri> = vec![];
                    let mut rotor_vis_mesh: Vec<Tri> = vec![];
                    let mut poly: Vec<[f64; 2]> = vec![];
                    if rotor_kind {
                        if !dim3 {
                            return Err(mctx("a rotor needs a 3D CFD domain".into()));
                        }
                        let dia = mp.num("diameter")?;
                        if dia <= 0.0 {
                            return Err(mctx("the diameter must be positive".into()));
                        }
                        let ccw = mp.choice("sense") == crate::cfd::defs::SENSES[0];
                        let blades = mp.int("blades")?.clamp(1, 12) as usize;
                        let tc = mp.num("tc")?.clamp(0.04, 0.3);
                        let (c_root, c_tip) = (mp.num("chord_root")?, mp.num("chord_tip")?);
                        let hubd = mp.num("hub")?;
                        let model = rotor_model(&mp);
                        let actuator = model == ROTOR_MODELS[0];
                        let ibm_rotor = model == ROTOR_MODELS[2];
                        let pitch = mp.num("pitch")?;
                        // blades thinner than ~1.6 cells would fall between the cell centers of the voxelizer
                        let t_min = 1.6 * dx;
                        let act = if actuator {
                            let rt = 0.5 * dia;
                            let rh = (0.5 * hubd).clamp(0.02 * rt, 0.6 * rt);
                            let nb = 12;
                            let w = (rt - rh) / nb as f64;
                            let r: Vec<f64> = (0..nb).map(|i| rh + (i as f64 + 0.5) * w).collect();
                            let chord = r
                                .iter()
                                .map(|ri| {
                                    let s = ((ri - rh) / (rt - rh)).clamp(0.0, 1.0);
                                    (c_root + (c_tip - c_root) * s) * (1.0 - 0.7 * s.powi(8)).max(0.3)
                                })
                                .collect();
                            let beta = r.iter().map(|ri| (pitch / (2.0 * PI * ri)).atan()).collect();
                            if dia / dx < 8.0 {
                                cx.log.push(format!("{mname}: warning: only {} cells across the rotor diameter (≥ 10 recommended for the actuator disk)", fmt(dia / dx)));
                            }
                            cx.log.push(format!("{mname}: actuator disk (blade element theory), {} cells across the diameter, 12 annuli", fmt(dia / dx)));
                            Some(Actuator {
                                r,
                                dr: vec![w; nb],
                                chord,
                                beta,
                                n_az: 16,
                                s0: 0,
                                thrust: vec![0.0; nb],
                                ftan: vec![0.0; nb],
                                v_in: 0.0,
                                cached_geom: None,
                                last_vforce: None,
                            })
                        } else {
                            None
                        };
                        if !actuator && !ibm_rotor && tc * c_root.min(c_tip) < t_min {
                            cx.log.push(format!(
                                "{mname}: the blade sections are thickened to at least {} m (1.6 cells) so that the lattice resolves them (given thickness {}–{} m); thrust and torque are approximate at this resolution",
                                fmt(t_min),
                                fmt(tc * c_tip.min(c_root)),
                                fmt(tc * c_root.max(c_tip))
                            ));
                        }
                        if ibm_rotor {
                            // thin blades need no thickening: the markers force the fluid on both faces
                            if let Some(gr) = &m.geom {
                                let asset = project
                                    .geometry(gr.asset_id)
                                    .ok_or_else(|| mctx(format!("Geometry Asset #{} not found", gr.asset_id)))?;
                                mesh = asset_to_cfd_geom_dx(project, case, asset, true, None, Some(dx)).map_err(mctx)?.0;
                            } else {
                                mesh = geom::propeller_on_lattice(blades, dia, hubd, c_root, c_tip, pitch, tc, ccw, 0.0, Some(dx));
                            }
                            rotor_vis_mesh = mesh.clone();
                            let h = mp.num("spacing")?.clamp(0.2, 2.0) * dx;
                            let mk = fsi::rigid_mesh(&mesh, h);
                            if c_tip.min(c_root) / dx < 4.0 {
                                cx.log.push(format!("{mname}: warning: the blade chord spans only {} cells: immersed-boundary blades need ≥ 4 (better ≥ 8) cells across the chord", fmt(c_tip.min(c_root) / dx)));
                            }
                            cx.log.push(format!("{mname}: immersed-boundary blades, {} markers (spacing {} m), {} cells across the diameter", mk.len(), fmt(h), fmt(dia / dx)));
                            let (v, c, j) = mass_props(&mesh);
                            // closed blades: the helper measures the fluid they carry along (mode bit 4)
                            let mode =
                                (if mp.boolean("wall_model") { 1 } else { 0 }) | if v > 0.0 && ibmp { 4 } else { 0 };
                            obj.ibm = Some(IbmObj {
                                force: vec![[0.0; 3]; mk.len()],
                                press_m: vec![0.0; mk.len()],
                                m: mk,
                                mode,
                                vol: (v > 0.0).then_some((v, c, j)),
                                prev: None,
                                f_enc: [0.0; 3],
                                t_enc: [0.0; 3],
                                up: ([0.0; 3], [0.0; 3]),
                                enc_prev: None,
                                press: vec![],
                                p_range: (0.0, 0.0),
                                viz: None,
                                y_plus_min: 0.0,
                                y_plus_max: 0.0,
                                mean_wall_shear: 0.0,
                                pressure_drag: 0.0,
                                friction_drag: 0.0,
                            });
                        } else if !actuator {
                            if let Some(gr) = &m.geom {
                                let asset = project
                                    .geometry(gr.asset_id)
                                    .ok_or_else(|| mctx(format!("Geometry Asset #{} not found", gr.asset_id)))?;
                                mesh = asset_to_cfd_geom_dx(project, case, asset, true, None, Some(dx)).map_err(mctx)?.0;
                                rotor_vis_mesh = mesh.clone();
                            } else {
                                mesh = geom::propeller_on_lattice(blades, dia, hubd, c_root, c_tip, pitch, tc, ccw, t_min, Some(dx));
                                // keep true geometric blade thickness (t_min = 0) for 3D visualization while solver uses thickened voxel mesh
                                rotor_vis_mesh = geom::propeller(blades, dia, hubd, c_root, c_tip, pitch, tc, ccw, 0.0);
                            }
                            if dia / dx < 100.0 {
                                cx.log.push(format!("{mname}: warning: only {} cells across the rotor diameter: resolved blades need ≥ 100 for meaningful loads (use the actuator disk on coarser lattices)", fmt(dia / dx)));
                            }
                        } else {
                            // actuator disk: solver uses blade-element body forces only (`mesh` stays empty);
                            // build the accurate 3D blade mesh strictly for 3D visualization
                            rotor_vis_mesh = if let Some(gr) = &m.geom
                                && let Some(asset) = project.geometry(gr.asset_id)
                                && let Ok((m3, _, _)) = asset_to_cfd_geom(project, case, asset, true, None)
                                && !m3.is_empty()
                            {
                                m3
                            } else {
                                geom::propeller(blades, dia, hubd, c_root, c_tip, pitch, tc, ccw, 0.0)
                            };
                        }
                        obj.q_off = geom::q_from_z(mp.vec3("axis")?);
                        let shaft = match shaft_interfaces.get(&(m.id, "shaft".to_string())) {
                            Some(&sid) if Some(sid) != gs => {
                                let g0 = cx.ground_shaft()?;
                                let item = cx.sim.shaft_couple_add(12, sid, g0, -1, &[], -1, -1)?;
                                Some((sid, item))
                            }
                            _ => None,
                        };
                        obj.a_ref = 0.25 * PI * dia * dia;
                        obj.reach = 0.5 * dia;
                        obj.reach_c = 0.5 * dia;
                        obj.rotor = Some(Rotor {
                            act,
                            blades,
                            radius: 0.5 * dia,
                            sense: if ccw { 1.0 } else { -1.0 },
                            shaft,
                            rpm: mp.func("rpm"),
                            angle: 0.0,
                            omega: 0.0,
                            mic_dist: mp.num("mic_dist")?,
                            mic_theta: mp.num("mic_angle")?.to_radians(),
                            harmonics: mp.int("harmonics")?.clamp(1, 20) as usize,
                            c0: mp.num("c0")?.max(1.0),
                            tc,
                            // NACA 00xx sections (area 0.685·t·c) with the linear chord taper from the hub to the tip
                            blade_vol: {
                                let span = (0.5 * dia - 0.5 * mp.num("hub")?).max(0.0);
                                0.685 * tc * span * (c_root * c_root + c_root * c_tip + c_tip * c_tip) / 3.0
                            },
                            floor: if mp.boolean("floor") {
                                Some(acoustic::Mirror {
                                    point: [0.0, 0.0, mp.num("floor_z")?],
                                    normal: [0.0, 0.0, 1.0],
                                    refl: 1.0,
                                })
                            } else {
                                None
                            },
                            thrust: 0.0,
                            torque: 0.0,
                            side: 0.0,
                            noise: vec![0.0; mp.int("harmonics")?.clamp(1, 20) as usize],
                            gutin1: 0.0,
                            p_sig: 0.0,
                            tonal: Default::default(),
                        });
                    } else {
                        let wired_body = match src {
                            Src::Body(b) => Some(b),
                            Src::Fixed => None,
                        };
                        let det = body_detailed(&mp);
                        let h_mk = mp.num("spacing")?.clamp(0.2, 2.0) * dx;
                        let use_own_geom = mp.choice("source") == BODY_SOURCES[1]
                            || (!m.params.contains_key("source") && m.geom.is_some());
                        if let Some(set) = flex_set.as_ref() {
                            let states = cx.sim.nodes_state(&set.nodes);
                            let fx = Flex::new(set, &states).map_err(mctx)?;
                            if mp.choice("source") == BODY_SOURCES[1] {
                                cx.log.push(format!("{mname}: the geometry is the surface of the wired FE part ('Geometry asset' is ignored)"));
                            }
                            obj.q_off = [1.0, 0.0, 0.0, 0.0];
                            obj.off = [0.0; 3];
                            // closed shape in the reference configuration: voxelized (simplified) and for the reference quantities
                            if dim3 {
                                mesh = fx.closed_mesh(2.0 * dx);
                            } else {
                                poly = fx.outline(2.0 * dx, center[2]).map_err(mctx)?;
                                if fx.kind != FlexKind::Line {
                                    cx.log.push(format!(
                                        "{mname}: 2D: the cross-section of '{}' with the plane z = {} m",
                                        fx.label,
                                        fmt(center[2])
                                    ));
                                }
                            }
                            let kind = match fx.kind {
                                FlexKind::Solid => "solid",
                                FlexKind::Shell => "shell",
                                FlexKind::Line => "line",
                            };
                            cx.log.push(format!(
                                "{mname}: flexible FE {kind} surface '{}' ({} nodes, {} {}), {} coupling",
                                fx.label,
                                fx.nodes.len(),
                                if fx.kind == FlexKind::Line { fx.segs.len() } else { fx.tris.len() },
                                if fx.kind == FlexKind::Line { "line elements" } else { "surface triangles" },
                                if det {
                                    "detailed (element-wise)"
                                } else {
                                    "simplified (rigid voxelized shape, resultant spread over the nodes)"
                                }
                            ));
                            if mp.boolean("vof_loads") {
                                if !free_surface {
                                    return Err(mctx(format!(
                                        "'VOF wall pressure → FE loads' needs 'Free surface (VOF)' on {name}"
                                    )));
                                }
                                if !dim3 || fx.kind != FlexKind::Solid {
                                    return Err(mctx("'VOF wall pressure → FE loads' needs an FE solid in a 3D domain (the outward normal of the surface faces points into the liquid)".into()));
                                }
                                if det {
                                    return Err(mctx("'VOF wall pressure → FE loads' replaces the loads of the simplified coupling: set the coupling to 'Simplified' (the immersed boundary cannot run in a free-surface lattice)".into()));
                                }
                                let ps = rho * (dx / dt) * (dx / dt) / 3.0;
                                let p_eps = (0.25 * rho * norm(g_dom) * dx).max(1e-4 * ps);
                                obj.vof = Some(post::VofLoads::new(&fx, 1.5 * dx, rho, g_dom, p_eps));
                                cx.log.push(format!("{mname}: nodal loads of '{}' from the wall pressure of the liquid (probes {} m off the {} surface faces, dry below {} Pa)", fx.label, fmt(1.5 * dx), fx.tris.len(), fmt(p_eps)));
                            }
                            obj.flex = Some(fx);
                        } else if use_own_geom {
                            let gr = m.geom.as_ref().ok_or_else(|| {
                                mctx("'Geometry asset' selected: bind a Geometry Asset to this component".into())
                            })?;
                            let asset = project
                                .geometry(gr.asset_id)
                                .ok_or_else(|| mctx(format!("Geometry Asset #{} not found", gr.asset_id)))?;
                            let (m3, p2, corr_hint) =
                                asset_to_cfd_geom_dx(project, case, asset, dim3, None, Some(dx)).map_err(mctx)?;
                            mesh = m3;
                            poly = p2;
                            if let Some((corr, lc)) = corr_hint {
                                obj.corr = corr;
                                obj.l_char = lc;
                            }
                        } else {
                            let Some(b) = wired_body else {
                                return Err(mctx(
                                    "'Wired body' needs a rigid body or FE part wired to the 'body' interface".into(),
                                ));
                            };
                            let wired_bodies: Vec<&crate::model::Component> = mech_group_comps(project, m.id, "body")
                                .into_iter()
                                .filter(|bc| bc.kind == "body")
                                .collect();
                            let geom_bodies: Vec<&crate::model::Component> =
                                wired_bodies.iter().copied().filter(|bc| bc.geom.is_some()).collect();
                            if !geom_bodies.is_empty() {
                                let single_body = wired_bodies.len() == 1;
                                let body_q_conj = qconj(body_q);
                                let body_yaw = yaw(body_q);
                                let (sy_neg, cy_neg) = (-body_yaw).sin_cos();
                                let mut poly_pts: Vec<[f64; 2]> = vec![];
                                let mut used_names: Vec<&str> = vec![];
                                for bc in &geom_bodies {
                                    let Some(gr) = &bc.geom else { continue };
                                    let Some(asset) = project.geometry(gr.asset_id) else {
                                        return Err(mctx(format!(
                                            "{}: Geometry Asset #{} not found",
                                            bc.name, gr.asset_id
                                        )));
                                    };
                                    let bp = P { comp: bc, project, case };
                                    let bc_pos = bp.vec3("pos")?;
                                    let bc_q = euler_quat(bp.vec3("rot")?);
                                    let qt = (!dim3).then(|| qmul(qaxis([0.0, 0.0, 1.0], -body_yaw), bc_q));
                                    let (m3, p2, corr_hint) =
                                        asset_to_cfd_geom_dx(project, case, asset, dim3, qt, Some(dx)).map_err(mctx)?;
                                    if dim3 {
                                        // Transform every vertex from bc's local frame into primary body b's local frame:
                                        //   p_world   = bc_pos + qrot(bc_q, p)
                                        //   p_primary = qrot(qconj(body_q), p_world - body_pos)
                                        for tri in m3 {
                                            let t = tri.map(|p| {
                                                let p_world = add(bc_pos, qrot(bc_q, p));
                                                qrot(body_q_conj, sub(p_world, body_pos))
                                            });
                                            mesh.push(t);
                                        }
                                    } else {
                                        // asset_to_cfd_geom already applied qt = Rz(-yaw(body_q)) * bc_q;
                                        // shift by Rz(-yaw(body_q)) * (bc_pos - body_pos) into primary body's 2D frame.
                                        let d = sub(bc_pos, body_pos);
                                        let shift = [d[0] * cy_neg - d[1] * sy_neg, d[0] * sy_neg + d[1] * cy_neg];
                                        let shifted: Vec<[f64; 2]> =
                                            p2.into_iter().map(|p| [p[0] + shift[0], p[1] + shift[1]]).collect();
                                        if geom_bodies.len() == 1 {
                                            poly = shifted;
                                        } else {
                                            poly_pts.extend(shifted);
                                        }
                                    }
                                    if single_body && let Some((corr, lc)) = corr_hint {
                                        obj.corr = corr;
                                        obj.l_char = lc;
                                    }
                                    used_names.push(bc.name.as_str());
                                }
                                if !dim3 && geom_bodies.len() > 1 {
                                    poly = geom::convex_hull(poly_pts);
                                }
                                if used_names.len() > 1 {
                                    cx.log.push(format!(
                                        "{mname}: combined geometry of {} wired rigid bodies ({})",
                                        used_names.len(),
                                        used_names.join(", ")
                                    ));
                                }
                            } else {
                                let (v, t, _) = cx.sim.body_visual(b);
                                if t.is_empty() {
                                    return Err(mctx(
                                        "the wired body has no visualization shape to take the geometry from".into(),
                                    ));
                                }
                                let vv: Vec<V3> = v.iter().map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).collect();
                                if dim3 {
                                    mesh = t
                                        .iter()
                                        .map(|tr| [vv[tr[0] as usize], vv[tr[1] as usize], vv[tr[2] as usize]])
                                        .collect();
                                } else {
                                    let qt = qmul(qaxis([0.0, 0.0, 1.0], -yaw(body_q)), body_q);
                                    poly = geom::convex_hull(
                                        vv.iter()
                                            .map(|p| {
                                                let r = qrot(qt, *p);
                                                [r[0], r[1]]
                                            })
                                            .collect(),
                                    );
                                }
                            }
                        }
                        // reference quantities at the initial orientation
                        let q0 = if obj.flex.is_some() { [1.0, 0.0, 0.0, 0.0] } else { qmul(body_q, obj.q_off) };
                        if dim3 {
                            let world: Vec<Tri> =
                                mesh.iter().map(|t| [qrot(q0, t[0]), qrot(q0, t[1]), qrot(q0, t[2])]).collect();
                            obj.a_ref = geom::frontal_area(&world, dir);
                            obj.area = geom::area(&mesh);
                            let (lo3, hi3) = geom::bounds(&world);
                            if obj.l_char <= 0.0 {
                                obj.l_char = (0..3).map(|k| (hi3[k] - lo3[k]) * dir[k].abs()).sum::<f64>().max(1e-6);
                            }
                            obj.reach = mesh.iter().flat_map(|t| t.iter().map(|p| norm(*p))).fold(0.0, f64::max);
                            (obj.shape_c, obj.reach_c) = shape_sphere(mesh.iter().flat_map(|t| t.iter().copied()));
                        } else {
                            if poly.len() < 3 {
                                return Err(mctx("the 2D outline has fewer than three points".into()));
                            }
                            let qz = yaw(q0);
                            let wp: Vec<[f64; 2]> = poly
                                .iter()
                                .map(|p| [p[0] * qz.cos() - p[1] * qz.sin(), p[0] * qz.sin() + p[1] * qz.cos()])
                                .collect();
                            obj.a_ref = geom::poly_width(&wp, [dir[0], dir[1]]) * span;
                            obj.area = geom::poly_area_perimeter(&poly).1 * span;
                            if obj.l_char <= 0.0 {
                                obj.l_char = geom::poly_width(&wp, [-dir[1], dir[0]]).max(1e-6);
                            }
                            obj.reach = poly.iter().map(|p| p[0].hypot(p[1])).fold(0.0, f64::max);
                            (obj.shape_c, obj.reach_c) = shape_sphere(poly.iter().map(|p| [p[0], p[1], 0.0]));
                        }
                        let a_given = mp.num("a_ref")?;
                        if a_given > 0.0 {
                            obj.a_ref = if dim3 { a_given } else { a_given * span };
                        }
                        // gravity: buoyancy of the displaced fluid and natural convection.
                        // Under Free surface (VOF), gravity acts directly inside the liquid lattice, so
                        // wetted boundary momentum exchange already yields exact partial-submersion Archimedes
                        // buoyancy without adding a separate analytical displaced-volume force.
                        if mp.boolean("gravity") && !free_surface {
                            obj.g = g_dom;
                        }
                        if norm(obj.g) > 0.0 {
                            match &obj.flex {
                                Some(fx) => {
                                    if fx.kind == FlexKind::Solid && !fx.closed_surface() {
                                        cx.log.push(format!("{mname}: warning: the faces of '{}' do not enclose a volume, so its buoyancy is wrong: select the whole surface (or switch 'Gravity' off on this body)", fx.label));
                                    }
                                }
                                None => {
                                    let (v, c) = if !dim3 {
                                        let (a, c) = geom::poly_area_centroid(&poly);
                                        (a * span, [c[0], c[1], 0.0])
                                    } else {
                                        geom::volume_centroid(&mesh)
                                    };
                                    obj.disp = Some((v, c));
                                    cx.log.push(format!(
                                        "{mname}: buoyancy of {} m³ displaced fluid: {} N",
                                        fmt(v),
                                        fmt(rho * v * norm(obj.g))
                                    ));
                                }
                            }
                        }
                        let mut m_struct: Option<f64> = None;
                        // added-mass stability of the staggered coupling (see `coupling.rs`): the
                        // fluid the structure moves (equivalent ellipsoid / ellipse / plate, potential flow) against its
                        // mass, and the impulse the lattice gives within one exchange (forcing band, pressure wave,
                        // viscous layer: coupling::stability); the scheme holds while ω·(1 + 0.7·k_imp/m_s) < 2 (a rigid body
                        // re-voxelized in a free-surface tank: added-mass partitioning beyond coupling::AMP_R0_MIN)
                        if obj.apply {
                            // mass of an FE part from its density and the coupled geometry (shells: thickness, lines: section)
                            let fe_mass = obj.flex.as_ref().and_then(|fx| {
                                let fe = project.connections.iter().find_map(|x| {
                                    if x.a.comp == m.id && x.a.interface == "body" {
                                        Some(x.b.comp)
                                    } else if x.b.comp == m.id && x.b.interface == "body" {
                                        Some(x.a.comp)
                                    } else {
                                        None
                                    }
                                })?;
                                let fc = project.comp(fe)?;
                                let fp = P { comp: fc, project, case };
                                let rs = fp.num("rho").ok()?;
                                match fx.kind {
                                    FlexKind::Solid => Some(rs * mass_props(&fx.closed_mesh(0.0)).0.abs()),
                                    FlexKind::Shell => {
                                        Some(rs * fp.num("t").ok()? * fx.tris.iter().map(|t| norm(t.1)).sum::<f64>())
                                    }
                                    FlexKind::Line => {
                                        let (circ, wy, wz, _) = fx.section;
                                        let a = if circ { 0.25 * PI * wy * wy } else { wy * wz };
                                        Some(
                                            rs * a
                                                * fx.segs
                                                    .iter()
                                                    .map(|s| {
                                                        norm(sub(fx.ref_pos[s[1] as usize], fx.ref_pos[s[0] as usize]))
                                                    })
                                                    .sum::<f64>(),
                                        )
                                    }
                                }
                            });
                            let m_s = match (&obj.flex, src) {
                                (Some(_), _) => fe_mass,
                                (None, Src::Body(b)) => Some(cx.sim.body_get_ext(b)[10]),
                                (None, Src::Fixed) => None,
                            };
                            if let Some(ms) = m_s.filter(|x| *x > 0.0) {
                                obj.m_s = ms;
                            }
                            let tri_elems = |m: &[Tri]| -> Vec<V3> {
                                m.iter().map(|t| scale(cross(sub(t[1], t[0]), sub(t[2], t[0])), 0.5)).collect()
                            };
                            let poly_elems = |p: &[[f64; 2]]| -> Vec<V3> {
                                let sa: f64 = (0..p.len())
                                    .map(|i| p[i][0] * p[(i + 1) % p.len()][1] - p[(i + 1) % p.len()][0] * p[i][1])
                                    .sum();
                                let sg = if sa >= 0.0 { 1.0 } else { -1.0 };
                                (0..p.len())
                                    .map(|i| {
                                        let (a, b) = (p[i], p[(i + 1) % p.len()]);
                                        // outward normal of a counter-clockwise outline × length × span
                                        [sg * (b[1] - a[1]) * span, -sg * (b[0] - a[0]) * span, 0.0]
                                    })
                                    .collect()
                            };
                            let est: Option<coupling::AddedMass> = match &obj.flex {
                                None if dim3 => {
                                    let (v, _, j) = mass_props(&mesh);
                                    (v > 0.0).then(|| {
                                        coupling::estimate(
                                            &coupling::Shape::Solid { v, m2: coupling::second_moments_from_inertia(j) },
                                            rho,
                                            &tri_elems(&mesh),
                                        )
                                    })
                                }
                                None => {
                                    let (a, m2) = coupling::poly_moments(&poly);
                                    (a > 0.0).then(|| {
                                        coupling::estimate(
                                            &coupling::Shape::Section { a, m2, span },
                                            rho,
                                            &poly_elems(&poly),
                                        )
                                    })
                                }
                                Some(fx) => {
                                    let p = |k: u32| sub(fx.ref_pos[k as usize], fx.ref_c);
                                    let len: f64 = fx
                                        .segs
                                        .iter()
                                        .map(|s| norm(sub(fx.ref_pos[s[1] as usize], fx.ref_pos[s[0] as usize])))
                                        .sum();
                                    let chord = |pts: Vec<V3>| -> V3 {
                                        // longest extent of the points (the direction of a line or strip)
                                        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                                        for q in &pts {
                                            for k in 0..3 {
                                                lo[k] = lo[k].min(q[k]);
                                                hi[k] = hi[k].max(q[k]);
                                            }
                                        }
                                        let d = sub(hi, lo);
                                        let k = if dim3 {
                                            (0..3).max_by(|a, b| d[*a].total_cmp(&d[*b])).unwrap_or(0)
                                        } else if d[0] >= d[1] {
                                            0
                                        } else {
                                            1
                                        };
                                        let mut e = [0.0; 3];
                                        e[k] = 1.0;
                                        e
                                    };
                                    match fx.kind {
                                        FlexKind::Solid => {
                                            let cm = fx.closed_mesh(0.0);
                                            let (v, _, j) = mass_props(&cm);
                                            (v.abs() > 0.0).then(|| {
                                                coupling::estimate(
                                                    &coupling::Shape::Solid {
                                                        v: v.abs(),
                                                        m2: coupling::second_moments_from_inertia(j),
                                                    },
                                                    rho,
                                                    &tri_elems(&cm),
                                                )
                                            })
                                        }
                                        FlexKind::Shell if dim3 => {
                                            let tris: Vec<Tri> =
                                                fx.tris.iter().map(|(t, _)| [p(t[0]), p(t[1]), p(t[2])]).collect();
                                            let (a, m2) = coupling::sheet_moments(&tris);
                                            let el: Vec<V3> = fx.tris.iter().map(|t| t.1).collect();
                                            (a > 0.0).then(|| {
                                                coupling::estimate(&coupling::Shape::Sheet { a, m2 }, rho, &el)
                                            })
                                        }
                                        FlexKind::Shell => {
                                            // a shell across the 2D lattice: a strip of its area per span in the plane
                                            let a: f64 = fx.tris.iter().map(|t| norm(t.1)).sum();
                                            let dir = chord(fx.ref_pos.clone());
                                            Some(coupling::estimate(
                                                &coupling::Shape::Line2 { l: a / span, dir, span },
                                                rho,
                                                &[],
                                            ))
                                        }
                                        FlexKind::Line if dim3 => {
                                            let r = if fx.section.0 {
                                                0.5 * fx.section.1
                                            } else {
                                                (fx.section.1 * fx.section.2 / PI).sqrt()
                                            };
                                            Some(coupling::estimate(
                                                &coupling::Shape::Line3 { l: len, r, dir: chord(fx.ref_pos.clone()) },
                                                rho,
                                                &[],
                                            ))
                                        }
                                        FlexKind::Line => Some(coupling::estimate(
                                            &coupling::Shape::Line2 { l: len, dir: chord(fx.ref_pos.clone()), span },
                                            rho,
                                            &[],
                                        )),
                                    }
                                }
                            };
                            if let (Some(am), Some(ms)) = (est, m_s.filter(|x| *x > 0.0)) {
                                let stab = coupling::stability(
                                    &am,
                                    ms,
                                    obj.flex.is_some(),
                                    det,
                                    dim3,
                                    rho,
                                    nu,
                                    dx,
                                    dt,
                                    st.dt,
                                    obj.relax,
                                );
                                obj.m_add = stab.m_a;
                                obj.r_add = stab.r;
                                obj.r_imp = stab.r_imp;
                                obj.r0 = stab.r0;
                                obj.m_s = ms;
                                m_struct = Some(ms);
                                // a rigid body re-voxelized at every exchange in a free-surface tank (the strong coupling
                                // refuses re-voxelized solids): beyond the feedback ratio coupling::AMP_R0_MIN it is coupled
                                // by added-mass partitioning, which holds up to coupling::R0_VOF_BODY
                                let vof_body =
                                    free_surface && !det && obj.flex.is_none() && matches!(src, Src::Body(_));
                                let steps = (st.dt / dt).round().max(1.0);
                                // (or below it, when the load relaxation is too high for the plain scheme: ω·(1 + r₀) ≥ 1.6)
                                let amp = coupling::amp_applies(vof_body, fsi_iter, &stab);
                                if amp && let Src::Body(b) = src {
                                    let mt = coupling::amp_mass(&stab, ms);
                                    cx.sim
                                        .added_mass_add(b, [mt, mt, if dim3 { mt } else { 0.0 }, 0.0, 0.0, 0.0], false)
                                        .map_err(|e| mctx(format!("added mass of the partitioned coupling: {e}")))?;
                                    obj.amp_m = mt;
                                    let relax_note = if obj.relax < 1.0 {
                                        format!(" (its load relaxation {} is not used: it would lag the loads)", fmt(obj.relax))
                                    } else {
                                        String::new()
                                    };
                                    obj.relax = 1.0;
                                    cx.log.push(format!(
                                        "{mname}: added-mass partitioned coupling: the fluid it moves ({} kg, equivalent ellipse) is {} times its mass ({} kg), and the lattice's feedback within one exchange of {} s ({} LBM steps) is {} times its mass; {} kg of added mass (the larger of the two) act in Chrono's mass matrix and the same mass times the body's last acceleration is added to the fluid load{relax_note}",
                                        fmt(stab.m_a),
                                        fmt(stab.r),
                                        fmt(ms),
                                        fmt(st.dt),
                                        fmt(steps),
                                        fmt(stab.r0),
                                        fmt(mt)
                                    ));
                                }
                                if fsi_iter > 1 {
                                    if stab.r0 > 0.3 {
                                        cx.log.push(format!(
                                            "{mname}: added mass {} kg = {} × its mass ({} kg), fluid impulse within one exchange {} × its mass: strongly coupled ({} coupling iterations at most per step)",
                                            fmt(stab.m_a),
                                            fmt(stab.r),
                                            fmt(ms),
                                            fmt(stab.r_imp),
                                            fsi_iter
                                        ));
                                    }
                                } else if amp {
                                    if stab.r0 > coupling::R0_VOF_BODY {
                                        let remedy = match coupling::max_step(&am, ms, false, det, dim3, rho, nu, dx, dt, st.dt, coupling::R0_VOF_BODY) {
                                            Some(t) => format!("use a Run Setup step of {} s or less ({} LBM steps per exchange)", fmt(t), fmt((t / dt).round())),
                                            None => "even one LBM step per exchange exceeds it: make the body denser or the cells coarser".to_string(),
                                        };
                                        cx.log.push(format!(
                                            "{mname}: warning: the lattice's feedback within one exchange of {} s ({} LBM steps) is {} times its mass; a body re-voxelized in a free-surface tank stays stable with the added-mass partitioned coupling up to {} (beyond that the pressure waves the walls and the surface return outgrow the correction, and the loads grow as a sawtooth); {remedy}",
                                            fmt(st.dt),
                                            fmt(steps),
                                            fmt(stab.r0),
                                            fmt(coupling::R0_VOF_BODY)
                                        ));
                                    }
                                } else if stab.warn {
                                    // strong coupling needs the detailed coupling for a body or FE part
                                    let strong = if det {
                                        "set 'Coupling iterations' of {name} to 4–8 (strong coupling, stable for any mass ratio)"
                                    } else {
                                        "use the detailed coupling (the domain's 'Fluid–structure coupling') with 'Coupling iterations' of {name} 4–8 (strong coupling, stable for any mass ratio; a re-voxelized solid cannot be iterated)"
                                    };
                                    let strong = strong.replace("{name}", &name);
                                    cx.log.push(format!(
                                        "{mname}: warning: the fluid it moves ({} kg, equivalent ellipsoid) is {} times its mass ({} kg), and the lattice's feedback within one exchange of {} s ({} LBM steps) is {} times its mass: the staggered fluid–structure coupling is unstable (added mass) at the load relaxation {} (it needs ω < 2/(1 + {}) = {}, a slow and lattice-noisy remedy); {strong}, or use a smaller Run Setup step (fewer LBM steps per exchange lower the feedback, down to the forcing band's share at one LBM step)",
                                        fmt(stab.m_a),
                                        fmt(stab.r),
                                        fmt(ms),
                                        fmt(st.dt),
                                        fmt(steps),
                                        fmt(stab.r0),
                                        fmt(obj.relax),
                                        fmt(stab.r0),
                                        fmt(2.0 / (1.0 + stab.r0))
                                    ));
                                }
                            }
                        }
                        // heat transfer
                        obj.heat = match mp.choice("heat").as_str() {
                            s if s == HEAT_MODES[1] => HeatMode::Corr,
                            s if s == HEAT_MODES[2] => HeatMode::Resolved,
                            _ => HeatMode::None,
                        };
                        if obj.heat == HeatMode::Resolved && !thermal_on_lbm {
                            return Err(mctx(format!(
                                "resolved heat transfer needs 'Heat transfer and buoyancy' on in {name} (not yet supported with compressible comp=1; use 'Forced convection correlation (local flow speed)' instead)"
                            )));
                        }
                        if obj.heat == HeatMode::Resolved && det {
                            return Err(mctx("resolved heat transfer needs the simplified coupling (a voxelized wall): use the convection correlation with the detailed coupling".into()));
                        }
                        // immersed boundary markers of the detailed coupling
                        if det {
                            let mk = match &obj.flex {
                                Some(fx) => fx.markers(h_mk, dim3, dx, center[2]),
                                None if dim3 => fsi::rigid_mesh(&mesh, h_mk),
                                None => fsi::rigid_poly(&poly, h_mk),
                            };
                            if mk.is_empty() {
                                return Err(mctx("the surface gave no immersed boundary markers (2D: the part does not cross the lattice plane)".into()));
                            }
                            // enclosed fluid of closed surfaces (not shells, not lines of markers on beam axes)
                            let closed = match &obj.flex {
                                Some(fx) => match fx.kind {
                                    FlexKind::Solid => true,
                                    FlexKind::Shell => false,
                                    FlexKind::Line => mk.normal.iter().any(|n| norm(*n) > 0.0),
                                },
                                None => true,
                            };
                            let vol = if !closed {
                                None
                            } else if dim3 {
                                let m3 = match &obj.flex {
                                    Some(fx) => fx.closed_mesh(0.0),
                                    None => mesh.clone(),
                                };
                                let (v, c, j) = mass_props(&m3);
                                (v > 0.0).then_some((v, c, j))
                            } else {
                                let p2 = match &obj.flex {
                                    Some(fx) if fx.kind == FlexKind::Line => {
                                        fx.outline(0.0, center[2]).unwrap_or_else(|_| poly.clone())
                                    }
                                    _ => poly.clone(),
                                };
                                poly_props(&p2, span)
                            };
                            let wall = mp.boolean("wall_model");
                            if wall && mk.two_sided {
                                cx.log.push(format!(
                                    "{mname}: the wall model needs a closed surface: not applied to the shell"
                                ));
                            }
                            // closed surfaces: the helper measures the momentum of the fluid inside (mode bit 4); an older
                            // helper leaves the estimate from the rigid motion of the reference point, which feeds the
                            // high-frequency response of the enclosed fluid back as a negative mass
                            let measured = vol.is_some() && ibmp;
                            let mode = (if wall && !mk.two_sided { 1 } else { 0 })
                                | (if mk.two_sided { 2 } else { 0 })
                                | if measured { 4 } else { 0 };
                            if let (Some((v, _, _)), false, Some(ms)) = (vol, measured, m_struct)
                                && rho * v > 0.8 * ms
                            {
                                cx.log.push(format!(
                                    "{mname}: warning: the fluid it encloses ({} kg) is {} times its mass, and omp-lbm reported no measured enclosed fluid (ibmp=1): its momentum is estimated from the body's acceleration",
                                    fmt(rho * v),
                                    fmt(rho * v / ms)
                                ));
                            }
                            cx.log.push(format!(
                                "{mname}: detailed coupling: {} immersed boundary markers (spacing {} m = {} cells){}{}",
                                mk.len(),
                                fmt(h_mk),
                                fmt(h_mk / dx),
                                if mode & 1 != 0 { ", log-law wall model" } else { "" },
                                match vol {
                                    Some((v, _, _)) => format!(", enclosed fluid {} m³", fmt(v)),
                                    None => String::new(),
                                }
                            ));
                            obj.ibm = Some(IbmObj {
                                force: vec![[0.0; 3]; mk.len()],
                                press_m: vec![0.0; mk.len()],
                                m: mk,
                                mode,
                                vol,
                                prev: None,
                                f_enc: [0.0; 3],
                                t_enc: [0.0; 3],
                                up: ([0.0; 3], [0.0; 3]),
                                enc_prev: None,
                                press: vec![],
                                p_range: (0.0, 0.0),
                                viz: None,
                                y_plus_min: 0.0,
                                y_plus_max: 0.0,
                                mean_wall_shear: 0.0,
                                pressure_drag: 0.0,
                                friction_drag: 0.0,
                            });
                        }
                        if obj.heat != HeatMode::None {
                            obj.t_wall_fn = mp.func("T_wall");
                            let lc = mp.num("l_char")?;
                            if lc > 0.0 {
                                obj.l_char = lc;
                            }
                            let ah = mp.num("area")?;
                            if ah > 0.0 {
                                obj.area = ah;
                            }
                            if let Some(th) = thermal.as_mut() {
                                obj.heat_ext = match pre_ext.get(&m.id) {
                                    Some(e) => *e,
                                    None => th.ext_attach(m.id, "heat").map_err(mctx)?,
                                };
                                if let Some(i) = obj.heat_ext {
                                    obj.cap = th.ext_capacity(i);
                                }
                            }
                        }
                        if mp.boolean("loads")
                            && obj.flex.is_none()
                            && let Src::Body(b) = src
                        {
                            let mut f = [0i32; 6];
                            for (k, slot) in f.iter_mut().enumerate() {
                                let fid = cx.sim.function(0, &[0.0])?;
                                let mut e = [0.0; 3];
                                e[k % 3] = 1.0;
                                cx.sim.body_load(b, k >= 3, [0.0; 3], e, true, fid)?;
                                *slot = fid;
                            }
                            obj.loads = Some(f);
                        }
                    }
                    // rotor mount loads
                    if rotor_kind && let Src::Body(b) = src {
                        let mut f = [0i32; 6];
                        for (k, slot) in f.iter_mut().enumerate() {
                            let fid = cx.sim.function(0, &[0.0])?;
                            let mut e = [0.0; 3];
                            e[k % 3] = 1.0;
                            cx.sim.body_load(b, k >= 3, [0.0; 3], e, true, fid)?;
                            *slot = fid;
                        }
                        obj.loads = Some(f);
                    }
                    // geometry for the 3D view: a 2D outline extruded across the plane, none for the shape of the
                    // wired body (the Chrono body is drawn), a large STL as its bounding box
                    let shape_v = match &obj.rotor {
                        Some(r) => {
                            let m3: Vec<Tri> = if rotor_vis_mesh.len() > 40_000 {
                                let (a, b) = geom::bounds(&rotor_vis_mesh);
                                let c = scale(add(a, b), 0.5);
                                geom::box_mesh(sub(b, a)).into_iter().map(|t| t.map(|p| add(p, c))).collect()
                            } else {
                                rotor_vis_mesh
                            };
                            ObjViz {
                                comp: mname.clone(),
                                id: m.id,
                                kind: if r.act.is_some() { ObjKind::Disk } else { ObjKind::Rotor },
                                surf: if m3.is_empty() { None } else { Some(crate::cfd::viz::weld(&m3)) },
                                radius: r.radius,
                                hub: (0.5 * mp.num("hub")?).clamp(0.02 * r.radius, 0.6 * r.radius),
                                blades: r.blades,
                                ..Default::default()
                            }
                        }
                        None => {
                            let wired_shape = !(mp.choice("source") == BODY_SOURCES[1]
                                || (!m.params.contains_key("source") && m.geom.is_some()))
                                || obj.flex.is_some();
                            let m3: Vec<Tri> = if wired_shape {
                                vec![]
                            } else if dim3 {
                                if mesh.len() > 40_000 {
                                    let (a, b) = geom::bounds(&mesh);
                                    let c = scale(add(a, b), 0.5);
                                    geom::box_mesh(sub(b, a)).into_iter().map(|t| t.map(|p| add(p, c))).collect()
                                } else {
                                    mesh.clone()
                                }
                            } else {
                                geom::extrude(&poly, 0.08 * size[0].min(size[1]))
                            };
                            // the shape of the wired rigid body: its own visual is colored by the flow on it
                            let body = match src {
                                Src::Body(b) if m3.is_empty() && obj.flex.is_none() => Some(b),
                                _ => None,
                            };
                            ObjViz {
                                comp: mname.clone(),
                                id: m.id,
                                kind: ObjKind::Body,
                                surf: if m3.is_empty() { None } else { Some(crate::cfd::viz::weld(&m3)) },
                                body,
                                nodes: obj.flex.as_ref().map(|fx| fx.nodes.clone()).unwrap_or_default(),
                                ..Default::default()
                            }
                        }
                    };
                    shapes.push(shape_v);
                    // FE surface output of the detailed coupling (surface pressure on the nodes)
                    if let (Some(fx), Some(ib)) = (&obj.flex, obj.ibm.as_mut()) {
                        ib.viz = Some(surfs.len());
                        surfs.push(SurfViz { comp: mname.clone(), nodes: fx.nodes.clone() });
                    }
                    // send the geometry (lattice units); an actuator disk acts through volume forces only, the markers of
                    // the detailed coupling are sent with every placement
                    let marker = id % 4;
                    // wall of a voxelized solid: the domain's 'Precise walls' and the object's own 'Wall'
                    let own_wall = mp.choice("wall");
                    if obj.rotor.as_ref().is_some_and(|r| r.act.is_some()) || obj.ibm.is_some() {
                        if own_wall != WALL_MODES[0] {
                            cx.log.push(format!("{mname}: 'Wall' is not used here: an immersed boundary or an actuator disk is not a voxelized solid"));
                        }
                        dom.objs.push(obj);
                        continue;
                    }
                    if precise_wall_vetoed(dom_p.precise_walls, &own_wall) {
                        cx.log.push(format!("{mname}: warning: 'Wall' = Precise (interpolated) is overridden by the domain's 'Precise walls' (off): voxel staircase walls"));
                    } else if ibb_on && !precise_wall(dom_p.precise_walls, &own_wall) {
                        if ibb2 {
                            dom.helper.call(&format!("IBB OBJ {id} 0"), None, T_CMD).map_err(mctx)?;
                        } else {
                            cx.log.push(format!("{mname}: warning: this omp-lbm cannot switch single objects to the staircase: the object keeps precise walls"));
                        }
                    }
                    if dim3 {
                        let flat: Vec<f32> = mesh
                            .iter()
                            .flat_map(|t| t.iter().flat_map(|p| p.iter().map(|x| (*x / dx) as f32)))
                            .collect();
                        dom.helper.send(&format!("OBJECT {id} mesh {marker}"), None).map_err(mctx)?;
                        dom.helper.call(&format!("MESH {}", mesh.len()), Some(&flat), T_CMD).map_err(mctx)?;
                        cx.log.push(format!(
                            "{mname}: {} triangles, reach {} m ({} cells) from its origin, radius {} m ({} cells) about its centre",
                            mesh.len(),
                            fmt(obj.reach),
                            fmt(obj.reach / dx),
                            fmt(obj.reach_c),
                            fmt(obj.reach_c / dx)
                        ));
                    } else {
                        let flat: Vec<f32> =
                            poly.iter().flat_map(|p| [(p[0] / dx) as f32, (p[1] / dx) as f32]).collect();
                        dom.helper.send(&format!("OBJECT {id} poly {marker}"), None).map_err(mctx)?;
                        dom.helper.call(&format!("POLY {}", poly.len()), Some(&flat), T_CMD).map_err(mctx)?;
                        if obj.ibm.is_none() && obj.rotor.is_none() {
                            let (c0, q0) = (add(body_pos, qrot(body_q, obj.off)), qmul(body_q, obj.q_off));
                            solid_polys_2d.push(
                                poly.iter()
                                    .map(|&[px, py]| {
                                        let w = add(c0, qrot(q0, [px, py, 0.0]));
                                        [w[0], w[1]]
                                    })
                                    .collect(),
                            );
                        }
                        cx.log.push(format!(
                            "{mname}: outline of {} points, reach {} m ({} cells) from its origin, radius {} m ({} cells) about its centre",
                            poly.len(),
                            fmt(obj.reach),
                            fmt(obj.reach / dx),
                            fmt(obj.reach_c),
                            fmt(obj.reach_c / dx)
                        ));
                    }
                    // a shape that reaches out of the box at its initial pose: cut off at the faces (a far-field face keeps
                    // the body's cells solid, a wall stays a wall; the cells in the face layers do not count in its force)
                    if obj.flex.is_none() {
                        let (c0, q0) = (add(body_pos, qrot(body_q, obj.off)), qmul(body_q, obj.q_off));
                        let hi = add(dom.lo, [dom.n[0] as f64 * dx, dom.n[1] as f64 * dx, dom.n[2] as f64 * dx]);
                        let pts: Vec<V3> = if dim3 {
                            mesh.iter().flat_map(|t| t.iter().copied()).collect()
                        } else {
                            poly.iter().map(|q| [q[0], q[1], 0.0]).collect()
                        };
                        let mut over = [0.0f64; 3];
                        let nd = if dim3 { 3 } else { 2 };
                        for q in pts {
                            let w = add(c0, qrot(q0, q));
                            for k in 0..nd {
                                over[k] = over[k].max(dom.lo[k] - w[k]).max(w[k] - hi[k]);
                            }
                        }
                        let worst = over[0].max(over[1]).max(over[2]);
                        if worst > 0.5 * dx {
                            let axes: Vec<&str> = ["x", "y", "z"]
                                .iter()
                                .enumerate()
                                .filter(|(k, _)| over[*k] > 0.5 * dx)
                                .map(|(_, a)| *a)
                                .collect();
                            cx.log.push(format!(
                                "{mname}: warning: the shape reaches {} m out of the box (along {}): the part outside is cut off; on a far-field face the body stays solid up to the face, a wall stays a wall, and the force counts the cells inside the box only (not those in the face layers)",
                                fmt(worst),
                                axes.join(", ")
                            ));
                        }
                    }
                    // bounding box of the voxelized shape at its initial pose, in base cells: it blocks a box that
                    // cuts it and, when small, asks for one
                    if obj.flex.is_none() {
                        let (c0, q0) = (add(body_pos, qrot(body_q, obj.off)), qmul(body_q, obj.q_off));
                        let nd = if dim3 { 3 } else { 2 };
                        let (mut blo, mut bhi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                        let mut take = |q: V3| {
                            let w = add(c0, qrot(q0, q));
                            for k in 0..nd {
                                let c = (w[k] - dom.lo[k]) / dx;
                                blo[k] = blo[k].min(c);
                                bhi[k] = bhi[k].max(c);
                            }
                        };
                        if dim3 {
                            mesh.iter().flat_map(|t| t.iter().copied()).for_each(&mut take);
                        } else {
                            poly.iter().for_each(|q| take([q[0], q[1], 0.0]));
                        }
                        if blo[0].is_finite() {
                            if !dim3 {
                                (blo[2], bhi[2]) = (0.0, 1.0);
                            }
                            let extent = (0..nd).map(|k| bhi[k] - blo[k]).fold(f64::INFINITY, f64::min);
                            let size = if m.kind == "cfd_rotor" { 2.0 * obj.reach / dx } else { extent };
                            // what the object may do, known before START: a body that is not fixed in space may turn (and move
                            // away from its start unless the box follows that body), and a rotor with a shaft or a speed
                            // turns about its axis
                            let body_free = matches!(src, Src::Body(_))
                                && mech_group_comps(project, m.id, interface)
                                    .iter()
                                    .any(|x| x.kind != "body" || !P { comp: x, project, case }.boolean("fixed"));
                            let box_follows = matches!((src, dom.follow), (Src::Body(b), Some((fb, _))) if b == fb);
                            let translates = body_free && !box_follows;
                            let spins = obj.rotor.as_ref().is_some_and(|r| {
                                r.shaft.is_some() || (0..=64).any(|i| r.rpm.eval(st.t_end * i as f64 / 64.0).abs() > 0.0)
                            });
                            let mut follow_ext = None;
                            let swept = if body_free || spins {
                                let given = mp.num("refine_travel")?;
                                let travel_m = if given >= 0.0 {
                                    given
                                } else if translates {
                                    2.0 * obj.reach_c
                                } else {
                                    0.0
                                };
                                let travel = travel_m / dx;
                                let sweep = if body_free {
                                    // about the reference point of the body it follows
                                    let ctr = scale(sub(body_pos, dom.lo), 1.0 / dx);
                                    Sweep::Sphere { centre: ctr, radius: (norm(obj.off) + obj.reach) / dx }
                                } else {
                                    // a rotor on a fixed mount: turns about its shaft (local z) through its hub
                                    let ctr = scale(sub(c0, dom.lo), 1.0 / dx);
                                    let (mut z0, mut z1, mut rho) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64);
                                    for t in &mesh {
                                        for q in t {
                                            z0 = z0.min(q[2]);
                                            z1 = z1.max(q[2]);
                                            rho = rho.max(q[0].hypot(q[1]));
                                        }
                                    }
                                    Sweep::Revolution {
                                        centre: ctr,
                                        axis: qrot(q0, [0.0, 0.0, 1.0]),
                                        z: (z0 / dx, z1 / dx),
                                        rho: rho / dx,
                                    }
                                };
                                let (mut lo, mut hi) = swept_box(&sweep, travel, nd);
                                for k in 0..nd {
                                    lo[k] = lo[k].min(blo[k]);
                                    hi[k] = hi[k].max(bhi[k]);
                                }
                                // a level that follows the object holds what it sweeps by turning only: the box moves with
                                // it, which the user switches off with an explicit travel
                                if translates && given < 0.0 {
                                    let (mut flo, mut fhi) = swept_box(&sweep, 0.0, nd);
                                    for k in 0..nd {
                                        flo[k] = flo[k].min(blo[k]);
                                        fhi[k] = fhi[k].max(bhi[k]);
                                    }
                                    follow_ext = Some((flo, fhi));
                                }
                                ref_travel.insert(mname.clone(), (travel_m, given < 0.0));
                                Some((lo, hi))
                            } else {
                                None
                            };
                            ref_solids.push(SolidBox { name: mname.clone(), lo: blo, hi: bhi, swept });
                            ref_ids.insert(mname.clone(), id);
                            ref_cands.push(RefineCand {
                                name: mname.clone(),
                                kind: CandKind::Object,
                                choice: RefineChoice::parse(&mp.choice("refine")),
                                lo: blo,
                                hi: bhi,
                                size,
                                swept,
                                follow: follow_ext,
                            });
                        }
                    }
                    if obj.reach_c / dx < 3.0 {
                        cx.log.push(format!(
                            "{mname}: warning: the object spans only {} cells: refine the lattice",
                            fmt(2.0 * obj.reach_c / dx)
                        ));
                    }
                    if use_comp && mach_info.ma_ref >= 3.00 {
                        if obj.heat == HeatMode::None {
                            cx.log.push(format!(
                                "{mname}: warning: adiabatic immersed body at Ma_ref = {}: surface temperature approaches recovery temperature T_aw (use 'Forced convection correlation (local flow speed)' if wall heat-transfer coupling is needed)",
                                fmt(mach_info.ma_ref)
                            ));
                        }
                        let min_dim = if dim3 && !mesh.is_empty() {
                            let (lo3, hi3) = geom::bounds(&mesh);
                            (hi3[0] - lo3[0]).min(hi3[1] - lo3[1]).min(hi3[2] - lo3[2])
                        } else if !dim3 && !poly.is_empty() {
                            let (mut lx, mut ly, mut hx, mut hy) =
                                (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
                            for &[px, py] in &poly {
                                lx = lx.min(px);
                                hx = hx.max(px);
                                ly = ly.min(py);
                                hy = hy.max(py);
                            }
                            (hx - lx).min(hy - ly)
                        } else {
                            2.0 * obj.reach
                        };
                        if min_dim > 0.0 && min_dim / dx < 16.0 {
                            cx.log.push(format!(
                                "{mname}: warning: coarse body resolution ({} cells across smallest dimension at Ma_ref = {}): thin shock-layer stand-off (δ/R ≈ 0.08–0.14) requires at least 16 cells across body thickness or diameter",
                                fmt(min_dim / dx),
                                fmt(mach_info.ma_ref)
                            ));
                        }
                    }
                    dom.objs.push(obj);
                }
                "particle_cloud" => {
                    if !dim3 {
                        return Err(mctx("Particle Cloud is 3D and requires a 3D CFD Fluid Domain".into()));
                    }
                    // Resolve the Chrono ChParticleCloud index assembled earlier in assemble.rs.
                    // Each `particle_cloud` calls `sim.particles_add` / `particles_add_positions`
                    // once (0-based sequential cloud_id) and pushes a matching `Visual::Particles`.
                    let mut seq = 0i32;
                    let mut found_cloud_id = None;
                    for vis in &cx.visuals {
                        if let crate::assemble::Visual::Particles { comp, .. } = vis
                            && project.comp(*comp).is_some_and(|c| c.kind == "particle_cloud")
                        {
                            if *comp == m.id {
                                found_cloud_id = Some(seq);
                                break;
                            }
                            seq += 1;
                        }
                    }
                    let cloud_id =
                        found_cloud_id.ok_or_else(|| mctx("particle cloud was not assembled in Chrono".into()))?;
                    let n_req = mp.int("n")?.clamp(1, 100_000) as usize;
                    let n = cx.sim.particles_get_f64(cloud_id, n_req).len();
                    let radius = mp.num("radius")?;
                    let density = mp.num("density")?;
                    if !(radius > 0.0 && density > 0.0) {
                        return Err(mctx("particle radius and density must be positive".into()));
                    }
                    let vol = (4.0 / 3.0) * PI * radius.powi(3);
                    let mass = density * vol;
                    let buoyancy = mp.boolean("cfd_buoyancy");
                    let two_way = mp.boolean("cfd_two_way");
                    let vforce_id = if two_way {
                        if next_id == 255 {
                            return Err(mctx("too many objects in one CFD domain (255)".into()));
                        }
                        let id = next_id;
                        next_id += 1;
                        id
                    } else {
                        0
                    };
                    cx.log.push(format!(
                        "{mname}: CFD-DEM coupled particle cloud ({n} spheres, r = {} m, ρ = {} kg/m³, {})",
                        fmt(radius),
                        fmt(density),
                        if two_way { "two-way" } else { "one-way" }
                    ));
                    dom.clouds.push(CfdCloud {
                        comp: mname.clone(),
                        cloud_id,
                        n,
                        radius,
                        mass,
                        vol,
                        buoyancy,
                        two_way,
                        vforce_id,
                        s0: 0,
                        s_idx: Vec::with_capacity(n),
                        u_fluid: vec![None; n],
                        x_sample: vec![[0.0; 3]; n],
                        u_grad: vec![[[0.0; 3]; 3]; n],
                        grad_probes: false,
                        grad_h: dx,
                        grad_signs: Vec::new(),
                        has_grad: false,
                        rho_fluid: vec![dom.rho; n],
                        last_drag: vec![[0.0; 3]; n],
                        total_drag: [0.0; 3],
                        mean_drag: 0.0,
                        mean_slip: 0.0,
                        in_domain: 0,
                    });
                }
                _ => {}
            }
        }
        // Strip 2D beam end-cap IBM markers at clamped/welded ends that sit inside or flush against
        // another voxelized solid body in the same domain (preventing solid-IBM force transfer overlap).
        if !dim3 && !solid_polys_2d.is_empty() {
            let tol = 1.5 * dx;
            let near_solid = |p: [f64; 2]| -> bool {
                solid_polys_2d.iter().any(|poly| {
                    if super::helpers::point_in_poly_2d(p, poly) {
                        return true;
                    }
                    let m = poly.len();
                    for k in 0..m {
                        let a = poly[k];
                        let b = poly[(k + 1) % m];
                        let ab = [b[0] - a[0], b[1] - a[1]];
                        let l2 = ab[0] * ab[0] + ab[1] * ab[1];
                        let t = if l2 > 0.0 {
                            (((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / l2).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let dxp = p[0] - (a[0] + t * ab[0]);
                        let dyp = p[1] - (a[1] + t * ab[1]);
                        if dxp * dxp + dyp * dyp <= tol * tol {
                            return true;
                        }
                    }
                    false
                })
            };
            for o in &mut dom.objs {
                if let (Some(fx), Some(ib)) = (&o.flex, o.ibm.as_mut())
                    && fx.kind == FlexKind::Line
                {
                    let before = ib.m.len();
                    ib.m.retain(|a| match a {
                        fsi::Anchor::Seg(seg, frac, _) if frac == 0.0 || frac == 1.0 => {
                            let end_idx = seg[usize::from(frac == 1.0)] as usize;
                            let ep = fx.ref_pos[end_idx];
                            !near_solid([ep[0], ep[1]])
                        }
                        _ => true,
                    });
                    if ib.m.len() != before {
                        ib.force.resize(ib.m.len(), [0.0; 3]);
                        ib.press_m.resize(ib.m.len(), 0.0);
                    }
                }
            }
        }
        // ---- probe pairs: pressure (with the hydrostatic part, where the lattice leaves it out) and temperature differences
        for m in members.iter().filter(|c| c.kind == "cfd_probe") {
            let name_ref = P { comp: m, project, case }.text("ref_probe");
            let name_ref = name_ref.trim();
            if name_ref.is_empty() {
                continue;
            }
            let (Some(i), Some(j)) =
                (dom.probes.iter().position(|p| p.comp == m.name), dom.probes.iter().position(|p| p.comp == name_ref))
            else {
                return Err(format!("{}: '{name_ref}' is not a CFD Flow Probe of {name}", m.name));
            };
            dom.probes[i].reference = Some(j);
            let lattice_weight = !thermal_on_lbm && !use_comp && norm(f_lat) > 0.0;
            dom.probes[i].dp_hydro =
                probe_dp_hydro(rho, g_dom, sub(dom.probes[i].rel, dom.probes[j].rel), lattice_weight);
        }
        // ---- output plane: the full-resolution plane every result frame stores. It is chosen here, normal to the
        // thinnest side of the box (a slab) and through its center (the middle y plane of a cube, as before); any
        // other plane is cut from the volume output in the result views.
        let (normal, ha, va) = if dim3 {
            if n[1] <= n[0] && n[1] <= n[2] {
                (1, 0, 2)
            } else if n[2] <= n[0] {
                (2, 0, 1)
            } else {
                (0, 1, 2)
            }
        } else {
            (2, 0, 1)
        };
        dom.plane = (normal, ha, va);
        let index = if dim3 { n[normal] / 2 } else { 0 };
        let px = dom_p.frame_px.clamp(16, 2048) as f64;
        let big = n[ha].max(n[va]) as f64;
        let fw = ((n[ha] as f64 * px / big).round() as usize).clamp(2, n[ha]);
        let fh = ((n[va] as f64 * px / big).round() as usize).clamp(2, n[va]);
        let axis_name = ["x", "y", "z"];
        dom.helper.call(&format!("SLICE {} {index} {fw} {fh}", axis_name[normal]), None, T_CMD).map_err(ctx)?;
        // volume output: the box box-filtered to about vol_cells blocks of (nearly) cubic shape
        let vol_cells = if dim3 { dom_p.vol_cells.max(0) as f64 } else { 0.0 };
        if vol_cells > 0.0 {
            if ver.contains("volume=1") {
                let s = (vol_cells / (n[0] * n[1] * n[2]) as f64).cbrt().min(1.0);
                let vn = [0, 1, 2].map(|k| ((n[k] as f64 * s).round() as usize).clamp(2.min(n[k]), n[k]));
                dom.helper.call(&format!("VOLUME {} {} {}", vn[0], vn[1], vn[2]), None, T_CMD).map_err(ctx)?;
                dom.vol = Some(vn);
                cx.log.push(format!(
                    "{name}: volume output {}×{}×{} blocks ({} cells each) per result frame",
                    vn[0],
                    vn[1],
                    vn[2],
                    fmt((n[0] * n[1] * n[2]) as f64 / (vn[0] * vn[1] * vn[2]) as f64)
                ));
            } else {
                cx.log.push(format!("{name}: omp-lbm reported no volume output support (volume=1): output plane only"));
            }
        }
        let plane_desc = if dim3 {
            format!(
                "{}–{} plane at {} = {} m",
                axis_name[ha],
                axis_name[va],
                axis_name[normal],
                fmt(lo[normal] + (index as f64 + 0.5) * dx)
            )
        } else {
            "x–y plane (2D)".to_string()
        };
        // ---- strong coupling: what the first version iterates (immersed boundaries and resting solids; the helper refuses
        // re-voxelized moving solids at run time)
        if fsi_iter > 1 {
            let why = if dom.follow.is_some() {
                Some("the box follows a body".to_string())
            } else if !dom.inlets.is_empty()
                || dom.sp.as_ref().is_some_and(|s| !s.names.is_empty())
                || dom.passive
                || dom.react.is_some()
            {
                Some("the domain has inlets, transported species or a passive temperature".to_string())
            } else if !dom.fwh.is_empty()
                || !dom.sprays.is_empty()
                || !dom.clouds.is_empty()
                || dom.objs.iter().any(|o| o.vof.is_some())
            {
                Some("the domain has an FW-H surface, droplets, CFD-coupled particle clouds or VOF wall-pressure loads (their state does not follow the sub-iterations)".to_string())
            } else if let Some(o) = dom.objs.iter().find(|o| o.rotor.is_some()) {
                Some(format!("{} is a rotor", o.comp))
            } else if let Some(o) =
                dom.objs.iter().find(|o| o.ibm.is_none() && (o.flex.is_some() || matches!(o.src, Src::Body(_))))
            {
                Some(format!(
                    "{} has the simplified coupling on a body or FE part (a re-voxelized solid; use the detailed coupling, the domain's 'Fluid–structure coupling' can switch all objects)",
                    o.comp
                ))
            } else {
                dom.objs.iter().find(|o| o.heat != HeatMode::None).map(|o| format!("{} has heat transfer", o.comp))
            };
            if let Some(w) = why {
                return Err(ctx(format!(
                    "the strong fluid–structure coupling ('Coupling iterations' > 1 in a CFD domain; it iterates every CFD domain of the model) does not support this yet: {w}; set 'Coupling iterations' to 1 in every CFD domain"
                )));
            }
            for o in dom.objs.iter_mut().filter(|o| o.relax < 1.0) {
                cx.log.push(format!("{}: 'Load relaxation' {} is not used with the strong coupling (the sub-iterations converge the loads)", o.comp, fmt(o.relax)));
                o.relax = 1.0;
            }
            cx.log.push(format!(
                "{name}: strong fluid–structure coupling (the largest 'Coupling iterations' of the CFD domains): up to {fsi_iter} sub-iterations per step to a relative interface residual of {} (Aitken relaxation for rigid bodies, IQN-ILS for FE parts); the lattice is saved on the device at every step (one more copy of it)",
                fmt(fsi_tol)
            ));
        }
        // ---- initial placement, sample points, start
        dom.place(&mut cx.sim, thermal.as_ref(), 0.0).map_err(ctx)?;
        // ---- probe sampling: every sample of the helper (probes, approach-flow samples, actuator rings, the inlet probe,
        // drag samples of particles) interpolates between cell centres (`probe=2`) unless 'Nearest cell' is chosen; the
        // field output (planes, volumes) is not a probe and does not depend on it
        if dom_p.probe_sampling == PROBE_SAMPLING[1] {
            if ver.contains("probe=2") {
                dom.helper.call("PROBEMODE nearest", None, T_CMD).map_err(ctx)?;
                cx.log.push(format!("{name}: probes sample the cell that contains them ('Probe sampling' = Nearest cell)"));
            } else {
                cx.log.push(format!("{name}: this omp-lbm samples probes in the nearest cell only (no probe=2)"));
            }
        } else if !ver.contains("probe=2") {
            cx.log.push(format!("{name}: this omp-lbm has no interpolated probes (probe=2): probes sample the nearest cell"));
        }
        // ---- grid refinement: one box of the lattice that runs at half the cell size, sent before `START`
        let level_flag = hello_level(&ver);
        let mut ref_sent = false;
        // the object (helper id) that the level follows
        let mut follow_final: Option<u8> = None;
        if dom_p.refine {
            // what the helper refuses a level for, known here (it reports the rest itself at `START` and while it runs)
            let blocker: Option<&str> = if level_flag == 0 {
                Some("This omp-lbm has no grid refinement.")
            } else if free_surface {
                Some("omp-lbm does not refine a lattice with a free surface.")
            } else if use_comp {
                Some("omp-lbm does not refine the compressible lattice.")
            } else if thermal_on_lbm {
                Some("omp-lbm does not refine a lattice with heat transfer.")
            } else if n_sp_total > 0 || passive || react_on {
                Some("omp-lbm does not refine a lattice with transported species, reactions or a passive temperature.")
            } else if rheo_cy {
                Some("omp-lbm does not refine a lattice with a non-Newtonian fluid.")
            } else if dom.mhd_live.is_some() || (mhd_sigma > 0.0 && norm(mhd_b) > 0.0) {
                Some("omp-lbm does not refine a lattice with magnetohydrodynamic forcing.")
            } else if !dom.inlets.is_empty() {
                Some("omp-lbm does not refine a lattice with gas jet inlets (they act through volume forces).")
            } else if any_ibm {
                Some("omp-lbm does not refine a lattice with immersed boundaries.")
            } else if next_porous_id > 0 {
                Some("omp-lbm does not refine a lattice with porous or fan zones.")
            } else if next_part_id > 0 || !dom.sprays.is_empty() || !dom.clouds.is_empty() {
                Some("omp-lbm does not refine a lattice with particles, droplets or clouds.")
            } else if dom.objs.iter().any(|o| o.rotor.as_ref().is_some_and(|r| r.act.is_some())) {
                Some("omp-lbm does not refine a lattice with actuator disks (they act through volume forces).")
            } else if frozen_flow_after > 0.0 {
                Some("omp-lbm does not refine a lattice with frozen flow.")
            } else if init_cmd.contains(" bulk=") {
                Some("omp-lbm does not refine a lattice with a bulk viscosity other than BGK.")
            } else if level_flag < 2 && (lattice_ramp > 0 || hydro || laplace) {
                // a helper that holds objects on levels also runs levels through the startup ramp and the hydrostatic start
                Some("This omp-lbm does not refine a lattice with a startup ramp or a hydrostatic start ('Startup ramp time' 0 and no body force remove them).")
            } else if dom.objs.iter().any(|o| o.flex.is_some()) {
                Some("omp-lbm does not refine a lattice with flexible structures (the helper moves rigid objects only).")
            } else if level_flag < 3 && dom.has_moving_body() {
                Some("This omp-lbm does not refine a lattice with moving or turning solids.")
            } else if dev_ids.len() > 1 {
                Some("omp-lbm does not refine a lattice on several devices.")
            } else {
                None
            };
            // closed faces carry a flagged layer of cells that the helper wants 3 cells away from a box; periodic faces none
            let face = [dom_p.bc_x.as_str(), dom_p.bc_y.as_str(), dom_p.bc_z.as_str()]
                .map(|bc| if bc == BCS[1] { 3.0 } else { 4.0 });
            let rs = RefineSettings {
                target: dom_p.refine_target,
                margin: dom_p.refine_margin,
                budget: dom_p.refine_budget,
                level: level_flag,
                face,
                n,
                dim3,
            };
            let fixed_plan = plan_refinement(&ref_cands, &ref_solids, &rs);
            // one translating object that is alone in its box: a box that follows it (no room for the travel)
            let mut plan = fixed_plan.clone();
            let mut follow_obj: Option<(u8, String)> = None;
            if blocker.is_none() {
                match plan_following(&ref_cands, &ref_solids, &rs) {
                    Ok(fp) => {
                        if let Some(obj_name) = fp.used.first()
                            && let Some(&oid) = ref_ids.get(obj_name)
                        {
                            follow_obj = Some((oid, obj_name.clone()));
                            plan = fp;
                        }
                    }
                    Err(why) if !why.is_empty() => {
                        cx.log.push(format!("{name}: refinement: the box does not follow a moving object: {why}"));
                    }
                    Err(_) => {}
                }
            }
            match (plan.bx, blocker) {
                (_, Some(why)) => {
                    // log only when something asked for a box
                    if plan.asked > 0 {
                        cx.log.push(format!("{name}: refinement: no box sent. {why}"));
                    }
                }
                (Some(first), None) => {
                    let send_box = |dom: &mut Dom, (l, h): ([u32; 3], [u32; 3])| {
                        dom.helper
                            .call(&format!("LEVEL {} {} {} {} {} {}", l[0], l[1], l[2], h[0], h[1], h[2]), None, T_CMD)
                            .map(|_| ())
                    };
                    let mut sent = Some(send_box(&mut dom, first));
                    if matches!(sent, Some(Ok(()))) && let Some((oid, oname)) = follow_obj.clone() {
                        match dom.helper.call(&format!("LEVEL FOLLOW {oid}"), None, T_CMD) {
                            Ok(_) => follow_final = Some(oid),
                            Err(e) => {
                                // back to the fixed box that holds the travel of the object
                                cx.log.push(format!(
                                    "{name}: refinement: omp-lbm refused to let the box follow {oname} ({e}): the box holds the volume {oname} may travel through instead"
                                ));
                                follow_obj = None;
                                plan = fixed_plan.clone();
                                let _ = dom.helper.call("LEVEL clear", None, T_CMD);
                                sent = plan.bx.map(|b| send_box(&mut dom, b));
                                if sent.is_none() {
                                    cx.log.push(format!("{name}: refinement: no box sent: {}", plan.reason));
                                }
                            }
                        }
                    }
                    for note in &plan.notes {
                        cx.log.push(format!("{name}: refinement: {note}"));
                    }
                    match (sent, plan.bx) {
                        (Some(Ok(())), Some((l, h))) => {
                            ref_sent = true;
                            cx.log.push(format!(
                                "{name}: refinement box [{}, {}) × [{}, {}){} cells, {} fine cells (factor two, around {})",
                                l[0],
                                h[0],
                                l[1],
                                h[1],
                                if dim3 { format!(" × [{}, {})", l[2], h[2]) } else { String::new() },
                                plan.fine_cells,
                                plan.used.join(", ")
                            ));
                            if let Some((_, oname)) = &follow_obj {
                                cx.log.push(format!(
                                    "{name}: refinement: the box follows {oname} (it shifts by whole cells with the object)"
                                ));
                            }
                            // objects that move or turn on the level: the box does not follow them
                            for u in plan.used.iter().filter(|u| level_flag < 3 && ref_travel.contains_key(*u)) {
                                cx.log.push(format!(
                                    "{name}: warning: {u} may move or turn: this omp-lbm switches the refinement off when an object on a level moves"
                                ));
                            }
                            if level_flag >= 3 {
                                for u in plan.used.iter().filter(|u| follow_obj.as_ref().is_none_or(|(_, f)| f != *u)) {
                                    if let Some((tr, auto)) = ref_travel.get(u) {
                                        cx.log.push(format!(
                                            "{name}: refinement: {u} may move and turn on its level: the box holds the volume it sweeps, with {} m of travel from its start ({}) and does not follow it",
                                            fmt(*tr),
                                            if *auto { "automatic" } else { "'Refinement travel'" }
                                        ));
                                    }
                                }
                            }
                        }
                        (Some(Err(e)), _) => {
                            follow_final = None;
                            cx.log.push(format!("{name}: warning: omp-lbm refused the refinement box ({e}): no refinement"));
                        }
                        _ => {}
                    }
                }
                (None, None) => {
                    if plan.asked > 0 {
                        for note in &plan.notes {
                            cx.log.push(format!("{name}: refinement: {note}"));
                        }
                        cx.log.push(format!("{name}: refinement: no box sent: {}", plan.reason));
                    }
                }
            }
        } else {
            for c in ref_cands.iter().filter(|c| c.choice == RefineChoice::Refine) {
                cx.log.push(format!("{}: warning: 'Refinement' = Refine is overridden by the domain's 'Grid refinement' (off)", c.name));
            }
        }
        let mem = dom.helper.call("START", None, T_INIT).map_err(ctx)?;
        let mem_mb = mem.first("STARTED").and_then(|f| f.first().and_then(|x| x.parse::<f64>().ok())).unwrap_or(0.0);
        // a helper without per-object walls takes precise walls on a single sub-domain only
        if ibb_after_start {
            if mem.all("DOMAIN").len() > 1 {
                ibb_on = false;
                cx.log.push(format!("{name}: precise walls need a newer omp-lbm on several sub-domains ({ver}): voxel staircase walls"));
            } else {
                dom.helper.call("IBB 1", None, T_CMD).map_err(ctx)?;
            }
        }
        if ref_sent {
            dom.refresh_level_stats().map_err(ctx)?;
            dom.ref_on = dom.ref_levels > 0.0;
            dom.ref_follow = follow_final;
        }
        dom.ibb_on = ibb_on;
        if ibb_on {
            dom.refresh_wall_stats().map_err(ctx)?;
            cx.log.push(format!(
                "{name}: precise walls: {} links, fallback {} %",
                dom.ibb_links as u64,
                fmt(dom.wall_fallback_percent())
            ));
        }
        let subdomains: Vec<SubdomainViz> = mem
            .all("DOMAIN")
            .into_iter()
            .filter_map(|f| {
                if f.len() < 10 {
                    return None;
                }
                let sid = f[0].parse().ok()?;
                let device_id = f[1].parse().ok()?;
                let runtime = f[2].to_string();
                let (ox, oy, oz): (f64, f64, f64) = (f[3].parse().ok()?, f[4].parse().ok()?, f[5].parse().ok()?);
                let (snx, sny, snz): (f64, f64, f64) = (f[6].parse().ok()?, f[7].parse().ok()?, f[8].parse().ok()?);
                Some(SubdomainViz {
                    sid,
                    device_id,
                    runtime,
                    lo: [dom.lo[0] + ox * dx, dom.lo[1] + oy * dx, dom.lo[2] + oz * dx],
                    hi: [dom.lo[0] + (ox + snx) * dx, dom.lo[1] + (oy + sny) * dx, dom.lo[2] + (oz + snz) * dx],
                })
            })
            .collect();
        if let Some(df) = mem.first("DOMAINS")
            && subdomains.len() > 1
        {
            cx.log.push(format!(
                "{name}: domain decomposed into {} sub-domains ({}×{}×{})",
                subdomains.len(),
                df.get(1).copied().unwrap_or("?"),
                df.get(2).copied().unwrap_or("?"),
                df.get(3).copied().unwrap_or("?")
            ));
        }
        let console = dom.helper.take_console();
        for l in console
            .iter()
            .filter(|l| l.contains("Device") || l.contains("Memory") || l.contains("|") && l.contains("MB"))
            .take(8)
        {
            cx.log.push(format!("{name}: {l}"));
        }
        // the helper's own account of the refinement: the levels it runs, or why it does not
        for l in console.iter().filter(|l| l.contains("omp-lbm: refinement")) {
            if l.contains("refinement off") {
                cx.log.push(format!("{name}: warning: {}", l.trim()));
            } else if l.contains("does not follow object") {
                // the helper keeps the level where it is: the box has no room for the travel of the object
                dom.ref_follow = None;
                cx.log.push(format!(
                    "{name}: warning: {}; the box was sized without travel and stays where it is, so the refinement turns off when the object comes within 3 cells of its face (set 'Refinement travel' of the object to a length for a fixed box that holds it)",
                    l.trim()
                ));
            } else {
                cx.log.push(format!("{name}: {}", l.trim()));
            }
        }
        cx.log.push(format!(
            "{name}: lattice initialized ({} MB on the device), {} object(s), {} probe(s)",
            fmt(mem_mb),
            dom.objs.len(),
            dom.probes.len()
        ));
        let mut extras = dom.sp.as_ref().filter(|s| !s.names.is_empty()).map(|s| s.metas()).unwrap_or_default();
        if dom.age_idx.is_some() {
            extras.push(ExtraMeta {
                name: "age of air".into(),
                unit: "s".into(),
                group: "Ventilation".into(),
                signed: false,
            });
        }
        if free_surface {
            extras.push(ExtraMeta {
                name: "fill fraction φ".into(),
                unit: "-".into(),
                group: "Free surface".into(),
                signed: false,
            });
        }
        if dom.record_stats {
            extras.push(ExtraMeta {
                name: "mean speed |<u>|".into(),
                unit: "m/s".into(),
                group: "Statistics".into(),
                signed: false,
            });
            extras.push(ExtraMeta {
                name: "RMS velocity u_rms".into(),
                unit: "m/s".into(),
                group: "Statistics".into(),
                signed: false,
            });
            extras.push(ExtraMeta {
                name: "effective viscosity ν_eff".into(),
                unit: "m²/s".into(),
                group: "Statistics".into(),
                signed: false,
            });
        }
        if dom.record_vorticity {
            extras.push(ExtraMeta {
                name: "vorticity magnitude |ω|".into(),
                unit: "1/s".into(),
                group: "Statistics".into(),
                signed: false,
            });
        }
        if use_comp {
            extras.push(ExtraMeta {
                name: "Mach number".into(),
                unit: "-".into(),
                group: "Compressible".into(),
                signed: false,
            });
            extras.push(ExtraMeta {
                name: "density ρ".into(),
                unit: "kg/m³".into(),
                group: "Compressible".into(),
                signed: false,
            });
        }
        dom.viz = DomainViz {
            comp: name.clone(),
            dim3,
            thermal: thermal_on_lbm || dom.passive || use_comp,
            plane: plane_desc,
            axes: [ha, va, normal],
            extent: [n[ha] as f64 * dx, n[va] as f64 * dx],
            cells: n,
            dx,
            dt,
            u_ref,
            objects: members.iter().map(|c| c.name.clone()).collect(),
            probes: dom
                .probes
                .iter()
                .map(|p| {
                    let w = add(dom.center, p.rel);
                    (p.comp.clone(), [w[ha] - dom.lo[ha], w[va] - dom.lo[va]])
                })
                .collect(),
            frames: vec![],
            size: [n[0] as f64 * dx, n[1] as f64 * dx, n[2] as f64 * dx],
            plane_at: if dim3 { (index as f64 + 0.5) * dx } else { 0.5 * dx },
            probes3,
            shapes,
            surfs,
            extras,
            free_surface,
            liquid_style: Default::default(),
            is_sph: false,
            subdomains,
            part_sets: part_set_viz,
        };
        rt.domains.push(dom);
    }
    // strong coupling: one interface over all domains (Aitken for rigid bodies, IQN-ILS once an FE part takes part)
    if let Some(it) = rt.domains.iter().map(|d| d.fsi_iter).max().filter(|i| *i > 1) {
        let objs = || {
            rt.domains
                .iter()
                .flat_map(|d| d.objs.iter())
                .filter(|o| o.apply && (o.flex.is_some() || matches!(o.src, Src::Body(_))))
        };
        let fe = objs().any(|o| o.flex.is_some());
        // first relaxation 1/(1 + k_imp/m_s): the fixed point of the one-degree-of-freedom model in one update
        let r = objs().map(|o| o.r_imp).fold(0.0, f64::max);
        rt.strong = Some(Strong {
            max_iter: it,
            tol: rt.domains.iter().filter(|d| d.fsi_iter > 1).map(|d| d.fsi_tol).fold(f64::INFINITY, f64::min),
            update: coupling::Update::new(fe, 1.0 / (1.0 + r)),
            u_prev: None,
            u_ref: rt.domains.iter().map(|d| d.viz.u_ref).fold(0.0, f64::max),
            unconverged: 0,
            steps: 0,
            iters: 0,
        });
    }
    // channels
    let labels = rt.values();
    for (i, (c, n, u, _)) in labels.iter().enumerate() {
        cx.ch(c, n, u, Probe::Cfd(i));
    }
    rt.out = labels.iter().map(|x| x.3).collect();
    rt.means = rt
        .domains
        .iter()
        .flat_map(|d| d.objs.iter())
        .flat_map(|o| {
            let names: &[(&str, &str)] = if o.rotor.is_some() {
                &[("thrust", "N"), ("torque", "N·m"), ("power", "W"), ("figure of merit", "-"), ("tonal OASPL", "dB")]
            } else {
                &[
                    ("drag", "N"),
                    ("lift", "N"),
                    ("drag coefficient C_d", "-"),
                    ("lift coefficient C_l", "-"),
                    ("heat flow", "W"),
                ]
            };
            names.iter().map(|(n, u)| (o.comp.clone(), n.to_string(), u.to_string(), 0.0, 0.0)).collect::<Vec<_>>()
        })
        .collect();
    Ok(Some(rt))
}
