use super::cht_field;
use super::coupling_math::{DomainAsyncEligibility, cfd_async_pipeline_diagnostic, rotor_performance};
use super::helpers::fmt;
use super::{
    AsyncFlight, AsyncStepPending, CfdRt, HeatMode, RES_FLOOR, Src, T_CMD, T_STEP, compute_and_apply_cloud_drag,
};
use crate::cfd::geom::{V3, add, dot, norm, qmul, qrot, scale, sub};
use crate::cfd::viz::{CfdViz, DomainViz};
use crate::cfd::{acoustic, coupling, helper};
use crate::chrono::Sim;
use crate::model::FnSpec;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::time::Duration;

impl CfdRt {
    /// Returns `(total_mlups, cumulative_gpu_busy_secs)` across all active CFD domains.
    pub fn gpu_perf(&self) -> (f64, f64) {
        let mlups: f64 = self.domains.iter().map(|d| d.mlups).sum();
        let busy: f64 = self.domains.iter().map(|d| d.gpu_busy_secs).sum();
        (mlups, busy)
    }

    /// Whether any domain uses strong fluid–structure coupling sub-iterations.
    pub fn has_strong_coupling(&self) -> bool {
        self.domains.iter().any(|d| d.fsi_iter > 1)
    }

    /// Peak solver convergence indicators across all CFD domains:
    /// `(max_lattice_velocity, max_coupling_iterations, max_coupling_residual)`.
    pub fn convergence_stats(&self) -> (f64, f64, f64) {
        let mut max_u_lat = 0.0_f64;
        let mut max_iters = 0.0_f64;
        let mut max_res = 0.0_f64;
        for d in &self.domains {
            let u_lat = if d.dx > 0.0 { d.umax * d.dt / d.dx } else { 0.0 };
            if u_lat.is_finite() {
                max_u_lat = max_u_lat.max(u_lat);
            }
            if d.cpl_iters.is_finite() {
                max_iters = max_iters.max(d.cpl_iters);
            }
            if d.cpl_res.is_finite() {
                max_res = max_res.max(d.cpl_res);
            }
        }
        (max_u_lat, max_iters, max_res)
    }

    /// Whether `comp` has a live-controllable input `key` in the assembled CFD runtime.
    pub(crate) fn has_live_input(&self, comp: &str, key: &str) -> bool {
        match key {
            "u_inf" => self.domains.iter().any(|d| d.comp == comp && d.has_ff),
            "rpm" => self
                .domains
                .iter()
                .any(|d| d.objs.iter().any(|o| o.comp == comp && o.rotor.as_ref().is_some_and(|r| r.shaft.is_none()))),
            "flow" => self.domains.iter().any(|d| d.inlets.iter().any(|i| i.comp == comp && !i.gas && !i.liquid)),
            _ => false,
        }
    }

    /// Real-time manual override (`Some(v)`) or Auto restore (`None`) on a CFD domain / rotor / inlet.
    pub fn set_live(&mut self, comp: &str, key: &str, val: Option<f64>) {
        let lk = (comp.to_string(), key.to_string());
        match key {
            "u_inf" => {
                for d in self.domains.iter_mut().filter(|d| d.comp == comp) {
                    match val {
                        Some(v) => {
                            self.saved_fn.entry(lk.clone()).or_insert_with(|| d.u_inf.clone());
                            d.u_inf = FnSpec::Const { v };
                        }
                        None => {
                            if let Some(orig) = self.saved_fn.remove(&lk) {
                                d.u_inf = orig;
                            }
                        }
                    }
                }
            }
            "rpm" => {
                for d in self.domains.iter_mut() {
                    for o in d.objs.iter_mut().filter(|o| o.comp == comp) {
                        if let Some(r) = o.rotor.as_mut().filter(|r| r.shaft.is_none()) {
                            match val {
                                Some(v) => {
                                    self.saved_fn.entry(lk.clone()).or_insert_with(|| r.rpm.clone());
                                    r.rpm = FnSpec::Const { v };
                                }
                                None => {
                                    if let Some(orig) = self.saved_fn.remove(&lk) {
                                        r.rpm = orig;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            "flow" => {
                for d in self.domains.iter_mut() {
                    for inl in d.inlets.iter_mut().filter(|i| i.comp == comp && !i.gas && !i.liquid) {
                        match val {
                            Some(v) => {
                                self.saved_fn.entry(lk.clone()).or_insert_with(|| inl.flow.clone());
                                inl.flow = FnSpec::Const { v: v.max(0.0) };
                            }
                            None => {
                                if let Some(orig) = self.saved_fn.remove(&lk) {
                                    inl.flow = orig;
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    /// Channel names, units and present values, in a fixed order.
    pub(super) fn values(&self) -> Vec<(String, String, &'static str, f64)> {
        let mut v = vec![];
        let mut put = |c: &str, n: &str, u: &'static str, x: f64| v.push((c.to_string(), n.to_string(), u, x));
        for d in &self.domains {
            put(&d.comp, "max. flow speed", "m/s", d.umax);
            put(&d.comp, "max. lattice velocity", "-", d.umax * d.dt / d.dx);
            put(&d.comp, "LBM time steps", "-", d.steps as f64);
            put(&d.comp, "performance", "MLUPs", d.mlups);
            put(&d.comp, "total fluid mass", "kg", d.total_mass);
            // solver regime (0 incompressible, 1 compressible) and the Mach number that selects it
            put(&d.comp, "flow regime", "-", if d.compressible { 1.0 } else { 0.0 });
            put(&d.comp, "regime Mach number", "-", d.ma_regime);
            if d.ibb_on {
                put(&d.comp, "precise wall links", "-", d.ibb_links);
                put(&d.comp, "wall fallback share", "%", d.wall_fallback_percent());
            }
            if d.ref_on {
                put(&d.comp, "refinement levels", "-", d.ref_levels);
                put(&d.comp, "refined cells", "-", d.ref_cells);
            }
            if d.record_stats {
                put(&d.comp, "domain mean u_rms", "m/s", d.mean_u_rms);
                put(&d.comp, "max. effective viscosity", "m²/s", d.max_nu_eff);
            }
            if d.record_vorticity {
                put(&d.comp, "max. vorticity |ω|", "1/s", d.max_vort);
            }
            if d.fsi_iter > 1 {
                put(&d.comp, "coupling iterations", "-", d.cpl_iters);
                put(&d.comp, "coupling residual", "-", d.cpl_res);
            }
            // transported scalars: what leaves through the far-field faces (net, out of the box positive)
            let n_sp_total = d.n_scalars_sp();
            if let Some(sp) = d.sp.as_ref() {
                for (k, nm) in sp.names.iter().enumerate() {
                    put(
                        &d.comp,
                        &format!("{nm} mass flow out of the box"),
                        "kg/s",
                        d.sc_out.get(k).copied().unwrap_or(0.0),
                    );
                }
            }
            if d.passive {
                put(&d.comp, "heat flow out of the box", "W", d.sc_out.get(n_sp_total).copied().unwrap_or(0.0));
            }
            if n_sp_total > 0 || d.passive {
                put(&d.comp, "scalar substeps per LBM step", "-", d.sc_sub);
            }
            // reactions in the flow: heat release, fuel burned and its conversion (burned / fed through the far-field
            // faces and the inlets; steady state: 1 − what leaves / what enters)
            if let Some(rc) = &d.react {
                put(&d.comp, "heat release rate", "W", rc.q);
                for (q, st) in rc.tab.steps.iter().enumerate() {
                    put(&d.comp, &format!("{} burned", st.fuel), "kg/s", rc.burned[q]);
                    put(
                        &d.comp,
                        &format!("{} conversion", st.fuel),
                        "-",
                        if rc.fed[q] > 1e-30 { rc.burned[q] / rc.fed[q] } else { 0.0 },
                    );
                }
                put(&d.comp, "chemistry substeps", "-", rc.sub);
            }
            // heat content of the thermal lattice relative to T0 (updated at the result frames)
            if d.thermal {
                put(&d.comp, "heat content of the fluid", "J", d.heat_fluid.unwrap_or(0.0));
            }
            if d.has_t() {
                put(&d.comp, "min fluid temperature", "K", d.t_fluid_min);
                put(&d.comp, "max fluid temperature", "K", d.t_fluid_max);
            }
            if d.compressible {
                put(&d.comp, "reference Mach number", "-", d.ma_ref);
                put(&d.comp, "max. Mach number", "-", d.ma_max);
                put(&d.comp, "min. density", "kg/m³", d.rho_min);
                put(&d.comp, "max. density", "kg/m³", d.rho_max);
                put(&d.comp, "stagnation temperature T0_stag", "K", d.t0_stag_k);
            }
            if d.free_surface {
                put(&d.comp, "liquid mass", "kg", d.fs_mass);
                put(&d.comp, "liquid volume", "m³", d.fs_vol);
                put(&d.comp, "interface area", "m²", d.fs_iface_area);
                // Deprecated alias kept for one release (lattice-unit interface area)
                put(&d.comp, "interface cells", "-", d.fs_iface);
            }
            for ps in &d.part_sets {
                put(&ps.comp, "active count", "-", ps.active_count);
                put(&ps.comp, "mean x", "m", ps.mean_pos[0]);
                put(&ps.comp, "mean y", "m", ps.mean_pos[1]);
                put(&ps.comp, "mean z", "m", ps.mean_pos[2]);
                put(&ps.comp, "mean speed", "m/s", ps.mean_speed);
                put(&ps.comp, "mean vx", "m/s", ps.mean_vel[0]);
                put(&ps.comp, "mean vy", "m/s", ps.mean_vel[1]);
                put(&ps.comp, "mean vz", "m/s", ps.mean_vel[2]);
                put(&ps.comp, "max speed", "m/s", ps.max_speed);
                put(&ps.comp, "kinetic energy", "J", ps.kinetic_energy);
            }
            for sp in &d.sprays {
                put(&sp.comp, "airborne parcels", "-", sp.n_air);
                put(&sp.comp, "evaporated mass", "kg", sp.evaporated_mass());
                put(&sp.comp, "evaporated mass fraction", "-", sp.evaporated_fraction());
                put(&sp.comp, "mean diameter", "m", sp.mean_d);
                put(&sp.comp, "mean d²", "m²", sp.mean_d2);
                put(&sp.comp, "mean droplet temperature", "K", sp.mean_t);
                put(&sp.comp, "mean x", "m", sp.mean_pos[0]);
                put(&sp.comp, "mean y", "m", sp.mean_pos[1]);
                put(&sp.comp, "mean z", "m", sp.mean_pos[2]);
                put(&sp.comp, "mean speed", "m/s", sp.mean_speed);
                put(&sp.comp, "wall impacts", "-", sp.impacts());
                if sp.has_erosion() {
                    let (vol, depth) = sp.erosion();
                    put(&sp.comp, "eroded volume", "m³", vol);
                    put(&sp.comp, "peak erosion depth", "m", depth);
                }
                if sp.two_way {
                    put(&sp.comp, "spray heat to gas", "W", sp.heat_to_gas_rate);
                    put(&sp.comp, "droplet force to gas x", "N", sp.force_to_gas[0]);
                    put(&sp.comp, "droplet force to gas y", "N", sp.force_to_gas[1]);
                    put(&sp.comp, "droplet force to gas z", "N", sp.force_to_gas[2]);
                }
            }
            for cl in &d.clouds {
                put(&cl.comp, "fluid drag force x", "N", cl.total_drag[0]);
                put(&cl.comp, "fluid drag force y", "N", cl.total_drag[1]);
                put(&cl.comp, "fluid drag force z", "N", cl.total_drag[2]);
                put(&cl.comp, "mean drag force", "N", cl.mean_drag);
                put(&cl.comp, "mean slip speed", "m/s", cl.mean_slip);
                put(&cl.comp, "particles in domain", "-", cl.in_domain as f64);
            }
            for f in &d.fwh {
                for i in 0..f.n_obs() {
                    put(&f.comp, &format!("p' at observer {}", i + 1), "Pa", f.p_obs[i]);
                    put(&f.comp, &format!("OASPL at observer {}", i + 1), "dB", f.oaspl(i));
                }
            }
            for o in d.objs.iter().filter(|o| o.vof.is_some()) {
                if let Some(v) = &o.vof {
                    for (k, a) in ["x", "y", "z"].iter().enumerate() {
                        put(&o.comp, &format!("wall pressure force {a}"), "N", v.force[k]);
                    }
                    put(&o.comp, "mean wall pressure", "Pa", v.p_mean);
                    put(&o.comp, "max. wall pressure", "Pa", v.p_max);
                }
            }
            if d.wall_force {
                put(&d.comp, "slosh wall force x", "N", d.follow_f[0]);
                put(&d.comp, "slosh wall force y", "N", d.follow_f[1]);
                put(&d.comp, "slosh wall force z", "N", d.follow_f[2]);
                put(&d.comp, "slosh wall torque x", "N·m", d.follow_tq[0]);
                put(&d.comp, "slosh wall torque y", "N·m", d.follow_tq[1]);
                put(&d.comp, "slosh wall torque z", "N·m", d.follow_tq[2]);
            }
            if let Some(ml) = &d.mhd_live {
                put(&d.comp, "MHD B x", "T", ml.last_b[0]);
                put(&d.comp, "MHD B y", "T", ml.last_b[1]);
                put(&d.comp, "MHD B z", "T", ml.last_b[2]);
            }
            if d.has_t() && (!d.inlets.is_empty() || d.objs.iter().any(|o| o.heat == HeatMode::Corr)) {
                let q: f64 = d.inlets.iter().map(|i| i.q_sens).sum::<f64>()
                    + d.objs.iter().filter(|o| o.heat == HeatMode::Corr).map(|o| o.q_fluid).sum::<f64>();
                put(&d.comp, "heat into the fluid", "W", q);
            }
            for i in &d.inlets {
                put(&i.comp, "mass flow into the box", "kg/s", i.mdot);
                put(&i.comp, "sensible heat flow into the box", "W", i.q_sens);
                put(&i.comp, "gas temperature", "K", i.t_gas);
                put(&i.comp, "equivalent temperature", "K", i.t_eq);
                put(&i.comp, "jet velocity", "m/s", i.u_jet);
                if i.gas {
                    put(&i.comp, "backflow not taken from the box", "kg", i.backflow);
                }
                put(&i.comp, "opening area", "m²", i.area);
                if let Some(sp) = d.sp.as_ref() {
                    for (k, nm) in sp.names.iter().enumerate() {
                        put(
                            &i.comp,
                            &format!("Y_{nm} of the gas"),
                            "-",
                            i.y_now.get(sp.idx[k]).copied().unwrap_or(0.0),
                        );
                    }
                }
            }
            for o in &d.objs {
                if let Some(r) = &o.rotor {
                    let axis = qrot(qmul(o.body_q, o.q_off), [0.0, 0.0, 1.0]);
                    // axial flight speed: the rotor's velocity relative to the far field along the thrust axis
                    // (a free stream towards the rotor, or the rotor moving through a box that does not follow it)
                    let v_ax = dot(sub(sub(o.v, d.v_frame), d.u_rel), axis);
                    let perf = rotor_performance(r.thrust, r.torque, r.omega, r.radius, d.rho, v_ax);
                    put(&o.comp, "thrust", "N", r.thrust);
                    put(&o.comp, "torque", "N·m", r.torque);
                    put(&o.comp, "power", "W", perf.power);
                    put(&o.comp, "speed", "rpm", r.omega * 30.0 / PI);
                    put(&o.comp, "thrust coefficient C_T", "-", perf.ct);
                    put(&o.comp, "power coefficient C_P", "-", perf.cp);
                    put(&o.comp, "advance ratio J", "-", perf.j);
                    // propulsive efficiency T·V/P is zero by definition at static thrust (V = 0); the static
                    // measures are the figure of merit and the power loading T/P
                    put(&o.comp, "propulsive efficiency", "-", perf.eta);
                    put(&o.comp, "figure of merit", "-", perf.fm);
                    put(&o.comp, "power loading", "N/W", perf.power_loading);
                    put(&o.comp, "side force", "N", r.side);
                    if let Some(a) = &r.act {
                        put(&o.comp, "disk inflow velocity", "m/s", a.v_in);
                    }
                    put(&o.comp, "sound pressure", "Pa", r.p_sig);
                    for (m, p) in r.noise.iter().enumerate() {
                        v_push_spl(&mut put, &o.comp, m, *p);
                    }
                    put(&o.comp, "tonal OASPL", "dB", acoustic::oaspl(&r.noise));
                    put(&o.comp, "SPL BPF1 Gutin (far field, free)", "dB", acoustic::spl(r.gutin1));
                } else {
                    // For 2-way coupled rigid bodies publish the actual hydrodynamic force handed to Chrono
                    // (relaxed `f_app` or Robin-adjusted `f_flow`); 1-way / fixed obstacles keep raw `o.f`.
                    let f_pub = if o.flex.is_none() && o.loads.is_some() && o.apply { o.f_sent } else { o.f };
                    for (k, a) in ["x", "y", "z"].iter().enumerate() {
                        put(&o.comp, &format!("force {a}"), "N", f_pub[k]);
                    }
                    put(&o.comp, "force magnitude", "N", norm(f_pub));
                    for (k, a) in ["x", "y", "z"].iter().enumerate() {
                        put(&o.comp, &format!("torque {a}"), "N·m", o.tq[k]);
                    }
                    if norm(o.g) > 0.0 {
                        for (k, a) in ["x", "y", "z"].iter().enumerate() {
                            put(&o.comp, &format!("buoyancy {a}"), "N", o.f_buoy[k]);
                        }
                    }
                    put(&o.comp, "drag", "N", o.drag);
                    put(&o.comp, "lift", "N", o.lift);
                    let u = norm(d.u_rel);
                    let qa = 0.5 * d.rho * u * u * o.a_ref;
                    put(&o.comp, "drag coefficient C_d", "-", if qa > 1e-12 { o.drag / qa } else { 0.0 });
                    put(&o.comp, "lift coefficient C_l", "-", if qa > 1e-12 { o.lift / qa } else { 0.0 });
                    // aerodynamic efficiency; 0 while the drag is still negligible (start-up, no approach flow)
                    put(
                        &o.comp,
                        "lift/drag ratio L/D",
                        "-",
                        if o.drag.abs() > 1e-9 * (1.0 + o.lift.abs()) { o.lift / o.drag } else { 0.0 },
                    );
                    if !d.dim3 {
                        // pitching moment about z at the reference point, reference length: the characteristic length
                        put(
                            &o.comp,
                            "moment coefficient C_m",
                            "-",
                            if qa > 1e-12 { o.tq[2] / (qa * o.l_char.max(1e-9)) } else { 0.0 },
                        );
                    } else {
                        let qal = qa * o.l_char.max(1e-9);
                        for (k, a) in ["x", "y", "z"].iter().enumerate() {
                            put(
                                &o.comp,
                                &format!("moment coefficient C_m {a}"),
                                "-",
                                if qal > 1e-12 { o.tq[k] / qal } else { 0.0 },
                            );
                        }
                    }
                    if let Some(ib) = &o.ibm {
                        put(&o.comp, "max. surface pressure", "Pa", ib.p_range.1);
                        put(&o.comp, "min. surface pressure", "Pa", ib.p_range.0);
                        let q_dyn = 0.5 * d.rho * u * u;
                        put(
                            &o.comp,
                            "min. pressure coefficient C_p",
                            "-",
                            if q_dyn > 1e-12 { ib.p_range.0 / q_dyn } else { 0.0 },
                        );
                        put(&o.comp, "y+ min", "-", ib.y_plus_min);
                        put(&o.comp, "y+ max", "-", ib.y_plus_max);
                        put(&o.comp, "mean wall shear", "Pa", ib.mean_wall_shear);
                        put(&o.comp, "pressure drag", "N", ib.pressure_drag);
                        put(&o.comp, "friction drag", "N", ib.friction_drag);
                        // the force of the fluid the closed surface carries along (included in the force)
                        if ib.vol.is_some() {
                            for (k, a) in ["x", "y", "z"].iter().enumerate() {
                                put(&o.comp, &format!("enclosed fluid force {a}"), "N", ib.f_enc[k]);
                            }
                        }
                    }
                    if o.m_add > 0.0 {
                        put(&o.comp, "added mass (estimate)", "kg", o.m_add);
                        put(&o.comp, "added-mass ratio", "-", o.r_add);
                    }
                    if let Some(fx) = &o.flex {
                        let (el, mx) = fx.deformation();
                        put(&o.comp, "elastic deformation (mean)", "m", el);
                        put(&o.comp, "max. displacement", "m", mx);
                        let fa: f64 = fx.f_nodes.iter().map(|f| norm(*f)).fold(0.0, f64::max);
                        put(&o.comp, "max. nodal fluid load", "N", fa);
                    }
                    if o.heat != HeatMode::None {
                        put(&o.comp, "heat flow", "W", o.q_heat);
                        put(&o.comp, "film coefficient h", "W/(m²·K)", o.h);
                        put(&o.comp, "Nusselt number h·L/k", "-", o.h * o.l_char / d.k);
                        put(&o.comp, "wall temperature", "K", o.t_wall);
                        put(&o.comp, "approach temperature", "K", o.t_app);
                        // heat in transit between the thermal node and the fluid (Correlation: given by the node, not yet
                        // by the fluid; Resolved: taken by the fluid, not yet paid by the node)
                        if o.heat_ext.is_some() {
                            put(&o.comp, "coupling energy pending", "J", o.heat_pending);
                        }
                        if o.heat == HeatMode::Corr {
                            put(&o.comp, "approach speed", "m/s", o.u_app);
                            if d.has_t() {
                                put(&o.comp, "heat into the fluid", "W", o.q_fluid);
                            }
                        }
                    }
                }
            }
            for p in &d.probes {
                put(&p.comp, "velocity x", "m/s", p.vals[0]);
                put(&p.comp, "velocity y", "m/s", p.vals[1]);
                put(&p.comp, "velocity z", "m/s", p.vals[2]);
                put(&p.comp, "speed", "m/s", p.vals[3]);
                put(&p.comp, "gauge pressure", "Pa", p.vals[4]);
                put(&p.comp, "sound pressure", "Pa", p.vals[5]);
                if d.has_t() {
                    put(&p.comp, "temperature", "K", p.vals[6]);
                }
                if let Some(sp) = d.sp.as_ref() {
                    let y = d.sampled_y.get(p.idx).cloned().unwrap_or_default();
                    for (k, nm) in sp.names.iter().enumerate() {
                        put(&p.comp, &format!("Y_{nm}"), "-", y.get(k).copied().unwrap_or(0.0));
                    }
                    if !sp.names.is_empty() {
                        let yf: Vec<f32> =
                            (0..sp.names.len()).map(|k| y.get(k).copied().unwrap_or(0.0) as f32).collect();
                        let (x, _, mm) = sp.moles(&yf);
                        for (k, nm) in sp.names.iter().enumerate() {
                            put(&p.comp, &format!("X_{nm}"), "-", x[k] as f64);
                        }
                        put(&p.comp, "mixture molar mass", "kg/kmol", mm as f64);
                    }
                }
                if let Some(a_idx) = d.age_idx {
                    let age = d.sampled_y.get(p.idx).and_then(|y| y.get(a_idx)).copied().unwrap_or(0.0);
                    put(&p.comp, "age of air", "s", age);
                }
                if p.reference.is_some() {
                    put(&p.comp, "pressure difference", "Pa", p.diff[0]);
                    if d.has_t() {
                        put(&p.comp, "temperature difference", "K", p.diff[1]);
                    }
                }
            }
        }
        // all rotors together at the combined microphone (centroid of their microphones): the sum of the rotors'
        // pressures, per harmonic the lines at the same frequency added as complex amplitudes
        if let Some((comp, nh)) = self.combined_info() {
            put(comp, "sound pressure (all rotors)", "Pa", self.comb.p_sig);
            for m in 0..nh {
                put(
                    comp,
                    &format!("SPL BPF{} (all rotors)", m + 1),
                    "dB",
                    acoustic::spl(self.comb.rms.get(m).copied().unwrap_or(0.0)),
                );
            }
            put(comp, "tonal OASPL (all rotors)", "dB", acoustic::oaspl(&self.comb.rms));
        }
        v
    }

    /// Whether multiple domains share a GPU device whose active domain count exceeds the
    /// configured per-GPU concurrency limit (`> 250k` cells defaults to 1, tunable via
    /// `OMP_LBM_GPU_CONCURRENCY`).
    fn has_same_gpu_throttled(&self) -> bool {
        if self.domains.len() <= 1 {
            return false;
        }
        let mut per_dev: HashMap<usize, (usize, usize)> = HashMap::new();
        for d in &self.domains {
            if let Some(lim) = d.helper.gpu_concurrency_limit() {
                let dev = d.helper.gpu_device_id().unwrap_or(0);
                let entry = per_dev.entry(dev).or_insert((0, lim));
                entry.0 += 1;
                entry.1 = entry.1.min(lim);
                if entry.0 > entry.1 {
                    return true;
                }
            }
        }
        false
    }

    fn step_all_domains_with_peers(
        &mut self,
        sim: &mut Sim,
        mut thermal: Option<&mut crate::thermal_net::Runtime>,
        mut gas: Option<&mut crate::gas::link::GasRt>,
        mut hyd: Option<&mut crate::hyd::link::HydRt>,
        mag: Option<&crate::mag::link::MagRuntime>,
        electro: &[std::sync::Arc<crate::fe::electro::Post>],
        t0: f64,
        dt: f64,
        field: bool,
    ) -> Result<(), String> {
        if self.domains.len() <= 1 || self.has_same_gpu_throttled() {
            for d in self.domains.iter_mut() {
                d.step(
                    sim,
                    thermal.as_deref_mut(),
                    gas.as_deref_mut(),
                    hyd.as_deref_mut(),
                    mag,
                    electro,
                    t0,
                    dt,
                    field,
                    self.g,
                )?;
            }
            return Ok(());
        }
        let _batch_permits =
            helper::acquire_gpu_permits_ordered(self.domains.iter().filter_map(|d| d.helper.gpu_slot()));
        let mut launched: Vec<Option<(u64, V3, f64, f64, f64)>> = Vec::with_capacity(self.domains.len());
        for i in 0..self.domains.len() {
            match self.domains[i].begin_sync_step(
                sim,
                thermal.as_deref_mut(),
                gas.as_deref_mut(),
                hyd.as_deref_mut(),
                mag,
                electro,
                t0,
                dt,
                field,
                true,
            ) {
                Ok(opt) => launched.push(opt),
                Err(e) => {
                    for (prev, opt) in self.domains[..i].iter_mut().zip(launched) {
                        if opt.is_some() {
                            let _ = prev.helper.recv_async_draining(Duration::from_secs(30));
                        }
                    }
                    return Err(e);
                }
            }
        }
        let g = self.g;
        let mut first_err: Option<String> = None;
        for (d, opt) in self.domains.iter_mut().zip(launched) {
            if let Some((nsteps, u_world, t0_exch, dt_exch, dt_study)) = opt {
                if first_err.is_some() {
                    let _ = d.helper.recv_async_draining(Duration::from_secs(30));
                    continue;
                }
                if let Err(e) = d.finish_sync_step(
                    sim,
                    thermal.as_deref_mut(),
                    t0_exch,
                    dt_exch,
                    dt_study,
                    nsteps,
                    field,
                    u_world,
                    g,
                ) {
                    first_err = Some(e);
                } else if let Some(h) = hyd.as_deref_mut() {
                    d.push_liquid_inlet_back_pressures(h);
                }
            }
        }
        drop(_batch_permits);
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(())
    }

    /// One study step of every domain (before the Chrono step).
    pub fn step(
        &mut self,
        sim: &mut Sim,
        thermal: Option<&mut crate::thermal_net::Runtime>,
        gas: Option<&mut crate::gas::link::GasRt>,
        t0: f64,
        dt: f64,
    ) -> Result<(), String> {
        self.step_with_peers(sim, thermal, gas, None, None, &[], t0, dt)
    }

    /// One study step of every domain with optional liquid-network, magnetic FE, and electrostatic FE peers.
    pub fn step_with_peers(
        &mut self,
        sim: &mut Sim,
        thermal: Option<&mut crate::thermal_net::Runtime>,
        gas: Option<&mut crate::gas::link::GasRt>,
        hyd: Option<&mut crate::hyd::link::HydRt>,
        mag: Option<&crate::mag::link::MagRuntime>,
        electro: &[std::sync::Arc<crate::fe::electro::Post>],
        t0: f64,
        dt: f64,
    ) -> Result<(), String> {
        let field = std::mem::take(&mut self.want_field);
        self.step_all_domains_with_peers(sim, thermal, gas, hyd, mag, electro, t0, dt, field)?;
        self.finish_step(t0, dt);
        Ok(())
    }

    /// Enables or disables strictly Real-Time-gated fast mode on this CFD runtime (default `false`;
    /// never active in Regular, Optimization/FD, Monte Carlo, or V&V runs).
    ///
    /// When enabled:
    /// 1. Raises automatic sub-rate exchange `batch_max` from `6` to `12` when stable and `fsi_iter <= 1`
    ///    (overridable via `OMP_CFD_BATCH_MAX`).
    /// 2. Relaxes [`CfdRt::can_pipeline_async`] to allow overlapped GPU stepping even when lumped
    ///    thermal-network wall heat transfer (`heat_ext`) is present, using an explicit 1-step
    ///    zero-order wall-temperature hold with exact `heat_pending` flux accumulation when paired
    ///    with [`CfdRt::begin_async_step_with_thermal`] / [`CfdRt::finish_async_step_with_thermal`].
    ///
    /// Note: to also auto-select `FP16S` shifted-population DDF storage for 2D domains that did not
    /// explicitly lock `FP32`, wrap assembly in [`with_rt_fast_mode`] (since GPU DDF storage precision
    /// is allocated at `INIT` time).
    pub fn set_rt_fast_mode(&mut self, enabled: bool) {
        self.rt_fast_mode = enabled;
        for d in &mut self.domains {
            d.rt_fast_mode = enabled;
        }
    }

    /// Whether strictly RT-gated fast mode is active on this CFD runtime.
    pub fn rt_fast_mode(&self) -> bool {
        self.rt_fast_mode
    }

    /// Whether any CFD domain has a gas-network-fed inlet (`cfd_inlet` wired on its `gas` interface).
    pub fn has_gas_inlets(&self) -> bool {
        self.domains.iter().any(|d| d.inlets.iter().any(|i| i.gas))
    }

    /// Whether any CFD domain has a liquid-network-fed inlet (`cfd_inlet` wired on its `liquid` interface).
    pub fn has_liquid_inlets(&self) -> bool {
        self.domains.iter().any(|d| d.inlets.iter().any(|i| i.liquid))
    }

    /// Whether any CFD domain reads live `B` from a magnetic domain or live `∇|E|²` from an electrostatic FE part.
    pub fn has_live_em_fields(&self) -> bool {
        self.domains.iter().any(|d| d.mhd_live.is_some() || !d.dep_lives.is_empty())
    }

    /// Evaluates staggered asynchronous CPU-Chrono / GPU-LBM eligibility across all CFD domains
    /// and returns a diagnostic explanation (`Ok(engaged_reason)` or `Err(blocked_reason)`).
    pub fn async_eligibility_diagnostic(&self) -> Result<String, String> {
        let doms: Vec<(&str, DomainAsyncEligibility)> =
            self.domains.iter().map(|d| (d.comp.as_str(), d.async_eligibility())).collect();
        cfd_async_pipeline_diagnostic(self.strong(), &doms, self.rt_fast_mode, self.has_same_gpu_throttled())
    }

    /// Whether every CFD domain is eligible for staggered asynchronous CPU-Chrono / GPU-LBM
    /// overlap: non-strong coupling, no gas-network inlets (`has_gas_inlets`), no flexible FE
    /// parts, and all applied moving bodies have staggered added-mass feedback ratio `r0 < 0.8`.
    /// Wired external thermal-network coupling (`heat_ext`) is supported safely via 1-step wall
    /// temperature hold and `heat_pending` conservation when `thermal` is passed to
    /// [`CfdRt::begin_async_step_with_thermal`]; multiple CFD domains sharing a single GPU are
    /// supported safely via deduplicated per-device concurrency permits in
    /// `acquire_gpu_permits_ordered`. Logs a clear one-time diagnostic line to stderr explaining
    /// why async CFD coupling did or did not engage.
    pub fn can_pipeline_async(&self) -> bool {
        let diag = self.async_eligibility_diagnostic();
        if !self.async_diag_logged.swap(true, std::sync::atomic::Ordering::Relaxed) {
            match &diag {
                Ok(msg) => eprintln!("omp-cfd: {msg}"),
                Err(msg) => eprintln!("omp-cfd: {msg}"),
            }
        }
        diag.is_ok()
    }

    /// Starts an asynchronous pipelined CFD exchange over `[t0, t0 + dt]` without external thermal
    /// network handles (falls back to synchronous [`CfdRt::step`] if any domain has `heat_ext`).
    /// See [`CfdRt::begin_async_step_with_thermal`] for RT-fast overlapped stepping with `heat_ext`.
    pub fn begin_async_step(&mut self, sim: &mut crate::chrono::Sim, t0: f64, dt: f64) -> Result<bool, String> {
        self.begin_async_step_with_thermal(sim, None, t0, dt)
    }

    /// Starts an asynchronous pipelined CFD exchange over `[t0, t0 + dt]`: predicts
    /// moving-body trajectories using clamped 2nd-order kinematic Taylor expansion
    /// `x + v·dt + 0.5·a·dt²`, sends `POSE`/`IBM`/`PROBES` and asynchronous `STEP` commands
    /// without blocking for replies, and returns `Ok(true)` when steps are in flight.
    ///
    /// When `rt_fast_mode` is enabled and a domain has `heat_ext` external thermal-network walls,
    /// `thermal` must be `Some(...)` so wall temperatures are sampled under an explicit 1-step
    /// zero-order hold and `heat_pending` flux debt is reconciled; if `thermal` is `None` while
    /// `heat_ext` is present, returns `Ok(false)` to fall back safely to synchronous [`CfdRt::step`].
    ///
    /// Returns `Ok(false)` (leaving `want_field` untouched) when pipelining is ineligible, on
    /// the initial bootstrap step (`steps == 0`), when sub-rate batching defers the step, or when
    /// any domain has zero LBM steps to take, so the caller cleanly falls back to [`CfdRt::step`].
    pub fn begin_async_step_with_thermal(
        &mut self,
        sim: &mut crate::chrono::Sim,
        thermal: Option<&crate::thermal_net::Runtime>,
        t0: f64,
        dt: f64,
    ) -> Result<bool, String> {
        if !self.can_pipeline_async() || self.async_pending.is_some() || !(dt > 0.0 && dt.is_finite()) {
            return Ok(false);
        }
        let has_ext_thermal = self.domains.iter().any(|d| d.objs.iter().any(|o| o.heat_ext.is_some()));
        if has_ext_thermal && thermal.is_none() {
            eprintln!(
                "omp-cfd: async CFD falling back to synchronous step: wired thermal network (heat_ext) requires thermal runtime handle"
            );
            return Ok(false);
        }
        let field = self.want_field;
        // Bootstrap step 0 synchronously so initial loads, body accelerations, and particle cloud
        // fluid samples are populated; also fall back when any domain takes zero LBM steps or
        // defers into a sub-rate batch.
        for d in &self.domains {
            if d.steps == 0 {
                return Ok(false);
            }
            let target = ((t0 + dt) / d.dt).round().max(0.0) as u64;
            let nsteps = target.saturating_sub(d.steps);
            if (nsteps == 0 && !field) || d.should_defer_batch(sim, t0, dt, nsteps, field) {
                return Ok(false);
            }
        }
        let field = std::mem::take(&mut self.want_field);
        // Pass 1: prepare poses, boundaries, probes, and revox on every domain before launching
        // asynchronous GPU STEP commands.
        let mut launch: Vec<(u64, usize, V3, Vec<(V3, V3)>, f64, f64)> = Vec::with_capacity(self.domains.len());
        for d in self.domains.iter_mut() {
            launch.push(d.prepare_async_step(sim, thermal, t0, dt, field)?);
        }
        // Acquire per-GPU concurrency permits in canonical ascending `device_id` order before
        // dispatching any `STEP`, stored via RAII on `AsyncStepPending` (automatically dropped
        // on partial error or completion).
        let batch_permits =
            helper::acquire_gpu_permits_ordered(self.domains.iter().filter_map(|d| d.helper.gpu_slot()));
        // Pass 2: dispatch non-blocking STEP commands across all domains so GPU execution overlaps
        // concurrently with Chrono substeps on the CPU.
        for (i, (nsteps, revox_eff, u_world, pred_vel, t0_exch, dt_exch)) in launch.into_iter().enumerate() {
            let name = self.domains[i].comp.clone();
            let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
            if let Err(e) = self.domains[i]
                .helper
                .send_async_with_external_permit(&format!("STEP {nsteps} {revox_eff} {}", field as i32))
                .map_err(ctx)
            {
                for prev in &mut self.domains[..i] {
                    if prev.async_flight.take().is_some() {
                        let _ = prev.helper.recv_async_draining(Duration::from_secs(30));
                    }
                }
                drop(batch_permits);
                return Err(e);
            }
            self.domains[i].async_flight =
                Some(AsyncFlight { t0: t0_exch, dt: dt_exch, dt_study: dt, nsteps, field, u_world, pred_vel });
        }
        self.async_pending = Some(AsyncStepPending { t0, dt, _gpu_permits: batch_permits });
        Ok(true)
    }

    /// Collects replies from all in-flight asynchronous `STEP` commands started by
    /// [`CfdRt::begin_async_step`] (without external thermal-network updates).
    pub fn finish_async_step(&mut self, sim: &mut crate::chrono::Sim, t1: f64, dt: f64) -> Result<(), String> {
        self.finish_async_step_with_thermal(sim, None, t1, dt)
    }

    /// Collects replies from all in-flight asynchronous `STEP` commands started by
    /// [`CfdRt::begin_async_step_with_thermal`], updates fluid loads (with Robin drag impedance),
    /// external thermal-network Robin heat transfer (when `thermal` is `Some`), particle
    /// cloud velocities & spatial gradients, probes, fields, and result channels at `t1`.
    pub fn finish_async_step_with_thermal(
        &mut self,
        sim: &mut crate::chrono::Sim,
        mut thermal: Option<&mut crate::thermal_net::Runtime>,
        t1: f64,
        dt: f64,
    ) -> Result<(), String> {
        let Some(pending) = self.async_pending.take() else {
            return Ok(());
        };
        let AsyncStepPending { t0: t0_flight, dt: dt_flight, _gpu_permits } = pending;
        let g = self.g;
        let mut first_err: Option<String> = None;
        for d in self.domains.iter_mut() {
            if let Some(flight) = d.async_flight.take() {
                if first_err.is_some() {
                    let _ = d.helper.recv_async_draining(Duration::from_secs(30));
                    continue;
                }
                let name = d.comp.clone();
                let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
                let res = (|| -> Result<(), String> {
                    let (pre, r) = d.helper.recv_async_draining(T_STEP).map_err(ctx)?;
                    d.apply_pipelined_replies(&pre);
                    let umax_fresh = !d.frozen_active && (flight.field || d.step_calls < 4 || (d.step_calls % 8 == 0));
                    d.process_step_reply(
                        sim,
                        thermal.as_deref_mut(),
                        r,
                        flight.t0,
                        flight.dt,
                        flight.dt_study,
                        flight.nsteps,
                        flight.field,
                        flight.u_world,
                        g,
                        true,
                        Some(&flight.pred_vel),
                    )?;
                    d.update_auto_freeze(flight.t0, flight.dt, flight.nsteps, umax_fresh)?;
                    Ok(())
                })();
                if let Err(e) = res {
                    first_err = Some(e);
                }
            }
        }
        drop(_gpu_permits);
        if let Some(e) = first_err {
            return Err(e);
        }
        let dt_use = if dt > 0.0 && dt.is_finite() { dt } else { dt_flight };
        let t0_use = if t1.is_finite() { t1 - dt_use } else { t0_flight };
        self.finish_step(t0_use, dt_use);
        Ok(())
    }

    /// Maximum staggered added-mass feedback ratio `r0 = κ · k_imp / m_s` across coupled moving
    /// bodies for stability and power-bond monitoring.
    pub fn max_added_mass_ratio(&self) -> f64 {
        self.domains
            .iter()
            .flat_map(|d| d.objs.iter())
            .filter(|o| o.apply && (o.flex.is_some() || matches!(o.src, Src::Body(_))))
            .map(|o| o.r0)
            .fold(0.0_f64, f64::max)
    }

    /// Returns `(e_transferred_abs, e_bond_residual)` [J] across all fluid–structure
    /// force/velocity coupling ports over the last exchange step `dt` [s] (Sadjina et al. 2017,
    /// *Engineering with Computers* 33:607):
    ///
    /// - `P_struct = F_ext · v_mid + T_ext · w_mid` (mechanical power delivered to Chrono)
    /// - `P_fluid  = F_now · v_lbm + T_now · w_lbm` (mechanical power extracted from LBM)
    /// - `e_transferred_abs = Σ 0.5 · (|P_struct| + |P_fluid|) · dt`
    /// - `e_bond_residual   = Σ (P_struct − P_fluid) · dt`
    pub fn power_bond_work(&self, dt: f64) -> (f64, f64) {
        if !(dt > 0.0 && dt.is_finite()) {
            return (0.0, 0.0);
        }
        let mut e_abs = 0.0_f64;
        let mut e_res = 0.0_f64;
        for d in &self.domains {
            for o in &d.objs {
                if !o.apply || !o.bond_valid {
                    continue;
                }
                let v_mid = scale(add(o.bond_v_prev, o.v), 0.5);
                let w_mid = scale(add(o.bond_w_prev, o.w), 0.5);
                let p_struct = dot(o.bond_f_ext, v_mid) + dot(o.bond_tq_ext, w_mid);
                let p_fluid = dot(o.f, o.bond_v_lbm) + dot(o.tq, o.bond_w_lbm);
                if p_struct.is_finite() && p_fluid.is_finite() {
                    e_abs += 0.5 * (p_struct.abs() + p_fluid.abs()) * dt;
                    e_res += (p_struct - p_fluid) * dt;
                }
            }
        }
        (e_abs, e_res)
    }

    /// Refreshes velocity-dependent substep loads across all CFD domains:
    /// 1. Spatial-gradient Taylor Schiller–Naumann drag on CFD-coupled particle clouds.
    /// 2. Robin/impedance-stabilized drag forces on light rigid bodies.
    pub fn refresh_substep_loads(&mut self, sim: &mut crate::chrono::Sim, dt_sub: f64) {
        for dom in &mut self.domains {
            let (nu, rho, g_dom, dx, dim3) = (dom.nu, dom.rho, dom.g_dom, dom.dx, dom.dim3);
            for cl in &mut dom.clouds {
                compute_and_apply_cloud_drag(cl, sim, nu, rho, g_dom, dx, dt_sub);
            }
            for o in &mut dom.objs {
                if o.d_imp > 0.0 {
                    o.refresh_robin_load(sim, rho, dt_sub, dim3);
                }
            }
        }
    }

    /// Recomputes velocity-dependent drag forces on CFD-coupled particle clouds and Robin-damped
    /// light rigid bodies using the fluid state cached at the last CFD exchange and current Chrono
    /// positions and velocities.
    pub(crate) fn refresh_cloud_drag(&mut self, sim: &mut crate::chrono::Sim, dt_sub: f64) {
        self.refresh_substep_loads(sim, dt_sub);
    }

    /// Whether the domains are strongly coupled (`fsi_iter` > 1): `Built::step` then calls `coupled_step` in place of
    /// `step` and the Chrono step.
    pub fn strong(&self) -> bool {
        self.strong.is_some()
    }

    /// Interface velocities of the coupled structures (absolute frame): rigid bodies v and ω·L (L the object's reach,
    /// so both parts are speeds), FE parts the velocities of their coupled nodes (plus ω·r_off when cross-section
    /// markers have a nonzero offset from the beam centerline).
    fn interface(&self, sim: &mut Sim) -> Vec<f64> {
        let mut x = vec![];
        for d in &self.domains {
            let dx = d.dx;
            for o in d.objs.iter().filter(|o| o.apply && o.rotor.is_none()) {
                match (&o.flex, o.src) {
                    (Some(fx), _) => {
                        let st = sim.nodes_state(&fx.nodes);
                        for s in &st {
                            x.extend_from_slice(&s[3..6]);
                        }
                        let r_off = if fx.rot { o.ibm.as_ref().map(|ib| ib.m.max_seg_offset()).unwrap_or(0.0) } else { 0.0 };
                        if r_off > 0.0 {
                            for s in &st {
                                x.extend_from_slice(&[s[10] * r_off, s[11] * r_off, s[12] * r_off]);
                            }
                        }
                    }
                    (None, Src::Body(b)) => {
                        let s = sim.body_get(b);
                        let l = o.reach.max(dx);
                        x.extend_from_slice(&[s[7], s[8], s[9], s[10] * l, s[11] * l, s[12] * l]);
                    }
                    (None, Src::Fixed) => {}
                }
            }
        }
        x
    }

    /// Sets (Some) or clears (None) the interface velocities the lattice holds in the coming calls (layout of `interface`).
    fn set_guess(&mut self, x: Option<&[f64]>) {
        let mut i = 0;
        for d in self.domains.iter_mut() {
            let dx = d.dx;
            for o in d.objs.iter_mut().filter(|o| o.apply && o.rotor.is_none()) {
                let r_off = o
                    .flex
                    .as_ref()
                    .filter(|fx| fx.rot)
                    .and_then(|_| o.ibm.as_ref().map(|ib| ib.m.max_seg_offset()))
                    .unwrap_or(0.0);
                match (o.flex.as_ref().map(|fx| (fx.nodes.len(), r_off)), o.src) {
                    (Some((n, l_rot)), _) => {
                        let use_rot = l_rot > 0.0;
                        o.guess = x.map(|x| {
                            let mut g = Vec::with_capacity(if use_rot { 2 * n } else { n });
                            for k in 0..n {
                                g.push([x[i + 3 * k], x[i + 3 * k + 1], x[i + 3 * k + 2]]);
                            }
                            if use_rot {
                                let j = i + 3 * n;
                                for k in 0..n {
                                    g.push([x[j + 3 * k] / l_rot, x[j + 3 * k + 1] / l_rot, x[j + 3 * k + 2] / l_rot]);
                                }
                            }
                            g
                        });
                        i += if use_rot { 6 * n } else { 3 * n };
                    }
                    (None, Src::Body(_)) => {
                        let l = o.reach.max(dx);
                        o.guess =
                            x.map(|x| vec![[x[i], x[i + 1], x[i + 2]], [x[i + 3] / l, x[i + 4] / l, x[i + 5] / l]]);
                        i += 6;
                    }
                    (None, Src::Fixed) => {}
                }
            }
        }
    }

    /// Strongly coupled study step: the lattice and Chrono are saved at the start,
    /// then each sub-iteration uploads the guess ũ_k of the interface velocities (held by the lattice over the call),
    /// runs the lattice call, applies its loads and takes the Chrono step; the velocities at its end u(F_k) give the
    /// residual r_k = u(F_k) − ũ_k and, unless ‖r_k‖ ≤ tol·(‖uⁿ‖ + 0.01·u_ref·√N), the next guess (Aitken / IQN-ILS) after
    /// both are restored. Converged, the lattice saw the structure move with its end-of-step velocity (an implicit
    /// interface, stable for any added-mass ratio). The thermal network and the other domains are not iterated (the
    /// caller runs them around this call).
    pub fn coupled_step(
        &mut self,
        sim: &mut Sim,
        thermal: Option<&mut crate::thermal_net::Runtime>,
        gas: Option<&mut crate::gas::link::GasRt>,
        t0: f64,
        dt: f64,
    ) -> Result<(), String> {
        self.coupled_step_with_peers(sim, thermal, gas, None, None, &[], t0, dt)
    }

    pub fn coupled_step_with_peers(
        &mut self,
        sim: &mut Sim,
        mut thermal: Option<&mut crate::thermal_net::Runtime>,
        mut gas: Option<&mut crate::gas::link::GasRt>,
        mut hyd: Option<&mut crate::hyd::link::HydRt>,
        mag: Option<&crate::mag::link::MagRuntime>,
        electro: &[std::sync::Arc<crate::fe::electro::Post>],
        t0: f64,
        dt: f64,
    ) -> Result<(), String> {
        let Some(mut sc) = self.strong.take() else {
            self.step_with_peers(sim, thermal, gas, hyd, mag, electro, t0, dt)?;
            return sim.step(dt);
        };
        let field = std::mem::take(&mut self.want_field);
        let res = (|| -> Result<(), String> {
            for d in self.domains.iter_mut() {
                d.save()?;
            }
            sim.state_save().map_err(|e| format!("strong fluid–structure coupling: the Chrono system cannot be saved for the sub-iterations ({e}); set 'Coupling iterations' to 1"))?;
            let u_n = self.interface(sim);
            // predictor: uⁿ + Δt·aⁿ with aⁿ from the last two steps
            let mut x = match sc.u_prev.as_ref() {
                Some(up) if up.len() == u_n.len() => u_n.iter().zip(up).map(|(a, b)| 2.0 * a - b).collect(),
                _ => u_n.clone(),
            };
            sc.update.reset();
            // relative to the interface speed, with a floor of 1 % of the reference speed per component: a floor of the
            // full reference speed accepted the predictor of a slow structure at once (an error of tol·u_ref per step,
            // amplified by the added-mass ratio in the next one)
            let scale_r = coupling::l2(&u_n) + RES_FLOOR * sc.u_ref * (u_n.len().max(1) as f64).sqrt();
            let mut k = 0usize;
            let mut res;
            loop {
                if k > 0 {
                    for d in self.domains.iter_mut() {
                        d.restore()?;
                    }
                    sim.state_restore_fsi().map_err(|e| {
                        format!("strong fluid–structure coupling: the Chrono system cannot be restored ({e})")
                    })?;
                }
                self.set_guess(Some(&x));
                self.step_all_domains_with_peers(
                    sim,
                    thermal.as_deref_mut(),
                    gas.as_deref_mut(),
                    hyd.as_deref_mut(),
                    mag,
                    electro,
                    t0,
                    dt,
                    field,
                )?;
                sim.step(dt)?;
                let xt = self.interface(sim);
                let r: Vec<f64> = xt.iter().zip(&x).map(|(a, b)| a - b).collect();
                res = coupling::l2(&r) / scale_r.max(1e-300);
                k += 1;
                if !res.is_finite() {
                    return Err(format!(
                        "strong fluid–structure coupling: the sub-iterations diverged at t = {} s (non-finite interface velocities): use a smaller Run Setup step",
                        fmt(t0 + dt)
                    ));
                }
                if res <= sc.tol || k >= sc.max_iter {
                    break;
                }
                x = sc.update.next(&x, &xt);
            }
            if res > sc.tol {
                sc.unconverged += 1;
                if sc.unconverged == 1
                    && let Some(d) = self.domains.first_mut()
                {
                    d.warnings.push(format!(
                        "{}: Warning: the strong fluid–structure coupling reached its {} sub-iterations at t = {} s with the interface residual {} (tolerance {}): the step was accepted as it is; raise 'Coupling iterations' or the tolerance, or use a smaller Run Setup step (the metric 'steps at the coupling iteration limit' counts such steps)",
                        d.comp,
                        k,
                        fmt(t0 + dt),
                        fmt(res),
                        fmt(sc.tol)
                    ));
                }
            }
            for d in self.domains.iter_mut() {
                d.cpl_iters = k as f64;
                d.cpl_res = res;
                d.saved = None;
            }
            sc.u_prev = Some(u_n);
            sc.steps += 1;
            sc.iters += k;
            Ok(())
        })();
        self.set_guess(None);
        self.strong = Some(sc);
        res?;
        self.finish_step(t0, dt);
        Ok(())
    }

    /// Bookkeeping after the domains took a study step: combined rotor tones, second-half histories and means, channels.
    fn finish_step(&mut self, t0: f64, dt: f64) {
        // several rotors: their tones add at one microphone, with the phase each rotor has now
        let nh = self.combined_info().map(|(_, nh)| nh);
        if let Some(nh) = nh {
            let mut logs: Vec<&mut acoustic::TonalLog> = self
                .domains
                .iter_mut()
                .flat_map(|d| d.objs.iter_mut())
                .filter_map(|o| o.rotor.as_mut().map(|r| &mut r.tonal))
                .collect();
            self.comb = acoustic::combine_tones(&mut logs, nh).unwrap_or_else(|| acoustic::Combined::new(nh));
        }
        if t0 + dt >= 0.5 * self.t_end {
            for d in self.domains.iter_mut() {
                let u = norm(d.u_rel);
                for o in d.objs.iter_mut().filter(|o| o.rotor.is_none()) {
                    o.lift_hist.push((t0 + dt, o.lift));
                    o.u_sum += u;
                }
                // rotor loads averaged over the second half of the run (tonal source of wave based acoustics)
                for r in d.objs.iter_mut().filter_map(|o| o.rotor.as_mut()) {
                    r.tonal.accumulate();
                }
            }
        }
        let vals = self.values();
        self.out = vals.iter().map(|x| x.3).collect();
        if t0 + dt >= 0.5 * self.t_end {
            for m in self.means.iter_mut() {
                if let Some(x) = vals.iter().find(|x| x.0 == m.0 && x.1 == m.1) {
                    m.3 += x.3;
                    m.4 += 1.0;
                }
            }
        }
    }

    /// The component that carries the combined rotor channels (the first domain with a rotor) and the largest
    /// number of blade passing harmonics of the rotors, when the model has two rotors or more.
    pub fn combined_info(&self) -> Option<(&str, usize)> {
        let rotors = || self.domains.iter().flat_map(|d| d.objs.iter()).filter_map(|o| o.rotor.as_ref());
        if rotors().count() < 2 {
            return None;
        }
        let dom = self.domains.iter().find(|d| d.objs.iter().any(|o| o.rotor.is_some()))?;
        Some((dom.comp.as_str(), rotors().map(|r| r.harmonics).max().unwrap_or(1)))
    }

    /// Tonal source records of the rotors (component name, record), for the audio recorder.
    pub fn rotor_logs(&self) -> impl Iterator<Item = (&str, &acoustic::TonalLog)> {
        self.domains
            .iter()
            .flat_map(|d| d.objs.iter())
            .filter_map(|o| o.rotor.as_ref().map(|r| (o.comp.as_str(), &r.tonal)))
    }

    /// The rotors as sources of wave based acoustics: compact sources with the loads and the speed averaged over
    /// the second half of the run (rotors that have not turned are left out).
    pub fn rotor_tones(&self) -> Vec<acoustic::RotorTones> {
        self.domains
            .iter()
            .flat_map(|d| d.objs.iter())
            .filter_map(|o| {
                let r = o.rotor.as_ref()?;
                let (src, omega) = r.tonal.mean()?;
                (omega.abs() > 1e-6).then(|| acoustic::RotorTones {
                    comp: o.comp.clone(),
                    src,
                    omega,
                    harmonics: r.harmonics,
                })
            })
            .collect()
    }

    /// Field frames of the run (taken once, at the end).
    pub fn viz(&mut self) -> Option<CfdViz> {
        let domains: Vec<DomainViz> = self.domains.iter_mut().map(|d| std::mem::take(&mut d.viz)).collect();
        if domains.is_empty() { None } else { Some(CfdViz { domains }) }
    }

    /// Scalar results: means over the second half of the run.
    pub fn metrics(&self, out: &mut Vec<(String, String, f64, String)>) {
        // strong coupling: sub-iterations per step over the run and the steps accepted at the iteration limit
        if let (Some(sc), Some(d)) = (self.strong.as_ref(), self.domains.first()) {
            out.push((
                d.comp.clone(),
                "mean coupling iterations".into(),
                sc.iters as f64 / sc.steps.max(1) as f64,
                "-".into(),
            ));
            out.push((
                d.comp.clone(),
                "steps at the coupling iteration limit".into(),
                sc.unconverged as f64,
                "-".into(),
            ));
        }
        // Strouhal number of the lift oscillation: frequency from the upward mean crossings over the second half
        for o in self.domains.iter().flat_map(|d| d.objs.iter()) {
            let h = &o.lift_hist;
            if h.len() < 8 {
                continue;
            }
            let mean = h.iter().map(|x| x.1).sum::<f64>() / h.len() as f64;
            let rms = (h.iter().map(|x| (x.1 - mean).powi(2)).sum::<f64>() / h.len() as f64).sqrt();
            // a lift oscillation, not the step-to-step jitter of a re-voxelized body or a steady wake: a moving average over
            // 5 samples, upward crossings with a hysteresis of half the rms
            let sm: Vec<(f64, f64)> = (0..h.len())
                .map(|i| {
                    let (lo, hi) = (i.saturating_sub(2), (i + 3).min(h.len()));
                    (h[i].0, h[lo..hi].iter().map(|x| x.1).sum::<f64>() / (hi - lo) as f64 - mean)
                })
                .collect();
            let rms_s = (sm.iter().map(|x| x.1 * x.1).sum::<f64>() / sm.len() as f64).sqrt();
            if rms_s <= 1e-12 || rms_s < 0.5 * rms {
                continue;
            }
            let hy = 0.5 * rms_s;
            let (mut armed, mut ups) = (false, vec![]);
            for w in sm.windows(2) {
                if w[0].1 < -hy {
                    armed = true;
                }
                if armed && w[0].1 < 0.0 && w[1].1 >= 0.0 {
                    ups.push(w[0].0 + (w[1].0 - w[0].0) * (-w[0].1) / (w[1].1 - w[0].1));
                    armed = false;
                }
            }
            if ups.len() >= 3 {
                let f = (ups.len() - 1) as f64 / (ups[ups.len() - 1] - ups[0]);
                let u = o.u_sum / h.len() as f64;
                out.push((o.comp.clone(), "lift frequency (second half)".into(), f, "Hz".into()));
                if u > 1e-9 {
                    out.push((o.comp.clone(), "Strouhal number f·L/U∞".into(), f * o.l_char / u, "-".into()));
                }
            }
        }
        // FW-H observers: level and peak since the surface is fully heard
        for f in self.domains.iter().flat_map(|d| d.fwh.iter()) {
            for i in 0..f.n_obs() {
                out.push((f.comp.clone(), format!("OASPL observer {}", i + 1), f.oaspl(i), "dB".into()));
                out.push((f.comp.clone(), format!("rms p' observer {}", i + 1), f.rms(i), "Pa".into()));
                out.push((f.comp.clone(), format!("peak p' observer {}", i + 1), f.peak(i), "Pa".into()));
            }
        }
        for (c, n, u, s, k) in &self.means {
            if *k > 0.0 {
                out.push((c.clone(), format!("mean {n} (second half)"), s / k, u.clone()));
            }
        }
        // lift/drag ratio of the means (not the mean of the instantaneous ratio, which a drag crossing zero spoils)
        for o in self.domains.iter().flat_map(|d| d.objs.iter()).filter(|o| o.rotor.is_none()) {
            let mean = |n: &str| self.means.iter().find(|m| m.0 == o.comp && m.1 == n && m.4 > 0.0).map(|m| m.3 / m.4);
            if let (Some(l), Some(dr)) = (mean("lift"), mean("drag"))
                && dr.abs() > 1e-12
            {
                out.push((o.comp.clone(), "mean lift/drag ratio L/D (second half)".into(), l / dr, "-".into()));
            }
        }
    }

    /// Collects step-rate audio tracks and narrowband SPL/amplitude spectra from all active FW-H observers.
    pub fn fwh_audio_and_spectra(
        &self,
    ) -> (Vec<crate::acoustics::audio::Track>, Vec<crate::wbm_link::Spectrum>) {
        let mut tracks = Vec::new();
        let mut spectra = Vec::new();
        for f in self.domains.iter().flat_map(|d| d.fwh.iter()) {
            let (mut ft, mut fs) = f.audio_and_spectra();
            tracks.append(&mut ft);
            spectra.append(&mut fs);
        }
        (tracks, spectra)
    }

    /// Engine console lines printed since the last call (run log).
    pub fn take_console(&mut self) -> Vec<String> {
        // a level that follows an object: the whole-cell shifts of its box over the run, read once from the idle helper
        // (not per step; a helper that is gone gives no line)
        for d in self.domains.iter_mut() {
            if let Some(oid) = d.ref_follow
                && !d.ref_follow_read
            {
                d.ref_follow_read = true;
                // (a level that was switched off after it stopped following reports no shifts any more: no line then)
                if d.drain_pipelined_replies(T_CMD).is_ok()
                    && d.refresh_level_stats().is_ok()
                    && (d.ref_follow_shifts > 0.0 || !d.ref_follow_stopped)
                {
                    let object = d.object_name(oid).unwrap_or("the object").to_string();
                    d.warnings.push(format!(
                        "{}: refinement: the box shifted {} time(s) with {object} over the run{}",
                        d.comp,
                        d.ref_follow_shifts as u64,
                        if d.ref_follow_stopped { " (it stopped following, see the warning above)" } else { "" }
                    ));
                }
            }
        }
        let mut v: Vec<String> = self.domains.iter_mut().flat_map(|d| std::mem::take(&mut d.warnings)).collect();
        for d in self.domains.iter_mut() {
            for l in d.helper.take_console() {
                if l.contains("refinement off") {
                    // the helper switched its refinement off while running: a warning of the run log, and no levels
                    // (not again when `note_refinement_off` has given the time and the object)
                    d.ref_levels = 0.0;
                    d.ref_cells = 0.0;
                    if !d.ref_off_noted {
                        v.push(format!("{}: Warning: {l}", d.comp));
                    }
                } else if l.contains("Warning") || l.contains("Error") {
                    v.push(format!("{}: {l}", d.comp));
                }
            }
        }
        v
    }

    /// Attaches a spatially-resolved 3D FE ↔ LBM conjugate heat transfer coupler (`TWALL_FIELD` /
    /// `@@OMP QFIELD`) to the voxelized `HeatMode::Resolved` body named `body_comp`.
    ///
    /// Once attached, every subsequent `place_inner` step queries nodal temperatures from
    /// `mp_id` (via `Sim::mp_nodes_temp_subset`, falling back to the wired thermal node / wall
    /// temperature function if `mp_id` is `None`), interpolates them onto a compact 3D grid in
    /// lattice coordinates, and pushes `TWALL_FIELD`; each `finish_step` decodes `@@OMP QFIELD`
    /// into conservative nodal heat powers `last_q_nodes_w` [W] and heat fluxes `last_q_flux_w_m2`
    /// [W/m²].
    pub fn attach_cht_field(
        &mut self,
        body_comp: &str,
        mp_id: Option<i32>,
        node_ids: Vec<i32>,
        node_pos_world: Vec<V3>,
        node_area: Vec<f64>,
        max_bins_per_axis: u32,
    ) -> Result<(), String> {
        for d in &mut self.domains {
            let (dom_lo, dom_dx) = (d.lo, d.dx);
            if let Some(o) = d.objs.iter_mut().find(|o| o.comp == body_comp) {
                if o.heat != HeatMode::Resolved || o.ibm.is_some() {
                    return Err(format!(
                        "{body_comp}: spatially-resolved TWALL_FIELD coupling requires voxelized HeatMode::Resolved"
                    ));
                }
                let coupler = cht_field::ChtFieldCoupler::from_surface_nodes(
                    o.id,
                    mp_id,
                    node_ids,
                    node_pos_world,
                    node_area,
                    dom_lo,
                    dom_dx,
                    max_bins_per_axis,
                )?;
                o.cht_field = Some(coupler);
                return Ok(());
            }
        }
        Err(format!("CFD body '{body_comp}' not found"))
    }

    /// Returns the spatially-resolved CHT field coupler (with latest decoded per-bin power,
    /// conservative nodal powers [W], and local convective heat fluxes [W/m²]) for `body_comp`.
    pub fn cht_field(&self, body_comp: &str) -> Option<&cht_field::ChtFieldCoupler> {
        self.domains
            .iter()
            .flat_map(|d| d.objs.iter())
            .find(|o| o.comp == body_comp)
            .and_then(|o| o.cht_field.as_ref())
    }
}

fn v_push_spl(put: &mut impl FnMut(&str, &str, &'static str, f64), comp: &str, m: usize, p: f64) {
    put(comp, &format!("SPL BPF{}", m + 1), "dB", acoustic::spl(p));
}

impl crate::assemble::Built {
    /// Advances the CFD domains over a study step (after the gas/magnetic steps, before the hydraulic and Chrono steps).
    pub(crate) fn cfd_step(&mut self, t0: f64, dt: f64) -> Result<(), String> {
        if let Some(mut c) = self.domains.take_typed::<CfdRt>() {
            let mut g = self.domains.take_typed::<crate::gas::link::GasRt>();
            let mut h = self.domains.take_typed::<crate::hyd::link::HydRt>();
            let mag = self.domains.take_typed::<crate::mag::link::MagRuntime>();
            let r = c.step_with_peers(
                &mut self.sim,
                self.domains.get_mut_typed::<crate::thermal_net::Runtime>(),
                g.as_deref_mut(),
                h.as_deref_mut(),
                mag.as_deref(),
                &self.electro,
                t0,
                dt,
            );
            if let Some(m) = mag {
                self.domains.put_typed(m);
            }
            if let Some(h) = h {
                self.domains.put_typed(h);
            }
            if let Some(g) = g {
                self.domains.put_typed(g);
            }
            self.domains.put_typed(c);
            r?;
        }
        Ok(())
    }

    /// Whether the CFD domains are strongly coupled to Chrono ('Coupling iterations' > 1): the study step then calls
    /// `cfd_coupled_step` in place of `cfd_step` and the Chrono step.
    pub(crate) fn cfd_strong(&self) -> bool {
        self.cfd().is_some_and(|c| c.strong())
    }

    /// Strongly coupled CFD + Chrono step (sub-iterations; it takes the Chrono step itself).
    pub(crate) fn cfd_coupled_step(&mut self, t0: f64, dt: f64) -> Result<(), String> {
        self.domains.run_cfd_coupled_pre(
            crate::domain_runtime::DEFAULT_COSIM_SCHEDULE.cfd_coupled_pre_order,
            &mut self.sim,
            dt,
        )?;
        let r = if let Some(mut c) = self.domains.take_typed::<CfdRt>() {
            let mut g = self.domains.take_typed::<crate::gas::link::GasRt>();
            let mut h = self.domains.take_typed::<crate::hyd::link::HydRt>();
            let mag = self.domains.take_typed::<crate::mag::link::MagRuntime>();
            let r = c.coupled_step_with_peers(
                &mut self.sim,
                self.domains.get_mut_typed::<crate::thermal_net::Runtime>(),
                g.as_deref_mut(),
                h.as_deref_mut(),
                mag.as_deref(),
                &self.electro,
                t0,
                dt,
            );
            if let Some(m) = mag {
                self.domains.put_typed(m);
            }
            if let Some(h) = h {
                self.domains.put_typed(h);
            }
            if let Some(g) = g {
                self.domains.put_typed(g);
            }
            self.domains.put_typed(c);
            r
        } else {
            self.sim.step(dt)
        };
        r?;
        self.domains
            .run_mech_macro_post(crate::domain_runtime::DEFAULT_COSIM_SCHEDULE.cfd_coupled_post_order, &mut self.sim)?;
        Ok(())
    }
}
