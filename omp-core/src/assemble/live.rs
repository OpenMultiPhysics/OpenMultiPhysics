//! Real-time interactive live control bounds and cross-domain live control registration.

use super::{Ctx, P};
use crate::model::{FnSpec, Project};

/// Computes `(initial, min, max)` slider bounds for a live-controllable `FnSpec` by sampling
/// across `0..=t_end` and inspecting analytic function extrema (`Table`, `Step`, `Sine`, `Pulse`, etc.).
pub(super) fn fn_live_bounds(f: &FnSpec, t_end: f64, default_min: f64, default_max: f64) -> (f64, f64, f64) {
    let initial = {
        let v = f.eval(0.0);
        if v.is_finite() { v } else { 0.0 }
    };
    let mut lo = initial;
    let mut hi = initial;
    let mut note = |v: f64| {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    };
    let span_t = if t_end.is_finite() && t_end > 0.0 { t_end } else { 1.0 };
    for i in 0..=64 {
        note(f.eval(span_t * (i as f64) / 64.0));
    }
    match f {
        FnSpec::Const { v } => note(*v),
        FnSpec::Ramp { y0, slope } => {
            note(*y0);
            note(y0 + slope * span_t);
        }
        FnSpec::Sine { amp, offset, .. } => {
            note(offset - amp.abs());
            note(offset + amp.abs());
        }
        FnSpec::Step { y0, y1, .. } => {
            note(*y0);
            note(*y1);
        }
        FnSpec::Pulse { value, .. } => {
            note(0.0);
            note(*value);
        }
        FnSpec::Table { pts } => {
            for pt in pts {
                note(pt[1]);
            }
        }
        FnSpec::File { pts, scale, .. } => {
            for pt in pts {
                note(pt[1] * scale);
            }
        }
        FnSpec::Poly { .. } => {}
    }
    scale_live_bounds(initial, lo, hi, default_min, default_max)
}

fn wave_live_bounds(
    w: &crate::circuit::waveform::Waveform,
    t_end: f64,
    default_min: f64,
    default_max: f64,
) -> (f64, f64, f64) {
    use crate::circuit::waveform::Waveform;
    match w {
        Waveform::Func(f) => fn_live_bounds(f, t_end, default_min, default_max),
        Waveform::Dc(v) => scale_live_bounds(*v, *v, *v, default_min, default_max),
        Waveform::Sine { amp, offset, .. } => {
            let init = w.eval(0.0);
            scale_live_bounds(init, offset - amp.abs(), offset + amp.abs(), default_min, default_max)
        }
        Waveform::Pulse { v1, v2, .. } => scale_live_bounds(*v1, v1.min(*v2), v1.max(*v2), default_min, default_max),
        Waveform::Pwm { lo, hi, .. } => scale_live_bounds(*lo, lo.min(*hi), lo.max(*hi), default_min, default_max),
    }
}

fn scale_live_bounds(initial: f64, lo: f64, hi: f64, default_min: f64, default_max: f64) -> (f64, f64, f64) {
    let initial = if initial.is_finite() { initial } else { 0.0 };
    let lo = if lo.is_finite() { lo } else { initial };
    let hi = if hi.is_finite() { hi } else { initial };
    let (mut min, mut max) = (default_min, default_max);
    let is_bounded = (default_min == 0.0
        && (default_max == 1.0 || default_max == 100.0 || default_max == 5.0 || default_max == 2.0))
        || (default_min == -1.0 && default_max == 1.0);
    if is_bounded {
        min = min.min(lo);
        max = max.max(hi);
    } else {
        let peak = lo.abs().max(hi.abs());
        if peak > 1e-12 {
            let span = (2.0 * peak).max(default_max.abs());
            if default_min < 0.0 {
                min = min.min(-span);
                max = max.max(span);
            } else {
                min = min.min(lo);
                max = max.max(span);
            }
        }
    }
    min = min.min(initial);
    max = max.max(initial);
    if max <= min {
        max = min + 1.0;
    }
    (initial, min, max)
}

/// Registers real-time interactive [`crate::realtime::LiveControl`] entries for all controllable
/// non-Chrono domain components (electrical drives, converters, sources, standalone machines,
/// PID controllers, gas/ECU elements, thermal networks, refrigeration loops, valvetrains, and CFD).
pub(super) fn register_domain_live_controls(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    circuit: Option<&crate::circuit::link::Runtime>,
    control: Option<&crate::control::CtlRt>,
    gas: Option<&crate::gas::link::GasRt>,
    thermal: Option<&crate::thermal_net::Runtime>,
    refrig: Option<&crate::refrig::link::RefRt>,
    valvetrain: Option<&crate::valvetrain::link::VtRt>,
    cfd: Option<&crate::cfd::link::CfdRt>,
    sph: Option<&crate::sph::link::SphRt>,
) {
    use crate::circuit::control::CtrlKind;
    use crate::circuit::engine::Kind as CircuitKind;
    use crate::gas::net::FlowKind;
    use crate::realtime::ControlTarget;

    let t_end = project.study.t_end;

    // 1. Electrical drive & converter controllers (highest priority in electromechanical systems like hoists/drives)
    if let Some(rt) = circuit {
        for c in &project.components {
            let p = P { comp: c, project, case };
            match c.kind.as_str() {
                "el_foc" => {
                    if let Some(ctrl) = rt.circuit.ctrls.iter().find(|k| k.comp == c.name) {
                        if let CtrlKind::Foc(f) = &ctrl.kind {
                            let (lbl, unit, dmin, dmax) = if f.torque_mode {
                                ("Torque reference", "N·m", -50.0, 50.0)
                            } else {
                                ("Speed reference", "rpm", -1500.0, 1500.0)
                            };
                            let (init, min, max) = fn_live_bounds(&f.speed_ref, t_end, dmin, dmax);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                lbl,
                                unit,
                                min,
                                max,
                                init,
                                ControlTarget::CircuitCtrl { comp: c.name.clone(), field: "ref".into() },
                                false,
                            );
                            let en_fn = p.func("enable");
                            let (init, min, max) = fn_live_bounds(&en_fn, t_end, 0.0, 1.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                "Drive enable",
                                "-",
                                min,
                                max,
                                init,
                                ControlTarget::CircuitCtrl { comp: c.name.clone(), field: "enable".into() },
                                false,
                            );
                        }
                    }
                }
                "el_dc_ctrl" => {
                    if let Some(ctrl) = rt.circuit.ctrls.iter().find(|k| k.comp == c.name) {
                        if let CtrlKind::Dc(d) = &ctrl.kind {
                            let (init, min, max) = fn_live_bounds(&d.speed_ref, t_end, -1500.0, 1500.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                "Speed reference",
                                "rpm",
                                min,
                                max,
                                init,
                                ControlTarget::CircuitCtrl { comp: c.name.clone(), field: "ref".into() },
                                false,
                            );
                            let en_fn = p.func("enable");
                            let (init, min, max) = fn_live_bounds(&en_fn, t_end, 0.0, 1.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                "Drive enable",
                                "-",
                                min,
                                max,
                                init,
                                ControlTarget::CircuitCtrl { comp: c.name.clone(), field: "enable".into() },
                                false,
                            );
                        }
                    }
                }
                "el_vhz" => {
                    if let Some(ctrl) = rt.circuit.ctrls.iter().find(|k| k.comp == c.name) {
                        if let CtrlKind::Vhz(v) = &ctrl.kind {
                            let (init, min, max) = fn_live_bounds(&v.f_ref, t_end, -100.0, 100.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                "Frequency reference",
                                "Hz",
                                min,
                                max,
                                init,
                                ControlTarget::CircuitCtrl { comp: c.name.clone(), field: "f_ref".into() },
                                false,
                            );
                            let en_fn = p.func("enable");
                            let (init, min, max) = fn_live_bounds(&en_fn, t_end, 0.0, 1.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                "Drive enable",
                                "-",
                                min,
                                max,
                                init,
                                ControlTarget::CircuitCtrl { comp: c.name.clone(), field: "enable".into() },
                                false,
                            );
                        }
                    }
                }
                "el_afe_ctrl" => {
                    if let Some(ctrl) = rt.circuit.ctrls.iter().find(|k| k.comp == c.name) {
                        if let CtrlKind::Afe(a) = &ctrl.kind {
                            let (init, min, max) = fn_live_bounds(&a.vdc_ref, t_end, 0.0, 1000.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                "DC link reference",
                                "V",
                                min,
                                max,
                                init,
                                ControlTarget::CircuitCtrl { comp: c.name.clone(), field: "ref".into() },
                                false,
                            );
                        }
                    }
                }
                "el_dab_ctrl" => {
                    if let Some(ctrl) = rt.circuit.ctrls.iter().find(|k| k.comp == c.name) {
                        if let CtrlKind::Dab(d) = &ctrl.kind {
                            let (init, min, max) = fn_live_bounds(&d.vref, t_end, 0.0, 1000.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                "Output voltage ref",
                                "V",
                                min,
                                max,
                                init,
                                ControlTarget::CircuitCtrl { comp: c.name.clone(), field: "ref".into() },
                                false,
                            );
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // 2. PID controller setpoints
    if let Some(ctl) = control {
        for c in project.components.iter().filter(|c| c.kind == "ctl_pid") {
            let p = P { comp: c, project, case };
            let unit = ctl.meas_unit(&cx.channels, &c.name);
            let (init, min, max) = fn_live_bounds(&p.func("sp"), t_end, -100.0, 100.0);
            cx.push_live_control(
                c.id,
                &c.name,
                &c.kind,
                "Setpoint",
                &unit,
                min,
                max,
                init,
                ControlTarget::PidSetpoint { comp: c.name.clone() },
                false,
            );
        }
    }

    // 3. Gas dynamics & IC engine controls
    if let Some(g) = gas {
        for c in &project.components {
            let p = P { comp: c, project, case };
            match c.kind.as_str() {
                "gas_ecu" => {
                    if let Some(e) = g.net.ecus.iter().find(|e| e.comp == c.name) {
                        let (init, min, max) = fn_live_bounds(&e.pedal, t_end, 0.0, 100.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Accelerator pedal",
                            "%",
                            min,
                            max,
                            init,
                            ControlTarget::Gas { comp: c.name.clone(), key: "pedal".into() },
                            false,
                        );
                    }
                }
                "gas_throttle" => {
                    if let Some(FlowKind::Throttle(th)) = g.net.flows.iter().find(|f| f.comp == c.name).map(|f| &f.kind)
                    {
                        if let Some(pos) = &th.pos {
                            let (init, min, max) = fn_live_bounds(pos, t_end, 0.0, 100.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                "Throttle position",
                                "%",
                                min,
                                max,
                                init,
                                ControlTarget::Gas { comp: c.name.clone(), key: "pos".into() },
                                false,
                            );
                        }
                    }
                }
                "gas_valve" => {
                    if let Some(FlowKind::Valve { f, cam: None, .. }) =
                        g.net.flows.iter().find(|f| f.comp == c.name).map(|f| &f.kind)
                    {
                        let (init, min, max) = fn_live_bounds(f, t_end, 0.0, 1.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Valve opening",
                            "-",
                            min,
                            max,
                            init,
                            ControlTarget::Gas { comp: c.name.clone(), key: "f".into() },
                            false,
                        );
                    }
                }
                "gas_orifice" => {
                    if let Some(FlowKind::Orifice { open, .. }) =
                        g.net.flows.iter().find(|f| f.comp == c.name).map(|f| &f.kind)
                    {
                        let (init, min, max) = fn_live_bounds(open, t_end, 0.0, 1.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Orifice opening",
                            "-",
                            min,
                            max,
                            init,
                            ControlTarget::Gas { comp: c.name.clone(), key: "open".into() },
                            false,
                        );
                    }
                }
                "gas_injector" => {
                    if let Some(FlowKind::Injector { flow, .. }) =
                        g.net.flows.iter().find(|f| f.comp == c.name).map(|f| &f.kind)
                    {
                        let (init, min, max) = fn_live_bounds(flow, t_end, 0.0, 0.1);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Injection flow",
                            "kg/s",
                            min,
                            max,
                            init,
                            ControlTarget::Gas { comp: c.name.clone(), key: "flow".into() },
                            false,
                        );
                    }
                }
                "gas_source" => {
                    if let Some(FlowKind::Source { q }) = g.net.flows.iter().find(|f| f.comp == c.name).map(|f| &f.kind)
                    {
                        let _ = p;
                        let (init, min, max) = fn_live_bounds(q, t_end, -0.1, 0.1);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Source flow",
                            "m³/s",
                            min,
                            max,
                            init,
                            ControlTarget::Gas { comp: c.name.clone(), key: "q".into() },
                            false,
                        );
                    }
                }
                _ => {}
            }
        }
    }

    // 4. Refrigeration loop controls
    if let Some(r) = refrig {
        for c in &project.components {
            let p = P { comp: c, project, case };
            match c.kind.as_str() {
                "ref_compressor" | "ref_pump" if r.has_live_input(&c.name, "rpm") => {
                    let (init, min, max) = fn_live_bounds(&p.func("rpm"), t_end, 0.0, 6000.0);
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        if c.kind == "ref_pump" { "Feed pump speed" } else { "Compressor speed" },
                        "rpm",
                        min,
                        max,
                        init,
                        ControlTarget::Refrig { comp: c.name.clone(), key: "rpm".into() },
                        false,
                    );
                }
                "ref_valve" if r.has_live_input(&c.name, "opening") => {
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Valve opening",
                        "-",
                        0.0,
                        5.0,
                        1.0,
                        ControlTarget::Refrig { comp: c.name.clone(), key: "opening".into() },
                        false,
                    );
                }
                "ref_evaporator" | "ref_condenser" if r.has_live_input(&c.name, "fan") => {
                    let (init, min, max) = fn_live_bounds(&p.func("fan"), t_end, 0.0, 1.0);
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Fan speed",
                        "-",
                        min,
                        max,
                        init,
                        ControlTarget::Refrig { comp: c.name.clone(), key: "fan".into() },
                        false,
                    );
                }
                _ => {}
            }
        }
    }

    // 5. Lumped thermal network controls
    if let Some(th) = thermal {
        for c in &project.components {
            let p = P { comp: c, project, case };
            match c.kind.as_str() {
                "th_heat_source" if th.has_live_input(&c.name, "P") => {
                    let (init, min, max) = fn_live_bounds(&p.func("P"), t_end, -1000.0, 1000.0);
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Heat flow",
                        "W",
                        min,
                        max,
                        init,
                        ControlTarget::Thermal { comp: c.name.clone(), key: "P".into() },
                        false,
                    );
                }
                "th_flow" if th.has_live_input(&c.name, "speed") => {
                    let (init, min, max) = fn_live_bounds(&p.func("speed"), t_end, 0.0, 1.0);
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Pump / fan speed",
                        "-",
                        min,
                        max,
                        init,
                        ControlTarget::Thermal { comp: c.name.clone(), key: "speed".into() },
                        false,
                    );
                }
                "th_temperature" if th.has_live_input(&c.name, "T") => {
                    let (init, min, max) = fn_live_bounds(&p.func("T"), t_end, 200.0, 500.0);
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Temperature",
                        "K",
                        min,
                        max,
                        init,
                        ControlTarget::Thermal { comp: c.name.clone(), key: "T".into() },
                        false,
                    );
                }
                "th_convection" if th.has_live_input(&c.name, "h") => {
                    let h0 = p.num("h").unwrap_or(10.0);
                    let (init, min, max) = scale_live_bounds(h0, h0, h0, 0.0, 500.0);
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Convection h",
                        "W/(m²·K)",
                        min,
                        max,
                        init,
                        ControlTarget::Thermal { comp: c.name.clone(), key: "h".into() },
                        false,
                    );
                }
                _ => {}
            }
        }
    }

    // 6. Electrical sources, open-loop converters, standalone machine loads & PV panels
    if let Some(rt) = circuit {
        for c in &project.components {
            let p = P { comp: c, project, case };
            match c.kind.as_str() {
                "el_vsource" => {
                    if let Some(CircuitKind::V(s)) = rt.circuit.elems.iter().find(|e| e.comp == c.name).map(|e| &e.kind)
                    {
                        let (init, min, max) = wave_live_bounds(&s.wave, t_end, -100.0, 100.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Voltage",
                            "V",
                            min,
                            max,
                            init,
                            ControlTarget::CircuitSource { comp: c.name.clone() },
                            false,
                        );
                    }
                }
                "el_isource" => {
                    if let Some(CircuitKind::I(s)) = rt.circuit.elems.iter().find(|e| e.comp == c.name).map(|e| &e.kind)
                    {
                        let (init, min, max) = wave_live_bounds(&s.wave, t_end, -10.0, 10.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Current",
                            "A",
                            min,
                            max,
                            init,
                            ControlTarget::CircuitSource { comp: c.name.clone() },
                            false,
                        );
                    }
                }
                "el_pwm" => {
                    if rt.circuit.elems.iter().any(|e| e.comp == c.name) {
                        let (init, min, max) = fn_live_bounds(&p.func("duty"), t_end, 0.0, 1.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "PWM duty",
                            "-",
                            min,
                            max,
                            init,
                            ControlTarget::CircuitPwmDuty { comp: c.name.clone() },
                            false,
                        );
                    }
                }
                "el_half_bridge" => {
                    if rt.conv_legs.contains_key(&c.name) {
                        let (init, min, max) = fn_live_bounds(&p.func("duty"), t_end, 0.0, 1.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Duty ratio",
                            "-",
                            min,
                            max,
                            init,
                            ControlTarget::CircuitConv { comp: c.name.clone(), field: "duty".into() },
                            false,
                        );
                    }
                }
                "el_hbridge" => {
                    if let Some(leg_ids) = rt.conv_legs.get(&c.name) {
                        let is_phase = leg_ids.first().is_some_and(|&li| rt.circuit.legs[li].phase_fn.is_some());
                        if is_phase {
                            let (init, min, max) = fn_live_bounds(&p.func("shift"), t_end, -180.0, 180.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                "Phase shift",
                                "deg",
                                min,
                                max,
                                init,
                                ControlTarget::CircuitConv { comp: c.name.clone(), field: "shift".into() },
                                false,
                            );
                        } else {
                            let (init, min, max) = fn_live_bounds(&p.func("duty"), t_end, 0.0, 1.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                "Duty ratio",
                                "-",
                                min,
                                max,
                                init,
                                ControlTarget::CircuitConv { comp: c.name.clone(), field: "duty".into() },
                                false,
                            );
                        }
                    }
                }
                "el_inverter3" => {
                    if rt.conv_legs.contains_key(&c.name) {
                        let f0 = p.num("f_out").unwrap_or(50.0);
                        let (init, min, max) = scale_live_bounds(f0, f0, f0, -200.0, 200.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Output frequency",
                            "Hz",
                            min,
                            max,
                            init,
                            ControlTarget::CircuitConv { comp: c.name.clone(), field: "f_out".into() },
                            false,
                        );
                        let m0 = p.num("m").unwrap_or(0.8).clamp(0.0, 1.15);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Modulation index",
                            "-",
                            0.0,
                            1.15,
                            m0,
                            ControlTarget::CircuitConv { comp: c.name.clone(), field: "m".into() },
                            false,
                        );
                    }
                }
                "el_pmsm" | "el_induction" | "el_dc_motor" | "el_voice_coil" => {
                    if let Some(elem) = rt.circuit.elems.iter().find(|e| e.comp == c.name) {
                        let mech_load = match &elem.kind {
                            CircuitKind::Pmsm(m) if !m.mech.ext => Some((&m.mech.load, "Load torque", "N·m")),
                            CircuitKind::Im(m) if !m.mech.ext => Some((&m.mech.load, "Load torque", "N·m")),
                            CircuitKind::Dcm(m) if !m.mech.ext => Some((
                                &m.mech.load,
                                if m.linear { "External force" } else { "Load torque" },
                                if m.linear { "N" } else { "N·m" },
                            )),
                            _ => None,
                        };
                        if let Some((load, lbl, unit)) = mech_load {
                            let (init, min, max) = fn_live_bounds(load, t_end, -50.0, 50.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                lbl,
                                unit,
                                min,
                                max,
                                init,
                                ControlTarget::CircuitLoad { comp: c.name.clone() },
                                false,
                            );
                        }
                    }
                }
                "el_pv" => {
                    if let Some(CircuitKind::Pv(pv)) =
                        rt.circuit.elems.iter().find(|e| e.comp == c.name).map(|e| &e.kind)
                    {
                        let (init, min, max) = fn_live_bounds(&pv.irr, t_end, 0.0, 1200.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Irradiance",
                            "W/m²",
                            min,
                            max,
                            init,
                            ControlTarget::CircuitLoad { comp: c.name.clone() },
                            false,
                        );
                    }
                }
                _ => {}
            }
        }
    }

    // 7. Valvetrain speed-function drives
    if let Some(vt) = valvetrain {
        for c in project.components.iter().filter(|c| matches!(c.kind.as_str(), "vt_cam" | "vt_actuator")) {
            if vt.has_live_rpm(&c.name) {
                let p = P { comp: c, project, case };
                let (init, min, max) = fn_live_bounds(&p.func("rpm"), t_end, 0.0, 8000.0);
                cx.push_live_control(
                    c.id,
                    &c.name,
                    &c.kind,
                    "Speed",
                    "rpm",
                    min,
                    max,
                    init,
                    ControlTarget::Valvetrain { comp: c.name.clone() },
                    false,
                );
            }
        }
    }

    // 8. CFD domain / rotor / inlet controls
    if let Some(cfd) = cfd {
        for c in &project.components {
            let p = P { comp: c, project, case };
            match c.kind.as_str() {
                "cfd_domain" if cfd.has_live_input(&c.name, "u_inf") => {
                    let (init, min, max) = fn_live_bounds(&p.func("u_inf"), t_end, 0.0, 50.0);
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Free-stream speed",
                        "m/s",
                        min,
                        max,
                        init,
                        ControlTarget::Cfd { comp: c.name.clone(), key: "u_inf".into() },
                        false,
                    );
                }
                "cfd_rotor" if cfd.has_live_input(&c.name, "rpm") => {
                    let (init, min, max) = fn_live_bounds(&p.func("rpm"), t_end, -6000.0, 6000.0);
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Rotor speed",
                        "rpm",
                        min,
                        max,
                        init,
                        ControlTarget::Cfd { comp: c.name.clone(), key: "rpm".into() },
                        false,
                    );
                }
                "cfd_inlet" if cfd.has_live_input(&c.name, "flow") => {
                    let (init, min, max) = fn_live_bounds(&p.func("flow"), t_end, 0.0, 1.0);
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Inlet flow",
                        "kg/s",
                        min,
                        max,
                        init,
                        ControlTarget::Cfd { comp: c.name.clone(), key: "flow".into() },
                        false,
                    );
                }
                _ => {}
            }
        }
    }

    // 9. SPH emitter & heated immersed-body wall temperature controls
    if let Some(sph) = sph {
        for c in &project.components {
            let p = P { comp: c, project, case };
            match c.kind.as_str() {
                "sph_inlet" => {
                    if sph.has_live_input(&c.name, "speed") {
                        let (init, min, max) = fn_live_bounds(&p.func("speed"), t_end, 0.0, 20.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Jet speed",
                            "m/s",
                            min,
                            max,
                            init,
                            ControlTarget::Sph { comp: c.name.clone(), key: "speed".into() },
                            false,
                        );
                    }
                    if sph.has_live_input(&c.name, "T") {
                        let (init, min, max) = fn_live_bounds(&p.func("T"), t_end, 250.0, 500.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Inflow temperature",
                            "K",
                            min,
                            max,
                            init,
                            ControlTarget::Sph { comp: c.name.clone(), key: "T".into() },
                            false,
                        );
                    }
                }
                "sph_body" if sph.has_live_input(&c.name, "T_wall") => {
                    let (init, min, max) = fn_live_bounds(&p.func("T_wall"), t_end, 250.0, 600.0);
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Wall temperature",
                        "K",
                        min,
                        max,
                        init,
                        ControlTarget::Sph { comp: c.name.clone(), key: "T_wall".into() },
                        false,
                    );
                }
                _ => {}
            }
        }
    }
}
