//! Component icons: electrical circuits and drives, heat transfer, gas dynamics and chemistry.
//!
//! One icon per component kind, named like the kind. Electrical parts use IEC schematic symbols
//! drawn horizontally (resistor = box); gas parts use thermodynamic-cycle symbols.

use super::pen::{Icon, P, Pen};

/// Declares `ALL` and `BY_KIND` from one list of kinds (each kind has an icon of the same name).
macro_rules! kinds {
    ($($k:literal),* $(,)?) => {
        /// Every icon of this module (icon gallery and tests).
        pub const ALL: &[Icon] = &[$(Icon($k)),*];
        /// Icon of each component kind of this module.
        pub const BY_KIND: &[(&str, Icon)] = &[$(($k, Icon($k))),*];
    };
}

kinds! {
    // electrical
    "el_ground", "el_resistor", "el_capacitor", "el_inductor", "el_coupled_inductors", "el_transformer",
    "el_ideal_transformer", "el_vsource", "el_isource", "el_pwm", "el_vcvs", "el_vccs", "el_ccvs", "el_cccs",
    "el_diode", "el_switch", "el_mosfet", "el_igbt", "el_nmos", "el_pmos", "el_npn", "el_pnp",
    "el_opamp", "el_comparator", "el_schmitt", "el_gate", "el_dff", "el_dlatch", "el_clock", "el_pattern", "el_adc", "el_dac",
    "el_saturable_inductor", "el_solenoid", "el_piezo",
    "el_half_bridge", "el_hbridge", "el_inverter3",
    "el_pmsm", "el_induction", "el_dc_motor", "el_foc", "el_vhz", "el_dc_ctrl", "el_afe_ctrl", "el_dab_ctrl",
    "el_voltmeter", "el_ammeter", "el_zprobe",
    "el_thermostat", "el_battery", "el_peltier", "el_voice_coil", "ctl_pid", "el_pv",
    // magnetics
    "mag_ground", "mag_mmf", "mag_reluctance", "mag_core", "mag_pm", "mag_flux_probe",
    "mag_domain_2d", "mag_domain_axi", "mag_domain_3d", "mag_winding", "mag_magnet", "mag_motion_link", "mag_field_probe",
    // heat transfer
    "th_mass", "th_temperature", "th_heat_source", "th_reaction", "th_conduction", "th_convection", "th_radiation", "th_flow", "th_heat_pipe", "th_pump",
    // gas dynamics and engines
    "gas_setup", "gas_ambient", "gas_volume", "gas_combustor", "gas_cylinder", "gas_rotary_rotor", "gas_pipe", "gas_duct",
    "gas_orifice", "gas_valve", "gas_nozzle", "gas_rocket_nozzle", "gas_compressor", "gas_turbine", "gas_injector", "gas_source",
    "gas_helmholtz", "gas_quarter_wave", "gas_muffler", "gas_throttle", "gas_fuel_injector", "gas_spark_plug",
    "gas_ecu", "gas_mic",
    // chemistry
    "chem_equilibrium", "chem_properties", "chem_transport", "chem_ignition", "chem_flame", "chem_reactor",
    // computational fluid dynamics
    "cfd_domain", "cfd_body", "cfd_rotor", "wind_rotor", "cfd_probe", "cfd_inlet", "cfd_liquid", "cfd_particles",
    "sph_domain", "sph_liquid", "sph_body", "sph_inlet", "sph_probe",
    // refrigeration and heat pumps
    "ref_compressor", "ref_pump", "ref_turbine", "ref_condenser", "ref_evaporator", "ref_valve", "ref_receiver", "ref_accumulator", "ref_ihx",
    // liquid hydraulic and coolant networks
    "hyd_setup", "hyd_pipe", "hyd_junction", "hyd_pump", "hyd_turbine", "hyd_valve_2way", "hyd_valve_3way", "hyd_valve_4way", "hyd_thermostat",
    "hyd_cold_plate", "hyd_hx", "hyd_tank", "hyd_ambient", "hyd_orifice", "hyd_check_valve", "hyd_relief_valve", "hyd_cylinder", "hyd_plunger", "hyd_injector",
    // control blocks, life monitors, duct acoustics, later physics
    "ctl_sensor",
    "ctl_rom",
    "ctl_wasm",
    "ctl_onnx",
    "rom_thermal",
    "rom_shaft",
    "ctl_actuator",
    "ctl_gain",
    "ctl_sum",
    "ctl_math",
    "ctl_filter",
    "ctl_state_space",
    "ctl_fmu",
    "ctl_delay",
    "ctl_rate_limit",
    "ctl_saturate",
    "ctl_relay",
    "ctl_switch",
    "ctl_mux",
    "ctl_lut1d",
    "ctl_lut2d",
    "ctl_lut3d",
    "ctl_state_machine",
    "ctl_pid_gs",
    "ctl_dq0",
    "ctl_pll",
    "ctl_grid_fault",
    "ctl_wireless_tx",
    "ctl_wireless_rx",
    "ctl_ik",
    "ctl_diff_ik",
    "ctl_osc",
    "ctl_lidar_localize",
    "ctl_vision_measure",
    "ctl_plc",
    "weld_process",
    "am_lpbf",
    "am_quench",
    "heat_source_moving",
    "ctl_life_fatigue",
    "ctl_life_solder",
    "ctl_life_bondwire",
    "ctl_life_aging",
    "ctl_life_bearing",
    "rotor_dynamics",
    "ctl_life_battery",
    "ctl_life_alt",
    "ctl_life_power_module",
    "ctl_life_semiconductor",
    "ctl_life_capacitor",
    "ctl_life_creep",
    "ctl_life_crack",
    "ctl_life_gear",
    "ctl_life_wear",
    "ctl_life_mission",
    "duct_pipe",
    "duct_chamber",
    "duct_transition",
    "duct_stub",
    "duct_helmholtz",
    "duct_perforated",
    "duct_end",
    "duct_source",
    "rayl_radiator",
    "pde_field_2d",
    "fvm_flow_2d",
    "fvm_twofluid_2d",
    "solid_elastic_2d",
    "solid_contact_2d",
    "solid_crack_2d",
    "solid_cohesive_2d",
    "solid_rve",
    "solid_drape",
    "solid_cure",
    "th_s2s_enclosure",
    "th_pcm",
    "th_pcm_slab",
    "th_moist_coil",
    "th_delphi",
    // valvetrains
    "vt_cam", "vt_tappet", "vt_pushrod", "vt_rocker", "vt_desmo", "vt_hydraulic", "vt_valve", "vt_spring", "vt_actuator",
    // electrochemistry, aftertreatment, DAC, MHD, RF, topology optimization, soft mechanics
    "echem_p2d_cell", "echem_fuel_cell", "echem_catalyst_brick", "echem_dac_sorbent",
    "mhd_blanket_duct", "th_point_kinetics",
    "rf_waveguide_2d",
    "rf_cavity_3d",
    "rf_fdtd_3d",
    "rf_em_2d",
    "rf_antenna",
    "rf_tline",
    "rf_microwave_heating",
    "topopt_simp_2d",
    "topopt_ipm_motor",
    "topopt_implicit_housing",
    "topopt_fluid_cht",
    "topopt_solid_adv",
    "topopt_solid_3d",
    "topopt_wave",
    "soft_pneumatic_actuator", "soft_nitinol_stent",
}

/// Small box with a diagonal blade: one power switch of a converter leg.
fn switch_box(p: &mut Pen, cx: f32, cy: f32, s: f32) {
    let h = s * 0.5;
    p.rect(cx - h, cy - h, cx + h, cy + h, 0.8);
    p.line([cx - h + 1.6, cy + h - 1.6], [cx + h - 1.6, cy - h + 1.6]);
}

/// Motor body: circle with an M drawn as strokes, shifted up by `dy` and squeezed to height `h`.
fn motor_m(p: &mut Pen, dy: f32, h: f32) {
    let (t, b) = (12.0 + dy - h * 0.5, 12.0 + dy + h * 0.5);
    p.circle([12.0, 12.0], 9.0);
    p.poly(&[[8.0, b], [8.0, t], [12.0, t + h * 0.6], [16.0, t], [16.0, b]]);
}

/// Meter body: circle with a letter drawn as strokes by the caller.
fn meter(p: &mut Pen) {
    p.circle([12.0, 12.0], 9.0);
}

/// Controller block: rounded rectangle, the caller draws the motif inside.
fn block(p: &mut Pen) {
    p.rect(3.0, 4.0, 21.0, 20.0, 2.5);
}

/// Closed flame outline centred on (cx, cy) with height `h`.
fn flame(p: &mut Pen, cx: f32, cy: f32, h: f32) {
    let q = |x: f32, y: f32| -> P { [cx + x * h, cy + y * h] };
    p.bezier(q(0.1, -0.5), q(0.1, -0.3), q(0.4, -0.1), q(0.4, 0.2));
    p.bezier(q(0.4, 0.2), q(0.4, 0.4), q(0.22, 0.5), q(0.0, 0.5));
    p.bezier(q(0.0, 0.5), q(-0.22, 0.5), q(-0.4, 0.4), q(-0.4, 0.2));
    p.bezier(q(-0.4, 0.2), q(-0.4, 0.0), q(-0.3, -0.14), q(-0.22, -0.3));
    p.bezier(q(-0.22, -0.3), q(-0.12, -0.2), q(-0.06, -0.25), q(0.1, -0.5));
}

/// Open circular arrow: arc from `a0` to `a1` (clockwise if `a1 > a0`) with a head at the end.
fn circ_arrow(p: &mut Pen, c: P, r: f32, a0: f32, a1: f32, head: f32) {
    p.arc(c, r, a0, a1);
    let a = a1.to_radians();
    let dir = if a1 >= a0 { a1 + 90.0 } else { a1 - 90.0 };
    p.head([c[0] + r * a.cos(), c[1] + r * a.sin()], dir, head);
}

/// Line between two circles of radius `r` centred on `a` and `b` (a bond).
fn bond(p: &mut Pen, a: P, b: P, r: f32) {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l = (dx * dx + dy * dy).sqrt();
    let (ux, uy) = (dx / l, dy / l);
    p.line([a[0] + ux * r, a[1] + uy * r], [b[0] - ux * r, b[1] - uy * r]);
}

/// Draws icon `name` if this module owns it.
pub fn draw(name: &str, p: &mut Pen) -> bool {
    match name {
        // ---------------------------------------------------------------- electrical
        "el_ground" => {
            p.line([12.0, 4.0], [12.0, 11.0]);
            p.line([4.5, 11.0], [19.5, 11.0]);
            p.line([7.5, 15.5], [16.5, 15.5]);
            p.line([10.5, 20.0], [13.5, 20.0]);
        }
        "el_resistor" => {
            p.line([2.5, 12.0], [5.5, 12.0]);
            p.rect(5.5, 8.0, 18.5, 16.0, 0.5);
            p.line([18.5, 12.0], [21.5, 12.0]);
        }
        "el_capacitor" => {
            p.line([2.5, 12.0], [10.0, 12.0]);
            p.line([10.0, 5.5], [10.0, 18.5]);
            p.line([14.0, 5.5], [14.0, 18.5]);
            p.line([14.0, 12.0], [21.5, 12.0]);
        }
        "el_inductor" => {
            p.line([2.5, 14.0], [4.5, 14.0]);
            for cx in [7.0, 12.0, 17.0] {
                p.arc([cx, 14.0], 2.5, 180.0, 360.0);
            }
            p.line([19.5, 14.0], [21.5, 14.0]);
        }
        "el_coupled_inductors" | "el_transformer" => {
            let (lx, rx) = if name == "el_transformer" { (7.0, 17.0) } else { (8.0, 16.0) };
            for cy in [6.67, 12.0, 17.33] {
                p.arc([lx, cy], 2.67, 90.0, 270.0);
                p.arc([rx, cy], 2.67, -90.0, 90.0);
            }
            if name == "el_transformer" {
                p.line([10.6, 4.0], [10.6, 20.0]);
                p.line([13.4, 4.0], [13.4, 20.0]);
            } else {
                p.dot([11.0, 5.0], 1.2);
                p.dot([13.0, 5.0], 1.2);
            }
        }
        "el_ideal_transformer" => {
            p.circle([8.5, 12.0], 6.0);
            p.circle([15.5, 12.0], 6.0);
        }
        "el_vsource" => {
            p.circle([12.0, 12.0], 7.0);
            p.line([2.5, 12.0], [5.0, 12.0]);
            p.line([19.0, 12.0], [21.5, 12.0]);
            p.line([7.4, 12.0], [10.6, 12.0]);
            p.line([9.0, 10.4], [9.0, 13.6]);
            p.line([13.4, 12.0], [16.6, 12.0]);
        }
        "el_isource" => {
            p.circle([12.0, 12.0], 7.0);
            p.line([2.5, 12.0], [5.0, 12.0]);
            p.line([19.0, 12.0], [21.5, 12.0]);
            p.arrow([8.0, 12.0], [16.0, 12.0], 3.0);
        }
        "el_pwm" => {
            p.circle([12.0, 12.0], 7.5);
            p.line([2.5, 12.0], [4.5, 12.0]);
            p.line([19.5, 12.0], [21.5, 12.0]);
            p.poly(&[[7.8, 14.5], [7.8, 9.5], [11.0, 9.5], [11.0, 14.5], [14.2, 14.5], [14.2, 9.5], [16.2, 9.5]]);
        }
        "el_vcvs" | "el_vccs" | "el_ccvs" | "el_cccs" => {
            let (vin, vout) = (matches!(name, "el_vcvs" | "el_vccs"), matches!(name, "el_vcvs" | "el_ccvs"));
            let (cx, cy, r) = (14.5, 12.0, 7.5);
            p.closed(&[[cx, cy - r], [cx + r, cy], [cx, cy + r], [cx - r, cy]]);
            if vout {
                p.line([cx - 1.7, 9.2], [cx + 1.7, 9.2]);
                p.line([cx, 7.5], [cx, 10.9]);
                p.line([cx - 1.7, 15.2], [cx + 1.7, 15.2]);
            } else {
                p.arrow([cx, 16.5], [cx, 7.8], 2.6);
            }
            if vin {
                p.dot([3.8, 8.0], 1.3);
                p.dot([3.8, 16.0], 1.3);
            } else {
                p.arrow([2.5, 12.0], [6.8, 12.0], 2.2);
            }
        }
        "el_diode" => {
            p.line([2.5, 12.0], [7.0, 12.0]);
            p.closed(&[[7.0, 6.0], [7.0, 18.0], [16.0, 12.0]]);
            p.line([16.0, 6.0], [16.0, 18.0]);
            p.line([16.0, 12.0], [21.5, 12.0]);
        }
        "el_switch" => {
            p.line([2.5, 16.0], [6.5, 16.0]);
            p.line([6.5, 16.0], [16.5, 7.5]);
            p.line([17.5, 16.0], [21.5, 16.0]);
            p.dot([6.5, 16.0], 1.3);
            p.dot([17.5, 16.0], 1.3);
        }
        "el_mosfet" => {
            p.line([2.5, 12.0], [7.0, 12.0]);
            p.line([7.0, 6.5], [7.0, 17.5]);
            p.line([10.5, 6.5], [10.5, 17.5]);
            p.poly(&[[10.5, 8.0], [18.0, 8.0], [18.0, 3.0]]);
            p.poly(&[[10.5, 16.0], [18.0, 16.0], [18.0, 21.0]]);
            p.head([10.5, 16.0], 180.0, 3.0);
        }
        "el_igbt" => {
            p.line([2.5, 12.0], [6.5, 12.0]);
            p.line([6.5, 6.5], [6.5, 17.5]);
            p.line([10.0, 6.5], [10.0, 17.5]);
            p.poly(&[[10.0, 9.5], [17.5, 5.0], [17.5, 3.0]]);
            p.poly(&[[10.0, 14.5], [17.5, 19.0], [17.5, 21.0]]);
            p.head([14.5, 17.2], 31.0, 2.8);
        }
        "el_nmos" | "el_pmos" => {
            // 4-pin MOSFET: gate bar, channel bar, D/S leads, bulk terminal with arrow
            p.line([2.0, 12.0], [6.0, 12.0]);
            p.line([6.0, 6.5], [6.0, 17.5]);
            p.line([10.0, 6.0], [10.0, 18.0]);
            p.poly(&[[10.0, 7.0], [17.5, 7.0], [17.5, 3.0]]);
            p.poly(&[[10.0, 17.0], [17.5, 17.0], [17.5, 21.0]]);
            p.line([10.0, 12.0], [21.5, 12.0]);
            if name == "el_nmos" {
                p.head([12.5, 12.0], 180.0, 3.0);
            } else {
                p.head([17.5, 12.0], 0.0, 3.0);
            }
        }
        "el_npn" | "el_pnp" => {
            // 3-pin BJT: base bar, angled collector & emitter with arrow
            p.line([2.5, 12.0], [8.5, 12.0]);
            p.line([8.5, 6.0], [8.5, 18.0]);
            p.poly(&[[8.5, 9.5], [17.0, 4.5], [17.0, 2.5]]);
            p.poly(&[[8.5, 14.5], [17.0, 19.5], [17.0, 21.5]]);
            if name == "el_npn" {
                p.head([15.2, 18.4], 30.0, 2.8);
            } else {
                p.head([10.5, 15.7], 210.0, 2.8);
            }
        }
        "el_opamp" => {
            p.closed(&[[5.0, 4.0], [20.0, 12.0], [5.0, 20.0]]);
            p.line([2.0, 8.5], [5.0, 8.5]);
            p.line([2.0, 15.5], [5.0, 15.5]);
            p.line([20.0, 12.0], [22.0, 12.0]);
            // + and -
            p.line([7.2, 9.0], [9.8, 9.0]);
            p.line([8.5, 7.7], [8.5, 10.3]);
            p.line([7.2, 15.0], [9.8, 15.0]);
        }
        "el_comparator" => {
            p.closed(&[[5.0, 4.0], [19.5, 12.0], [5.0, 20.0]]);
            p.line([2.0, 8.5], [5.0, 8.5]);
            p.line([2.0, 15.5], [5.0, 15.5]);
            p.line([19.5, 12.0], [22.0, 12.0]);
            p.poly(&[[8.0, 10.0], [12.0, 12.0], [8.0, 14.0]]);
        }
        "el_schmitt" => {
            p.closed(&[[4.5, 4.5], [18.5, 12.0], [4.5, 19.5]]);
            p.line([2.0, 12.0], [4.5, 12.0]);
            p.circle([20.0, 12.0], 1.5);
            // hysteresis loop inside
            p.poly(&[[7.0, 14.0], [10.0, 14.0], [10.0, 10.0], [12.0, 10.0]]);
            p.poly(&[[10.0, 14.0], [11.8, 14.0], [11.8, 10.0], [14.0, 10.0]]);
        }
        "el_gate" => {
            // IEEE AND/NAND gate outline with 2 inputs, output bubble
            p.line([2.0, 8.5], [5.5, 8.5]);
            p.line([2.0, 15.5], [5.5, 15.5]);
            p.poly(&[[5.5, 5.5], [11.5, 5.5]]);
            p.arc([11.5, 12.0], 6.5, -90.0, 90.0);
            p.poly(&[[11.5, 18.5], [5.5, 18.5], [5.5, 5.5]]);
            p.circle([19.2, 12.0], 1.2);
            p.line([20.4, 12.0], [22.0, 12.0]);
        }
        "el_dff" => {
            p.rect(5.5, 4.0, 18.5, 20.0, 1.5);
            p.line([2.5, 8.0], [5.5, 8.0]);
            p.line([2.5, 16.0], [5.5, 16.0]);
            p.poly(&[[5.5, 13.8], [8.5, 16.0], [5.5, 18.2]]);
            p.line([18.5, 8.0], [21.5, 8.0]);
            p.line([18.5, 16.0], [21.5, 16.0]);
        }
        "el_dlatch" => {
            p.rect(5.5, 4.0, 18.5, 20.0, 1.5);
            p.line([2.5, 8.0], [5.5, 8.0]);
            p.line([2.5, 16.0], [5.5, 16.0]);
            p.line([18.5, 8.0], [21.5, 8.0]);
            p.line([18.5, 16.0], [21.5, 16.0]);
            p.dot([12.0, 12.0], 2.0);
        }
        "el_clock" => {
            p.rect(3.5, 4.5, 20.5, 19.5, 3.0);
            p.poly(&[
                [6.0, 15.0],
                [9.0, 15.0],
                [9.0, 9.0],
                [13.0, 9.0],
                [13.0, 15.0],
                [17.0, 15.0],
                [17.0, 9.0],
                [18.5, 9.0],
            ]);
        }
        "el_pattern" => {
            p.rect(3.5, 4.0, 18.5, 20.0, 2.0);
            for y in [7.5, 12.0, 16.5] {
                p.line([18.5, y], [21.5, y]);
            }
            p.poly(&[[6.5, 9.5], [9.0, 9.5], [9.0, 7.0], [12.5, 7.0], [12.5, 9.5], [15.5, 9.5]]);
            p.poly(&[[6.5, 15.5], [11.0, 15.5], [11.0, 13.0], [15.5, 13.0]]);
        }
        "el_adc" | "el_dac" => {
            if name == "el_adc" {
                p.closed(&[[4.0, 5.0], [16.0, 5.0], [20.5, 12.0], [16.0, 19.0], [4.0, 19.0]]);
                p.wave(6.0, 12.5, 12.0, 2.5, 1.0);
                p.line([14.0, 9.5], [14.0, 14.5]);
            } else {
                p.closed(&[[20.0, 5.0], [8.0, 5.0], [3.5, 12.0], [8.0, 19.0], [20.0, 19.0]]);
                p.line([9.5, 9.5], [9.5, 14.5]);
                p.wave(11.5, 18.0, 12.0, 2.5, 1.0);
            }
        }
        "el_saturable_inductor" => {
            p.line([2.5, 15.5], [4.5, 15.5]);
            for cx in [7.0, 12.0, 17.0] {
                p.arc([cx, 15.5], 2.5, 180.0, 360.0);
            }
            p.line([19.5, 15.5], [21.5, 15.5]);
            p.line([5.0, 9.5], [19.0, 9.5]);
            p.line([5.0, 6.5], [19.0, 6.5]);
            p.thin(|p| p.bezier([7.0, 6.0], [10.0, 2.5], [14.0, 6.0], [17.0, 2.5]));
        }
        "el_solenoid" => {
            p.rect(4.5, 6.0, 14.0, 18.0, 1.5);
            p.line([2.0, 9.0], [4.5, 9.0]);
            p.line([2.0, 15.0], [4.5, 15.0]);
            p.rect(10.5, 9.5, 19.0, 14.5, 1.0);
            p.arrow([15.5, 12.0], [21.5, 12.0], 2.5);
        }
        "el_half_bridge" => {
            switch_box(p, 9.5, 6.5, 7.0);
            switch_box(p, 9.5, 17.5, 7.0);
            p.line([9.5, 10.0], [9.5, 14.0]);
            p.line([9.5, 12.0], [21.5, 12.0]);
            p.dot([9.5, 12.0], 1.3);
        }
        "el_hbridge" => {
            for (x, y) in [(6.5, 6.5), (17.5, 6.5), (6.5, 17.5), (17.5, 17.5)] {
                switch_box(p, x, y, 7.0);
            }
            p.line([6.5, 10.0], [6.5, 14.0]);
            p.line([17.5, 10.0], [17.5, 14.0]);
            p.line([6.5, 12.0], [17.5, 12.0]);
        }
        "el_inverter3" => {
            p.rect(3.0, 4.5, 21.0, 19.5, 2.0);
            p.line([3.0, 19.5], [21.0, 4.5]);
            p.line([6.0, 8.5], [10.0, 8.5]);
            p.wave(13.5, 19.0, 15.5, 1.6, 1.0);
        }
        "el_pmsm" => {
            motor_m(p, -2.2, 6.0);
            p.dot([12.0, 16.6], 1.5);
        }
        "el_induction" => {
            motor_m(p, -2.2, 6.0);
            p.wave(8.5, 15.5, 16.6, 1.4, 1.0);
        }
        "el_dc_motor" => {
            motor_m(p, -2.2, 6.0);
            p.line([8.5, 16.6], [15.5, 16.6]);
        }
        "el_foc" => {
            block(p);
            circ_arrow(p, [12.0, 12.0], 3.6, 150.0, 420.0, 2.6);
        }
        "el_vhz" => {
            block(p);
            p.poly(&[[6.5, 16.0], [11.0, 8.5], [17.5, 8.5]]);
        }
        "el_dc_ctrl" => {
            block(p);
            p.arrow([6.5, 9.0], [17.5, 9.0], 2.4);
            p.arrow([14.5, 15.5], [8.5, 15.5], 2.4);
            p.line([14.5, 9.0], [14.5, 15.5]);
        }
        "el_afe_ctrl" => {
            block(p);
            p.wave(5.5, 11.0, 12.0, 2.4, 1.0);
            p.arrow([13.0, 12.0], [18.5, 12.0], 2.4);
        }
        "el_dab_ctrl" => {
            block(p);
            p.poly(&[[6.0, 10.5], [9.0, 10.5], [9.0, 7.5], [14.0, 7.5], [14.0, 10.5], [18.0, 10.5]]);
            p.poly(&[[6.0, 16.5], [11.0, 16.5], [11.0, 13.5], [16.0, 13.5], [16.0, 16.5], [18.0, 16.5]]);
        }
        "el_thermostat" => {
            // switch contact with a thermometer bulb beneath it
            p.line([2.5, 9.0], [6.5, 9.0]);
            p.line([6.5, 9.0], [16.0, 4.0]);
            p.line([17.5, 9.0], [21.5, 9.0]);
            p.dot([6.5, 9.0], 1.3);
            p.dot([17.5, 9.0], 1.3);
            p.line([12.0, 10.5], [12.0, 16.0]);
            p.dot([12.0, 18.5], 2.4);
        }
        "el_battery" => {
            // two cells: long (+) and short (−) plates
            p.line([2.5, 12.0], [7.0, 12.0]);
            p.line([7.0, 5.0], [7.0, 19.0]);
            p.line([10.0, 8.5], [10.0, 15.5]);
            p.line([14.0, 5.0], [14.0, 19.0]);
            p.line([17.0, 8.5], [17.0, 15.5]);
            p.line([17.0, 12.0], [21.5, 12.0]);
        }
        "el_peltier" => {
            // cold and hot plates with the pellets between them, heat pumped upward
            p.line([4.0, 6.0], [20.0, 6.0]);
            p.line([4.0, 18.0], [20.0, 18.0]);
            for x in [6.5, 17.5] {
                p.rect(x - 1.5, 8.5, x + 1.5, 15.5, 0.3);
            }
            p.arrow([12.0, 16.0], [12.0, 8.0], 2.4);
        }
        "el_voice_coil" => {
            // loudspeaker: magnet / coil box and cone
            p.rect(4.0, 9.0, 9.0, 15.0, 0.5);
            p.closed(&[[9.0, 9.0], [18.0, 4.0], [18.0, 20.0], [9.0, 15.0]]);
            p.line([21.0, 9.5], [21.0, 14.5]);
        }
        "el_pv" => {
            // tilted panel with cell grid under a sun
            p.closed(&[[4.0, 19.0], [16.0, 19.0], [20.0, 11.0], [8.0, 11.0]]);
            p.line([10.0, 19.0], [14.0, 11.0]);
            p.line([6.0, 15.0], [18.0, 15.0]);
            p.dot([6.0, 5.5], 2.2);
            p.line([9.0, 5.5], [11.0, 5.5]);
            p.line([6.0, 8.5], [6.0, 10.0]);
        }
        "ctl_pid" => {
            // controller block with a step response settling on its setpoint
            block(p);
            p.line([6.0, 9.0], [18.0, 9.0]);
            p.bezier([6.0, 17.0], [9.0, 4.0], [11.0, 11.0], [18.0, 9.2]);
        }
        "el_voltmeter" => {
            meter(p);
            p.poly(&[[8.0, 8.0], [12.0, 16.5], [16.0, 8.0]]);
        }
        "el_ammeter" => {
            meter(p);
            p.poly(&[[8.0, 16.5], [12.0, 7.5], [16.0, 16.5]]);
            p.line([9.8, 13.6], [14.2, 13.6]);
        }
        "el_zprobe" => {
            meter(p);
            p.poly(&[[8.2, 8.2], [15.8, 8.2], [8.2, 15.8], [15.8, 15.8]]);
        }

        // ---------------------------------------------------------------- heat transfer
        "th_heat_pipe" => {
            // sealed tube: evaporator heat in, condenser heat out
            p.rect(3.0, 9.5, 21.0, 14.5, 2.5);
            p.line([7.0, 12.0], [17.0, 12.0]);
            p.arrow([6.0, 20.0], [6.0, 15.5], 2.0);
            p.arrow([18.0, 8.5], [18.0, 4.0], 2.0);
        }
        "th_pump" => {
            // pump symbol: circle with a triangle pointing in the flow direction, inlet stub, outlet arrow, drive shaft
            p.circle([11.0, 11.5], 6.0);
            p.closed(&[[8.8, 8.2], [8.8, 14.8], [14.0, 11.5]]);
            p.line([2.0, 11.5], [5.0, 11.5]);
            p.arrow([17.0, 11.5], [22.0, 11.5], 2.2);
            p.line([11.0, 17.5], [11.0, 21.5]);
        }
        "th_mass" => {
            p.rect(4.0, 5.5, 20.0, 18.5, 2.5);
            p.dot([12.0, 12.0], 2.4);
        }
        "th_temperature" => return super::comp_mech::draw("thermometer_bc", p),
        "th_heat_source" => return super::views::draw("heat_source", p),
        "th_reaction" => {
            // flame over a flask
            p.bezier([12.0, 3.0], [6.0, 8.5], [7.5, 13.0], [12.0, 14.0]);
            p.bezier([12.0, 3.0], [18.0, 8.5], [16.5, 13.0], [12.0, 14.0]);
            p.bezier([12.0, 8.0], [10.0, 10.5], [10.5, 12.5], [12.0, 13.0]);
            p.line([7.0, 20.5], [17.0, 20.5]);
            p.line([9.0, 17.0], [7.0, 20.5]);
            p.line([15.0, 17.0], [17.0, 20.5]);
            p.line([9.0, 17.0], [15.0, 17.0]);
        }
        "th_conduction" => {
            p.rect(8.5, 5.0, 15.5, 19.0, 0.5);
            p.arrow([2.5, 12.0], [21.5, 12.0], 3.2);
        }
        "th_convection" => {
            p.line([3.0, 20.5], [21.0, 20.5]);
            circ_arrow(p, [12.0, 11.0], 6.0, -50.0, 255.0, 3.0);
        }
        "th_radiation" => {
            p.line([3.0, 4.5], [3.0, 19.5]);
            for y in [8.0, 16.0] {
                p.wave(6.0, 16.0, y, 1.5, 1.5);
                p.arrow([16.0, y], [21.5, y], 3.0);
            }
        }
        "th_flow" => {
            p.bezier([12.0, 2.5], [13.5, 5.0], [16.5, 8.0], [16.5, 11.5]);
            p.arc([12.0, 11.5], 4.5, 0.0, 180.0);
            p.bezier([7.5, 11.5], [7.5, 8.0], [10.5, 5.0], [12.0, 2.5]);
            p.arrow([3.0, 19.5], [21.0, 19.5], 3.2);
        }

        // ---------------------------------------------------------------- gas dynamics and engines
        "gas_setup" => {
            let (a, b, c) = ([12.0, 5.5], [5.5, 17.5], [18.5, 17.5]);
            bond(p, a, b, 2.9);
            bond(p, a, c, 2.9);
            bond(p, b, c, 2.9);
            for q in [a, b, c] {
                p.circle(q, 2.4);
            }
        }
        "gas_ambient" => {
            p.arc([7.0, 14.0], 3.5, 90.0, 270.0);
            p.arc([11.5, 10.5], 4.5, 180.0, 360.0);
            p.arc([16.0, 14.0], 3.5, 270.0, 450.0);
            p.line([7.0, 17.5], [16.0, 17.5]);
        }
        "gas_volume" => {
            p.rect(6.0, 5.5, 18.0, 18.5, 5.0);
            p.line([2.5, 12.0], [6.0, 12.0]);
            p.line([18.0, 12.0], [21.5, 12.0]);
        }
        "gas_combustor" => {
            p.rect(3.0, 5.0, 21.0, 19.0, 4.0);
            flame(p, 12.0, 12.0, 9.0);
        }
        "gas_cylinder" => return super::views::draw("engine", p),
        "gas_rotary_rotor" => {
            // 2-lobe epitrochoid housing oval + orbiting Reuleaux rotor triangle
            p.circle([12.0, 12.0], 3.0);
            p.closed(&[
                [4.0, 7.5],
                [12.0, 4.5],
                [20.0, 7.5],
                [21.5, 12.0],
                [20.0, 16.5],
                [12.0, 19.5],
                [4.0, 16.5],
                [2.5, 12.0],
            ]);
            p.closed(&[[7.5, 8.5], [17.0, 12.0], [7.5, 15.5]]);
        }
        "gas_pipe" => {
            p.line([2.5, 6.5], [21.5, 6.5]);
            p.line([2.5, 17.5], [21.5, 17.5]);
            p.arrow([6.0, 12.0], [18.0, 12.0], 3.2);
        }
        "gas_duct" => {
            p.poly(&[[2.5, 5.0], [18.0, 5.0], [18.0, 21.5]]);
            p.poly(&[[2.5, 12.0], [11.0, 12.0], [11.0, 21.5]]);
        }
        "gas_orifice" => {
            p.line([2.5, 5.0], [21.5, 5.0]);
            p.line([2.5, 19.0], [21.5, 19.0]);
            p.line([12.0, 5.0], [12.0, 9.5]);
            p.line([12.0, 14.5], [12.0, 19.0]);
        }
        "gas_valve" => {
            p.closed(&[[4.0, 8.0], [12.0, 14.0], [4.0, 20.0]]);
            p.closed(&[[20.0, 8.0], [12.0, 14.0], [20.0, 20.0]]);
            p.line([12.0, 14.0], [12.0, 5.0]);
            p.line([8.5, 4.0], [15.5, 4.0]);
        }
        "gas_throttle" => {
            p.line([2.5, 4.5], [21.5, 4.5]);
            p.line([2.5, 19.5], [21.5, 19.5]);
            p.line([8.5, 17.0], [15.5, 7.0]);
            p.circle([12.0, 12.0], 1.5);
        }
        "gas_nozzle" => {
            p.poly(&[[3.0, 4.5], [10.0, 9.5], [21.0, 3.5]]);
            p.poly(&[[3.0, 19.5], [10.0, 14.5], [21.0, 20.5]]);
        }
        "gas_rocket_nozzle" => {
            // chamber, throat and a curved bell
            p.poly(&[[2.5, 5.0], [6.0, 5.0], [9.0, 9.5], [10.5, 10.0], [13.0, 8.5], [17.0, 5.5], [21.5, 3.0]]);
            p.poly(&[[2.5, 19.0], [6.0, 19.0], [9.0, 14.5], [10.5, 14.0], [13.0, 15.5], [17.0, 18.5], [21.5, 21.0]]);
        }
        "gas_compressor" => {
            p.closed(&[[5.0, 4.0], [19.0, 9.0], [19.0, 15.0], [5.0, 20.0]]);
            p.line([2.5, 12.0], [5.0, 12.0]);
            p.line([19.0, 12.0], [21.5, 12.0]);
        }
        "gas_turbine" => {
            p.closed(&[[5.0, 9.0], [19.0, 4.0], [19.0, 20.0], [5.0, 15.0]]);
            p.line([2.5, 12.0], [5.0, 12.0]);
            p.line([19.0, 12.0], [21.5, 12.0]);
        }
        "gas_injector" => {
            p.circle([8.0, 12.0], 5.0);
            p.arrow([13.0, 12.0], [21.5, 12.0], 3.2);
        }
        "gas_source" => return super::ui::draw("phys_acoustics", p),
        "gas_helmholtz" => {
            p.line([2.5, 3.0], [21.5, 3.0]);
            p.line([2.5, 8.0], [10.0, 8.0]);
            p.line([14.0, 8.0], [21.5, 8.0]);
            p.line([10.0, 8.0], [10.0, 10.9]);
            p.line([14.0, 8.0], [14.0, 10.9]);
            p.arc([12.0, 16.0], 5.5, -68.6, 248.6);
        }
        "gas_quarter_wave" => {
            p.line([2.5, 3.0], [21.5, 3.0]);
            p.line([2.5, 8.0], [10.0, 8.0]);
            p.line([14.0, 8.0], [21.5, 8.0]);
            p.poly(&[[10.0, 8.0], [10.0, 21.0], [14.0, 21.0], [14.0, 8.0]]);
        }
        "gas_muffler" => {
            p.poly(&[[2.5, 9.5], [6.5, 9.5], [6.5, 4.5], [17.5, 4.5], [17.5, 9.5], [21.5, 9.5]]);
            p.poly(&[[2.5, 14.5], [6.5, 14.5], [6.5, 19.5], [17.5, 19.5], [17.5, 14.5], [21.5, 14.5]]);
        }
        "gas_fuel_injector" => {
            p.rect(8.5, 2.5, 15.5, 9.5, 1.0);
            p.poly(&[[10.0, 9.5], [10.0, 12.5], [12.0, 14.5], [14.0, 12.5], [14.0, 9.5]]);
            p.line([12.0, 17.0], [7.0, 21.5]);
            p.line([12.0, 17.0], [12.0, 21.5]);
            p.line([12.0, 17.0], [17.0, 21.5]);
        }
        "gas_spark_plug" => {
            p.line([12.0, 2.5], [12.0, 4.5]);
            p.rect(9.5, 4.5, 14.5, 11.5, 1.0);
            p.rect(8.0, 11.5, 16.0, 15.5, 0.5);
            p.line([12.0, 15.5], [12.0, 18.0]);
            p.line([7.0, 21.0], [9.5, 19.5]);
            p.line([17.0, 21.0], [14.5, 19.5]);
            p.line([12.0, 21.5], [12.0, 20.0]);
        }
        "gas_ecu" => {
            p.rect(6.5, 6.5, 17.5, 17.5, 1.5);
            for t in [9.5, 14.5] {
                p.line([2.5, t], [6.5, t]);
                p.line([17.5, t], [21.5, t]);
                p.line([t, 2.5], [t, 6.5]);
                p.line([t, 17.5], [t, 21.5]);
            }
        }
        "gas_mic" => return super::comp_mech::draw("microphone", p),

        // ---------------------------------------------------------------- chemistry
        "chem_equilibrium" => {
            p.line([4.0, 8.5], [20.0, 8.5]);
            p.poly(&[[16.5, 5.0], [20.0, 8.5]]);
            p.line([4.0, 15.5], [20.0, 15.5]);
            p.poly(&[[7.5, 19.0], [4.0, 15.5]]);
        }
        "chem_properties" => {
            p.poly(&[[9.5, 3.5], [9.5, 9.5], [4.0, 19.5], [20.0, 19.5], [14.5, 9.5], [14.5, 3.5]]);
            p.line([8.0, 3.5], [16.0, 3.5]);
            p.line([7.2, 15.0], [16.8, 15.0]);
        }
        "chem_transport" => {
            p.dot([4.5, 18.0], 1.5);
            p.poly(&[[4.5, 18.0], [8.5, 9.5], [12.5, 15.5], [18.0, 7.5]]);
            p.head([18.0, 7.5], -53.0, 3.2);
        }
        // ignition delay: a timer with a spark (a plain bolt would read as the electric physics icon)
        "chem_ignition" => {
            p.circle([10.5, 13.5], 7.0);
            p.line([10.5, 13.5], [10.5, 9.5]);
            p.line([10.5, 13.5], [13.3, 15.2]);
            p.line([8.5, 4.0], [12.5, 4.0]);
            for (a, b) in [([18.5, 6.0], [21.0, 3.5]), ([19.5, 8.5], [22.0, 8.5]), ([16.0, 5.0], [16.0, 2.0])] {
                p.line(a, b);
            }
        }
        "chem_flame" => {
            flame(p, 12.0, 10.5, 15.0);
            p.line([5.5, 20.5], [18.5, 20.5]);
        }
        "chem_reactor" => {
            p.rect(5.0, 6.5, 19.0, 20.5, 3.0);
            p.line([12.0, 2.5], [12.0, 15.0]);
            p.line([8.5, 15.0], [15.5, 15.0]);
        }

        // ---------------------------------------------------------------- computational fluid dynamics
        "cfd_domain" => {
            p.rect(2.5, 4.0, 21.5, 20.0, 1.0);
            p.thin(|p| {
                for x in [7.25, 12.0, 16.75] {
                    p.line([x, 4.0], [x, 20.0]);
                }
                for y in [8.0, 12.0, 16.0] {
                    p.line([2.5, y], [21.5, y]);
                }
            });
        }
        "cfd_body" => {
            p.ellipse([13.5, 12.0], 5.0, 3.5);
            p.wave(2.0, 8.0, 7.0, 0.8, 1.0);
            p.wave(2.0, 8.0, 17.0, 0.8, 1.0);
            p.bezier([18.5, 12.0], [20.0, 9.5], [21.0, 14.5], [22.0, 12.0]);
        }
        "wind_rotor" => {
            // tower, hub and three blades
            p.circle([12.0, 9.0], 1.8);
            for k in 0..3 {
                let a = (90.0 + 120.0 * k as f32).to_radians();
                let at = |r: f32, t: f32| {
                    [12.0 + r * a.cos() - t * a.sin(), 9.0 - r * a.sin() - t * a.cos()]
                };
                p.bezier(at(1.8, 0.0), at(3.5, 2.2), at(6.0, 1.2), at(7.5, 0.0));
                p.line(at(7.5, 0.0), at(1.8, 0.0));
            }
            p.line([11.4, 13.0], [10.8, 21.5]);
            p.line([12.6, 13.0], [13.2, 21.5]);
            p.line([8.5, 21.5], [15.5, 21.5]);
        }
        "cfd_rotor" => {
            p.circle([12.0, 12.0], 2.0);
            p.bezier([12.0, 10.0], [9.0, 2.0], [14.0, 1.5], [14.5, 5.0]);
            p.line([14.5, 5.0], [12.8, 10.2]);
            p.bezier([12.0, 14.0], [15.0, 22.0], [10.0, 22.5], [9.5, 19.0]);
            p.line([9.5, 19.0], [11.2, 13.8]);
        }
        "cfd_probe" => return super::comp_mech::draw("point_probe", p),
        "cfd_inlet" => {
            // wall with an opening, and the jet entering the box through it
            p.line([8.0, 2.5], [8.0, 8.0]);
            p.line([8.0, 16.0], [8.0, 21.5]);
            p.arrow([2.5, 12.0], [14.5, 12.0], 3.2);
            p.line([11.0, 8.5], [20.5, 5.5]);
            p.line([11.0, 15.5], [20.5, 18.5]);
        }
        "cfd_liquid" => {
            // tank/region with a wavy VOF free surface and subtle liquid lines below
            p.rect(3.0, 4.0, 21.0, 20.0, 1.5);
            p.wave(3.0, 21.0, 11.0, 1.5, 2.0);
            p.thin(|p| {
                p.line([5.5, 15.0], [18.5, 15.0]);
                p.line([7.0, 17.8], [17.0, 17.8]);
            });
        }
        "cfd_particles" => {
            // Lagrangian point particles with short motion trails
            for (x, y) in [(10.0, 6.5), (17.5, 12.0), (11.5, 17.5)] {
                p.dot([x, y], 1.9);
                p.thin(|p| p.line([x - 6.5, y], [x - 2.8, y]));
            }
        }
        "sph_domain" => {
            // open-top tank with wavy liquid surface and SPH particles inside
            p.poly(&[[3.0, 5.0], [3.0, 20.0], [21.0, 20.0], [21.0, 5.0]]);
            p.wave(3.0, 21.0, 10.5, 1.4, 1.5);
            for x in [7.5, 12.0, 16.5] {
                p.dot([x, 15.8], 1.5);
            }
        }
        "sph_liquid" => {
            p.rect(3.0, 4.0, 21.0, 20.0, 1.5);
            p.wave(3.0, 21.0, 10.0, 1.4, 1.5);
            for x in [7.5, 12.0, 16.5] {
                p.dot([x, 15.5], 1.5);
            }
        }
        "sph_body" => {
            p.ellipse([13.0, 12.5], 4.8, 3.4);
            p.dot([5.0, 8.0], 1.2);
            p.dot([6.0, 13.0], 1.2);
            p.dot([5.2, 17.5], 1.2);
            p.dot([19.8, 9.0], 1.2);
            p.dot([20.2, 15.5], 1.2);
        }
        "sph_inlet" => {
            p.line([7.5, 3.0], [7.5, 8.5]);
            p.line([7.5, 15.5], [7.5, 21.0]);
            p.arrow([2.5, 12.0], [13.0, 12.0], 2.8);
            p.dot([16.0, 10.0], 1.2);
            p.dot([18.5, 12.0], 1.3);
            p.dot([16.2, 14.2], 1.2);
            p.dot([20.5, 14.8], 1.1);
        }
        "sph_probe" => return super::comp_mech::draw("point_probe", p),

        // ---------------------------------------------------------------- refrigeration (ISO 1219-style cycle symbols)
        "ref_compressor" => {
            // circle with the two lines converging towards the discharge
            p.circle([12.0, 12.0], 8.0);
            p.line([5.5, 7.3], [19.5, 10.0]);
            p.line([5.5, 16.7], [19.5, 14.0]);
        }
        "ref_turbine" => {
            // circle with the two lines diverging towards the exhaust (expansion)
            p.circle([12.0, 12.0], 8.0);
            p.line([5.5, 10.0], [19.5, 7.3]);
            p.line([5.5, 14.0], [19.5, 16.7]);
        }
        "ref_pump" => {
            // circle with the discharge triangle (liquid feed pump)
            p.circle([12.0, 12.0], 8.0);
            p.closed(&[[7.0, 16.5], [12.0, 5.5], [17.0, 16.5]]);
        }
        "ref_condenser" | "ref_evaporator" => {
            if name == "ref_condenser" {
                p.rect(3.0, 8.0, 21.0, 20.5, 1.5);
                p.zigzag([3.0, 14.25], [21.0, 14.25], 5, 3.2);
                p.arrow([12.0, 7.5], [12.0, 2.0], 2.4);
            } else {
                p.rect(3.0, 3.5, 21.0, 16.0, 1.5);
                p.zigzag([3.0, 9.75], [21.0, 9.75], 5, 3.2);
                p.arrow([12.0, 22.0], [12.0, 16.5], 2.4);
            }
        }
        "ref_valve" => {
            // two-way valve (bow tie) with the thermostatic bulb line
            p.closed(&[[3.0, 8.0], [12.0, 12.0], [3.0, 16.0]]);
            p.closed(&[[21.0, 8.0], [12.0, 12.0], [21.0, 16.0]]);
            p.line([12.0, 12.0], [12.0, 5.0]);
            p.circle([12.0, 3.5], 1.5);
        }
        "ref_receiver" => {
            p.rect(7.0, 3.0, 17.0, 21.0, 4.0);
            p.thin(|p| p.wave(7.5, 16.5, 13.0, 0.7, 1.5));
            p.line([3.0, 6.0], [7.0, 6.0]);
            p.line([17.0, 18.0], [21.0, 18.0]);
        }
        "ref_accumulator" => {
            p.rect(7.0, 3.0, 17.0, 21.0, 4.0);
            p.thin(|p| p.wave(7.5, 16.5, 17.0, 0.7, 1.5));
            p.poly(&[[3.0, 6.0], [10.0, 6.0], [10.0, 14.0]]);
            p.poly(&[[14.0, 8.0], [14.0, 6.0], [21.0, 6.0]]);
        }
        "ref_ihx" => {
            p.rect(3.0, 6.0, 21.0, 18.0, 1.5);
            p.arrow([5.0, 10.0], [19.0, 10.0], 2.2);
            p.arrow([19.0, 14.0], [5.0, 14.0], 2.2);
        }

        // ---------------------------------------------------------------- liquid hydraulic and coolant networks
        "hyd_setup" => {
            // gauge: dial with a needle
            p.circle([12.0, 13.0], 8.5);
            p.line([12.0, 13.0], [17.0, 8.0]);
            p.dot([12.0, 13.0], 1.2);
            p.thin(|p| p.arc([12.0, 13.0], 6.0, 200.0, 340.0));
        }
        "hyd_pipe" => {
            // pipe walls with the flow arrow
            p.line([2.0, 7.0], [22.0, 7.0]);
            p.line([2.0, 17.0], [22.0, 17.0]);
            p.arrow([5.0, 12.0], [19.0, 12.0], 2.4);
        }
        "hyd_junction" => {
            p.line([2.0, 12.0], [22.0, 12.0]);
            p.line([12.0, 12.0], [12.0, 22.0]);
            p.dot([12.0, 12.0], 2.2);
        }
        "hyd_pump" => {
            // circle with the discharge triangle and the outlet branch (ISO 1219 pump)
            p.circle([12.0, 13.0], 8.0);
            p.line([12.0, 5.0], [20.0, 3.0]);
            p.line([20.0, 3.0], [22.0, 3.0]);
            p.closed(&[[7.0, 17.5], [12.0, 6.5], [17.0, 17.5]]);
        }
        "hyd_turbine" => {
            // casing circle with a runner of three blades and the inlet / outlet stubs
            p.circle([12.0, 12.0], 8.0);
            p.line([2.0, 12.0], [4.0, 12.0]);
            p.line([20.0, 12.0], [22.0, 12.0]);
            p.line([12.0, 12.0], [12.0, 5.5]);
            p.line([12.0, 12.0], [17.6, 15.2]);
            p.line([12.0, 12.0], [6.4, 15.2]);
            p.dot([12.0, 12.0], 1.6);
        }
        "hyd_valve_2way" => {
            p.closed(&[[3.0, 7.0], [12.0, 12.0], [3.0, 17.0]]);
            p.closed(&[[21.0, 7.0], [12.0, 12.0], [21.0, 17.0]]);
            p.line([12.0, 12.0], [12.0, 4.0]);
            p.line([8.0, 4.0], [16.0, 4.0]);
        }
        "hyd_valve_3way" => {
            p.line([2.0, 12.0], [10.0, 12.0]);
            p.closed(&[[10.0, 8.0], [10.0, 16.0], [16.0, 12.0]]);
            p.line([16.0, 12.0], [22.0, 6.0]);
            p.line([16.0, 12.0], [22.0, 18.0]);
            p.line([12.0, 4.0], [12.0, 8.0]);
        }
        "hyd_valve_4way" => {
            p.rect(4.0, 6.0, 20.0, 18.0, 1.0);
            p.line([9.0, 6.0], [9.0, 18.0]);
            p.line([15.0, 6.0], [15.0, 18.0]);
            p.arrow([4.5, 16.0], [8.5, 8.0], 2.0);
            p.arrow([15.5, 8.0], [19.5, 16.0], 2.0);
        }
        "hyd_thermostat" => {
            // two-way valve with a wax-element bulb
            p.closed(&[[3.0, 10.0], [12.0, 14.0], [3.0, 18.0]]);
            p.closed(&[[21.0, 10.0], [12.0, 14.0], [21.0, 18.0]]);
            p.line([12.0, 14.0], [12.0, 8.0]);
            p.circle([12.0, 5.5], 2.5);
        }
        "hyd_cold_plate" => {
            // plate with a serpentine channel
            p.rect(3.0, 4.0, 21.0, 20.0, 1.5);
            p.poly(&[[3.0, 8.0], [17.0, 8.0], [17.0, 12.0], [7.0, 12.0], [7.0, 16.0], [21.0, 16.0]]);
        }
        "hyd_hx" => {
            p.rect(3.0, 5.0, 21.0, 19.0, 1.5);
            p.arrow([5.0, 9.0], [19.0, 9.0], 2.2);
            p.arrow([19.0, 15.0], [5.0, 15.0], 2.2);
        }
        "hyd_tank" => {
            // open tank with the free surface
            p.poly(&[[5.0, 3.0], [5.0, 20.0], [19.0, 20.0], [19.0, 3.0]]);
            p.thin(|p| p.wave(5.5, 18.5, 10.0, 0.7, 1.5));
            p.line([2.0, 17.0], [5.0, 17.0]);
        }
        "hyd_ambient" => {
            // ground-like reference of the line: fixed pressure and temperature
            p.line([12.0, 3.0], [12.0, 12.0]);
            p.line([5.0, 12.0], [19.0, 12.0]);
            p.line([7.5, 16.0], [16.5, 16.0]);
            p.line([10.0, 20.0], [14.0, 20.0]);
        }
        "hyd_orifice" => {
            p.line([2.0, 12.0], [8.0, 12.0]);
            p.line([16.0, 12.0], [22.0, 12.0]);
            p.line([8.0, 4.0], [8.0, 9.5]);
            p.line([8.0, 14.5], [8.0, 20.0]);
            p.line([16.0, 4.0], [16.0, 9.5]);
            p.line([16.0, 14.5], [16.0, 20.0]);
        }
        "hyd_check_valve" => {
            // ball seated against the flow
            p.line([2.0, 12.0], [22.0, 12.0]);
            p.circle([11.0, 12.0], 3.5);
            p.poly(&[[15.5, 6.0], [15.5, 18.0]]);
            p.line([15.5, 6.0], [18.5, 6.0]);
            p.line([15.5, 18.0], [18.5, 18.0]);
        }
        "hyd_relief_valve" => {
            // square with the offset arrow and the spring
            p.rect(6.0, 8.0, 18.0, 20.0, 0.5);
            p.arrow([12.0, 19.0], [12.0, 9.0], 2.4);
            p.line([12.0, 3.0], [12.0, 8.0]);
            p.thin(|p| p.zigzag([21.0, 8.0], [21.0, 20.0], 4, 1.4));
            p.line([2.0, 14.0], [6.0, 14.0]);
        }
        "hyd_cylinder" => {
            p.rect(3.0, 7.0, 15.0, 17.0, 0.5);
            p.line([15.0, 12.0], [22.0, 12.0]);
            p.line([9.0, 7.0], [9.0, 17.0]);
            p.thin(|p| p.line([9.0, 12.0], [15.0, 12.0]));
        }
        "hyd_plunger" => {
            // barrel with the plunger, the cam below
            p.rect(7.0, 2.5, 17.0, 12.5, 0.5);
            p.rect(9.5, 8.0, 14.5, 16.5, 0.3);
            p.circle([12.0, 19.0], 2.5);
            p.line([2.5, 5.5], [7.0, 5.5]);
            p.line([17.0, 5.5], [21.5, 5.5]);
        }
        "hyd_injector" => {
            // nozzle body tapering to the tip, needle, spray
            p.poly(&[[8.0, 2.5], [8.0, 13.0], [12.0, 18.0], [16.0, 13.0], [16.0, 2.5]]);
            p.thin(|p| p.line([12.0, 4.5], [12.0, 16.0]));
            p.thin(|p| {
                p.line([12.0, 18.0], [9.0, 22.0]);
                p.line([12.0, 18.0], [15.0, 22.0]);
            });
        }
        "el_piezo" => {
            // piezoelectric crystal between electrode plates
            p.line([2.0, 12.0], [6.5, 12.0]);
            p.line([6.5, 6.0], [6.5, 18.0]);
            p.rect(9.5, 4.5, 14.5, 19.5, 0.5);
            p.line([17.5, 6.0], [17.5, 18.0]);
            p.line([17.5, 12.0], [22.0, 12.0]);
        }

        // ---------------------------------------------------------------- valvetrains
        "vt_cam" => {
            // egg-shaped lobe on its shaft
            p.closed(&[[12.0, 3.0], [17.5, 7.5], [19.0, 13.5], [15.5, 19.5], [9.0, 20.5], [5.0, 15.5], [6.0, 8.5]]);
            p.dot([12.0, 14.0], 1.3);
        }
        "vt_tappet" => {
            // bucket tappet with its stem
            p.poly(&[[5.0, 4.0], [5.0, 14.0], [19.0, 14.0], [19.0, 4.0]]);
            p.line([12.0, 14.0], [12.0, 21.0]);
            p.line([5.0, 4.0], [19.0, 4.0]);
        }
        "vt_pushrod" => {
            p.line([12.0, 6.0], [12.0, 18.0]);
            p.circle([12.0, 4.5], 1.8);
            p.circle([12.0, 19.5], 1.8);
        }
        "vt_rocker" => {
            // arm on its pivot, the two ends moving
            p.line([3.0, 15.0], [21.0, 9.0]);
            p.circle([10.0, 12.5], 2.0);
            p.arrow([3.0, 6.0], [3.0, 13.0], 2.2);
            p.arrow([21.0, 18.0], [21.0, 11.0], 2.2);
        }
        "vt_desmo" => {
            // closing arm: the cam pushes one end down, the other end pulls the valve down
            p.line([4.0, 12.0], [20.0, 12.0]);
            p.circle([12.0, 12.0], 2.0);
            p.arrow([5.0, 3.5], [5.0, 10.5], 2.2);
            p.arrow([19.0, 3.5], [19.0, 10.5], 2.2);
            p.line([19.0, 12.0], [19.0, 20.0]);
        }
        "vt_hydraulic" => {
            p.rect(6.0, 8.0, 18.0, 21.0, 2.0);
            p.line([9.0, 8.0], [15.0, 8.0]);
            p.line([12.0, 8.0], [12.0, 2.5]);
            p.thin(|p| p.wave(7.0, 17.0, 16.0, 0.8, 1.5));
        }
        "vt_valve" => {
            // poppet valve: stem, head and seat
            p.line([12.0, 2.5], [12.0, 14.0]);
            p.closed(&[[5.0, 14.0], [19.0, 14.0], [16.0, 18.5], [8.0, 18.5]]);
            p.line([3.0, 21.0], [8.0, 21.0]);
            p.line([16.0, 21.0], [21.0, 21.0]);
        }
        "vt_spring" => {
            p.zigzag([12.0, 3.0], [12.0, 21.0], 6, 3.5);
        }
        "vt_actuator" => {
            // double-acting piston with its rod
            p.rect(6.0, 3.0, 18.0, 15.0, 1.5);
            p.line([6.0, 9.0], [18.0, 9.0]);
            p.line([12.0, 15.0], [12.0, 21.0]);
            p.line([8.0, 21.0], [16.0, 21.0]);
        }

        // ---------------------------------------------------------------- magnetics
        "mag_ground" => {
            p.line([12.0, 3.5], [12.0, 10.5]);
            p.line([4.5, 10.5], [19.5, 10.5]);
            p.line([7.5, 14.5], [16.5, 14.5]);
            p.line([10.5, 18.5], [13.5, 18.5]);
            p.dot([12.0, 4.0], 1.3);
        }
        "mag_mmf" => {
            p.circle([12.0, 12.0], 7.0);
            p.line([2.0, 12.0], [5.0, 12.0]);
            p.line([19.0, 12.0], [22.0, 12.0]);
            p.arc([9.5, 12.0], 2.5, 180.0, 360.0);
            p.arc([14.5, 12.0], 2.5, 180.0, 360.0);
        }
        "mag_reluctance" => {
            p.line([2.5, 12.0], [7.5, 12.0]);
            p.line([16.5, 12.0], [21.5, 12.0]);
            p.rect(7.5, 7.0, 10.5, 17.0, 0.5);
            p.rect(13.5, 7.0, 16.5, 17.0, 0.5);
        }
        "mag_core" => {
            p.line([2.5, 12.0], [5.5, 12.0]);
            p.line([18.5, 12.0], [21.5, 12.0]);
            p.rect(5.5, 6.0, 18.5, 18.0, 1.5);
            // B-H hysteresis curve inside
            p.bezier([8.0, 16.0], [11.0, 16.0], [11.0, 8.0], [16.0, 8.0]);
            p.bezier([8.0, 16.0], [13.0, 16.0], [13.0, 8.0], [16.0, 8.0]);
        }
        "mag_pm" => {
            p.line([2.5, 12.0], [5.5, 12.0]);
            p.line([18.5, 12.0], [21.5, 12.0]);
            p.rect(5.5, 7.0, 18.5, 17.0, 1.5);
            p.line([12.0, 7.0], [12.0, 17.0]);
            p.arrow([7.5, 12.0], [16.5, 12.0], 2.6);
        }
        "mag_flux_probe" => {
            p.circle([12.0, 12.0], 7.0);
            p.line([2.0, 12.0], [5.0, 12.0]);
            p.line([19.0, 12.0], [22.0, 12.0]);
            p.line([12.0, 6.5], [12.0, 17.5]);
            p.circle([12.0, 12.0], 3.2);
        }
        "mag_domain_2d" => {
            p.rect(3.0, 4.0, 21.0, 20.0, 1.5);
            p.poly(&[[3.0, 19.0], [12.0, 5.0], [21.0, 19.0]]);
            p.bezier([5.0, 14.0], [10.0, 9.0], [14.0, 9.0], [19.0, 14.0]);
        }
        "mag_domain_axi" => {
            p.thin(|p| p.line([4.5, 3.0], [4.5, 21.0]));
            p.rect(7.5, 5.0, 20.0, 19.0, 1.5);
            p.bezier([9.5, 16.0], [13.5, 9.0], [16.5, 9.0], [18.5, 16.0]);
        }
        "mag_domain_3d" => {
            super::ui::draw("cube", p);
            p.arrow([8.0, 10.0], [16.5, 14.5], 2.5);
        }
        "mag_winding" => {
            p.circle([12.0, 12.0], 7.5);
            p.circle([12.0, 12.0], 3.5);
            p.dot([12.0, 12.0], 1.3);
        }
        "mag_magnet" => {
            p.rect(5.0, 6.0, 19.0, 18.0, 2.0);
            p.line([12.0, 6.0], [12.0, 18.0]);
            p.arrow([7.0, 12.0], [17.0, 12.0], 2.8);
        }
        "mag_motion_link" => {
            p.arrow([4.0, 8.5], [20.0, 8.5], 3.0);
            p.arrow([20.0, 15.5], [4.0, 15.5], 3.0);
        }
        "mag_field_probe" => return super::comp_mech::draw("point_probe", p),
        _ => return draw_ext(name, p),
    }
    true
}

/// Icons of control blocks, life monitors, 1D duct acoustics and later physics families
/// (field solver, finite volume flow, radiation enclosure, phase change, compact thermal models).
fn draw_ext(name: &str, p: &mut Pen) -> bool {
    match name {
        // ---------------------------------------------------------------- control blocks
        "ctl_rom" => {
            // reduced-order block: large state-space block projected into a compact one
            p.rect(2.5, 4.0, 10.5, 20.0, 1.5);
            p.thin(|p| {
                p.line([10.5, 6.5], [15.5, 9.5]);
                p.line([10.5, 17.5], [15.5, 14.5]);
            });
            p.rect(15.5, 8.5, 21.5, 15.5, 1.2);
            p.dot([6.5, 9.5], 1.4);
            p.dot([6.5, 14.5], 1.4);
        }
        "ctl_wasm" => {
            // module block with a W-shaped trace
            p.rect(3.5, 3.5, 20.5, 20.5, 2.0);
            p.poly(&[[6.5, 8.5], [9.0, 16.5], [12.0, 10.0], [15.0, 16.5], [17.5, 8.5]]);
        }
        "ctl_onnx" => {
            // 3-node / 2-layer neural network inside a control block frame
            p.rect(2.5, 3.5, 21.5, 20.5, 2.0);
            p.thin(|p| {
                p.line([7.5, 8.5], [16.5, 12.0]);
                p.line([7.5, 15.5], [16.5, 12.0]);
            });
            p.dot([7.5, 8.5], 1.8);
            p.dot([7.5, 15.5], 1.8);
            p.dot([16.5, 12.0], 1.8);
        }
        "rom_thermal" => {
            // thermometer feeding a reduced model block
            p.rect(11.5, 5.0, 21.0, 19.0, 1.5);
            p.poly(&[[13.5, 12.0], [15.5, 9.0], [17.0, 15.0], [19.0, 12.0]]);
            p.line([3.0, 12.0], [6.0, 12.0]);
            p.circle([8.0, 16.5], 2.2);
            p.poly(&[[8.0, 14.3], [8.0, 6.0]]);
            p.line([6.0, 12.0], [10.0, 12.0]);
        }
        "rom_shaft" => {
            // shaft with a disc load and the reduced-model bracket on it
            p.line([2.5, 12.0], [21.5, 12.0]);
            p.ellipse([9.0, 12.0], 2.2, 6.0);
            p.poly(&[[17.0, 5.0], [14.5, 5.0], [14.5, 19.0], [17.0, 19.0]]);
            p.poly(&[[19.5, 5.0], [21.5, 5.0], [21.5, 19.0], [19.5, 19.0]]);
        }
        "ctl_sensor" => {
            // dial with needle, signal out
            p.arc([10.0, 14.0], 7.5, 180.0, 360.0);
            p.line([2.5, 14.0], [17.5, 14.0]);
            p.line([10.0, 14.0], [14.0, 8.0]);
            p.arrow([17.5, 14.0], [22.0, 14.0], 2.0);
        }
        "ctl_actuator" => {
            // drive box with a rod that extends
            p.rect(2.5, 7.0, 12.0, 17.0, 1.5);
            p.line([12.0, 12.0], [17.0, 12.0]);
            p.line([17.0, 8.5], [17.0, 15.5]);
            p.arrow([17.0, 12.0], [22.0, 12.0], 2.0);
        }
        "ctl_gain" => {
            p.closed(&[[5.5, 4.0], [5.5, 20.0], [20.5, 12.0]]);
            p.line([2.0, 12.0], [5.5, 12.0]);
        }
        "ctl_sum" => {
            p.circle([12.0, 12.0], 6.2);
            p.line([12.0, 9.0], [12.0, 15.0]);
            p.line([9.0, 12.0], [15.0, 12.0]);
            p.line([2.0, 12.0], [5.8, 12.0]);
            p.arrow([18.2, 12.0], [22.0, 12.0], 2.0);
        }
        "ctl_math" => {
            block(p);
            p.line([8.5, 8.5], [15.5, 15.5]);
            p.line([15.5, 8.5], [8.5, 15.5]);
        }
        "ctl_filter" => {
            // low-pass magnitude response
            block(p);
            p.poly(&[[6.0, 9.5], [11.0, 9.5]]);
            p.bezier([11.0, 9.5], [14.0, 9.5], [14.0, 16.0], [18.0, 16.0]);
        }
        "ctl_state_space" => {
            // matrix brackets with dots
            p.poly(&[[8.0, 4.0], [4.5, 4.0], [4.5, 20.0], [8.0, 20.0]]);
            p.poly(&[[16.0, 4.0], [19.5, 4.0], [19.5, 20.0], [16.0, 20.0]]);
            for (x, y) in [(10.0, 9.0), (14.0, 9.0), (10.0, 15.0), (14.0, 15.0)] {
                p.dot([x, y], 1.2);
            }
        }
        "ctl_fmu" => return super::ui::draw("cube", p),
        "ctl_delay" => {
            // clock face: a sample is held back in time
            p.circle([12.0, 12.0], 8.5);
            p.poly(&[[12.0, 6.5], [12.0, 12.0], [16.0, 14.0]]);
        }
        "ctl_rate_limit" => {
            // step input answered by a ramp of limited slope
            p.thin(|p| p.poly(&[[4.0, 19.0], [4.0, 6.0], [20.0, 6.0]]));
            p.poly(&[[4.0, 19.0], [17.0, 6.0]]);
        }
        "ctl_saturate" => {
            // clipped ramp
            p.poly(&[[3.5, 17.5], [8.0, 17.5], [16.0, 6.5], [20.5, 6.5]]);
            p.thin(|p| {
                p.line([3.5, 12.0], [20.5, 12.0]);
                p.line([12.0, 3.5], [12.0, 20.5]);
            });
        }
        "ctl_relay" => {
            // hysteresis loop
            p.poly(&[[3.5, 17.0], [14.0, 17.0], [14.0, 7.0], [20.5, 7.0]]);
            p.poly(&[[20.5, 7.0], [10.0, 7.0], [10.0, 17.0]]);
            p.head([14.0, 12.0], 270.0, 2.2);
            p.head([10.0, 12.0], 90.0, 2.2);
        }
        "ctl_switch" => {
            // two-way selector
            p.line([2.5, 7.0], [7.0, 7.0]);
            p.line([2.5, 17.0], [7.0, 17.0]);
            p.line([17.0, 12.0], [21.5, 12.0]);
            p.line([7.0, 17.0], [16.0, 9.0]);
            p.dot([7.0, 7.0], 1.4);
            p.dot([17.0, 12.0], 1.4);
        }
        "ctl_mux" => {
            p.closed(&[[8.0, 4.0], [16.0, 8.0], [16.0, 16.0], [8.0, 20.0]]);
            for y in [8.0, 12.0, 16.0] {
                p.line([2.5, y], [8.0, y]);
            }
            p.line([16.0, 12.0], [21.5, 12.0]);
        }
        "ctl_lut1d" => {
            // tabulated curve with sample points
            p.poly(&[[4.0, 19.0], [4.0, 4.5]]);
            p.poly(&[[4.0, 19.0], [20.0, 19.0]]);
            let pts: [[f32; 2]; 4] = [[7.0, 16.0], [11.0, 11.0], [15.0, 12.5], [19.0, 6.0]];
            p.poly(&pts);
            for q in pts {
                p.dot(q, 1.3);
            }
        }
        "ctl_lut2d" => {
            p.rect(3.5, 3.5, 20.5, 20.5, 1.5);
            p.line([3.5, 9.0], [20.5, 9.0]);
            p.line([3.5, 15.0], [20.5, 15.0]);
            p.line([9.0, 3.5], [9.0, 20.5]);
            p.line([15.0, 3.5], [15.0, 20.5]);
        }
        "ctl_lut3d" => {
            // two table layers
            p.rect(3.5, 8.5, 16.0, 20.5, 1.0);
            p.line([3.5, 14.5], [16.0, 14.5]);
            p.line([9.75, 8.5], [9.75, 20.5]);
            p.poly(&[[7.5, 8.5], [7.5, 4.5], [20.5, 4.5], [20.5, 16.5], [16.0, 16.5]]);
        }
        "ctl_state_machine" => {
            // two states with clean directional transitions
            p.circle([7.0, 7.5], 3.3);
            p.circle([17.0, 16.5], 3.3);
            p.poly(&[[10.3, 7.5], [17.0, 7.5], [17.0, 13.0]]);
            p.head([17.0, 13.0], 90.0, 2.6);
            p.poly(&[[13.7, 16.5], [7.0, 16.5], [7.0, 11.0]]);
            p.head([7.0, 11.0], 270.0, 2.6);
        }
        "ctl_pid_gs" => {
            // controller with stepped (scheduled) gain levels
            block(p);
            p.poly(&[[5.5, 17.0], [9.0, 17.0], [9.0, 13.0], [13.0, 13.0], [13.0, 9.0], [18.5, 9.0]]);
        }
        "ctl_dq0" => {
            // rotating frame axes with counter-clockwise rotation arrow
            p.arrow([12.0, 20.0], [12.0, 4.0], 2.5);
            p.arrow([4.0, 12.0], [20.0, 12.0], 2.5);
            circ_arrow(p, [12.0, 12.0], 6.5, -15.0, -70.0, 2.2);
        }
        "ctl_pll" => {
            // locked oscillator
            p.circle([12.0, 12.0], 9.0);
            p.wave(6.0, 18.0, 12.0, 3.5, 1.0);
        }
        "ctl_grid_fault" => {
            // sine that sags
            p.wave(2.5, 12.0, 12.0, 6.0, 1.0);
            p.wave(12.0, 21.5, 12.0, 2.0, 1.0);
        }
        "ctl_wireless_tx" => {
            p.line([6.0, 21.0], [6.0, 12.0]);
            p.dot([6.0, 11.0], 1.5);
            p.arc([6.0, 11.0], 5.0, -40.0, 40.0);
            p.arc([6.0, 11.0], 8.8, -40.0, 40.0);
            p.arc([6.0, 11.0], 12.6, -40.0, 40.0);
        }
        "ctl_wireless_rx" => {
            p.line([18.0, 21.0], [18.0, 12.0]);
            p.dot([18.0, 11.0], 1.5);
            p.arc([18.0, 11.0], 5.0, 140.0, 220.0);
            p.arc([18.0, 11.0], 8.8, 140.0, 220.0);
            p.arc([18.0, 11.0], 12.6, 140.0, 220.0);
        }
        "ctl_ik" => {
            // two-link articulated arm reaching a target point
            p.line([4.0, 18.0], [10.0, 10.0]);
            p.line([10.0, 10.0], [18.5, 7.5]);
            p.dot([4.0, 18.0], 1.6);
            p.dot([10.0, 10.0], 1.5);
            p.circle([18.5, 7.5], 2.2);
        }
        "ctl_diff_ik" => {
            // two-link arm with velocity arrow at end-effector
            p.line([4.0, 18.0], [10.0, 11.0]);
            p.line([10.0, 11.0], [15.5, 9.0]);
            p.dot([4.0, 18.0], 1.5);
            p.dot([10.0, 11.0], 1.4);
            p.arrow([15.5, 9.0], [21.5, 6.0], 2.0);
        }
        "ctl_osc" => {
            // end-effector pressing on a surface with normal force arrow
            p.line([3.5, 19.0], [20.5, 19.0]);
            p.line([5.0, 6.0], [11.0, 11.5]);
            p.line([11.0, 11.5], [13.0, 16.0]);
            p.dot([5.0, 6.0], 1.4);
            p.dot([11.0, 11.5], 1.4);
            p.arrow([13.0, 16.0], [13.0, 19.0], 1.8);
            p.arrow([17.5, 11.0], [21.5, 11.0], 1.8);
        }
        "ctl_lidar_localize" => {
            // 2D LiDAR scan-matching target: central sensor, radial scan rays and matched wall hits
            p.circle([12.0, 12.0], 2.2);
            p.arc([12.0, 12.0], 6.0, -55.0, 55.0);
            p.arc([12.0, 12.0], 6.0, 125.0, 235.0);
            p.thin(|p| {
                p.line([12.0, 9.8], [12.0, 4.5]);
                p.line([12.0, 14.2], [12.0, 19.5]);
                p.line([14.2, 12.0], [19.5, 12.0]);
                p.line([9.8, 12.0], [4.5, 12.0]);
            });
            p.dot([12.0, 4.5], 1.2);
            p.dot([19.5, 12.0], 1.2);
            p.dot([4.5, 12.0], 1.2);
            p.dot([12.0, 19.5], 1.2);
        }
        "ctl_vision_measure" => {
            // calibrated inspection camera frame with central optics and measurement reticle
            p.rect(3.0, 5.5, 21.0, 18.5, 1.8);
            p.circle([12.0, 12.0], 3.4);
            p.dot([12.0, 12.0], 1.0);
            p.thin(|p| {
                p.line([5.5, 8.0], [8.0, 8.0]);
                p.line([5.5, 8.0], [5.5, 10.5]);
                p.line([18.5, 16.0], [16.0, 16.0]);
                p.line([18.5, 16.0], [18.5, 13.5]);
            });
        }
        "ctl_plc" => {
            // PLC controller module with IEC 61131-3 ladder-logic rung inside
            p.rect(3.0, 4.5, 21.0, 19.5, 1.6);
            p.line([6.0, 7.5], [6.0, 16.5]);
            p.line([18.0, 7.5], [18.0, 16.5]);
            p.thin(|p| {
                p.line([6.0, 10.0], [9.2, 10.0]);
                p.line([9.2, 8.5], [9.2, 11.5]);
                p.line([11.2, 8.5], [11.2, 11.5]);
                p.line([11.2, 10.0], [14.0, 10.0]);
                p.circle([15.4, 10.0], 1.3);
                p.line([16.7, 10.0], [18.0, 10.0]);
                p.line([6.0, 14.5], [18.0, 14.5]);
            });
        }
        "weld_process" => {
            // angled welding torch depositing a melt bead on a plate
            p.line([3.0, 19.0], [21.0, 19.0]);
            p.poly(&[[15.5, 3.5], [19.0, 6.0], [13.5, 13.5], [10.8, 11.5], [15.5, 3.5]]);
            p.line([12.0, 12.5], [10.0, 15.8]);
            p.arc([10.0, 18.8], 3.2, 195.0, 345.0);
            p.thin(|p| {
                p.line([6.0, 13.0], [7.8, 14.5]);
                p.line([13.2, 15.2], [15.5, 14.2]);
            });
        }
        "am_lpbf" => {
            // laser powder-bed fusion: descending laser beam fusing stacked layers
            p.rect(3.0, 12.5, 21.0, 20.0, 1.0);
            p.arrow([12.0, 3.0], [12.0, 12.0], 2.0);
            p.dot([12.0, 12.5], 1.2);
            p.thin(|p| {
                p.line([5.0, 15.0], [19.0, 15.0]);
                p.line([5.0, 17.5], [19.0, 17.5]);
            });
        }
        "am_quench" => {
            // heat-treatment quench: workpiece submerged in wavy coolant bath with cooling plume
            p.rect(7.0, 9.0, 17.0, 16.5, 1.2);
            p.wave(3.0, 21.0, 18.5, 1.6, 2.0);
            p.thin(|p| {
                p.arrow([9.5, 7.8], [9.5, 3.5], 1.5);
                p.arrow([14.5, 7.8], [14.5, 3.5], 1.5);
            });
        }
        "heat_source_moving" => {
            // travelling Gaussian heat source with velocity trail lines
            p.circle([15.5, 12.0], 4.8);
            p.dot([15.5, 12.0], 1.5);
            p.thin(|p| {
                p.line([3.5, 9.0], [9.2, 9.0]);
                p.line([2.5, 12.0], [9.0, 12.0]);
                p.line([4.5, 15.0], [9.2, 15.0]);
            });
        }

        // ---------------------------------------------------------------- life monitors
        "ctl_life_fatigue" => {
            // S-N curve
            p.poly(&[[4.0, 3.5], [4.0, 20.0], [21.0, 20.0]]);
            p.bezier([6.0, 6.0], [9.0, 15.0], [14.0, 15.5], [20.0, 15.5]);
        }
        "ctl_life_solder" => {
            // solder ball between two pads with a crack
            p.line([3.0, 5.0], [21.0, 5.0]);
            p.line([3.0, 19.0], [21.0, 19.0]);
            p.closed(&[
                [7.0, 5.0],
                [7.0, 8.0],
                [5.5, 12.0],
                [7.0, 16.0],
                [7.0, 19.0],
                [17.0, 19.0],
                [17.0, 16.0],
                [18.5, 12.0],
                [17.0, 8.0],
                [17.0, 5.0],
            ]);
            p.poly(&[[7.0, 12.0], [11.0, 10.5], [10.0, 13.5], [14.0, 12.0]]);
        }
        "ctl_life_bondwire" => {
            // wire loop between two pads
            p.rect(2.5, 16.0, 8.0, 20.0, 0.5);
            p.rect(16.0, 16.0, 21.5, 20.0, 0.5);
            p.bezier([5.0, 16.0], [5.0, 3.0], [19.0, 3.0], [19.0, 16.0]);
        }
        "ctl_life_aging" => return super::ui::draw("busy", p),
        "rotor_dynamics" => {
            // shaft through two bearing pedestals with a disk, and a whirl orbit around it
            p.line([2.0, 12.0], [22.0, 12.0]);
            p.rect(5.0, 13.0, 8.0, 19.0, 0.5);
            p.rect(16.0, 13.0, 19.0, 19.0, 0.5);
            p.line([12.0, 5.0], [12.0, 19.0]);
            p.circle([12.0, 12.0], 4.5);
        }
        "ctl_life_bearing" => {
            // rolling element ring
            p.circle([12.0, 12.0], 9.0);
            p.circle([12.0, 12.0], 4.0);
            for [x, y] in [[12.0, 6.5], [12.0, 17.5], [6.5, 12.0], [17.5, 12.0]] {
                p.dot([x, y], 1.3);
            }
        }
        "ctl_life_battery" => {
            // cell with a partly worn charge level
            p.rect(2.5, 7.0, 19.5, 17.0, 1.5);
            p.line([21.5, 10.5], [21.5, 13.5]);
            p.fill_rect(5.0, 9.5, 9.0, 14.5, 0.5);
            p.thin(|p| p.line([12.0, 12.0], [17.0, 12.0]));
        }
        "ctl_life_alt" => {
            p.circle([10.0, 12.0], 7.0);
            p.poly(&[[10.0, 8.0], [10.0, 12.0], [13.5, 13.5]]);
            p.arrow([17.0, 18.0], [21.5, 6.0], 2.0);
        }
        "ctl_life_power_module" => {
            p.rect(2.5, 15.5, 21.5, 20.0, 0.8);
            p.rect(7.5, 11.0, 16.5, 15.5, 0.5);
            p.bezier([5.0, 15.5], [5.0, 3.5], [12.0, 3.5], [12.0, 11.0]);
            p.bezier([12.0, 11.0], [12.0, 3.5], [19.0, 3.5], [19.0, 15.5]);
        }
        "ctl_life_semiconductor" => {
            p.rect(6.0, 6.0, 18.0, 18.0, 1.0);
            p.thin(|p| p.line([6.0, 10.5], [18.0, 10.5]));
            for y in [9.0, 12.0, 15.0] {
                p.line([2.5, y], [6.0, y]);
                p.line([18.0, y], [21.5, y]);
            }
        }
        "ctl_life_capacitor" => {
            p.line([3.0, 12.0], [9.5, 12.0]);
            p.line([9.5, 5.0], [9.5, 19.0]);
            p.line([14.5, 5.0], [14.5, 19.0]);
            p.line([14.5, 12.0], [21.0, 12.0]);
            p.dot([12.0, 12.0], 1.5);
        }
        "ctl_life_creep" => {
            p.poly(&[[3.5, 3.5], [3.5, 20.5], [20.5, 20.5]]);
            p.bezier([3.5, 19.5], [6.0, 14.0], [14.0, 13.5], [19.5, 5.0]);
        }
        "ctl_life_crack" => {
            p.rect(3.5, 4.0, 20.5, 20.0, 0.5);
            p.poly(&[[3.5, 12.0], [8.5, 12.0], [11.0, 10.0], [13.5, 13.5], [16.5, 11.0]]);
        }
        "ctl_life_gear" => {
            p.circle([12.0, 12.0], 7.0);
            p.circle([12.0, 12.0], 2.5);
            for k in 0..8 {
                let a = (k as f32) * std::f32::consts::FRAC_PI_4;
                p.line([12.0 + 7.0 * a.cos(), 12.0 + 7.0 * a.sin()], [12.0 + 9.5 * a.cos(), 12.0 + 9.5 * a.sin()]);
            }
        }
        "ctl_life_wear" => {
            p.rect(6.0, 4.5, 16.0, 11.5, 0.8);
            p.arrow([17.0, 8.0], [21.5, 8.0], 1.8);
            p.poly(&[[2.5, 15.0], [7.0, 15.0], [9.5, 18.0], [14.5, 18.0], [17.0, 15.0], [21.5, 15.0]]);
        }
        "ctl_life_mission" => {
            p.poly(&[[3.0, 4.0], [3.0, 20.0], [21.0, 20.0]]);
            p.fill_rect(5.5, 13.0, 8.5, 20.0, 0.4);
            p.fill_rect(10.5, 8.5, 13.5, 20.0, 0.4);
            p.fill_rect(15.5, 11.0, 18.5, 20.0, 0.4);
            p.arrow([6.5, 7.0], [18.5, 7.0], 1.8);
        }

        // ---------------------------------------------------------------- 1D duct acoustics
        "duct_pipe" => {
            p.line([2.5, 8.0], [21.5, 8.0]);
            p.line([2.5, 16.0], [21.5, 16.0]);
        }
        "duct_chamber" => {
            p.poly(&[[2.5, 9.5], [6.0, 9.5], [6.0, 4.5], [18.0, 4.5], [18.0, 9.5], [21.5, 9.5]]);
            p.poly(&[[2.5, 14.5], [6.0, 14.5], [6.0, 19.5], [18.0, 19.5], [18.0, 14.5], [21.5, 14.5]]);
        }
        "duct_transition" => {
            p.poly(&[[2.5, 9.0], [8.0, 9.0], [16.0, 5.5], [21.5, 5.5]]);
            p.poly(&[[2.5, 15.0], [8.0, 15.0], [16.0, 18.5], [21.5, 18.5]]);
        }
        "duct_stub" => {
            // closed side branch
            p.line([2.5, 17.0], [21.5, 17.0]);
            p.poly(&[[2.5, 12.0], [9.0, 12.0], [9.0, 3.5], [15.0, 3.5], [15.0, 12.0], [21.5, 12.0]]);
        }
        "duct_helmholtz" => {
            // neck and cavity on a pipe
            p.line([2.5, 4.0], [21.5, 4.0]);
            p.poly(&[[2.5, 9.0], [10.5, 9.0], [10.5, 12.5]]);
            p.poly(&[[21.5, 9.0], [13.5, 9.0], [13.5, 12.5]]);
            p.poly(&[[10.5, 12.5], [6.0, 12.5], [6.0, 21.0], [18.0, 21.0], [18.0, 12.5], [13.5, 12.5]]);
        }
        "duct_perforated" => {
            // pipe wall with holes
            p.line([2.5, 7.0], [21.5, 7.0]);
            p.line([2.5, 17.0], [21.5, 17.0]);
            for x in [7.0, 12.0, 17.0] {
                p.dot([x, 7.0], 1.5);
                p.dot([x, 17.0], 1.5);
            }
            p.thin(|p| p.line([3.0, 12.0], [21.0, 12.0]));
        }
        "duct_end" => {
            // termination: wall with hatching
            p.line([2.5, 8.0], [17.0, 8.0]);
            p.line([2.5, 16.0], [17.0, 16.0]);
            p.line([17.0, 4.5], [17.0, 19.5]);
            p.thin(|p| {
                for y in [6.0, 10.0, 14.0, 18.0] {
                    p.line([17.0, y + 2.0], [20.5, y - 1.5]);
                }
            });
        }
        "duct_source" => {
            // piston at the pipe inlet
            p.line([8.0, 8.0], [21.5, 8.0]);
            p.line([8.0, 16.0], [21.5, 16.0]);
            p.line([8.0, 5.0], [8.0, 19.0]);
            p.arrow([2.5, 12.0], [6.0, 12.0], 2.0);
            p.thin(|p| p.wave(11.0, 20.0, 12.0, 2.5, 1.0));
        }
        "rayl_radiator" => {
            // baffled piston radiating spherical waves
            p.line([4.0, 3.5], [4.0, 20.5]);
            p.line([6.5, 8.0], [6.5, 16.0]);
            p.arc([4.0, 12.0], 7.0, -50.0, 50.0);
            p.arc([4.0, 12.0], 11.0, -50.0, 50.0);
            p.arc([4.0, 12.0], 15.0, -40.0, 40.0);
        }

        // ---------------------------------------------------------------- fields and other physics
        "pde_field_2d" => {
            // triangulated domain with a field contour
            p.rect(3.5, 3.5, 20.5, 20.5, 1.5);
            p.thin(|p| {
                p.line([3.5, 20.5], [20.5, 3.5]);
                p.line([3.5, 12.0], [12.0, 3.5]);
                p.line([12.0, 20.5], [20.5, 12.0]);
            });
            p.circle([12.0, 12.0], 3.5);
        }
        "fvm_flow_2d" => {
            // channel with an obstacle and streamlines
            p.rect(2.5, 4.5, 21.5, 19.5, 1.5);
            p.circle([10.0, 12.0], 2.8);
            p.arrow([3.5, 8.0], [8.0, 8.0], 2.0);
            p.arrow([3.5, 16.0], [8.0, 16.0], 2.0);
            p.arrow([13.5, 12.0], [20.0, 12.0], 2.0);
        }
        "solid_elastic_2d" => {
            // plate with a hole under tension
            p.rect(6.0, 6.5, 18.0, 17.5, 1.0);
            p.circle([12.0, 12.0], 2.8);
            p.arrow([18.0, 12.0], [22.0, 12.0], 2.0);
            p.arrow([6.0, 12.0], [2.0, 12.0], 2.0);
        }
        "solid_contact_2d" => {
            // roller pressed on a block
            p.thin(|p| p.arrow([12.0, 2.0], [12.0, 6.2], 2.0));
            p.circle([12.0, 10.8], 4.2);
            p.rect(3.0, 15.0, 21.0, 21.5, 1.0);
        }
        "solid_crack_2d" => {
            // cracked panel opened by tension
            p.rect(4.5, 6.0, 19.5, 18.0, 1.0);
            p.line([4.5, 12.0], [11.5, 12.0]);
            p.arrow([12.0, 6.0], [12.0, 2.0], 2.0);
            p.arrow([12.0, 18.0], [12.0, 22.0], 2.0);
        }
        "solid_cohesive_2d" => {
            // split beam with cohesive ligaments ahead of the crack
            p.rect(2.5, 6.0, 21.5, 10.5, 0.5);
            p.rect(2.5, 13.5, 21.5, 18.0, 0.5);
            p.thin(|p| {
                for x in [11.0, 14.5, 18.0] {
                    p.line([x, 10.5], [x, 13.5]);
                }
            });
            p.arrow([4.5, 6.0], [4.5, 2.0], 1.8);
            p.arrow([4.5, 18.0], [4.5, 22.0], 1.8);
        }
        "solid_rve" => {
            // periodic cell with a fibre
            p.rect(4.0, 4.0, 20.0, 20.0, 0.5);
            p.circle([12.0, 12.0], 4.5);
            p.thin(|p| {
                p.arc([4.0, 4.0], 3.0, 0.0, 90.0);
                p.arc([20.0, 4.0], 3.0, 90.0, 180.0);
                p.arc([20.0, 20.0], 3.0, 180.0, 270.0);
                p.arc([4.0, 20.0], 3.0, 270.0, 360.0);
            });
        }
        "solid_drape" => {
            // fabric net draped over a dome
            p.arc([12.0, 19.0], 9.0, 180.0, 360.0);
            p.line([2.0, 19.0], [22.0, 19.0]);
            p.thin(|p| {
                p.ellipse_arc([12.0, 19.0], 4.5, 9.0, 180.0, 360.0);
                p.ellipse_arc([12.0, 19.0], 9.0, 4.5, 180.0, 360.0);
                p.line([12.0, 10.0], [12.0, 19.0]);
            });
        }
        "solid_cure" => {
            // degree of cure rising along an S curve to full cure
            p.rect(3.0, 3.0, 21.0, 21.0, 1.0);
            p.poly(&[[5.0, 18.5], [8.5, 18.0], [11.0, 15.5], [13.0, 10.5], [15.5, 7.0], [19.0, 6.0]]);
            p.thin(|p| p.line([5.0, 6.0], [19.0, 6.0]));
        }
        "fvm_twofluid_2d" => {
            // vertical column with rising bubbles
            p.rect(6.5, 2.5, 17.5, 21.5, 1.5);
            p.circle([10.0, 16.0], 1.6);
            p.circle([14.0, 12.0], 1.6);
            p.circle([10.5, 8.0], 1.6);
            p.arrow([12.0, 20.0], [12.0, 4.0], 2.0);
        }
        "th_s2s_enclosure" => {
            // surfaces exchanging radiation
            p.rect(3.5, 3.5, 20.5, 20.5, 1.5);
            p.arrow([7.0, 7.0], [17.0, 17.0], 2.5);
            p.arrow([17.0, 7.0], [7.0, 17.0], 2.5);
        }
        "th_pcm" => {
            // phase change material: solid hatched below, melt waves above
            p.rect(4.5, 3.5, 19.5, 20.5, 2.0);
            p.wave(6.0, 18.0, 9.0, 1.4, 1.5);
            p.thin(|p| {
                p.line([6.0, 18.0], [10.0, 14.0]);
                p.line([10.0, 18.5], [14.0, 14.5]);
                p.line([14.0, 18.5], [18.0, 14.5]);
            });
        }
        "th_pcm_slab" => {
            // slab with a melt front
            p.rect(2.5, 6.5, 21.5, 17.5, 1.5);
            p.line([12.0, 6.5], [12.0, 17.5]);
            p.wave(14.0, 20.0, 12.0, 1.8, 1.0);
            p.thin(|p| {
                p.line([4.0, 15.5], [8.0, 8.5]);
                p.line([7.0, 15.5], [11.0, 8.5]);
            });
        }
        "th_moist_coil" => {
            // coil with condensate drop
            p.zigzag([2.5, 8.0], [21.5, 8.0], 6, 3.0);
            p.closed(&[[12.0, 14.0], [9.5, 18.0], [10.0, 20.0], [12.0, 21.0], [14.0, 20.0], [14.5, 18.0]]);
        }
        "th_delphi" => {
            // compact thermal IC package: die inside package with well-spaced pins
            p.rect(6.5, 6.5, 17.5, 17.5, 1.5);
            p.thin(|p| p.rect(9.5, 9.5, 14.5, 14.5, 0.5));
            for v in [9.5, 14.5] {
                p.line([v, 2.5], [v, 6.5]);
                p.line([v, 17.5], [v, 21.5]);
                p.line([2.5, v], [6.5, v]);
                p.line([17.5, v], [21.5, v]);
            }
        }
        "echem_p2d_cell" => {
            // Li-ion cell electrodes + separator + porous particles
            p.rect(3.5, 5.0, 20.5, 19.0, 1.5);
            p.line([12.0, 5.0], [12.0, 19.0]);
            p.circle([7.5, 9.5], 1.6);
            p.circle([7.5, 14.5], 1.6);
            p.circle([16.5, 9.5], 1.6);
            p.circle([16.5, 14.5], 1.6);
        }
        "echem_fuel_cell" => {
            // stacked bipolar plates with H2/O2 arrows
            p.rect(6.0, 4.0, 18.0, 20.0, 1.0);
            p.line([10.0, 4.0], [10.0, 20.0]);
            p.line([14.0, 4.0], [14.0, 20.0]);
            p.arrow([2.0, 9.0], [6.0, 9.0], 1.6);
            p.arrow([22.0, 15.0], [18.0, 15.0], 1.6);
        }
        "echem_catalyst_brick" => {
            // honeycomb monolith channels with exhaust flow arrow
            p.rect(5.0, 5.0, 19.0, 19.0, 1.5);
            p.thin(|p| {
                p.line([5.0, 9.5], [19.0, 9.5]);
                p.line([5.0, 14.5], [19.0, 14.5]);
                p.line([9.5, 5.0], [9.5, 19.0]);
                p.line([14.5, 5.0], [14.5, 19.0]);
            });
            p.arrow([2.0, 12.0], [5.0, 12.0], 1.5);
        }
        "echem_dac_sorbent" => {
            // packed sorbent bed column with CO2 capture flow
            p.rect(6.5, 3.0, 17.5, 21.0, 1.5);
            for (x, y) in [(9.5, 8.0), (14.5, 8.0), (12.0, 12.0), (9.5, 16.0), (14.5, 16.0)] {
                p.circle([x, y], 1.4);
            }
            p.arrow([2.5, 12.0], [6.5, 12.0], 1.6);
        }
        "mhd_blanket_duct" => {
            // liquid-metal duct with transverse B-field arrow
            p.rect(3.0, 6.5, 21.0, 17.5, 1.0);
            p.arrow([5.0, 12.0], [19.0, 12.0], 2.0);
            p.thin(|p| p.arrow([12.0, 2.5], [12.0, 21.5], 1.8));
        }
        "th_point_kinetics" => {
            // natural-circulation thermosyphon loop with thermal power source
            p.rect(5.0, 4.0, 19.0, 20.0, 3.0);
            p.arrow([5.0, 15.0], [5.0, 9.0], 1.8);
            p.arrow([19.0, 9.0], [19.0, 15.0], 1.8);
            p.circle([12.0, 12.0], 2.4);
        }
        "rf_waveguide_2d" => {
            // rectangular waveguide with standing/propagating wave & dielectric slab
            p.rect(2.5, 6.0, 21.5, 18.0, 0.8);
            p.thin(|p| p.rect(10.0, 6.0, 14.0, 18.0, 0.0));
            p.wave(3.5, 20.5, 12.0, 3.2, 2.0);
        }
        "rf_cavity_3d" => {
            // 3D resonant cavity box with standing E-field loop inside
            p.rect(3.0, 7.0, 16.5, 20.5, 0.8);
            p.line([3.0, 7.0], [7.5, 3.5]);
            p.line([16.5, 7.0], [21.0, 3.5]);
            p.line([16.5, 20.5], [21.0, 17.0]);
            p.line([7.5, 3.5], [21.0, 3.5]);
            p.line([21.0, 3.5], [21.0, 17.0]);
            p.thin(|p| p.circle([9.75, 13.75], 3.4));
        }
        "rf_fdtd_3d" => {
            // Yee staggered grid cell with propagating pulse wave
            p.rect(3.0, 3.0, 21.0, 21.0, 0.8);
            p.thin(|p| {
                p.line([9.0, 3.0], [9.0, 21.0]);
                p.line([15.0, 3.0], [15.0, 21.0]);
                p.line([3.0, 9.0], [21.0, 9.0]);
                p.line([3.0, 15.0], [21.0, 15.0]);
            });
            p.wave(4.0, 20.0, 12.0, 3.0, 1.5);
        }
        "rf_em_2d" => {
            // periodic Floquet unit cell with oblique incident & transmitted wave arrows
            p.rect(8.5, 3.0, 15.5, 21.0, 0.6);
            p.arrow([2.5, 16.5], [7.8, 12.5], 1.6);
            p.arrow([16.2, 12.5], [21.5, 8.5], 1.6);
            p.thin(|p| p.line([8.5, 12.0], [15.5, 12.0]));
        }
        "rf_antenna" => {
            // dipole feed with concentric far-field radiation arcs
            p.line([12.0, 19.5], [12.0, 11.5]);
            p.line([8.0, 11.5], [16.0, 11.5]);
            p.dot([12.0, 11.5], 1.2);
            p.thin(|p| {
                p.arc([12.0, 11.5], 4.5, -143.0, -37.0);
                p.arc([12.0, 11.5], 7.8, -138.0, -42.0);
            });
        }
        "rf_tline" => {
            // coaxial / two-conductor transmission line with port terminals
            p.line([3.0, 8.0], [21.0, 8.0]);
            p.line([3.0, 16.0], [21.0, 16.0]);
            p.dot([3.0, 8.0], 1.1);
            p.dot([21.0, 8.0], 1.1);
            p.dot([3.0, 16.0], 1.1);
            p.dot([21.0, 16.0], 1.1);
            p.thin(|p| p.wave(5.5, 18.5, 12.0, 2.0, 2.0));
        }
        "rf_microwave_heating" => {
            // dielectric load illuminated by RF wave with rising heat arrows
            p.rect(11.0, 4.5, 20.5, 19.5, 1.0);
            p.wave(2.5, 10.5, 12.0, 2.8, 1.5);
            p.thin(|p| {
                p.arrow([14.0, 16.5], [14.0, 7.5], 1.5);
                p.arrow([17.5, 16.5], [17.5, 7.5], 1.5);
            });
        }
        "topopt_simp_2d" => {
            // truss-like optimized MBB beam silhouette inside design box
            p.rect(2.5, 6.5, 21.5, 17.5, 0.8);
            p.poly(&[[3.5, 16.5], [8.5, 7.5], [13.5, 16.5], [18.5, 7.5], [20.5, 16.5]]);
            p.line([3.5, 7.5], [20.5, 7.5]);
        }
        "topopt_ipm_motor" => {
            // interior permanent-magnet rotor with V-shaped magnet pockets inside stator ring
            p.circle([12.0, 12.0], 9.0);
            p.thin(|p| p.circle([12.0, 12.0], 5.6));
            p.circle([12.0, 12.0], 1.8);
            p.line([9.4, 7.8], [12.0, 9.2]);
            p.line([14.6, 7.8], [12.0, 9.2]);
            p.line([9.4, 16.2], [12.0, 14.8]);
            p.line([14.6, 16.2], [12.0, 14.8]);
        }
        "topopt_implicit_housing" => {
            // ribbed implicit housing / TPMS lattice inside structural enclosure
            p.rect(3.0, 4.0, 21.0, 20.0, 1.4);
            p.circle([12.0, 12.0], 3.4);
            p.thin(|p| {
                p.line([3.5, 4.5], [9.6, 9.6]);
                p.line([20.5, 4.5], [14.4, 9.6]);
                p.line([3.5, 19.5], [9.6, 14.4]);
                p.line([20.5, 19.5], [14.4, 14.4]);
            });
        }
        "topopt_fluid_cht" => {
            // bifurcating cooling manifold inside thermal plate
            p.rect(2.5, 5.0, 21.5, 19.0, 1.0);
            p.poly(&[[2.5, 12.0], [7.5, 12.0], [11.5, 8.2], [16.5, 8.2], [21.5, 12.0]]);
            p.poly(&[[7.5, 12.0], [11.5, 15.8], [16.5, 15.8], [21.5, 12.0]]);
        }
        "topopt_solid_adv" => {
            // unstructured Tri3 continuum topology with angled overhang ribs
            p.rect(2.5, 5.5, 21.5, 18.5, 0.8);
            p.poly(&[[3.5, 17.5], [7.5, 6.5], [12.0, 14.5], [16.5, 6.5], [20.5, 17.5]]);
            p.thin(|p| {
                p.line([7.5, 6.5], [16.5, 6.5]);
                p.line([5.5, 12.0], [18.5, 12.0]);
            });
        }
        "topopt_solid_3d" => {
            // 3D isometric voxel bracket with internal diagonal truss struts
            p.poly(&[[3.0, 9.0], [12.0, 4.0], [21.0, 9.0], [21.0, 16.5], [12.0, 21.0], [3.0, 16.5], [3.0, 9.0]]);
            p.thin(|p| {
                p.line([3.0, 9.0], [12.0, 13.5]);
                p.line([21.0, 9.0], [12.0, 13.5]);
                p.line([12.0, 13.5], [12.0, 21.0]);
                p.line([5.5, 15.0], [12.0, 7.5]);
                p.line([18.5, 15.0], [12.0, 7.5]);
            });
        }
        "topopt_wave" => {
            // wave inverse-design domain with propagating wave and optimized scatterers
            p.rect(2.5, 5.5, 21.5, 18.5, 0.8);
            p.wave(3.5, 11.0, 12.0, 2.8, 1.5);
            p.rect(12.2, 7.5, 14.8, 11.2, 0.4);
            p.rect(15.8, 12.8, 18.4, 16.5, 0.4);
            p.arrow([18.8, 12.0], [21.0, 12.0], 1.4);
        }
        "soft_pneumatic_actuator" => {
            // curved bellows bending finger
            p.arc([14.0, 18.0], 9.0, 180.0, 320.0);
            p.arc([14.0, 18.0], 5.5, 180.0, 320.0);
            p.line([5.0, 18.0], [8.5, 18.0]);
            p.arrow([2.0, 20.5], [6.5, 18.0], 1.5);
        }
        "soft_nitinol_stent" => {
            // self-expanding diamond-mesh vascular stent
            p.poly(&[[3.0, 8.0], [7.5, 16.0], [12.0, 8.0], [16.5, 16.0], [21.0, 8.0]]);
            p.poly(&[[3.0, 16.0], [7.5, 8.0], [12.0, 16.0], [16.5, 8.0], [21.0, 16.0]]);
            p.line([3.0, 5.5], [21.0, 5.5]);
            p.line([3.0, 18.5], [21.0, 18.5]);
        }
        _ => return false,
    }
    true
}
