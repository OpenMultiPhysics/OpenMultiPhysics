#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};
use omp_core::rom::interface::{fit_interface_rom, InterfaceData, InterfaceRomOptions};
use omp_core::rom::io::RomFile;
use omp_core::rom::{OpInfOptions, PodOptions, ReducedSystem, TimeMode};

/// A free body that takes the reaction of a machine: no joints, no gravity, mass and inertia given.
fn frame(b: &mut B, name: &str, x: f32, y: f32, mass: f64, j: f64) -> u32 {
    let id = b.add("body", name, x, y, &[("mass_mode", ch("Given mass and inertia")), ("mass", n(mass)), ("inertia", v3(j, j, j))]);
    b.set_geom(id, box_asset(name, [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    id
}

/// Bearing film of the shaft ROM lane: shear c1 on the shaft side, c2 on the housing side, film inertia jf.
fn film() -> (f64, f64, f64) {
    (0.5, 0.5, 2.0e-3)
}

fn hash01(k: u64) -> f64 {
    let mut x = k.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    (x >> 11) as f64 / (1u64 << 53) as f64
}

/// Trains the 1-state film ROM: 4 trajectories of 2 s (Δt = 1 ms, backward Euler) with random steps of the shaft
/// speed (−100 … 100 rad/s, every 50 … 200 ms); POD (1 mode) of the film speed, continuous operator inference with
/// the exact derivatives, output torque fitted on the full film model.
fn train_film_rom() -> Result<ReducedSystem, String> {
    let (c1, c2, jf) = film();
    let h = 1e-3;
    let mut data = vec![];
    let mut seed: u64 = 1;
    for _ in 0..4 {
        let mut wf = 0.0_f64;
        let mut d = InterfaceData::default();
        let mut w = 0.0;
        let mut next = 0;
        for s in 0..2000 {
            if s == next {
                seed += 2;
                w = 200.0 * hash01(seed) - 100.0;
                next = s + 50 + (150.0 * hash01(seed + 1)) as usize;
            }
            d.times.push(s as f64 * h);
            d.states.push(vec![wf]);
            d.derivs.get_or_insert_with(Vec::new).push(vec![(c1 * (w - wf) - c2 * wf) / jf]);
            d.inputs.push(vec![w]);
            d.outputs.push(vec![c1 * (w - wf)]);
            // backward Euler of j_f dω_f/dt = c₁(ω − ω_f) − c₂ ω_f
            wf = (jf / h * wf + c1 * w) / (jf / h + c1 + c2);
        }
        data.push(d);
    }
    let opts = InterfaceRomOptions {
        pod: PodOptions { energy: 1.0, max_rank: 1, center: false, weights: None },
        opinf: OpInfOptions { mode: TimeMode::Continuous { max_step: 0.0 }, constant: false, quadratic: false, reg_linear: 0.0, reg_quadratic: 0.0 },
        input_names: vec!["shaft speed".into()],
        input_units: vec!["rad/s".into()],
        output_names: vec!["load torque".into()],
        output_units: vec!["N·m".into()],
        ..Default::default()
    };
    let mut sys = fit_interface_rom(&data, &opts)?;
    sys.name = "bearing film, 1 state".into();
    Ok(sys)
}

/// Reaction of fluid machines on their housing: a refrigerant compressor, a centrifugal pump, a fuel plunger, a hydraulic
/// cylinder (rod and housing bodies) and a shaft ROM, each with its housing interface on a free body. Momentum about the
/// shaft axis (along the cylinder axis for the cylinder) is conserved in every lane.
pub fn build() -> Project {
    let rom_json = match train_film_rom().and_then(|s| serde_json::to_string(&RomFile::System(s)).map_err(|e| e.to_string())) {
        Ok(s) => s,
        Err(e) => format!("{{\"error\": \"{e}\"}}"),
    };
    let mut b = B::new(
        "Fluid machines on a free housing - momentum of the reaction (refrigerant compressor, pump, plunger, cylinder, shaft ROM)",
        "Five independent lanes, no gravity, no joints. In each lane the housing interface of the machine sits on a free body, so the reaction of the fluid torque (force) turns (pushes) the frame instead of loading the ground. \
Lane 1: an R-134a compressor (24 cm³ per revolution, isentropic efficiency 0.68) in a condenser - receiver - thermostatic valve - evaporator loop, driven through its shaft interface by a 0.01 kg·m² flywheel that starts at 3500 rpm; the frame is 0.02 kg·m². The 0.06 s window is the start-up of the loop from its initial state, not a closed cycle: the run audit therefore reports a first-law cycle imbalance for this lane (the heat flows are small against the change of the stored refrigerant and wall energy), which does not affect the momentum balance this example is about. \
Lane 2: a centrifugal water pump (3000 rpm rated, 20 m shut-off head) throttled by a 10 mm orifice, on a 0.005 kg·m² flywheel at 3000 rpm; frame 0.02 kg·m². \
Lane 3: a single-element fuel plunger (8 mm bore, spill-port control) pumping diesel from a 4 bar gallery through a delivery valve into a 300 bar rail, on a 0.05 kg·m² flywheel at 600 rpm; frame 0.1 kg·m². \
Lane 4: a double-acting cylinder (50 mm bore, 28 mm rod, 200 mm stroke) between a 2 bar supply and a 1 bar tank, with a 5 kg rod body and a 20 kg housing body: the net hydraulic force F = ΔP·A = 196 N accelerates the rod at 39.1 m/s² and the housing in the opposite direction at 9.8 m/s². \
Lane 5: a bearing-film reduced-order shaft model (operator inference, trained when the example is built) on a 0.02 kg·m² flywheel at 100 rad/s; its torque on the shaft is reacted by a 0.04 kg·m² frame. \
Check, for every shaft lane: J_f·(ω_f − ω_f0) + J_b·ω_b = 0 at every instant; for the cylinder lane m_r·v_r + m_b·v_b = 0. After 0.06 s: the compressor flywheel lost 3.40 rad/s and the frame turns at +1.70 rad/s, the pump flywheel lost 6.6 rad/s and the frame turns at 1.65 rad/s, the plunger flywheel lost 1.8 rad/s and the frame turns at 0.90 rad/s, the rod moves at +2.35 m/s and the housing at −0.587 m/s (momentum 11.73 kg·m/s each), the ROM flywheel lost 44 rad/s and the frame turns at 22 rad/s.",
    );
    b.add("hyd_setup", "HydraulicSettings", 0.0, 0.0, &[("cavitation", yes())]);
    // lane 1: refrigerant compressor
    let comp = b.add(
        "ref_compressor",
        "RefComp",
        240.0,
        120.0,
        &[
            ("fluid", ch("R-134a (HFC-134a)")),
            ("disp", n(24.0)),
            ("eta_is", n(0.68)),
            ("clearance", n(0.02)),
            ("drive", ch("Shaft (shaft interface)")),
            ("rpm_static", n(3500.0)),
            ("housing_axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    let cond = b.add("ref_condenser", "Condenser", 440.0, 120.0, &[("ua", n(350.0)), ("ua1", n(0.45)), ("vol", n(0.6)), ("flow", n(0.6)), ("cp", n(1006.0)), ("T_in", fc(308.15))]);
    let rec = b.add("ref_receiver", "Receiver", 640.0, 120.0, &[]);
    let txv = b.add("ref_valve", "TXV", 840.0, 120.0, &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(6.0))]);
    let evap = b.add("ref_evaporator", "Evaporator", 1040.0, 120.0, &[("ua", n(200.0)), ("ua1", n(0.4)), ("vol", n(0.5)), ("flow", n(0.12)), ("cp", n(1006.0)), ("T_in", fc(298.15))]);
    let w1 = b.add("shaft", "FlyRef", 240.0, 260.0, &[("inertia", n(0.01)), ("speed0", n(366.5))]);
    let f1 = frame(&mut b, "FrameRef", 240.0, 0.0, 5.0, 0.02);
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", rec, "in");
    b.con(rec, "out", txv, "in");
    b.con(txv, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    b.con(comp, "shaft", w1, "shaft");
    b.con(comp, "housing", f1, "frame");
    // lane 2: pump
    let sump = b.add("hyd_ambient", "Sump", 40.0, 480.0, &[("fluid", ch("Water")), ("p", fc(1.0)), ("T", fc(293.15))]);
    let pump = b.add(
        "hyd_pump",
        "Pump",
        240.0,
        480.0,
        &[
            ("drive", ch("Shaft (shaft interface)")),
            ("n_rated", n(3000.0)),
            ("curve", ch("Quadratic (shut-off head, free delivery)")),
            ("h0", n(20.0)),
            ("q_max", n(90.0)),
            ("eta_peak", n(0.65)),
            ("q_bep", n(60.0)),
            ("eta_motor", n(0.9)),
            ("heat_frac", n(1.0)),
            ("housing_axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    let thr = b.add("hyd_orifice", "Throttle", 440.0, 480.0, &[("d", n(10.0)), ("cd", n(0.7))]);
    let ret = b.add("hyd_ambient", "Return", 640.0, 480.0, &[("fluid", ch("Water")), ("p", fc(1.0)), ("T", fc(293.15))]);
    let w2 = b.add("shaft", "FlyPump", 240.0, 620.0, &[("inertia", n(0.005)), ("speed0", n(314.16))]);
    let f2 = frame(&mut b, "FramePump", 240.0, 360.0, 5.0, 0.02);
    b.con(sump, "node", pump, "in");
    b.con(pump, "out", thr, "in");
    b.con(thr, "out", ret, "node");
    b.con(pump, "shaft", w2, "shaft");
    b.con(pump, "housing", f2, "frame");
    // lane 3: fuel plunger
    let gal = b.add("hyd_ambient", "Gallery", 40.0, 840.0, &[("fluid", ch("Diesel fuel (ISO 4113 test oil)")), ("p", fc(4.0)), ("T", fc(313.15))]);
    let plg = b.add(
        "hyd_plunger",
        "Plunger",
        240.0,
        840.0,
        &[
            ("drive", ch("Shaft (shaft interface)")),
            ("d_p", n(8.0)),
            ("v_dead", n(200.0)),
            ("h_close", n(2.5)),
            ("h_spill", fc(6.0)),
            ("d_port", n(2.5)),
            ("n_port", i(2)),
            ("cd_port", n(0.7)),
            ("d_out", n(1.5)),
            ("cd_out", n(0.75)),
            ("gap", n(2.0)),
            ("l_gap", n(20.0)),
            ("housing_axis", v3(0.0, 0.0, 1.0)),
        ],
    );
    let dv = b.add(
        "hyd_check_valve",
        "DeliveryValve",
        440.0,
        840.0,
        &[("p_crack", n(0.5)), ("p_full", n(5.0)), ("d_seat", n(4.0)), ("x_max", n(1.0)), ("cd", n(0.7)), ("m", n(2.0)), ("zeta", n(0.6)), ("a_leak", n(0.001))],
    );
    let rail = b.add("hyd_ambient", "Rail", 640.0, 840.0, &[("fluid", ch("Diesel fuel (ISO 4113 test oil)")), ("p", fc(300.0)), ("T", fc(313.15))]);
    let w3 = b.add("shaft", "FlyPlunger", 240.0, 980.0, &[("inertia", n(0.05)), ("speed0", n(62.83))]);
    let f3 = frame(&mut b, "FramePlunger", 240.0, 720.0, 5.0, 0.1);
    b.con(gal, "node", plg, "in");
    b.con(plg, "out", dv, "in");
    b.con(dv, "out", rail, "node");
    b.con(plg, "shaft", w3, "shaft");
    b.con(plg, "housing", f3, "frame");
    // lane 4: cylinder with rod and housing bodies
    let sup = b.add("hyd_ambient", "Supply", 40.0, 1200.0, &[("fluid", ch("Hydraulic oil ISO VG 46")), ("p", fc(2.0)), ("T", fc(300.0))]);
    let la = b.add("hyd_junction", "LineA", 160.0, 1200.0, &[]);
    let cyl = b.add("hyd_cylinder", "Cylinder", 340.0, 1200.0, &[("bore", n(50.0)), ("rod_d", n(28.0)), ("stroke", n(200.0)), ("v_dead", n(20.0)), ("axis", v3(1.0, 0.0, 0.0))]);
    let lb = b.add("hyd_junction", "LineB", 520.0, 1200.0, &[]);
    let tank = b.add("hyd_ambient", "Tank", 640.0, 1200.0, &[("fluid", ch("Hydraulic oil ISO VG 46")), ("p", fc(1.0)), ("T", fc(300.0))]);
    let rod = frame(&mut b, "RodBody", 340.0, 1340.0, 5.0, 0.01);
    let blk = frame(&mut b, "BlockBody", 340.0, 1060.0, 20.0, 0.1);
    b.con(sup, "node", la, "node");
    b.con(la, "node", cyl, "a");
    b.con(cyl, "b", lb, "node");
    b.con(lb, "node", tank, "node");
    b.con(cyl, "rod", rod, "frame");
    b.con(cyl, "housing", blk, "frame");
    // lane 5: shaft ROM
    let rm = b.add("rom_shaft", "BearingRom", 240.0, 1560.0, &[("source", ch("Embedded in the model")), ("rom_data", txt(&rom_json)), ("housing_axis", v3(0.0, 0.0, 1.0))]);
    let w5 = b.add("shaft", "FlyRom", 240.0, 1700.0, &[("inertia", n(0.02)), ("speed0", n(100.0))]);
    let f5 = frame(&mut b, "FrameRom", 240.0, 1440.0, 3.0, 0.04);
    b.con(rm, "shaft", w5, "shaft");
    b.con(rm, "housing", f5, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.06;
    s.dt = 5e-5;
    s.out_dt = 1e-3;
    b.p
}
