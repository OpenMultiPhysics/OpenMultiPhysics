//! Hand-tuned map layouts of the examples whose structure the automatic flow layout
//! (`layout_flow`) cannot express well: closed refrigerant cycles drawn as a ring, banks of
//! parallel engine cylinders with an ECU, bridge circuits. A tuning moves the components of the
//! automatic result by name (centers in canvas units; the map is shifted to the origin afterwards)
//! and may give lines explicit bend points; the lines it leaves alone are routed around boxes.

use omp_core::model::Project;

/// Moves and resizes components by name.
pub struct Hand<'a> {
    p: &'a mut Project,
}

impl Hand<'_> {
    fn idx(&self, name: &str) -> Option<usize> {
        self.p.components.iter().position(|c| c.name == name)
    }
    /// Center of the box of `name`.
    pub fn at(&mut self, name: &str, x: f32, y: f32) -> &mut Self {
        if let Some(i) = self.idx(name) {
            self.p.components[i].pos = [x, y];
        }
        self
    }
    /// Box size of `name`.
    pub fn size(&mut self, name: &str, w: f32, h: f32) -> &mut Self {
        if let Some(i) = self.idx(name) {
            self.p.components[i].size = Some([w, h]);
        }
        self
    }
    /// Bend points of the connections between `a` and `b` (from `a` to `b`).
    pub fn via(&mut self, a: &str, b: &str, pts: &[(f32, f32)]) -> &mut Self {
        let (Some(ia), Some(ib)) = (self.idx(a), self.idx(b)) else { return self };
        let (ida, idb) = (self.p.components[ia].id, self.p.components[ib].id);
        for c in self.p.connections.iter_mut() {
            if c.a.comp == ida && c.b.comp == idb {
                c.pts = pts.iter().map(|q| [q.0, q.1]).collect();
            } else if c.a.comp == idb && c.b.comp == ida {
                c.pts = pts.iter().rev().map(|q| [q.0, q.1]).collect();
            }
        }
        self
    }
    /// Places several components in a row (centers `step` apart, starting at `x`, `y`).
    pub fn row(&mut self, names: &[&str], x: f32, y: f32, step: f32) -> &mut Self {
        for (k, n) in names.iter().enumerate() {
            self.at(n, x + step * k as f32, y);
        }
        self
    }
    pub fn exists(&self, name: &str) -> bool {
        self.idx(name).is_some()
    }
}

/// Engine with `n` cylinders in rows and an optional ECU; `banks` is 1 (in-line) or 2 (V).
fn engine(h: &mut Hand, n: usize, banks: usize, ecu: bool) {
    let per = n / banks;
    let pitch = if ecu { 215.0 } else { 150.0 };
    // columns
    let (xr, xi, xc, xp, x_dp) =
        if ecu { (620.0, 844.0, 984.0, 1226.0, 1416.0) } else { (640.0, 780.0, 920.0, 1100.0, 1290.0) };
    let height = (n as f32 - 1.0) * pitch + if banks == 2 { 90.0 } else { 0.0 };
    let ymid = height / 2.0;
    h.row(&["AirIntake", "AirFilterPipe", "Throttle"], 0.0, ymid, 140.0);
    h.at("Plenum", 460.0, ymid);
    h.size("Plenum", 64.0, (height + 80.0).clamp(80.0, 560.0));
    let row_y = |k: usize| -> f32 {
        // cylinders alternate between the banks in a V engine (1 3 5 7 | 2 4 6 8): bank A on top
        let (bank, i) = if banks == 2 { (k % 2, k / 2) } else { (0, k) };
        i as f32 * pitch + bank as f32 * (per as f32 * pitch + 90.0)
    };
    for k in 0..n {
        let y = row_y(k);
        let s = k + 1;
        h.at(&format!("Runner{s}"), xr, y);
        h.at(&format!("Cylinder{s}"), xc, y);
        h.at(&format!("Primary{s}"), xp, y);
        h.at(&format!("Injector{s}"), xi, y - 100.0);
        h.at(&format!("SparkPlug{s}"), xc, y - 100.0);
    }
    // exhaust: one collector per bank
    let names: [(&str, &str, &str, &str, &str); 2] = if banks == 2 {
        [
            ("DownpipeL", "MufflerL", "TailPipeL", "AtmosphereL", "MicL"),
            ("DownpipeR", "MufflerR", "TailPipeR", "AtmosphereR", "MicR"),
        ]
    } else {
        [("Downpipe", "Muffler", "TailPipe", "Atmosphere", "Mic"), ("", "", "", "", "")]
    };
    for (b, (dp, mu, tp, at, mic)) in names.iter().enumerate().take(banks) {
        let y0 = if banks == 2 { row_y(b) } else { 0.0 };
        let y1 = if banks == 2 { row_y(b + n - 2) } else { height };
        let y = (y0 + y1) / 2.0;
        h.at(dp, x_dp, y);
        h.at(mu, x_dp + 190.0, y);
        h.at(tp, x_dp + 380.0, y);
        h.at(at, x_dp + 570.0, y);
        h.at(mic, x_dp + 570.0, y - 110.0);
        h.at("TailMic", x_dp + 570.0, y - 110.0);
    }
    if h.exists("Resonator") {
        h.at("Resonator", x_dp + 380.0, -110.0 + height / 2.0);
    }
    // crankshaft below the cylinders
    let ylast = row_y(n - 1).max(row_y(n.saturating_sub(2)));
    h.at("Flywheel", xc, ylast + 190.0);
    h.at("Dyno", xc + 200.0, ylast + 190.0);
    h.at("GasSetup", 0.0, ylast + 190.0);
    if ecu {
        // Place the ECU above both banks with dedicated 15 px-pitch vertical channels
        // (left of injectors: 680..785, right of cylinders/spark plugs: 1060..1165).
        // Pitch 15 px exceeds layout_flow's 14 px minimum port spacing so ports do not shift.
        h.size("ECU", 580.0, 64.0);
        h.at("ECU", (680.0 + 1165.0) / 2.0, -250.0);
        for k in 0..n {
            let (s, y) = (k + 1, row_y(k) - 100.0);
            let r = if banks == 2 { (k % 2) * per + (k / 2) } else { k };
            let x_inj = 680.0 + 15.0 * (n - 1 - r) as f32;
            let x_spk = 1060.0 + 15.0 * r as f32;
            h.via("ECU", &format!("Injector{s}"), &[(x_inj, y)]);
            h.via("ECU", &format!("SparkPlug{s}"), &[(x_spk, y)]);
        }
    }
}

/// Single-cylinder engine with ECU on one gas path row.
fn single(h: &mut Hand) {
    h.row(&["AirIntake", "AirFilterPipe", "Throttle", "Plenum", "Runner1"], 0.0, 0.0, 150.0);
    h.at("Cylinder1", 820.0, 0.0).at("Injector1", 700.0, -115.0).at("SparkPlug1", 820.0, -115.0);
    let mut x = 1020.0;
    for n in ["Primary1", "Downpipe", "Muffler", "Mid1", "Mid2", "Tail", "TailPipe", "Atmosphere"] {
        if h.exists(n) {
            h.at(n, x, 0.0);
            x += 150.0;
        }
    }
    h.at("Resonator", 1020.0 + 150.0 * 3.0, 125.0).at("QuarterWave", 1020.0 + 150.0 * 4.0, 125.0);
    h.at("Mic", x - 150.0, 125.0);
    h.at("Flywheel", 820.0, 190.0).at("Dyno", 1020.0, 190.0).at("GasSetup", 0.0, 190.0);
    h.size("ECU", 420.0, 64.0).at("ECU", 640.0, -270.0);
}

/// Applies the hand tuning of example `id` (if any) to the arranged project; returns whether it did.
pub fn tune(id: &str, p: &mut Project) -> bool {
    let mut h = Hand { p };
    match id {
        "gas_exhaust_tl" | "gas_spark_sweep" => single(&mut h),
        "gas_engine_i4" => engine(&mut h, 4, 1, false),
        "gas_engine_i4_ecu" => engine(&mut h, 4, 1, true),
        "gas_engine_v8_ecu" => engine(&mut h, 8, 2, true),
        "ref_fridge_r134a" => {
            h.at("Compressor", 0.0, 170.0).at("Condenser", 250.0, 0.0).at("CapillaryTube", 500.0, 170.0).at(
                "Evaporator",
                250.0,
                340.0,
            );
            h.at("Kitchen", 820.0, 0.0).at("CabinetWalls", 820.0, 170.0).at("CabinetAir", 820.0, 340.0);
            h.at("FoodToAir", 1040.0, 340.0).at("Food", 1260.0, 340.0).at("DoorOpenings", 820.0, 510.0);
            h.size("CabinetWalls", 76.0, 60.0);
        }
        "ref_co2_heat_pump" => {
            h.at("Compressor", 0.0, 190.0).at("GasCooler", 260.0, 0.0).at("InternalHX", 520.0, 0.0).at(
                "HighPressureValve",
                780.0,
                0.0,
            );
            h.at("Evaporator", 780.0, 270.0).at("Accumulator", 520.0, 270.0);
        }
        "ref_cascade_freezer" => {
            h.at("CO2Compressor", 0.0, 200.0)
                .at("CO2Condenser", 250.0, 0.0)
                .at("CO2Receiver", 500.0, 0.0)
                .at("CO2Valve", 500.0, 200.0)
                .at("StoreCoil", 250.0, 400.0);
            h.at("CascadeWall", 500.0, -200.0);
            h.at("CascadeEvaporator", 760.0, 0.0)
                .at("R134aCompressor", 1000.0, 0.0)
                .at("AirCondenser", 1240.0, 0.0)
                .at("R134aReceiver", 1240.0, 200.0)
                .at("R134aValve", 1000.0, 200.0);
            h.at("ColdStore", 500.0, 400.0).at("StoreWalls", 740.0, 400.0).at("Outdoor", 980.0, 400.0);
        }
        "ref_ecompressor_ac" => {
            h.at("Supply48V", 0.0, 0.0).at("MotorCurrent", 200.0, 0.0).at("Motor", 400.0, 0.0).at("GND", 200.0, 170.0);
            h.at("CompressorMount", 400.0, -170.0).size("CompressorMount", 64.0, 52.0);
            h.at("MotorCase", 400.0, 220.0).size("MotorCase", 96.0, 68.0);
            h.at("MotorCooling", 400.0, 420.0).size("MotorCooling", 92.0, 60.0);
            h.at("CompressorShaft", 620.0, 0.0).at("Compressor", 840.0, 190.0);
            h.at("Condenser", 1090.0, 0.0).at("ReceiverDrier", 1340.0, 0.0).at("TXV", 1590.0, 190.0).at(
                "Evaporator",
                1215.0,
                380.0,
            );
            h.at("Cabin", 1215.0, 570.0)
                .at("SolarLoad", 970.0, 570.0)
                .at("BodyShell", 1460.0, 570.0)
                .at("Ambient", 1700.0, 570.0);
            h.via("MotorCooling", "Ambient", &[(400.0, 700.0), (1700.0, 700.0)]);
        }
        "el_bridge_dc" => {
            h.at("V10", 0.0, 170.0)
                .at("R1", 250.0, 0.0)
                .at("R2", 500.0, 0.0)
                .at("R3", 250.0, 170.0)
                .at("Rx", 500.0, 170.0)
                .at("Rd", 250.0, 340.0)
                .at("D1", 500.0, 340.0);
            h.at("Bridge", 375.0, 85.0).at("Vdiode", 620.0, 255.0).at("GND", 740.0, 170.0);
            h.via("V10", "GND", &[(0.0, 450.0), (740.0, 450.0)]);
        }
        "el_sallen_key_ac" => {
            h.at("Vin", 0.0, 200.0)
                .at("R1", 230.0, 200.0)
                .at("R2", 470.0, 200.0)
                .at("OpAmp", 760.0, 200.0)
                .at("Vout", 1000.0, 200.0);
            h.at("C1", 500.0, 30.0).at("C2", 620.0, 390.0).at("GND", 480.0, 560.0);
        }
        "el_ev_charger" | "el_ev_charger_step" => {
            for (k, ph) in ["A", "B", "C"].iter().enumerate() {
                let y = 130.0 + 170.0 * k as f32;
                h.at(&format!("Grid{ph}"), 0.0, y).at(&format!("Lboost{ph}"), 230.0, y);
            }
            h.at("AFE", 480.0, 300.0).at("AFE_Ctrl", 480.0, 60.0);
            h.at("Cdc", 720.0, 130.0).at("Vlink", 870.0, 130.0).at("GND_grid", 720.0, -30.0);
            h.at("HB1", 720.0, 300.0).at("Lk", 930.0, 300.0).at("HFT", 1130.0, 300.0).at("Lm", 1130.0, 130.0);
            h.at("HB2", 1330.0, 300.0).at("DAB_Ctrl", 1030.0, 50.0);
            h.at("Cout", 1540.0, 300.0).at("Vout", 1540.0, 130.0).at("GND_out", 1540.0, 480.0);
            h.at("Rbat", 1740.0, 300.0).at("Battery", 1940.0, 300.0).at("Load", 1740.0, 300.0);
        }
        "el_sst_ev_dcfc" | "el_sst_ev_dcfc_load_step" | "opt_sst_dab_design" | "opt_sst_afe_filter" => {
            for (k, ph) in ["A", "B", "C"].iter().enumerate() {
                let y = 130.0 + 170.0 * k as f32;
                h.at(&format!("Grid{ph}"), 0.0, y).at(&format!("Lboost{ph}"), 230.0, y);
            }
            h.at("AFE", 480.0, 300.0).size("AFE", 120.0, 110.0);
            h.at("AFE_Ctrl", 480.0, 60.0).size("AFE_Ctrl", 110.0, 64.0);
            h.at("Cdc", 720.0, 130.0).at("Vlink", 870.0, 130.0).at("GND_grid", 720.0, -30.0);
            h.at("HB1", 720.0, 300.0).size("HB1", 110.0, 88.0);
            h.at("Lk", 930.0, 300.0);
            h.at("HFT", 1130.0, 300.0).size("HFT", 104.0, 84.0);
            h.at("Lm", 1130.0, 130.0).size("Lm", 104.0, 60.0);
            h.at("HB2", 1330.0, 300.0).size("HB2", 110.0, 88.0);
            h.at("DAB_Ctrl", 1030.0, 50.0).size("DAB_Ctrl", 110.0, 64.0);
            h.at("Cout", 1540.0, 300.0).at("Vout", 1540.0, 130.0).at("GND_out", 1540.0, 480.0);
            h.at("Iout", 1740.0, 300.0)
                .at("Rbat", 1940.0, 300.0)
                .at("Load", 1940.0, 300.0)
                .at("Battery", 2140.0, 300.0);
        }
        "opt_ev_charger_dab" => {
            for (k, ph) in ["A", "B", "C"].iter().enumerate() {
                let y = 120.0 + 220.0 * k as f32;
                h.at(&format!("Grid{ph}"), 0.0, y)
                    .at(&format!("Lgrid{ph}"), 180.0, y)
                    .at(&format!("Lconv{ph}"), 420.0, y)
                    .at(&format!("Cfilt{ph}"), 300.0, y + 95.0)
                    .at(&format!("Rdamp{ph}"), 430.0, y + 95.0);
            }
            h.at("AFE", 680.0, 340.0).size("AFE", 120.0, 110.0);
            h.at("AFE_Ctrl", 680.0, 10.0).size("AFE_Ctrl", 110.0, 64.0);
            h.at("Cdc", 900.0, 160.0).at("Vlink", 1060.0, 160.0).at("GND_grid", 900.0, -10.0);
            h.at("HB1", 940.0, 340.0).size("HB1", 110.0, 88.0);
            h.at("Lk", 1140.0, 340.0);
            h.at("HFT", 1340.0, 340.0).size("HFT", 104.0, 84.0);
            h.at("Lm", 1340.0, 160.0).size("Lm", 104.0, 60.0);
            h.at("HB2", 1540.0, 340.0).size("HB2", 110.0, 88.0);
            h.at("DAB_Ctrl", 1240.0, 10.0).size("DAB_Ctrl", 110.0, 64.0);
            h.at("Cout", 1740.0, 340.0).at("Vout", 1740.0, 160.0).at("GND_out", 1740.0, 540.0);
            h.at("Iout", 1920.0, 340.0).at("Load", 2100.0, 340.0);
        }
        "cfd_drone" => {
            let y = |k: usize| 230.0 * k as f32;
            h.at("Battery", 0.0, 330.0)
                .at("Battery current", 340.0, 330.0)
                .at("GND", 300.0, 1120.0);
            h.via("Battery", "GND", &[(0.0, 1120.0)]);
            for k in 1..=4usize {
                let yk = y(k - 1);
                h.at(&format!("ESC {k}"), 560.0, yk).at(&format!("FOC {k}"), 700.0, yk - 108.0).at(
                    &format!("Motor {k}"),
                    860.0,
                    yk,
                );
                h.at(&format!("Rotor {k}"), 1090.0, yk).at(&format!("Prop {k}"), 1320.0, yk).at(
                    &format!("Motor {k} housing"),
                    1090.0,
                    yk + 112.0,
                );
                h.via(&format!("ESC {k}"), "GND", &[(490.0 - 8.0 * k as f32, yk), (490.0 - 8.0 * k as f32, 1120.0)]);
                h.via(&format!("Motor {k}"), "Airframe", &[(860.0, yk - 50.0)]);
            }
            h.at("Airframe", 1520.0, 345.0).size("Airframe", 70.0, 940.0);
            h.at("Air", 1520.0, -420.0).at("Airframe flow", 1520.0, -255.0).at("Launch pad flow", 1740.0, -255.0);
            // the pad's flow object runs down the right edge of the map, clear of the sensor column
            h.via("Launch pad flow", "Launch pad", &[(1900.0, -255.0), (1900.0, 900.0)]);
            h.at("FlightControllerIMU", 1740.0, 360.0).size("FlightControllerIMU", 112.0, 52.0);
            h.at("Height", 1740.0, 600.0).at("Guide rail", 1520.0, 1120.0).at("Ground", 1520.0, 1270.0).at(
                "Launch pad",
                1740.0,
                900.0,
            );
        }
        "rocket_nozzle_gimbal_3d" => {
            // mechanics on top: ground on the left, the gimbal and its two actuators in a column (B to ground on the left, A to the
            // engine on the right), the engine above the nozzle ('mount' on the nozzle's top); the gas chain in the row below
            h.at("Ground", 0.0, 170.0).size("Ground", 64.0, 48.0);
            h.at("TVCyaw", 250.0, 50.0).size("TVCyaw", 84.0, 52.0);
            h.at("Gimbal", 250.0, 170.0).size("Gimbal", 96.0, 60.0);
            h.at("TVCpitch", 250.0, 290.0).size("TVCpitch", 84.0, 52.0);
            h.at("Engine", 620.0, 170.0).size("Engine", 150.0, 76.0);
            h.at("Chamber", 250.0, 470.0).size("Chamber", 110.0, 72.0);
            h.at("Nozzle", 620.0, 470.0).size("Nozzle", 200.0, 100.0);
            h.at("BackPressure", 950.0, 470.0).size("BackPressure", 96.0, 64.0);
            h.at("GasSetup", 0.0, 470.0).size("GasSetup", 60.0, 48.0);
        }
        "cfd_chem_reactor_wall_3d" => {
            // gas row (feed → reactor → outlet → exhaust), the shell below the reactor, the tube and its duct in the row below
            h.at("Premix feed", 0.0, 0.0).size("Premix feed", 92.0, 60.0);
            h.at("Reactor", 240.0, 0.0).size("Reactor", 132.0, 88.0);
            h.at("Outlet", 450.0, 0.0).size("Outlet", 76.0, 56.0);
            h.at("Exhaust", 620.0, 0.0).size("Exhaust", 72.0, 52.0);
            h.at("GasSetup", 620.0, -110.0).size("GasSetup", 60.0, 48.0);
            h.at("Shell", 240.0, 190.0).size("Shell", 112.0, 70.0);
            h.at("Reactor tube", 240.0, 380.0).size("Reactor tube", 132.0, 92.0);
            h.at("Cross-flow duct", 540.0, 380.0).size("Cross-flow duct", 200.0, 124.0);
            h.at("Wake probe", 790.0, 380.0).size("Wake probe", 60.0, 48.0);
        }
        "cfd_chem_combustor_hx_3d" => {
            // gas path in one row (air → combustor → three passes with orifices → stack); every pass has its tube wall below it and its CFD tube below that; the duct spans all three tubes
            let xo = [390.0, 710.0, 1030.0, 1350.0];
            let xp = [550.0, 870.0, 1190.0];
            h.at("Air blower", 0.0, 0.0).size("Air blower", 92.0, 60.0);
            h.at("Combustor", 200.0, 0.0).size("Combustor", 136.0, 92.0);
            h.at("Stack", 1490.0, 0.0).size("Stack", 72.0, 52.0);
            h.at("Tube fins", 1360.0, 380.0).size("Tube fins", 70.0, 48.0);
            h.at("GasSetup", 200.0, -110.0).size("GasSetup", 60.0, 48.0);
            for k in 0..4 {
                h.at(&format!("Orifice {}", k + 1), xo[k], 0.0).size(&format!("Orifice {}", k + 1), 70.0, 52.0);
            }
            for k in 0..3 {
                h.at(&format!("Pass {}", k + 1), xp[k], 0.0).size(&format!("Pass {}", k + 1), 112.0, 76.0);
                h.at(&format!("Tube {} wall", k + 1), xp[k], 190.0).size(&format!("Tube {} wall", k + 1), 100.0, 64.0);
                h.at(&format!("Tube {}", k + 1), xp[k], 380.0).size(&format!("Tube {}", k + 1), 112.0, 80.0);
            }
            h.at("Duct", 870.0, 590.0).size("Duct", 1000.0, 112.0);
            h.at("Outlet probe", 1500.0, 590.0).size("Outlet probe", 64.0, 48.0);
        }
        "cfd_chem_thermal_explosion_3d" => {
            // vessel above its wall node, heater to the left of the node, the sphere and its duct in the row below
            h.at("H2-air vessel", 330.0, 0.0).size("H2-air vessel", 150.0, 96.0);
            h.at("GasSetup", 80.0, -100.0).size("GasSetup", 60.0, 48.0);
            h.at("Heater", 60.0, 200.0).size("Heater", 84.0, 60.0);
            h.at("Vessel wall", 330.0, 200.0).size("Vessel wall", 120.0, 76.0);
            h.at("Finned sphere", 330.0, 400.0).size("Finned sphere", 132.0, 92.0);
            h.at("Cooling-air duct", 650.0, 400.0).size("Cooling-air duct", 200.0, 124.0);
            h.at("Wake probe", 900.0, 400.0).size("Wake probe", 60.0, 48.0);
        }
        "ctl_pump_flow_cooling" => {
            // controller on top of the pump drive (shaft lane), the heat path in one row: module loss → cold plate →
            // channels ⇄ pump ⇄ radiator → ambient; the return flow runs below it
            h.at("PlatePID", 640.0, 40.0).size("PlatePID", 112.0, 68.0);
            h.at("PumpMotor", 640.0, 180.0).size("PumpMotor", 92.0, 64.0);
            h.at("PumpShaft", 820.0, 180.0).size("PumpShaft", 64.0, 52.0);
            h.at("Load", 70.0, 330.0).size("Load", 60.0, 48.0);
            h.at("ColdPlate", 250.0, 330.0).size("ColdPlate", 132.0, 88.0);
            h.at("PlateToCoolant", 450.0, 330.0).size("PlateToCoolant", 84.0, 60.0);
            h.at("Channels", 640.0, 330.0).size("Channels", 100.0, 72.0);
            h.at("Pump", 820.0, 330.0).size("Pump", 120.0, 84.0);
            h.at("Radiator", 1010.0, 330.0).size("Radiator", 120.0, 88.0);
            h.at("RadiatorUA", 1190.0, 330.0).size("RadiatorUA", 84.0, 60.0);
            h.at("Ambient", 1360.0, 330.0).size("Ambient", 60.0, 48.0);
            h.at("Return", 820.0, 470.0).size("Return", 84.0, 60.0);
        }
        "ctl_cruise_control" => {
            // controller above the actuator it drives; actuator → car → grade force in one row, drag and ground below
            h.at("CruisePID", 150.0, 40.0).size("CruisePID", 112.0, 68.0);
            h.at("Drive", 150.0, 220.0).size("Drive", 108.0, 76.0);
            h.at("Car", 400.0, 220.0).size("Car", 152.0, 100.0);
            h.at("Hill", 650.0, 220.0).size("Hill", 64.0, 50.0);
            h.at("Drag", 400.0, 390.0).size("Drag", 84.0, 60.0);
            h.at("Ground", 150.0, 400.0).size("Ground", 60.0, 48.0);
            // the guide line runs around the left of the actuator instead of through its name
            h.via("Drive", "Ground", &[(40.0, 220.0), (40.0, 400.0)]);
        }
        "el_loudspeaker" => {
            // amplifier → coil current → voice coil in one row, ground and impedance probe below
            h.at("Amplifier", 100.0, 150.0).size("Amplifier", 92.0, 68.0);
            h.at("CoilCurrent", 300.0, 150.0).size("CoilCurrent", 70.0, 52.0);
            h.at("Woofer", 520.0, 150.0).size("Woofer", 132.0, 88.0);
            h.at("Impedance", 100.0, 350.0).size("Impedance", 76.0, 56.0);
            h.at("GND", 300.0, 350.0).size("GND", 64.0, 52.0);
        }
        "th_room_thermostat" => {
            // electrical row (mains → thermostat → heater) with ground below, thermal row above: both heat flows meet in the room, then envelope and outdoor
            h.at("Mains", 90.0, 330.0).size("Mains", 92.0, 68.0);
            h.at("Thermostat", 270.0, 330.0).size("Thermostat", 112.0, 70.0);
            h.at("Heater", 470.0, 330.0).size("Heater", 92.0, 64.0);
            h.at("GND", 270.0, 500.0).size("GND", 64.0, 52.0);
            h.at("Room", 370.0, 140.0).size("Room", 124.0, 80.0);
            h.at("Envelope", 590.0, 140.0).size("Envelope", 92.0, 64.0);
            h.at("Outdoor", 760.0, 140.0).size("Outdoor", 84.0, 60.0);
        }
        "el_ev_battery_thermal" => {
            // drive cycle and module (with ground below) → module mass → cold plate → coolant node; the pump and return hose run between the coolant node and the radiator node below it; the pump controller sits between the module mass and the pump
            h.at("DriveCycle", 80.0, 170.0).size("DriveCycle", 88.0, 64.0);
            h.at("Module", 270.0, 170.0).size("Module", 112.0, 80.0);
            h.at("GND", 175.0, 350.0).size("GND", 64.0, 52.0);
            h.at("ModuleMass", 470.0, 170.0).size("ModuleMass", 104.0, 72.0);
            h.at("ColdPlate", 650.0, 170.0).size("ColdPlate", 88.0, 64.0);
            h.at("PlateCoolant", 840.0, 170.0).size("PlateCoolant", 104.0, 72.0);
            h.at("Pump", 720.0, 320.0).size("Pump", 100.0, 72.0);
            h.at("ReturnHose", 960.0, 320.0).size("ReturnHose", 88.0, 64.0);
            h.at("RadiatorCoolant", 840.0, 470.0).size("RadiatorCoolant", 104.0, 72.0);
            h.at("Radiator", 650.0, 470.0).size("Radiator", 92.0, 66.0);
            h.at("PumpController", 520.0, 320.0).size("PumpController", 112.0, 68.0);
        }
        "el_pv_offgrid" => {
            // module → battery → load in one row, ground below the battery, module mass and wind convection below the module
            h.at("Module", 120.0, 150.0).size("Module", 120.0, 88.0);
            h.at("LFP", 360.0, 150.0).size("LFP", 150.0, 100.0);
            h.at("Load", 600.0, 150.0).size("Load", 92.0, 68.0);
            h.at("GND", 360.0, 330.0).size("GND", 64.0, 52.0);
            h.at("ModuleMass", 120.0, 330.0).size("ModuleMass", 110.0, 74.0);
            h.at("Wind", 120.0, 500.0).size("Wind", 90.0, 64.0);
        }
        "el_peltier_fridge" => {
            // two Peltier modules: the fridge (supply → TEC; cold side → cabinet → insulation → ambient, hot side → sink fan → ambient) and, below it, the exhaust-heat generator (TEG → load; hot face to exhaust, cold face to engine coolant); the thermostat PID sits above the cold-side row
            h.at("Supply", 80.0, 300.0).size("Supply", 92.0, 68.0);
            h.at("TEC", 270.0, 300.0).size("TEC", 108.0, 84.0);
            h.at("GND", 175.0, 480.0).size("GND", 64.0, 52.0);
            h.at("ColdPlate", 470.0, 170.0).size("ColdPlate", 112.0, 72.0);
            h.at("InnerFan", 650.0, 170.0).size("InnerFan", 92.0, 64.0);
            h.at("Cabinet", 850.0, 170.0).size("Cabinet", 136.0, 92.0);
            h.at("Insulation", 1040.0, 170.0).size("Insulation", 92.0, 64.0);
            h.at("Ambient", 1230.0, 300.0).size("Ambient", 100.0, 68.0);
            h.at("HeatSink", 470.0, 430.0).size("HeatSink", 112.0, 72.0);
            h.at("SinkFan", 650.0, 430.0).size("SinkFan", 92.0, 64.0);
            h.at("Thermostat PID", 400.0, 40.0).size("Thermostat PID", 116.0, 68.0);
            h.at("Load", 80.0, 720.0).size("Load", 92.0, 68.0);
            h.at("TEG", 270.0, 720.0).size("TEG", 108.0, 84.0);
            h.at("GND2", 175.0, 900.0).size("GND2", 64.0, 52.0);
            h.at("HotFace", 470.0, 640.0).size("HotFace", 100.0, 68.0);
            h.at("ExhaustContact", 650.0, 640.0).size("ExhaustContact", 100.0, 64.0);
            h.at("Exhaust", 840.0, 640.0).size("Exhaust", 92.0, 64.0);
            h.at("ColdFace", 470.0, 800.0).size("ColdFace", 100.0, 68.0);
            h.at("CoolantContact", 650.0, 800.0).size("CoolantContact", 100.0, 64.0);
            h.at("EngineCoolant", 840.0, 800.0).size("EngineCoolant", 100.0, 64.0);
        }
        "el_battery_runaway_propagation" => {
            // ground bus on top; one column per cell (cell and balancer on top, cell mass below, decomposition and cooling under the mass), contacts between the masses; the internal short of cell 1 sits left of it
            h.at("GND", 850.0, 50.0).size("GND", 1700.0, 40.0);
            h.at("InternalShort", 215.0, 290.0).size("InternalShort", 88.0, 62.0);
            h.at("ShortBreakdown", 60.0, 290.0).size("ShortBreakdown", 96.0, 66.0);
            h.at("Cell1", 380.0, 290.0).size("Cell1", 104.0, 76.0);
            h.at("Cell1Mass", 380.0, 470.0).size("Cell1Mass", 108.0, 74.0);
            h.at("Cell1Decomposition", 295.0, 620.0).size("Cell1Decomposition", 104.0, 62.0);
            h.at("Cell1Cooling", 465.0, 620.0).size("Cell1Cooling", 96.0, 62.0);
            h.at("Contact12", 550.0, 470.0).size("Contact12", 84.0, 58.0);
            h.at("Cell2", 720.0, 290.0).size("Cell2", 104.0, 76.0);
            h.at("Cell2Mass", 720.0, 470.0).size("Cell2Mass", 108.0, 74.0);
            h.at("Cell2Decomposition", 635.0, 620.0).size("Cell2Decomposition", 104.0, 62.0);
            h.at("Cell2Cooling", 805.0, 620.0).size("Cell2Cooling", 96.0, 62.0);
            h.at("Cell2Balancer", 870.0, 290.0).size("Cell2Balancer", 80.0, 58.0);
            h.at("Contact23", 890.0, 470.0).size("Contact23", 84.0, 58.0);
            h.at("Cell3", 1060.0, 290.0).size("Cell3", 104.0, 76.0);
            h.at("Cell3Mass", 1060.0, 470.0).size("Cell3Mass", 108.0, 74.0);
            h.at("Cell3Decomposition", 975.0, 620.0).size("Cell3Decomposition", 104.0, 62.0);
            h.at("Cell3Cooling", 1145.0, 620.0).size("Cell3Cooling", 96.0, 62.0);
            h.at("Cell3Balancer", 1210.0, 290.0).size("Cell3Balancer", 80.0, 58.0);
            h.at("Contact34", 1230.0, 470.0).size("Contact34", 84.0, 58.0);
            h.at("Cell4", 1400.0, 290.0).size("Cell4", 104.0, 76.0);
            h.at("Cell4Mass", 1400.0, 470.0).size("Cell4Mass", 108.0, 74.0);
            h.at("Cell4Decomposition", 1315.0, 620.0).size("Cell4Decomposition", 104.0, 62.0);
            h.at("Cell4Cooling", 1485.0, 620.0).size("Cell4Cooling", 96.0, 62.0);
            h.at("Cell4Balancer", 1550.0, 290.0).size("Cell4Balancer", 80.0, 58.0);
        }
        "ref_heat_pump_pid" => {
            // two heat pumps, A above B: refrigerant ring (compressor, condenser, receiver, valve, evaporator) with the room, envelope and occupants below it; the outdoor node is one tall box on the left; the speed controller sits inside the ring of unit A
            h.at("Outdoor", 60.0, 415.0).size("Outdoor", 72.0, 700.0);
            h.at("CompressorA", 330.0, 200.0).size("CompressorA", 104.0, 76.0);
            h.at("CondenserA", 330.0, 50.0).size("CondenserA", 104.0, 76.0);
            h.at("ReceiverA", 520.0, 50.0).size("ReceiverA", 64.0, 76.0);
            h.at("TXVA", 710.0, 50.0).size("TXVA", 68.0, 60.0);
            h.at("EvaporatorA", 710.0, 200.0).size("EvaporatorA", 104.0, 76.0);
            h.at("RoomA", 710.0, 340.0).size("RoomA", 104.0, 70.0);
            h.at("EnvelopeA", 500.0, 340.0).size("EnvelopeA", 90.0, 62.0);
            h.at("OccupantsA", 910.0, 340.0).size("OccupantsA", 90.0, 62.0);
            h.at("CompressorB", 330.0, 640.0).size("CompressorB", 104.0, 76.0);
            h.at("CondenserB", 330.0, 490.0).size("CondenserB", 104.0, 76.0);
            h.at("ReceiverB", 520.0, 490.0).size("ReceiverB", 64.0, 76.0);
            h.at("TXVB", 710.0, 490.0).size("TXVB", 68.0, 60.0);
            h.at("EvaporatorB", 710.0, 640.0).size("EvaporatorB", 104.0, 76.0);
            h.at("RoomB", 710.0, 780.0).size("RoomB", 104.0, 70.0);
            h.at("EnvelopeB", 500.0, 780.0).size("EnvelopeB", 90.0, 62.0);
            h.at("OccupantsB", 910.0, 780.0).size("OccupantsB", 90.0, 62.0);
            h.at("SpeedControllerA", 520.0, 142.0).size("SpeedControllerA", 108.0, 52.0);
            // the envelope of room B lies below the outdoor box: its line drops straight from Outdoor and runs level into the envelope
            h.via("Outdoor", "EnvelopeB", &[(60.0, 780.0)]);
        }
        "app_wind_turbine" => {
            // grid phases and neutral on the left, generator, then the shaft line to the rotor
            h.at("N", 60.0, 260.0).size("N", 68.0, 52.0);
            h.at("GridA", 240.0, 110.0).size("GridA", 92.0, 64.0);
            h.at("GridB", 240.0, 260.0).size("GridB", 92.0, 64.0);
            h.at("GridC", 240.0, 410.0).size("GridC", 92.0, 64.0);
            h.at("Generator", 480.0, 260.0).size("Generator", 120.0, 92.0);
            h.at("HighSpeedShaft", 660.0, 260.0).size("HighSpeedShaft", 88.0, 60.0);
            h.at("Gearbox", 820.0, 260.0).size("Gearbox", 104.0, 76.0);
            h.at("GearInput", 980.0, 260.0).size("GearInput", 88.0, 60.0);
            h.at("LowSpeedShaft", 1140.0, 260.0).size("LowSpeedShaft", 100.0, 64.0);
            h.at("Rotor", 1300.0, 260.0).size("Rotor", 92.0, 64.0);
            h.at("WindRotor", 1300.0, 110.0).size("WindRotor", 96.0, 64.0);
            h.at("Energy", 60.0, 440.0).size("Energy", 64.0, 52.0);
        }
        "gas_microturbine_genset" => {
            // gas path in a row, the spool below the compressor / turbine with the starter and the generator, load bank and ground below
            h.at("Atmosphere", 70.0, 100.0).size("Atmosphere", 88.0, 64.0);
            h.at("InletDuct", 230.0, 100.0).size("InletDuct", 88.0, 60.0);
            h.at("Compressor", 410.0, 100.0).size("Compressor", 108.0, 80.0);
            h.at("Combustor", 590.0, 100.0).size("Combustor", 108.0, 80.0);
            h.at("Turbine", 770.0, 100.0).size("Turbine", 108.0, 80.0);
            h.at("ExhaustDuct", 950.0, 100.0).size("ExhaustDuct", 88.0, 60.0);
            h.at("Stack", 1110.0, 100.0).size("Stack", 88.0, 64.0);
            h.at("GasSetup", 70.0, 270.0).size("GasSetup", 64.0, 52.0);
            h.at("Spool", 590.0, 290.0).size("Spool", 300.0, 56.0);
            h.at("Starter", 330.0, 290.0).size("Starter", 92.0, 64.0);
            h.at("Generator", 590.0, 440.0).size("Generator", 108.0, 80.0);
            h.at("GensetFrame", 380.0, 440.0).size("GensetFrame", 64.0, 52.0);
            h.at("GenStator", 590.0, 600.0).size("GenStator", 96.0, 68.0);
            h.at("GenCooling", 380.0, 600.0).size("GenCooling", 92.0, 60.0);
            h.at("LoadBank", 800.0, 400.0).size("LoadBank", 88.0, 60.0);
            h.at("GND", 800.0, 530.0).size("GND", 64.0, 52.0);
        }
        "ref_cold_room" => {
            // refrigerant ring on top (condenser, receiver, valve / compressor, unit cooler), room and goods below it with the door heat load and the insulated walls to the outdoor node
            h.at("Condenser", 300.0, 80.0).size("Condenser", 108.0, 80.0);
            h.at("Receiver", 500.0, 80.0).size("Receiver", 68.0, 80.0);
            h.at("TXV", 700.0, 80.0).size("TXV", 72.0, 60.0);
            h.at("Compressor", 300.0, 230.0).size("Compressor", 108.0, 80.0);
            h.at("UnitCooler", 700.0, 230.0).size("UnitCooler", 108.0, 80.0);
            h.at("RoomAndGoods", 500.0, 390.0).size("RoomAndGoods", 116.0, 76.0);
            h.at("DoorOpenings", 300.0, 390.0).size("DoorOpenings", 92.0, 64.0);
            h.at("InsulatedWalls", 720.0, 390.0).size("InsulatedWalls", 100.0, 64.0);
            h.at("Outdoor", 900.0, 390.0).size("Outdoor", 92.0, 64.0);
        }
        "app_elevator_hoist" => {
            // drive on the left (supply, inverter, FOC, motor), shaft line to the drum, car above and counterweight below the drum, guides and bearing to the frame on the right
            h.at("Vdc", 70.0, 260.0).size("Vdc", 88.0, 64.0);
            h.at("Inverter", 260.0, 260.0).size("Inverter", 112.0, 98.0);
            h.at("GND", 165.0, 440.0).size("GND", 64.0, 52.0);
            h.at("SpeedControl", 360.0, 100.0).size("SpeedControl", 116.0, 64.0);
            h.at("Motor", 470.0, 260.0).size("Motor", 112.0, 80.0);
            h.at("MotorShaft", 650.0, 260.0).size("MotorShaft", 88.0, 60.0);
            h.at("HoldingBrake", 650.0, 110.0).size("HoldingBrake", 92.0, 64.0);
            h.at("Gear20", 800.0, 260.0).size("Gear20", 88.0, 64.0);
            h.at("DrumShaft", 940.0, 260.0).size("DrumShaft", 88.0, 60.0);
            h.at("ShaftToDrum", 1090.0, 260.0).size("ShaftToDrum", 96.0, 60.0);
            h.at("Drum", 1260.0, 260.0).size("Drum", 100.0, 84.0);
            h.at("DrumBearing", 1430.0, 260.0).size("DrumBearing", 92.0, 64.0);
            h.at("CarRope", 1260.0, 130.0).size("CarRope", 92.0, 64.0);
            h.at("Car", 1260.0, 20.0).size("Car", 104.0, 68.0);
            h.at("CounterweightRope", 1260.0, 390.0).size("CounterweightRope", 100.0, 64.0);
            h.at("Counterweight", 1260.0, 500.0).size("Counterweight", 104.0, 68.0);
            h.at("CarGuide", 1430.0, 20.0).size("CarGuide", 92.0, 64.0);
            h.at("CounterweightGuide", 1430.0, 500.0).size("CounterweightGuide", 104.0, 64.0);
            h.at("Frame", 1620.0, 260.0).size("Frame", 48.0, 560.0);
            h.at("HoistwayRails", 1760.0, 260.0).size("HoistwayRails", 104.0, 56.0);
            h.at("HoistMachine", 1760.0, 360.0).size("HoistMachine", 104.0, 56.0);
            h.at("Energy", 70.0, 520.0).size("Energy", 64.0, 52.0);
        }
        "app_washing_machine" => {
            // drive on the left (supply, inverter, FOC, motor), shaft to the drum with the laundry above, bearing to the tub, suspension (springs, dampers, plane joint) between tub and cabinet
            h.at("Vdc", 50.0, 260.0).size("Vdc", 88.0, 64.0);
            h.at("BusCurrent", 155.0, 260.0).size("BusCurrent", 60.0, 48.0);
            h.at("Inverter", 275.0, 260.0).size("Inverter", 112.0, 98.0);
            h.at("GND", 165.0, 440.0).size("GND", 64.0, 52.0);
            h.at("SpeedControl", 360.0, 100.0).size("SpeedControl", 116.0, 64.0);
            h.at("Motor", 470.0, 260.0).size("Motor", 112.0, 80.0);
            h.at("MotorShaft", 650.0, 260.0).size("MotorShaft", 88.0, 60.0);
            h.at("DirectDrive", 810.0, 260.0).size("DirectDrive", 96.0, 60.0);
            h.at("Drum", 1000.0, 260.0).size("Drum", 104.0, 84.0);
            h.at("LaundryOnDrum", 1000.0, 135.0).size("LaundryOnDrum", 96.0, 64.0);
            h.at("Laundry", 1000.0, 20.0).size("Laundry", 92.0, 64.0);
            h.at("DrumBearing", 1160.0, 260.0).size("DrumBearing", 92.0, 64.0);
            h.at("Tub", 1380.0, 260.0).size("Tub", 230.0, 88.0);
            h.at("TubIMU", 1320.0, 130.0).size("TubIMU", 64.0, 48.0);
            h.at("TubOrbit", 1440.0, 130.0).size("TubOrbit", 60.0, 48.0);
            h.at("SpringL", 1170.0, 450.0).size("SpringL", 80.0, 60.0);
            h.at("DamperL", 1265.0, 450.0).size("DamperL", 80.0, 60.0);
            h.at("DrumPlane", 1360.0, 450.0).size("DrumPlane", 88.0, 60.0);
            h.at("DamperR", 1455.0, 450.0).size("DamperR", 80.0, 60.0);
            h.at("SpringR", 1550.0, 450.0).size("SpringR", 80.0, 60.0);
            h.at("Cabinet", 1370.0, 640.0).size("Cabinet", 560.0, 44.0);
            h.at("WasherCabinet", 1760.0, 640.0).size("WasherCabinet", 112.0, 56.0);
        }
        "gas_engine_cooling" => {
            // crankshaft lane above the gas path driving the coolant pump directly, gas path in the middle row,
            // coolant circuit in the row below: liner and head → wall heat transfer → jacket → pump / return hose → radiator → air
            h.at("Dyno", 260.0, -60.0).size("Dyno", 92.0, 64.0);
            h.at("Crankshaft", 700.0, -60.0).size("Crankshaft", 580.0, 48.0);
            h.at("IntakeAir", 70.0, 100.0).size("IntakeAir", 88.0, 64.0);
            h.at("IntakeRunner", 230.0, 100.0).size("IntakeRunner", 92.0, 60.0);
            h.at("Cylinder", 430.0, 100.0).size("Cylinder", 120.0, 92.0);
            h.at("ExhaustPipe", 640.0, 100.0).size("ExhaustPipe", 92.0, 60.0);
            h.at("Atmosphere", 810.0, 100.0).size("Atmosphere", 88.0, 64.0);
            h.at("GasSetup", 70.0, 250.0).size("GasSetup", 64.0, 52.0);
            h.at("LinerAndHead", 430.0, 270.0).size("LinerAndHead", 104.0, 72.0);
            h.at("WallToCoolant", 610.0, 270.0).size("WallToCoolant", 92.0, 60.0);
            h.at("CoolantJacket", 790.0, 270.0).size("CoolantJacket", 108.0, 76.0);
            h.at("Pump", 970.0, 190.0).size("Pump", 96.0, 68.0);
            h.at("ReturnHose", 970.0, 350.0).size("ReturnHose", 96.0, 68.0);
            h.at("Radiator", 1150.0, 270.0).size("Radiator", 108.0, 76.0);
            h.at("RadiatorAir", 1320.0, 270.0).size("RadiatorAir", 92.0, 64.0);
        }
        "th_ev_cable_cooling" => {
            // the charging circuit is the outer loop (charger left, plus conductor and pin along the top, vehicle battery right,
            // minus pin and conductor along the bottom); the oil loop runs inside it (supply row above the return row, the
            // connector volume at the vehicle end joins them); each conductor and pin hangs on the oil volume that cools it
            h.at("ChargerCurrent", 40.0, 480.0).size("ChargerCurrent", 88.0, 64.0);
            h.at("ConductorPlus", 720.0, 100.0).size("ConductorPlus", 92.0, 64.0);
            h.at("PinPlus", 1170.0, 100.0).size("PinPlus", 100.0, 70.0);
            h.at("VehicleBattery", 1600.0, 480.0).size("VehicleBattery", 88.0, 64.0);
            h.at("PinMinus", 1170.0, 860.0).size("PinMinus", 100.0, 70.0);
            h.at("ConductorMinus", 720.0, 860.0).size("ConductorMinus", 92.0, 64.0);
            h.at("GND", -70.0, 480.0).size("GND", 60.0, 48.0);
            h.at("Tank", 150.0, 420.0).size("Tank", 88.0, 64.0);
            h.at("RadiatorOil", 430.0, 420.0).size("RadiatorOil", 88.0, 64.0);
            h.at("SupplyHoseOil", 720.0, 420.0).size("SupplyHoseOil", 88.0, 64.0);
            h.at("ConnectorOil", 1170.0, 480.0).size("ConnectorOil", 80.0, 360.0);
            h.at("ReturnHoseOil", 720.0, 540.0).size("ReturnHoseOil", 88.0, 64.0);
            h.at("RadiatorCore", 430.0, 240.0).size("RadiatorCore", 88.0, 64.0);
            h.at("Pump", 290.0, 420.0).size("Pump", 84.0, 62.0);
            h.at("FlowRadiatorToSupply", 575.0, 420.0).size("FlowRadiatorToSupply", 108.0, 60.0);
            h.at("FlowSupplyToConnector", 945.0, 420.0).size("FlowSupplyToConnector", 116.0, 60.0);
            h.at("FlowConnectorToReturn", 945.0, 540.0).size("FlowConnectorToReturn", 116.0, 60.0);
            h.at("FlowReturnToTank", 430.0, 540.0).size("FlowReturnToTank", 84.0, 60.0);
            h.at("OilToCore", 430.0, 330.0).size("OilToCore", 70.0, 60.0);
            h.at("FanAir", 290.0, 240.0).size("FanAir", 70.0, 60.0);
            h.at("TankLoss", 150.0, 300.0).size("TankLoss", 70.0, 60.0);
            h.at("ConductorPlusToOil", 720.0, 260.0).size("ConductorPlusToOil", 96.0, 60.0);
            h.at("ConductorMinusToOil", 720.0, 700.0).size("ConductorMinusToOil", 100.0, 60.0);
            h.at("VehicleInlet", 1420.0, 480.0).size("VehicleInlet", 70.0, 60.0);
            h.at("PinPlusToOil", 1170.0, 215.0).size("PinPlusToOil", 70.0, 60.0);
            h.at("PinPlusToConductor", 945.0, 100.0).size("PinPlusToConductor", 96.0, 60.0);
            h.at("PinPlusToVehicle", 1420.0, 100.0).size("PinPlusToVehicle", 84.0, 60.0);
            h.at("PinMinusToOil", 1170.0, 745.0).size("PinMinusToOil", 70.0, 60.0);
            h.at("PinMinusToConductor", 945.0, 860.0).size("PinMinusToConductor", 100.0, 60.0);
            h.at("PinMinusToVehicle", 1420.0, 860.0).size("PinMinusToVehicle", 88.0, 60.0);
            h.via("ChargerCurrent", "ConductorPlus", &[(40.0, 100.0)]);
            h.via("ConductorPlus", "PinPlus", &[(720.0, 36.0), (1150.0, 36.0)]);
            h.via("PinPlus", "VehicleBattery", &[(1190.0, 20.0), (1600.0, 20.0)]);
            h.via("VehicleBattery", "PinMinus", &[(1600.0, 940.0), (1190.0, 940.0)]);
            h.via("PinMinus", "ConductorMinus", &[(1150.0, 924.0), (720.0, 924.0)]);
            h.via("ConductorMinus", "ChargerCurrent", &[(40.0, 860.0)]);
            h.via("FlowReturnToTank", "Tank", &[(150.0, 540.0)]);
        }
        "cfd_propeller" => {
            h.at("Motor", 0.0, 0.0).size("Motor", 92.0, 64.0);
            h.at("Prop shaft", 190.0, 0.0).size("Prop shaft", 64.0, 52.0);
            h.at("Prop", 420.0, 0.0).size("Prop", 170.0, 110.0);
            h.at("Test cell", 420.0, -210.0).size("Test cell", 240.0, 120.0);
            h.at("Slipstream probe", 690.0, -90.0).size("Slipstream probe", 76.0, 52.0);
            h.at("Stand", 420.0, 200.0).size("Stand", 100.0, 64.0);
            h.at("Rail", 230.0, 200.0).size("Rail", 70.0, 52.0);
            h.at("Load cell", 610.0, 200.0).size("Load cell", 76.0, 52.0);
            h.at("Ground", 420.0, 350.0).size("Ground", 60.0, 48.0);
            h.at("Air (acoustic)", 880.0, 0.0).size("Air (acoustic)", 170.0, 96.0);
            h.at("Rotor acoustics", 1130.0, 0.0).size("Rotor acoustics", 150.0, 96.0);
            h.at("Floor", 780.0, 170.0).size("Floor", 76.0, 52.0);
            h.at("Dome", 920.0, 170.0).size("Dome", 84.0, 56.0);
            h.at("Observers", 1070.0, 170.0).size("Observers", 100.0, 60.0);
        }
        "robot_delta" => {
            h.size("Base", 140.0, 560.0).at("Base", 0.0, 230.0);
            h.size("Platform", 140.0, 560.0).at("Platform", 960.0, 230.0);
            h.size("Grip", 56.0, 40.0)
                .at("Grip", 1130.0, 230.0)
                .size("Payload", 80.0, 60.0)
                .at("Payload", 1260.0, 230.0);
            for k in 0..3usize {
                let y = 230.0 * k as f32;
                let n = k + 1;
                h.at(&format!("J{n}"), 250.0, y + 35.0).at(&format!("J{n} PID"), 250.0, y - 70.0);
                h.size(&format!("Arm{n}"), 110.0, 56.0).at(&format!("Arm{n}"), 490.0, y);
                for (tag, dy) in [("a", -50.0f32), ("b", 50.0)] {
                    h.size(&format!("Rod{n}{tag}"), 70.0, 40.0).at(&format!("Rod{n}{tag}"), 730.0, y + dy);
                }
            }
        }
        "gearbox_housing_cms_nvh" => {
            // Lane 1 (drivetrain): stator -> drive motor -> input shaft -> helical stage -> output shaft -> load.
            h.at("Stator", 0.0, 120.0).size("Stator", 60.0, 48.0);
            h.at("DriveMotor", 170.0, 120.0).size("DriveMotor", 84.0, 64.0);
            h.at("InputShaft", 350.0, 120.0).size("InputShaft", 80.0, 56.0);
            h.at("HelicalStage", 540.0, 120.0).size("HelicalStage", 104.0, 76.0);
            h.at("OutputShaft", 730.0, 120.0).size("OutputShaft", 84.0, 56.0);
            h.at("OutputLoad", 910.0, 120.0).size("OutputLoad", 84.0, 60.0);
            // Lane 2 (housing & CMS NVH shell): probe -> housing body -> bearing tie -> CMS shell -> support.
            h.at("HousingProbe", 350.0, 290.0).size("HousingProbe", 68.0, 48.0);
            h.at("HousingBody", 540.0, 290.0).size("HousingBody", 92.0, 64.0);
            h.at("BearingTie", 730.0, 290.0).size("BearingTie", 84.0, 56.0);
            h.at("HousingShellCMS", 920.0, 290.0).size("HousingShellCMS", 124.0, 76.0);
            h.at("Support8", 1110.0, 290.0).size("Support8", 64.0, 48.0);
            // Optional/bottom probes aligned under their parent bodies.
            h.at("HousingVibrationIMU", 540.0, 440.0).size("HousingVibrationIMU", 116.0, 52.0);
            h.at("ShellEdgeProbe", 920.0, 440.0).size("ShellEdgeProbe", 76.0, 48.0);
            h.at("BearingForce", 350.0, 440.0).size("BearingForce", 76.0, 48.0);
            h.at("WhineRadiation", 730.0, 440.0).size("WhineRadiation", 112.0, 64.0);
        }
        "wind_gearbox_grid_fault_wec" => {
            // Lane 1 (control, grid fault, PLL/Park, phase monitors).
            h.at("LVRTGridFault", 80.0, 140.0).size("LVRTGridFault", 124.0, 84.0);
            h.at("GridPLL", 340.0, 40.0).size("GridPLL", 112.0, 60.0);
            h.at("GridPark", 560.0, 40.0).size("GridPark", 112.0, 60.0);
            h.at("ActVA", 340.0, 140.0).at("ActVB", 340.0, 230.0).at("ActVC", 340.0, 320.0);
            h.at("StatorCurrentMonitor", 740.0, 140.0).size("StatorCurrentMonitor", 128.0, 52.0);
            // Lane 2 (3-phase grid -> generator -> 3-stage drivetrain shaft line -> rotor).
            h.at("GridNeutral", 60.0, 540.0).size("GridNeutral", 76.0, 56.0);
            h.at("GridA", 240.0, 440.0).at("GridB", 240.0, 540.0).at("GridC", 240.0, 640.0);
            h.at("WindGenerator", 480.0, 540.0).size("WindGenerator", 112.0, 84.0);
            h.at("HSSShaft", 720.0, 540.0);
            h.at("HighSpeedStage", 920.0, 540.0).size("HighSpeedStage", 104.0, 72.0);
            h.at("InterShaft2", 1120.0, 540.0);
            h.at("InterGearStage", 1320.0, 540.0).size("InterGearStage", 104.0, 72.0);
            h.at("InterShaft1", 1520.0, 540.0);
            h.at("PlanetaryStage", 1720.0, 540.0).size("PlanetaryStage", 108.0, 76.0);
            h.at("RotorHub", 1920.0, 540.0);
            h.at("KaimalWindRotor", 2120.0, 540.0);
            h.at("RingHousing", 1720.0, 400.0);
            // Lane 3 (3D Chrono bodies, shaft couplers, bearings, and wide GearboxHousing bus).
            h.at("HSSCouple", 720.0, 740.0);
            h.at("HSSRotor3D", 920.0, 860.0);
            h.at("BrakeDiscMount", 920.0, 990.0).at("BrakeDisc", 920.0, 1120.0);
            h.at("RollerBearingA", 1090.0, 860.0).at("RollerBearingB", 1260.0, 860.0);
            h.at("BrakeCaliper3D", 1430.0, 860.0).at("CaliperMount", 1430.0, 990.0);
            h.at("GeneratorStator3D", 1610.0, 860.0).size("GeneratorStator3D", 124.0, 60.0);
            h.at("GenStatorMount", 1610.0, 990.0);
            h.at("PlanetaryStage3D", 1810.0, 860.0);
            h.at("PlanetaryCarrierBearing", 1810.0, 990.0).size("PlanetaryCarrierBearing", 132.0, 60.0);
            h.at("LSSCouple", 1920.0, 740.0);
            h.at("GearboxCasing3D", 2030.0, 860.0).at("CasingMount", 2030.0, 990.0);
            h.at("GearboxHousing", 1560.0, 1120.0).size("GearboxHousing", 1060.0, 56.0);
            // Lane 4 (thermal oil cooling loop + life/fatigue monitors + optional housing IMU).
            h.at("OilSump", 120.0, 1280.0).at("LubePump", 320.0, 1280.0);
            h.at("GearboxOilCooler", 520.0, 1280.0).size("GearboxOilCooler", 116.0, 60.0);
            h.at("GearboxThermalMass", 740.0, 1280.0).size("GearboxThermalMass", 136.0, 64.0);
            h.at("OilAirCooler", 320.0, 1420.0);
            h.at("RollerLifeWecMonitor", 1500.0, 1280.0).size("RollerLifeWecMonitor", 136.0, 60.0);
            h.at("GearToothFatigue", 1700.0, 1280.0).size("GearToothFatigue", 116.0, 60.0);
            h.at("GearboxHousingIMU", 1900.0, 1280.0).size("GearboxHousingIMU", 124.0, 52.0);
            // Explicit orthogonal routing for cross-lane signal, electrical, bearing, and heat buses.
            h.via("LVRTGridFault", "GridPark", &[(190.0, 140.0), (190.0, -20.0), (560.0, -20.0)]);
            h.via("LVRTGridFault", "GridPLL", &[(205.0, 40.0)]);
            h.via("LVRTGridFault", "ActVB", &[(205.0, 230.0)]);
            h.via("LVRTGridFault", "ActVC", &[(205.0, 320.0)]);
            h.via("GridA", "WindGenerator", &[(360.0, 440.0), (360.0, 520.0)]);
            h.via("GridC", "WindGenerator", &[(360.0, 640.0), (360.0, 560.0)]);
            h.via("GridA", "GridNeutral", &[(135.0, 440.0), (135.0, 525.0)]);
            h.via("GridC", "GridNeutral", &[(135.0, 640.0), (135.0, 555.0)]);
            h.via("HSSCouple", "HSSRotor3D", &[(720.0, 860.0)]);
            h.via("LSSCouple", "PlanetaryStage3D", &[(1810.0, 740.0)]);
            h.via("HSSRotor3D", "RollerBearingB", &[(920.0, 775.0), (1260.0, 775.0)]);
            h.via("RollerBearingA", "GearboxHousing", &[(1090.0, 1120.0)]);
            h.via("RollerBearingB", "GearboxHousing", &[(1260.0, 1120.0)]);
            h.via("WindGenerator", "GearboxThermalMass", &[(480.0, 635.0), (585.0, 635.0), (585.0, 1180.0), (770.0, 1180.0)]);
            h.via("HighSpeedStage", "GearboxThermalMass", &[(920.0, 622.0), (600.0, 622.0), (600.0, 1195.0), (750.0, 1195.0)]);
            h.via("InterGearStage", "GearboxThermalMass", &[(1320.0, 636.0), (615.0, 636.0), (615.0, 1210.0), (730.0, 1210.0)]);
            h.via("PlanetaryStage", "GearboxThermalMass", &[(1720.0, 650.0), (630.0, 650.0), (630.0, 1225.0), (710.0, 1225.0)]);
            h.via("OilSump", "OilAirCooler", &[(120.0, 1420.0)]);
            h.via("GearboxOilCooler", "OilAirCooler", &[(520.0, 1420.0)]);
        }
        _ => return false,
    }
    true
}
