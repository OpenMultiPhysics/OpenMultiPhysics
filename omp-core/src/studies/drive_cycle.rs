//! Drive-cycle and mission studies: a speed trace through a road-load model and the motor efficiency map
//! ([`crate::studies::effmap`]) gives traction power, losses and battery energy.
//!
//! # Cycles
//!
//! [`DriveCycle::wltp_class3`] (UN GTR 15 WLTC class 3b, 1800 s, 23.27 km), [`DriveCycle::ftp75`] (EPA FTP-75,
//! 1874 s, 17.77 km), [`DriveCycle::us06`] (EPA US06, 600 s, 12.89 km) and [`DriveCycle::nedc`] (UNECE R101 /
//! 70/220/EEC: 4 × ECE-15 + EUDC, 1180 s, idealized as piecewise-linear phases) at 1 Hz; or any trace from
//! [`DriveCycle::from_speed_kmh`].
//!
//! # Vehicle model (per interval `[t_k, t_{k+1}]`, mean speed `v`, acceleration `a`)
//!
//! ```text
//! F = m_eff·a + m·g·c_rr·cosθ + ½·ρ·(C_d·A)·v² + m·g·sinθ ,   m_eff = m + m_rot + n·J_m·i²/r²
//! ω_m = v·i / r ,   T_sh = F·r / (i·η_g·n)            (traction,  F > 0)
//!                   T_sh = F_reg·r·η_g / (i·n)          (braking:   F_reg = regen_share·|F|, limited by the map envelope)
//! P_in = n·(T_sh·ω_m + P_loss(ω_m, T_sh))              (electrical input of the machines, map lookup)
//! P_bat = (P_in + P_aux)/η_dis   (≥ 0)   or   (P_in + P_aux)·η_chg   (< 0, regeneration)
//! ```
//!
//! Traction beyond the map envelope is limited (the cycle is then not followed; the shortfall is reported as
//! `limited_s` and `unmet_wheel_wh`). Friction brakes absorb the braking force the machine does not take. At
//! standstill the machine is off and only the auxiliary power is drawn.

use crate::run::{CaseResult, ChannelMeta, empty_result};
use crate::studies::cycle_data::{FTP75_MPH_X10, US06_MPH_X10, WLTC_CLASS3_KMH_X10};
use crate::studies::effmap::EffMap;
use std::collections::BTreeMap;

const G: f64 = 9.80665;
const RPM: f64 = std::f64::consts::TAU / 60.0;

/// Speed trace on a time grid.
#[derive(Clone, Debug)]
pub struct DriveCycle {
    pub name: String,
    pub time: Vec<f64>,
    /// vehicle speed [m/s]
    pub speed_ms: Vec<f64>,
    /// road grade (rise over run) per sample; empty = flat
    pub grade: Vec<f64>,
}

impl DriveCycle {
    /// Cycle from speeds in km/h sampled every `dt` seconds starting at `t = 0`.
    pub fn from_speed_kmh(name: &str, dt: f64, kmh: &[f64]) -> DriveCycle {
        DriveCycle {
            name: name.into(),
            time: (0..kmh.len()).map(|k| dt * k as f64).collect(),
            speed_ms: kmh.iter().map(|v| v / 3.6).collect(),
            grade: Vec::new(),
        }
    }

    /// WLTC class 3b (UN GTR No. 15), 1801 samples.
    pub fn wltp_class3() -> DriveCycle {
        let kmh: Vec<f64> = WLTC_CLASS3_KMH_X10.iter().map(|&v| v as f64 / 10.0).collect();
        DriveCycle::from_speed_kmh("WLTP class 3", 1.0, &kmh)
    }

    /// EPA FTP-75 (UDDS + repeated transient phase), 1875 samples.
    pub fn ftp75() -> DriveCycle {
        let kmh: Vec<f64> = FTP75_MPH_X10.iter().map(|&v| v as f64 / 10.0 * 1.609_344).collect();
        DriveCycle::from_speed_kmh("FTP-75", 1.0, &kmh)
    }

    /// EPA US06 supplemental cycle, 601 samples.
    pub fn us06() -> DriveCycle {
        let kmh: Vec<f64> = US06_MPH_X10.iter().map(|&v| v as f64 / 10.0 * 1.609_344).collect();
        DriveCycle::from_speed_kmh("US06", 1.0, &kmh)
    }

    /// NEDC: four ECE-15 urban cycles (195 s) and the EUDC (400 s), linear between the phase end speeds.
    pub fn nedc() -> DriveCycle {
        // (duration [s], speed at the end of the phase [km/h])
        let ece: [(usize, f64); 15] = [
            (11, 0.0),
            (4, 15.0),
            (8, 15.0),
            (5, 0.0),
            (21, 0.0),
            (12, 32.0),
            (24, 32.0),
            (11, 0.0),
            (21, 0.0),
            (26, 50.0),
            (12, 50.0),
            (8, 35.0),
            (13, 35.0),
            (12, 0.0),
            (7, 0.0),
        ];
        let eudc: [(usize, f64); 13] = [
            (20, 0.0),
            (41, 70.0),
            (50, 70.0),
            (8, 50.0),
            (69, 50.0),
            (13, 70.0),
            (50, 70.0),
            (35, 100.0),
            (30, 100.0),
            (20, 120.0),
            (10, 120.0),
            (34, 0.0),
            (20, 0.0),
        ];
        let mut phases: Vec<(usize, f64)> = Vec::new();
        for _ in 0..4 {
            phases.extend_from_slice(&ece);
        }
        phases.extend_from_slice(&eudc);
        let mut kmh = vec![0.0];
        let mut v = 0.0;
        for (dur, v_end) in phases {
            for s in 1..=dur {
                kmh.push(v + (v_end - v) * s as f64 / dur as f64);
            }
            v = v_end;
        }
        DriveCycle::from_speed_kmh("NEDC", 1.0, &kmh)
    }

    /// Cycle by name: `wltp` / `wltc` / `wltp_class3`, `ftp75`, `us06`, `nedc` (case-insensitive).
    pub fn by_name(name: &str) -> Option<DriveCycle> {
        match name.trim().to_lowercase().replace(['-', ' '], "_").as_str() {
            "wltp" | "wltc" | "wltp_class3" | "wltc_class3" | "wltp_class_3" => Some(DriveCycle::wltp_class3()),
            "ftp75" | "ftp_75" | "ftp" => Some(DriveCycle::ftp75()),
            "us06" => Some(DriveCycle::us06()),
            "nedc" => Some(DriveCycle::nedc()),
            _ => None,
        }
    }

    pub fn duration_s(&self) -> f64 {
        match (self.time.first(), self.time.last()) {
            (Some(a), Some(b)) => b - a,
            _ => 0.0,
        }
    }

    /// Distance [m] by the trapezoid rule.
    pub fn distance_m(&self) -> f64 {
        self.time.windows(2).zip(self.speed_ms.windows(2)).map(|(t, v)| (t[1] - t[0]) * 0.5 * (v[0] + v[1])).sum()
    }

    pub fn max_speed_kmh(&self) -> f64 {
        self.speed_ms.iter().cloned().fold(0.0, f64::max) * 3.6
    }

    pub fn mean_speed_kmh(&self) -> f64 {
        let d = self.duration_s();
        if d > 0.0 { self.distance_m() / d * 3.6 } else { 0.0 }
    }
}

/// Vehicle and drivetrain data.
#[derive(Clone, Debug)]
pub struct VehicleSpec {
    pub mass_kg: f64,
    /// drag area `C_d·A` [m²]
    pub cd_a_m2: f64,
    /// rolling resistance coefficient
    pub c_rr: f64,
    pub rho_air: f64,
    pub wheel_radius_m: f64,
    /// motor-to-wheel gear ratio
    pub gear_ratio: f64,
    pub gear_eff: f64,
    /// equivalent translational mass of the rotating wheels and driveline [kg]
    pub rotating_mass_kg: f64,
    /// rotor inertia of one machine [kg·m²]
    pub motor_inertia: f64,
    /// number of identical machines sharing the traction
    pub n_motors: f64,
    pub aux_power_w: f64,
    pub battery_eff_discharge: f64,
    pub battery_eff_charge: f64,
    /// share of the braking force the machine takes (rest: friction brakes)
    pub regen_share: f64,
}

impl Default for VehicleSpec {
    /// Mid-size passenger EV: 1650 kg, `C_d·A` = 0.62 m², `c_rr` = 0.009, 0.32 m wheels, 9:1 gear.
    fn default() -> Self {
        VehicleSpec {
            mass_kg: 1650.0,
            cd_a_m2: 0.62,
            c_rr: 0.009,
            rho_air: 1.2,
            wheel_radius_m: 0.32,
            gear_ratio: 9.0,
            gear_eff: 0.97,
            rotating_mass_kg: 40.0,
            motor_inertia: 0.04,
            n_motors: 1.0,
            aux_power_w: 300.0,
            battery_eff_discharge: 0.96,
            battery_eff_charge: 0.96,
            regen_share: 0.6,
        }
    }
}

impl VehicleSpec {
    /// Names accepted by [`VehicleSpec::set`].
    pub const FIELDS: [&'static str; 14] = [
        "mass_kg",
        "cd_a_m2",
        "c_rr",
        "rho_air",
        "wheel_radius_m",
        "gear_ratio",
        "gear_eff",
        "rotating_mass_kg",
        "motor_inertia",
        "n_motors",
        "aux_power_w",
        "battery_eff_discharge",
        "battery_eff_charge",
        "regen_share",
    ];

    /// Sets a field by name (for command-line and tool arguments).
    pub fn set(&mut self, key: &str, v: f64) -> Result<(), String> {
        let f = match key {
            "mass_kg" => &mut self.mass_kg,
            "cd_a_m2" => &mut self.cd_a_m2,
            "c_rr" => &mut self.c_rr,
            "rho_air" => &mut self.rho_air,
            "wheel_radius_m" => &mut self.wheel_radius_m,
            "gear_ratio" => &mut self.gear_ratio,
            "gear_eff" => &mut self.gear_eff,
            "rotating_mass_kg" => &mut self.rotating_mass_kg,
            "motor_inertia" => &mut self.motor_inertia,
            "n_motors" => &mut self.n_motors,
            "aux_power_w" => &mut self.aux_power_w,
            "battery_eff_discharge" => &mut self.battery_eff_discharge,
            "battery_eff_charge" => &mut self.battery_eff_charge,
            "regen_share" => &mut self.regen_share,
            _ => return Err(format!("unknown vehicle field '{key}' (fields: {})", Self::FIELDS.join(", "))),
        };
        *f = v;
        Ok(())
    }

    fn validate(&self) -> Result<(), String> {
        let pos = |v: f64, n: &str| {
            if v.is_finite() && v > 0.0 { Ok(()) } else { Err(format!("vehicle '{n}' must be positive")) }
        };
        pos(self.mass_kg, "mass")?;
        pos(self.wheel_radius_m, "wheel radius")?;
        pos(self.gear_ratio, "gear ratio")?;
        pos(self.n_motors, "number of motors")?;
        pos(self.gear_eff, "gear efficiency")?;
        pos(self.battery_eff_discharge, "battery discharge efficiency")?;
        pos(self.battery_eff_charge, "battery charge efficiency")?;
        if !(0.0..=1.0).contains(&self.regen_share) {
            return Err("regen share must be within 0 and 1".into());
        }
        Ok(())
    }

    /// Road-load force at constant speed `v` [m/s] on a flat road [N].
    pub fn road_load_n(&self, v: f64) -> f64 {
        self.mass_kg * G * self.c_rr + 0.5 * self.rho_air * self.cd_a_m2 * v * v
    }
}

/// Result of a drive-cycle simulation (traces at the cycle samples, scalars for the whole cycle).
#[derive(Clone, Debug)]
pub struct DriveCycleResult {
    pub cycle: String,
    pub time: Vec<f64>,
    pub speed_kmh: Vec<f64>,
    pub accel_ms2: Vec<f64>,
    pub wheel_force_n: Vec<f64>,
    pub motor_speed_rpm: Vec<f64>,
    /// shaft torque per machine [N·m]
    pub motor_torque_nm: Vec<f64>,
    /// electrical input power of all machines [W] (negative: regeneration)
    pub motor_power_in_w: Vec<f64>,
    pub motor_loss_w: Vec<f64>,
    pub battery_power_w: Vec<f64>,
    /// cumulative battery energy [Wh]
    pub battery_energy_wh: Vec<f64>,
    /// cumulative distance [km]
    pub distance_km: Vec<f64>,
    pub duration_s: f64,
    pub total_distance_km: f64,
    /// net battery energy [Wh] and per distance [Wh/km]
    pub battery_wh: f64,
    pub wh_per_km: f64,
    /// positive tractive energy at the wheels [Wh]
    pub wheel_traction_wh: f64,
    /// electrical energy regenerated at the machine terminals [Wh]
    pub regen_wh: f64,
    /// machine + gear losses over the cycle [Wh] (map losses, positive)
    pub motor_loss_wh: f64,
    pub auxiliary_wh: f64,
    /// energy dissipated in the friction brakes [Wh]
    pub friction_brake_wh: f64,
    /// seconds at which the requested traction exceeded the machine envelope, and the wheel energy not delivered [Wh]
    pub limited_s: f64,
    pub unmet_wheel_wh: f64,
    pub peak_battery_kw: f64,
    pub peak_regen_kw: f64,
    /// mean machine efficiency, weighted by energy (shaft + losses) while the machine is on
    pub mean_motor_efficiency: f64,
}

impl DriveCycleResult {
    /// Scalars for reports and the MCP summary.
    pub fn scalars(&self) -> BTreeMap<String, f64> {
        let mut m = BTreeMap::new();
        m.insert("duration_s".into(), self.duration_s);
        m.insert("distance_km".into(), self.total_distance_km);
        m.insert("battery_wh".into(), self.battery_wh);
        m.insert("wh_per_km".into(), self.wh_per_km);
        m.insert("wheel_traction_wh".into(), self.wheel_traction_wh);
        m.insert("regen_wh".into(), self.regen_wh);
        m.insert("motor_loss_wh".into(), self.motor_loss_wh);
        m.insert("auxiliary_wh".into(), self.auxiliary_wh);
        m.insert("friction_brake_wh".into(), self.friction_brake_wh);
        m.insert("limited_s".into(), self.limited_s);
        m.insert("unmet_wheel_wh".into(), self.unmet_wheel_wh);
        m.insert("peak_battery_kw".into(), self.peak_battery_kw);
        m.insert("peak_regen_kw".into(), self.peak_regen_kw);
        m.insert("mean_motor_efficiency".into(), self.mean_motor_efficiency);
        m
    }

    /// The traces as a [`CaseResult`] (channels of component `Vehicle`, `Motor` and `Battery`, metrics of the scalars) so that
    /// KPI expressions, report templates and the result viewers apply.
    pub fn to_case_result(&self) -> CaseResult {
        let mut r = empty_result(&crate::model::Project::default(), 0);
        r.case_name = self.cycle.clone();
        r.kind = crate::model::StudyKind::Transient;
        r.time = self.time.clone();
        let mut add = |comp: &str, name: &str, unit: &str, v: &Vec<f64>| {
            r.channels.push(ChannelMeta { comp: comp.into(), name: name.into(), unit: unit.into() });
            r.data.push(v.clone());
        };
        add("Vehicle", "speed", "km/h", &self.speed_kmh);
        add("Vehicle", "acceleration", "m/s²", &self.accel_ms2);
        add("Vehicle", "wheel force", "N", &self.wheel_force_n);
        add("Vehicle", "distance", "km", &self.distance_km);
        add("Motor", "speed", "rpm", &self.motor_speed_rpm);
        add("Motor", "torque", "N·m", &self.motor_torque_nm);
        add("Motor", "input power", "W", &self.motor_power_in_w);
        add("Motor", "loss power", "W", &self.motor_loss_w);
        add("Battery", "power", "W", &self.battery_power_w);
        add("Battery", "energy", "Wh", &self.battery_energy_wh);
        let units: [(&str, &str); 14] = [
            ("duration_s", "s"),
            ("distance_km", "km"),
            ("battery_wh", "Wh"),
            ("wh_per_km", "Wh/km"),
            ("wheel_traction_wh", "Wh"),
            ("regen_wh", "Wh"),
            ("motor_loss_wh", "Wh"),
            ("auxiliary_wh", "Wh"),
            ("friction_brake_wh", "Wh"),
            ("limited_s", "s"),
            ("unmet_wheel_wh", "Wh"),
            ("peak_battery_kw", "kW"),
            ("peak_regen_kw", "kW"),
            ("mean_motor_efficiency", "-"),
        ];
        let sc = self.scalars();
        for (k, u) in units {
            if let Some(v) = sc.get(k) {
                r.metrics.push(("Cycle".into(), k.into(), *v, u.into()));
            }
        }
        r
    }

    pub fn summary(&self) -> String {
        format!(
            "{}: {:.0} s, {:.2} km, battery {:.0} Wh ({:.1} Wh/km), wheel traction {:.0} Wh, regenerated {:.0} Wh, machine losses {:.0} Wh, mean machine efficiency {:.1} %, limited {:.0} s",
            self.cycle,
            self.duration_s,
            self.total_distance_km,
            self.battery_wh,
            self.wh_per_km,
            self.wheel_traction_wh,
            self.regen_wh,
            self.motor_loss_wh,
            100.0 * self.mean_motor_efficiency,
            self.limited_s
        )
    }
}

/// Simulates `cycle` with `vehicle` and the machine map.
pub fn simulate_drive_cycle(
    cycle: &DriveCycle,
    vehicle: &VehicleSpec,
    map: &EffMap,
) -> Result<DriveCycleResult, String> {
    vehicle.validate()?;
    let n = cycle.time.len();
    if n < 2 || cycle.speed_ms.len() != n {
        return Err("a drive cycle needs at least 2 samples with matching times and speeds".into());
    }
    let r_w = vehicle.wheel_radius_m;
    let ig = vehicle.gear_ratio;
    let nm = vehicle.n_motors;
    let m_eff = vehicle.mass_kg + vehicle.rotating_mass_kg + nm * vehicle.motor_inertia * ig * ig / (r_w * r_w);
    let mut res = DriveCycleResult {
        cycle: cycle.name.clone(),
        time: cycle.time.clone(),
        speed_kmh: cycle.speed_ms.iter().map(|v| v * 3.6).collect(),
        accel_ms2: vec![0.0; n],
        wheel_force_n: vec![0.0; n],
        motor_speed_rpm: vec![0.0; n],
        motor_torque_nm: vec![0.0; n],
        motor_power_in_w: vec![0.0; n],
        motor_loss_w: vec![0.0; n],
        battery_power_w: vec![0.0; n],
        battery_energy_wh: vec![0.0; n],
        distance_km: vec![0.0; n],
        duration_s: cycle.duration_s(),
        total_distance_km: 0.0,
        battery_wh: 0.0,
        wh_per_km: 0.0,
        wheel_traction_wh: 0.0,
        regen_wh: 0.0,
        motor_loss_wh: 0.0,
        auxiliary_wh: 0.0,
        friction_brake_wh: 0.0,
        limited_s: 0.0,
        unmet_wheel_wh: 0.0,
        peak_battery_kw: 0.0,
        peak_regen_kw: 0.0,
        mean_motor_efficiency: 0.0,
    };
    let (mut e_batt, mut dist) = (0.0f64, 0.0f64);
    let (mut shaft_pos_j, mut loss_pos_j) = (0.0f64, 0.0f64);
    for k in 0..n - 1 {
        let dt = cycle.time[k + 1] - cycle.time[k];
        if !(dt > 0.0) {
            return Err(format!("cycle times must increase (sample {k})"));
        }
        let (v0, v1) = (cycle.speed_ms[k], cycle.speed_ms[k + 1]);
        let v = 0.5 * (v0 + v1);
        let a = (v1 - v0) / dt;
        let grade = if cycle.grade.len() == n { 0.5 * (cycle.grade[k] + cycle.grade[k + 1]) } else { 0.0 };
        let (sin_t, cos_t) = {
            let th = grade.atan();
            (th.sin(), th.cos())
        };
        let standstill = v < 0.01 && a.abs() < 1e-3;
        let f_roll = if v > 0.01 { vehicle.mass_kg * G * vehicle.c_rr * cos_t } else { 0.0 };
        let f_aero = 0.5 * vehicle.rho_air * vehicle.cd_a_m2 * v * v;
        let f_total = if standstill { 0.0 } else { m_eff * a + f_roll + f_aero + vehicle.mass_kg * G * sin_t };
        let omega = v * ig / r_w;
        let mut p_in = 0.0; // electrical input of all machines [W]
        let mut loss = 0.0;
        let mut t_sh = 0.0;
        let mut f_delivered = f_total;
        if !standstill && f_total > 0.0 {
            let t_req = f_total * r_w / (ig * vehicle.gear_eff * nm);
            let (_, tmax) = map.envelope_at(omega);
            t_sh = t_req.min(tmax.max(0.0));
            if t_req > t_sh * (1.0 + 1e-9) + 1e-9 {
                f_delivered = t_sh * ig * vehicle.gear_eff * nm / r_w;
                res.limited_s += dt;
                res.unmet_wheel_wh += (f_total - f_delivered) * v * dt / 3600.0;
            }
            let l = map.loss_at(omega, t_sh).unwrap_or(0.0);
            loss = nm * l;
            p_in = nm * t_sh * omega + loss;
            res.wheel_traction_wh += f_delivered.max(0.0) * v * dt / 3600.0;
            shaft_pos_j += nm * t_sh * omega * dt;
            loss_pos_j += loss * dt;
        } else if !standstill && f_total < 0.0 && v > 0.01 {
            // braking: the machine takes its share within the regeneration envelope
            let p_w_regen = vehicle.regen_share * f_total * v; // wheel power into the machine path (negative)
            let mut t_req = if omega > 1e-6 { p_w_regen * vehicle.gear_eff / (omega * nm) } else { 0.0 };
            let (tmin, _) = map.envelope_at(omega);
            t_req = t_req.max(tmin.min(0.0));
            t_sh = t_req;
            let l = if t_sh < 0.0 { map.loss_at(omega, t_sh).unwrap_or(0.0) } else { 0.0 };
            loss = nm * l;
            p_in = nm * t_sh * omega + loss;
            let regen_wheel = nm * t_sh * omega / vehicle.gear_eff; // wheel power absorbed by the machines
            let brake_total = (f_total * v).abs();
            res.friction_brake_wh += (brake_total - regen_wheel.abs()).max(0.0) * dt / 3600.0;
            if p_in < 0.0 {
                res.regen_wh += -p_in * dt / 3600.0;
            }
            f_delivered = f_total;
        } else if !standstill && f_total < 0.0 {
            res.friction_brake_wh += (f_total * v).abs() * dt / 3600.0;
        }
        let p_bus = p_in + vehicle.aux_power_w;
        let p_bat =
            if p_bus >= 0.0 { p_bus / vehicle.battery_eff_discharge } else { p_bus * vehicle.battery_eff_charge };
        e_batt += p_bat * dt / 3600.0;
        dist += v * dt / 1000.0;
        res.auxiliary_wh += vehicle.aux_power_w * dt / 3600.0;
        res.motor_loss_wh += loss * dt / 3600.0;
        res.accel_ms2[k] = a;
        res.wheel_force_n[k] = f_delivered;
        res.motor_speed_rpm[k] = omega / RPM;
        res.motor_torque_nm[k] = t_sh;
        res.motor_power_in_w[k] = p_in;
        res.motor_loss_w[k] = loss;
        res.battery_power_w[k] = p_bat;
        res.battery_energy_wh[k + 1] = e_batt;
        res.distance_km[k + 1] = dist;
        res.peak_battery_kw = res.peak_battery_kw.max(p_bat / 1e3);
        res.peak_regen_kw = res.peak_regen_kw.max(-p_bat / 1e3);
    }
    // the last sample repeats the last interval
    for v in [
        &mut res.accel_ms2,
        &mut res.wheel_force_n,
        &mut res.motor_speed_rpm,
        &mut res.motor_torque_nm,
        &mut res.motor_power_in_w,
        &mut res.motor_loss_w,
        &mut res.battery_power_w,
    ] {
        let l = v[n - 2];
        v[n - 1] = l;
    }
    res.total_distance_km = dist;
    res.battery_wh = e_batt;
    res.wh_per_km = if dist > 0.0 { e_batt / dist } else { 0.0 };
    res.mean_motor_efficiency =
        if shaft_pos_j + loss_pos_j > 0.0 { shaft_pos_j / (shaft_pos_j + loss_pos_j) } else { 0.0 };
    Ok(res)
}
