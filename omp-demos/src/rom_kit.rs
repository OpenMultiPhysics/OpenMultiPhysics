//! Building blocks of the reduced-order-model examples: a plane wall between a heated room and the outdoors as a
//! lumped RC ladder (the full model), its row on the model map, and the operator-inference ROM trained on it for
//! the heat interfaces of `rom_thermal` and for the `ctl_rom` signal block.

use crate::prelude::*;
use omp_core::rom::interface::{InterfaceData, InterfaceRomOptions, fit_interface_rom};
use omp_core::rom::linalg::{DMat, Lu};
use omp_core::rom::{OpInfOptions, PodOptions, ReducedSystem, TimeMode};

/// Adds the heater, the room, the full 8-slice wall (Thermal Masses "Slice k", Conductions "Conduction k") and the
/// outdoor temperature as one row at height `y` of the model map (`names`: heater, room, outdoor).
pub fn full_wall_row(b: &mut B, w: &Wall, y: f32, names: (&str, &str, &str), t0: f64) {
    let heater = b.add("th_heat_source", names.0, 0.0, y, &[("P", fc(w.p))]);
    let room = b.add("th_mass", names.1, 130.0, y, &[("c", n(w.c_room)), ("T0", n(t0))]);
    b.con(heater, "node", room, "node");
    let (cap, _, ga, gb) = w.matrices();
    let g_in = w.k * w.area / w.dx();
    let mut prev = room;
    for j in 0..=w.n {
        let g = if j == 0 {
            ga
        } else if j == w.n {
            gb
        } else {
            g_in
        };
        let cond = b.add(
            "th_conduction",
            &format!("Conduction {}", j + 1),
            260.0 + 115.0 * j as f32,
            y,
            &[("mode", ch("Thermal conductance")), ("g", n(g))],
        );
        b.con(prev, "node", cond, "a");
        if j < w.n {
            let mass = b.add(
                "th_mass",
                &format!("Slice {}", j + 1),
                317.5 + 115.0 * j as f32,
                y + 80.0,
                &[("c", n(cap[j])), ("T0", n(t0))],
            );
            b.con(cond, "b", mass, "node");
            prev = mass;
        } else {
            let out = b.add("th_temperature", names.2, 1290.0, y, &[("T", fc(t0))]);
            b.con(cond, "b", out, "node");
        }
    }
    for c in b.p.components.iter_mut() {
        if c.name.starts_with("Conduction") || c.name.starts_with("Slice") {
            c.size = Some([56.0, 40.0]);
        }
    }
}

/// The wall, the room and the heater of the example.
#[derive(Clone, Copy, Debug)]
pub struct Wall {
    /// slices
    pub n: usize,
    /// thickness [m]
    pub l: f64,
    /// conductivity [W/(m K)]
    pub k: f64,
    /// volumetric heat capacity [J/(m³ K)]
    pub rho_c: f64,
    /// area [m²]
    pub area: f64,
    /// film coefficients inside / outside [W/(m² K)]
    pub h_in: f64,
    pub h_out: f64,
    /// heat capacity of the room [J/K]
    pub c_room: f64,
    /// heater power [W]
    pub p: f64,
}

impl Default for Wall {
    fn default() -> Self {
        Wall { n: 8, l: 0.1, k: 0.7, rho_c: 1.4e6, area: 10.0, h_in: 8.0, h_out: 25.0, c_room: 2.0e5, p: 1000.0 }
    }
}

impl Wall {
    pub fn dx(&self) -> f64 {
        self.l / self.n as f64
    }

    /// Resistance room → outdoors [K/W].
    pub fn r_total(&self) -> f64 {
        1.0 / (self.h_in * self.area) + self.l / (self.k * self.area) + 1.0 / (self.h_out * self.area)
    }

    /// Slice capacities [J/K], conductance matrix K [W/K] of `C dθ/dt = −K θ + g_a T_a e₁ + g_b T_b e_N`, and the
    /// end conductances g_a, g_b (film + half slice) [W/K].
    pub fn matrices(&self) -> (Vec<f64>, DMat, f64, f64) {
        let n = self.n;
        let half = self.dx() / (2.0 * self.k * self.area);
        let ga = 1.0 / (1.0 / (self.h_in * self.area) + half);
        let gb = 1.0 / (1.0 / (self.h_out * self.area) + half);
        let gw = self.k * self.area / self.dx();
        let mut km = DMat::zeros(n, n);
        for i in 0..n - 1 {
            km.add_at(i, i, gw);
            km.add_at(i + 1, i + 1, gw);
            km.add_at(i, i + 1, -gw);
            km.add_at(i + 1, i, -gw);
        }
        km.add_at(0, 0, ga);
        km.add_at(n - 1, n - 1, gb);
        (vec![self.rho_c * self.area * self.dx(); n], km, ga, gb)
    }

    /// Right-hand side `dθ/dt` of the full wall for the interface temperatures `u = [T_a, T_b]`.
    pub fn deriv(&self, theta: &[f64], u: &[f64]) -> Vec<f64> {
        let (cap, km, ga, gb) = self.matrices();
        let n = self.n;
        let mut d = km.matvec(theta);
        for v in d.iter_mut() {
            *v = -*v;
        }
        d[0] += ga * u[0];
        d[n - 1] += gb * u[1];
        d.iter().zip(&cap).map(|(v, c)| v / c).collect()
    }

    /// Outputs of the full wall: heat flows into it from the room and from the outdoors [W], mid-plane temperature [K].
    pub fn outputs(&self, theta: &[f64], u: &[f64]) -> Vec<f64> {
        let (_, _, ga, gb) = self.matrices();
        let n = self.n;
        vec![ga * (u[0] - theta[0]), gb * (u[1] - theta[n - 1]), 0.5 * (theta[n / 2 - 1] + theta[n / 2])]
    }

    /// Backward-Euler step `(C/h + K) θ₁ = C/h θ + g u` of the full wall.
    pub fn step(&self, theta: &[f64], u: &[f64], h: f64) -> Vec<f64> {
        let (cap, km, ga, gb) = self.matrices();
        let n = self.n;
        let m = DMat::from_fn(n, n, |i, j| km.at(i, j) + if i == j { cap[i] / h } else { 0.0 });
        let mut rhs: Vec<f64> = theta.iter().zip(&cap).map(|(t, c)| c / h * t).collect();
        rhs[0] += ga * u[0];
        rhs[n - 1] += gb * u[1];
        Lu::new(&m).map(|lu| lu.solve(&rhs)).unwrap_or_else(|_| theta.to_vec())
    }
}

/// Deterministic piecewise-constant excitation: value `k` of a sequence in [0, 1).
fn hash01(k: u64) -> f64 {
    let mut x = k.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    (x >> 11) as f64 / (1u64 << 53) as f64
}

/// Trains the wall ROM: 4 trajectories of 48 h (Δt = 60 s, backward Euler) with random steps of the room
/// temperature (0 … 40 °C) and of the outdoor temperature (−10 … 15 °C) every 1 … 6.7 h; POD in the energy inner
/// product (weights = slice capacities), 3 modes; continuous operator inference with the exact derivatives of the
/// full model; outputs fitted on the full model's heat flows and mid-plane temperature.
pub fn train_wall_rom(w: &Wall) -> Result<ReducedSystem, String> {
    let h = 60.0;
    let steps = 48 * 60;
    let (cap, _, _, _) = w.matrices();
    let mut data = vec![];
    let mut seed: u64 = 1;
    for tr in 0..4 {
        let mut theta = vec![273.15 + 20.0 * hash01(1000 + tr); w.n];
        let mut d = InterfaceData::default();
        let mut u = [273.15, 273.15];
        let mut next = 0;
        for s in 0..steps {
            if s == next {
                seed += 3;
                u = [273.15 + 40.0 * hash01(seed), 263.15 + 25.0 * hash01(seed + 1)];
                next = s + 60 + (340.0 * hash01(seed + 2)) as usize;
            }
            d.times.push(s as f64 * h);
            d.states.push(theta.clone());
            d.derivs.get_or_insert_with(Vec::new).push(w.deriv(&theta, &u));
            d.inputs.push(u.to_vec());
            d.outputs.push(w.outputs(&theta, &u));
            theta = w.step(&theta, &u, h);
        }
        data.push(d);
    }
    let opts = InterfaceRomOptions {
        pod: PodOptions { energy: 1.0, max_rank: 3, center: true, weights: Some(cap) },
        opinf: OpInfOptions {
            mode: TimeMode::Continuous { max_step: 0.0 },
            constant: true,
            quadratic: false,
            reg_linear: 0.0,
            reg_quadratic: 0.0,
        },
        input_names: vec!["room temperature".into(), "outdoor temperature".into()],
        input_units: vec!["K".into(), "K".into()],
        output_names: vec![
            "heat flow from the room".into(),
            "heat flow from outdoors".into(),
            "mid-plane temperature".into(),
        ],
        output_units: vec!["W".into(), "W".into(), "K".into()],
        ..Default::default()
    };
    let mut sys = fit_interface_rom(&data, &opts)?;
    sys.name = "brick wall, 8 slices -> 3 states".into();
    Ok(sys)
}

/// Bearing film of the shaft ROM lane: shear c1 on the shaft side, c2 on the housing side, film inertia jf.
pub fn film() -> (f64, f64, f64) {
    (0.5, 0.5, 2.0e-3)
}

/// Trains the 1-state film ROM: 4 trajectories of 2 s (Δt = 1 ms, backward Euler) with random steps of the shaft
/// speed (−100 … 100 rad/s, every 50 … 200 ms); POD (1 mode) of the film speed, continuous operator inference with
/// the exact derivatives, output torque fitted on the full film model.
pub fn train_film_rom() -> Result<ReducedSystem, String> {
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
