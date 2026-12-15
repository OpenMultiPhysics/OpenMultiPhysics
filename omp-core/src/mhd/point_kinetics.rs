//! General-purpose academic 6-group point-kinetics and passive natural-circulation thermosyphon loop.
//!
//! Strictly general-purpose public-domain textbook physics (EAR §734.7 safe harbor):
//! * Duderstadt & Hamilton (1976), *Nuclear Reactor Analysis*, Wiley (6-group point kinetics,
//!   prompt-jump approximation, Inhour equation, and Doppler temperature feedback).
//! * Keepin, Wimett & Zeigler (1957), *Phys. Rev.* 107, 1044 (U-235 6-group delayed neutron yields).
//! * Way & Wigner (1948), *Phys. Rev.* 73, 1318 (open empirical fission-product decay heat law) plus
//!   user-supplied multi-exponential decay-heat groups.
//! * Todreas & Kazimi (2011), *Nuclear Systems*, CRC Press (Boussinesq single-phase natural-circulation
//!   thermosyphon momentum and energy loop balance).

/// One delayed-neutron precursor family `(beta_i, lambda_i)`.
#[derive(Clone, Copy, Debug)]
pub struct DelayedGroup {
    /// Delayed-neutron fraction $\beta_i$ [-].
    pub beta: f64,
    /// Precursor decay constant $\lambda_i$ [1/s].
    pub lambda: f64,
}

/// Standard textbook U-235 thermal-fission 6-group delayed neutron dataset (Keepin 1957 / Duderstadt & Hamilton 1976).
pub const KEEPIN_U235_6GROUP: [DelayedGroup; 6] = [
    DelayedGroup { beta: 0.000_215, lambda: 0.0124 },
    DelayedGroup { beta: 0.001_420, lambda: 0.0305 },
    DelayedGroup { beta: 0.001_270, lambda: 0.111 },
    DelayedGroup { beta: 0.002_570, lambda: 0.301 },
    DelayedGroup { beta: 0.000_750, lambda: 1.14 },
    DelayedGroup { beta: 0.000_270, lambda: 3.01 },
];

/// Prompt-jump analytical ratio $n_1 / n_0 = \beta / (\beta - \rho)$ for $\rho < \beta$.
pub fn prompt_jump_ratio(rho: f64, beta_total: f64) -> f64 {
    beta_total / (beta_total - rho).max(1e-12)
}

/// Largest real root $\omega$ [1/s] of the textbook Inhour equation
/// $\rho = \omega \Lambda + \sum_i \frac{\omega \beta_i}{\omega + \lambda_i}$ for $\rho > 0$.
pub fn inhour_omega(rho: f64, lambda_gen: f64, groups: &[DelayedGroup]) -> f64 {
    if rho <= 0.0 {
        return 0.0;
    }
    let f = |w: f64| -> f64 {
        let sum: f64 = groups.iter().map(|g| w * g.beta / (w + g.lambda)).sum();
        w * lambda_gen + sum - rho
    };
    let mut lo = 0.0;
    let mut hi = (rho / lambda_gen.max(1e-9)).max(10.0);
    while f(hi) < 0.0 {
        hi *= 2.0;
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Point-kinetics parameters with linear thermal reactivity feedback.
#[derive(Clone, Debug)]
pub struct PointKineticsParams {
    pub groups: Vec<DelayedGroup>,
    /// Prompt neutron generation time $\Lambda$ [s].
    pub lambda_gen_s: f64,
    /// Reference nominal thermal power $P_0$ [W].
    pub p0_w: f64,
    /// Lumped fuel thermal capacity $C_f$ [J/K] and fuel-to-coolant conductance $G_{fc}$ [W/K].
    pub fuel_heat_cap_j_k: f64,
    pub fuel_coolant_ua_w_k: f64,
    /// Reference fuel & coolant temperatures [K].
    pub t_fuel_ref_k: f64,
    pub t_coolant_ref_k: f64,
    /// Doppler fuel reactivity coefficient $\alpha_f$ [1/K] (negative for stabilizing feedback).
    pub alpha_fuel_1_k: f64,
    /// Coolant temperature reactivity coefficient $\alpha_c$ [1/K] (negative for stabilizing feedback).
    pub alpha_coolant_1_k: f64,
}

impl Default for PointKineticsParams {
    fn default() -> Self {
        Self {
            groups: KEEPIN_U235_6GROUP.to_vec(),
            lambda_gen_s: 5.0e-5,
            p0_w: 1.0e7,
            fuel_heat_cap_j_k: 2.0e6,
            fuel_coolant_ua_w_k: 1.0e5,
            t_fuel_ref_k: 900.0,
            t_coolant_ref_k: 570.0,
            alpha_fuel_1_k: -2.5e-5,
            alpha_coolant_1_k: -1.5e-4,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PointKineticsStep {
    pub time_s: f64,
    pub power_w: f64,
    pub norm_power: f64,
    pub reactivity: f64,
    pub reactivity_dollars: f64,
    pub t_fuel_k: f64,
}

/// Stiff-stable 6-group point-kinetics solver (L-stable 2-stage Rosenbrock ROS2 & implicit Backward Euler).
#[derive(Clone, Debug)]
pub struct PointKineticsSolver {
    pub params: PointKineticsParams,
    /// Normalized power $n(t) = P(t)/P_0$ [-].
    pub n: f64,
    /// Normalized precursor concentrations $c_i(t) = C_i(t) \Lambda / (\beta_i/\lambda_i)$? Stored directly as $C_i$ in units where $C_{i,0} = \frac{\beta_i}{\Lambda \lambda_i} n_0$.
    pub precursors: Vec<f64>,
    pub t_fuel_k: f64,
    pub time_s: f64,
}

impl PointKineticsSolver {
    pub fn new(params: PointKineticsParams, n0: f64) -> Self {
        let precursors = params
            .groups
            .iter()
            .map(|g| n0 * g.beta / (params.lambda_gen_s * g.lambda))
            .collect();
        let t_fuel_k = params.t_fuel_ref_k;
        Self { params, n: n0, precursors, t_fuel_k, time_s: 0.0 }
    }

    pub fn beta_total(&self) -> f64 {
        self.params.groups.iter().map(|g| g.beta).sum()
    }

    /// Evaluates total reactivity $\rho = \rho_{\text{ext}} + \alpha_f (T_f - T_{f,0}) + \alpha_c (T_c - T_{c,0})$.
    pub fn total_reactivity(&self, rho_ext: f64, t_coolant_k: f64) -> f64 {
        rho_ext
            + self.params.alpha_fuel_1_k * (self.t_fuel_k - self.params.t_fuel_ref_k)
            + self.params.alpha_coolant_1_k * (t_coolant_k - self.params.t_coolant_ref_k)
    }

    fn solve_linear_pk(&self, rho: f64, gamma_dt: f64, rhs_n: f64, rhs_c: &[f64]) -> (f64, Vec<f64>) {
        // Solve (I - gamma_dt * M) [dn, dc_i] = [rhs_n, rhs_c_i] analytically via Schur complement!
        // Since precursor equations are diagonal: (1 + gamma_dt * lam_i) c_i = rhs_c_i + gamma_dt*(beta_i/Lam)*n
        let beta = self.beta_total();
        let lam_gen = self.params.lambda_gen_s;
        let mut diag_n = 1.0 - gamma_dt * (rho - beta) / lam_gen;
        let mut sum_rhs = rhs_n;
        for (i, g) in self.params.groups.iter().enumerate() {
            let denom = 1.0 + gamma_dt * g.lambda;
            diag_n -= gamma_dt * g.lambda * (gamma_dt * g.beta / lam_gen) / denom;
            sum_rhs += gamma_dt * g.lambda * rhs_c[i] / denom;
        }
        let n_sol = sum_rhs / diag_n;
        let c_sol: Vec<f64> = self
            .params
            .groups
            .iter()
            .enumerate()
            .map(|(i, g)| (rhs_c[i] + gamma_dt * (g.beta / lam_gen) * n_sol) / (1.0 + gamma_dt * g.lambda))
            .collect();
        (n_sol, c_sol)
    }

    /// Advances one step via implicit Backward Euler (1st-order L-stable) with lumped fuel temperature update.
    pub fn step_backward_euler(&mut self, rho_ext: f64, t_coolant_k: f64, dt: f64) -> PointKineticsStep {
        let rho = self.total_reactivity(rho_ext, t_coolant_k);
        let (n_new, c_new) = self.solve_linear_pk(rho, dt, self.n, &self.precursors);
        self.n = n_new.max(0.0);
        self.precursors = c_new;
        self.update_fuel_temp(t_coolant_k, dt);
        self.time_s += dt;
        PointKineticsStep {
            time_s: self.time_s,
            power_w: self.n * self.params.p0_w,
            norm_power: self.n,
            reactivity: rho,
            reactivity_dollars: rho / self.beta_total().max(1e-12),
            t_fuel_k: self.t_fuel_k,
        }
    }

    /// Advances one step via L-stable 2-stage Rosenbrock ROS2 (2nd-order accurate on stiff kinetics).
    pub fn step_ros2(&mut self, rho_ext: f64, t_coolant_k: f64, dt: f64) -> PointKineticsStep {
        // Verwer et al. (1999) L-stable ROS2: gamma = 1 - 1/sqrt(2)
        let gamma = 1.0 - 0.5_f64.sqrt();
        let rho = self.total_reactivity(rho_ext, t_coolant_k);
        let beta = self.beta_total();
        let lam_gen = self.params.lambda_gen_s;

        let eval_rhs = |n_v: f64, c_v: &[f64]| -> (f64, Vec<f64>) {
            let sum_lc: f64 = self.params.groups.iter().zip(c_v).map(|(g, &c)| g.lambda * c).sum();
            let fn_v = ((rho - beta) / lam_gen) * n_v + sum_lc;
            let fc_v: Vec<f64> = self
                .params
                .groups
                .iter()
                .zip(c_v)
                .map(|(g, &c)| (g.beta / lam_gen) * n_v - g.lambda * c)
                .collect();
            (fn_v, fc_v)
        };

        let (f0_n, f0_c) = eval_rhs(self.n, &self.precursors);
        let (k1_n, k1_c) = self.solve_linear_pk(rho, gamma * dt, f0_n, &f0_c);

        let n_stg = self.n + dt * k1_n;
        let c_stg: Vec<f64> = self.precursors.iter().zip(&k1_c).map(|(&c, &k)| c + dt * k).collect();
        let (f1_n, f1_c) = eval_rhs(n_stg, &c_stg);

        // Stage 2 RHS: f(y + dt*k1) - 2*k1  (since (1 - 2*gamma)/(gamma) = -2? Wait: exact ROS2 uses:
        // (I - gamma*dt*J) k2 = f(y + dt*k1) - 2*k1 + ... -> actually y_{n+1} = y_n + 0.5*dt*(k1 + k2)
        // where (I - gamma*dt*J) k2 = f(y_n + dt*k1) - 2*k1? Let's verify Taylor expansion:
        // k1 = f + gamma*dt*J*f + O(dt^2); f(y+dt*k1) = f + dt*J*f + O(dt^2)
        // If rhs2 = f(y+dt*k1) - 2*k1 = -f + (1 - 2*gamma)*dt*J*f => Wait: then k2 ~ -f + ... and 0.5*(k1+k2) ~ 0!
        // Correct Verwer ROS2 stage 2: (I - gamma*dt*J) k2 = f(y_n + dt*k1) - (2 - 1/gamma)? No:
        // Check: k1 = (I - g h J)^-1 f0 = f0 + g h J f0 + O(h^2)
        // Let k2 = (I - g h J)^-1 [ f(y0 + h k1) - 2 k1 ]? No, that gives -f0.
        // Standard Verwer (1999) ROS2:
        // (I - g h J) k1 = f(y0)
        // (I - g h J) k2 = f(y0 + h k1) - 2*g*h*J*k1  <=> rhs2 = f(y0 + h k1) - 2*(k1 - f0)!
        // Check: (I - g h J) k2 = (f0 + h J f0) - 2*(g h J f0) = f0 + (1 - 2g) h J f0
        // => k2 = f0 + (1 - g) h J f0 => 0.5*(k1 + k2) = f0 + 0.5*h*J*f0 (EXACT 2nd order!!).
        // And check L-stability as z = h*J -> -inf: k1 -> 0, k2 -> (I - g z)^-1 (f0 + h*J*0 - 2*(0 - f0)) -> 0 => R(inf) = 0!!
        let rhs2_n = f1_n - 2.0 * (k1_n - f0_n);
        let rhs2_c: Vec<f64> = f1_c.iter().zip(&k1_c).zip(&f0_c).map(|((&f1, &k1), &f0)| f1 - 2.0 * (k1 - f0)).collect();
        let (k2_n, k2_c) = self.solve_linear_pk(rho, gamma * dt, rhs2_n, &rhs2_c);

        self.n = (self.n + 0.5 * dt * (k1_n + k2_n)).max(0.0);
        for i in 0..self.precursors.len() {
            self.precursors[i] += 0.5 * dt * (k1_c[i] + k2_c[i]);
        }
        self.update_fuel_temp(t_coolant_k, dt);
        self.time_s += dt;
        PointKineticsStep {
            time_s: self.time_s,
            power_w: self.n * self.params.p0_w,
            norm_power: self.n,
            reactivity: rho,
            reactivity_dollars: rho / self.beta_total().max(1e-12),
            t_fuel_k: self.t_fuel_k,
        }
    }

    fn update_fuel_temp(&mut self, t_coolant_k: f64, dt: f64) {
        let cap = self.params.fuel_heat_cap_j_k / dt.max(1e-9);
        let ua = self.params.fuel_coolant_ua_w_k;
        self.t_fuel_k = (cap * self.t_fuel_k + self.n * self.params.p0_w + ua * t_coolant_k) / (cap + ua);
    }
}

/// Decay-heat power fraction $P_d(t) / P_0$ after reactor shutdown.
#[derive(Clone, Debug)]
pub enum DecayHeatCurve {
    /// Open Way–Wigner (1948) empirical power law: $0.0622 [t^{-0.2} - (t + t_{\text{op}})^{-0.2}]$.
    WignerWay { t_operation_s: f64 },
    /// User-supplied or open multi-exponential curve $\sum_j \alpha_j \exp(-\lambda_j t)$.
    MultiExponential { terms: Vec<(f64, f64)> },
}

impl DecayHeatCurve {
    /// Evaluates decay heat fraction $P_d(t_s) / P_0$ at shutdown elapsed time `t_s >= 0.1` [s].
    pub fn fraction(&self, t_s: f64) -> f64 {
        let t = t_s.max(0.1);
        match self {
            DecayHeatCurve::WignerWay { t_operation_s } => {
                let top = t_operation_s.max(1.0);
                0.0622 * (t.powf(-0.2) - (t + top).powf(-0.2))
            }
            DecayHeatCurve::MultiExponential { terms } => {
                terms.iter().map(|&(a, lam)| a * (-lam * t).exp()).sum::<f64>().max(0.0)
            }
        }
    }

    /// Evaluates thermal decay-heat power [W] given nominal pre-shutdown thermal power `p0_w`.
    pub fn power_w(&self, p0_w: f64, t_s: f64) -> f64 {
        p0_w * self.fraction(t_s)
    }
}

/// Geometry and hydraulic-thermal parameters of a passive single-phase natural-circulation thermosyphon loop.
#[derive(Clone, Debug)]
pub struct ThermosyphonConfig {
    /// Effective elevation difference between heat sink (HX) and heat source thermal centers $\Delta z$ [m].
    pub delta_z_m: f64,
    /// Total circulation loop length $L_{\text{loop}}$ [m] and reference flow area $A_{\text{ref}}$ [m²].
    pub loop_length_m: f64,
    pub flow_area_m2: f64,
    /// Hydraulic diameter $D_h$ [m] and total form+friction loss coefficient $K_{\text{tot}}$ [-].
    pub k_loss_total: f64,
    /// Reference fluid density $\rho_0$ [kg/m³], thermal expansion $\beta_{\text{th}}$ [1/K], specific heat $c_p$ [J/(kg·K)].
    pub rho0_kg_m3: f64,
    pub beta_th_1_k: f64,
    pub cp_j_kg_k: f64,
    /// Heat-exchanger overall conductance $U A_{\text{hx}}$ [W/K] to ultimate heat sink at `t_sink_k`.
    pub hx_ua_w_k: f64,
    pub t_sink_k: f64,
    /// Thermal capacities of heated-leg fluid and cold-leg fluid [J/K].
    pub c_hot_leg_j_k: f64,
    pub c_cold_leg_j_k: f64,
}

impl Default for ThermosyphonConfig {
    fn default() -> Self {
        Self {
            delta_z_m: 6.0,
            loop_length_m: 18.0,
            flow_area_m2: 0.05,
            k_loss_total: 12.0,
            rho0_kg_m3: 990.0,
            beta_th_1_k: 4.0e-4,
            cp_j_kg_k: 4180.0,
            hx_ua_w_k: 5.0e4,
            t_sink_k: 313.15,
            c_hot_leg_j_k: 1.2e6,
            c_cold_leg_j_k: 1.2e6,
        }
    }
}

impl ThermosyphonConfig {
    /// Exact analytical steady-state mass flow rate $\dot{m}_{\text{ss}}$ [kg/s] for constant heat input `q_w` [W]:
    /// $\dot{m}_{\text{ss}} = \left(\frac{2 g \rho_0^2 \beta_{\text{th}} \dot{Q} \Delta z A_{\text{ref}}^2}{c_p K_{\text{tot}}}\right)^{1/3}$.
    pub fn steady_state_flow_kg_s(&self, q_w: f64) -> f64 {
        const G: f64 = 9.806_65;
        let num = 2.0 * G * self.rho0_kg_m3.powi(2) * self.beta_th_1_k * q_w.max(0.0) * self.delta_z_m * self.flow_area_m2.powi(2);
        let den = (self.cp_j_kg_k * self.k_loss_total).max(1e-12);
        (num / den).cbrt()
    }
}

#[derive(Clone, Debug)]
pub struct ThermosyphonStep {
    pub time_s: f64,
    pub mdot_kg_s: f64,
    pub t_hot_k: f64,
    pub t_cold_k: f64,
    pub dp_buoyancy_pa: f64,
    pub dp_friction_pa: f64,
    pub heat_rejected_w: f64,
}

/// Transient 1D natural-circulation thermosyphon loop solver (Todreas & Kazimi 2011).
#[derive(Clone, Debug)]
pub struct ThermosyphonLoop {
    pub cfg: ThermosyphonConfig,
    pub mdot_kg_s: f64,
    pub t_hot_k: f64,
    pub t_cold_k: f64,
    pub time_s: f64,
}

impl ThermosyphonLoop {
    pub fn new(cfg: ThermosyphonConfig, mdot_init_kg_s: f64, t_init_k: f64) -> Self {
        Self {
            cfg,
            mdot_kg_s: mdot_init_kg_s.max(0.0),
            t_hot_k: t_init_k,
            t_cold_k: t_init_k,
            time_s: 0.0,
        }
    }

    /// Advances the passive thermosyphon loop by `dt` seconds under heat input `q_source_w`.
    pub fn step(&mut self, q_source_w: f64, dt: f64) -> ThermosyphonStep {
        const G: f64 = 9.806_65;
        let dt_pos = dt.max(1e-6);
        let dt_leg = (self.t_hot_k - self.t_cold_k).max(0.0);
        let dp_buoy = G * self.cfg.rho0_kg_m3 * self.cfg.beta_th_1_k * dt_leg * self.cfg.delta_z_m;
        // Loop inertia L/A * d(mdot)/dt = dp_buoy - K/(2*rho*A^2) * mdot * |mdot|
        let inertance = self.cfg.loop_length_m / self.cfg.flow_area_m2.max(1e-6);
        let r_quad = self.cfg.k_loss_total / (2.0 * self.cfg.rho0_kg_m3 * self.cfg.flow_area_m2.powi(2));
        // Semi-implicit linearization of quadratic friction
        let m_new = ((inertance / dt_pos * self.mdot_kg_s + dp_buoy)
            / (inertance / dt_pos + r_quad * self.mdot_kg_s.abs()))
        .max(0.0);

        let w_cap = m_new * self.cfg.cp_j_kg_k;
        // Coupled 2-node implicit energy balance: hot riser + cold downcomer
        let c_h = self.cfg.c_hot_leg_j_k / dt_pos;
        let c_c = self.cfg.c_cold_leg_j_k / dt_pos;
        // c_h*(Th_new - Th) = q_source + w_cap*(Tc_new - Th_new)
        // c_c*(Tc_new - Tc) = w_cap*(Th_new - Tc_new) - ua*(Tc_new - T_sink)
        let a11 = c_h + w_cap;
        let a12 = -w_cap;
        let b1 = c_h * self.t_hot_k + q_source_w;
        let a21 = -w_cap;
        let a22 = c_c + w_cap + self.cfg.hx_ua_w_k;
        let b2 = c_c * self.t_cold_k + self.cfg.hx_ua_w_k * self.cfg.t_sink_k;
        let det = a11 * a22 - a12 * a21;
        let th_new = (b1 * a22 - a12 * b2) / det;
        let tc_new = (a11 * b2 - b1 * a21) / det;

        self.mdot_kg_s = m_new;
        self.t_hot_k = th_new;
        self.t_cold_k = tc_new;
        self.time_s += dt_pos;

        let dp_fric = r_quad * m_new * m_new;
        let q_rej = self.cfg.hx_ua_w_k * (tc_new - self.cfg.t_sink_k);

        ThermosyphonStep {
            time_s: self.time_s,
            mdot_kg_s: m_new,
            t_hot_k: th_new,
            t_cold_k: tc_new,
            dp_buoyancy_pa: G * self.cfg.rho0_kg_m3 * self.cfg.beta_th_1_k * (th_new - tc_new).max(0.0) * self.cfg.delta_z_m,
            dp_friction_pa: dp_fric,
            heat_rejected_w: q_rej,
        }
    }
}
