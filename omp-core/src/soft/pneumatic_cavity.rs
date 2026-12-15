//! Internal pneumatic cavity coupled to hyperelastic soft bending actuator.
//!
//! References:
//! - Polygerinos, P. et al., "Modeling of soft fiber-reinforced bending actuators",
//!   IEEE Trans. Robotics 31(3), 778-789 (2015).
//! - Ogden, R. W., *Non-Linear Elastic Deformations*, Dover (1997).

/// Hyperelastic incompressible strain-energy model for the extensible elastomeric wall.
#[derive(Debug, Clone)]
pub enum HyperelasticModel {
    /// Neo-Hookean elastomer with shear modulus `mu` (Pa).
    NeoHookean { mu: f64 },
    /// N-term Ogden model `W = sum_k (mu_k / alpha_k) * (lam1^alpha_k + lam2^alpha_k + lam3^alpha_k - 3)`.
    /// Under plane strain (`lam2 = 1`, `lam3 = 1 / lam1`), `sigma_11 - sigma_33 = sum_k mu_k * (lam1^alpha_k - lam1^-alpha_k)`.
    Ogden { terms: Vec<(f64, f64)> },
}

impl HyperelasticModel {
    /// Silicone elastomer preset (~100 kPa shear modulus, Shore ~10A).
    pub fn ecoflex_0030() -> Self {
        Self::NeoHookean { mu: 45_000.0 }
    }

    /// Sylgard / Dragon Skin preset (~180 kPa shear modulus).
    pub fn dragon_skin_10() -> Self {
        Self::NeoHookean { mu: 150_000.0 }
    }

    /// Plane-strain incompressible Cauchy membrane stress `sigma_xx - sigma_zz` for axial stretch `lam >= 0.2`.
    pub fn plane_strain_stress(&self, lam: f64) -> f64 {
        let lam = lam.clamp(0.2, 10.0);
        match self {
            HyperelasticModel::NeoHookean { mu } => mu * (lam * lam - 1.0 / (lam * lam)),
            HyperelasticModel::Ogden { terms } => terms
                .iter()
                .map(|&(mu_k, alpha_k)| mu_k * (lam.powf(alpha_k) - lam.powf(-alpha_k)))
                .sum(),
        }
    }
}

/// Geometry and constitutive specification of a pressurized pneumatic bending actuator
/// (e.g. PneuNet / bellows finger with inextensible neutral-axis strain-limiting layer).
#[derive(Debug, Clone)]
pub struct PneumaticBendingActuator {
    /// Active bending length (m).
    pub length_m: f64,
    /// Cross-section width (m).
    pub width_m: f64,
    /// Distance from neutral bending layer to extensible top membrane centroid (m).
    pub wall_offset_m: f64,
    /// Extensible top/bellows effective elastomeric wall thickness (m).
    pub wall_thickness_m: f64,
    /// Cross-sectional area of pressurized internal cavity normal to axis (m^2).
    pub cavity_area_m2: f64,
    /// Distance from neutral layer to centroid of pressurized chamber area (m).
    pub pressure_moment_arm_m: f64,
    /// Bending rigidity `E*I` of the passive strain-limiting / bellows hinge layer (N*m^2).
    pub base_ei_nm2: f64,
    /// Rest cavity internal volume at zero curvature (m^3).
    pub rest_volume_m3: f64,
    /// Volume compliance factor with curvature: `V(kappa) = V0 * (1 + vol_curvature_gain * kappa * L)`.
    pub vol_curvature_gain: f64,
    /// Hyperelastic wall material.
    pub material: HyperelasticModel,
    /// Atmospheric reference pressure (Pa).
    pub p_atm_pa: f64,
    /// Gas temperature (K) and specific gas constant (J/(kg*K), dry air = 287.058).
    pub temperature_k: f64,
    pub r_gas: f64,
}

impl Default for PneumaticBendingActuator {
    fn default() -> Self {
        Self {
            length_m: 0.10,
            width_m: 0.020,
            wall_offset_m: 0.008,
            wall_thickness_m: 0.0025,
            cavity_area_m2: 1.8e-4,
            pressure_moment_arm_m: 0.0055,
            base_ei_nm2: 1.5e-4,
            rest_volume_m3: 1.8e-5,
            vol_curvature_gain: 0.35,
            material: HyperelasticModel::dragon_skin_10(),
            p_atm_pa: 101_325.0,
            temperature_k: 293.15,
            r_gas: 287.058,
        }
    }
}

/// Static coupled hyperelastic-pneumatic equilibrium state.
#[derive(Debug, Clone, Copy)]
pub struct PneumaticEquilibrium {
    /// Gauge pressure inside cavity (Pa).
    pub gauge_pressure_pa: f64,
    /// Absolute pressure `P_cav` (Pa).
    pub abs_pressure_pa: f64,
    /// Constant-curvature arc curvature `kappa` (1/m).
    pub curvature_inv_m: f64,
    /// Tip bending angle `theta = kappa * L` (rad).
    pub tip_angle_rad: f64,
    /// Tip coordinates `(x_tip, y_tip)` (m) from clamped base along `+x` bending toward `+y`.
    pub tip_pos_m: [f64; 2],
    /// Cavity volume `V_cav(kappa)` (m^3).
    pub cavity_volume_m3: f64,
    /// Enclosed ideal-gas mass `m = P_cav * V_cav / (R * T)` (kg).
    pub gas_mass_kg: f64,
    /// Blocked normal contact force at the tip when constrained against a rigid target (N).
    pub blocked_force_n: f64,
}

/// Transient pneumatic charging response trace (`t`, `P_gauge`, `kappa`, `V_cav`, `gas_mass`).
#[derive(Debug, Clone)]
pub struct PneumaticTransientTrace {
    pub time_s: Vec<f64>,
    pub gauge_pressure_pa: Vec<f64>,
    pub curvature_inv_m: Vec<f64>,
    pub cavity_volume_m3: Vec<f64>,
    pub gas_mass_kg: Vec<f64>,
    pub tip_angle_rad: Vec<f64>,
}

impl PneumaticBendingActuator {
    /// Cavity internal volume `V(kappa)` (m^3).
    pub fn cavity_volume(&self, kappa: f64) -> f64 {
        self.rest_volume_m3 * (1.0 + self.vol_curvature_gain * kappa.max(-0.5 / self.length_m) * self.length_m)
    }

    /// Hyperelastic + base flexural resisting bending moment `M_el(kappa)` (N*m) integrated across
    /// top extensible membrane (`3-point Gauss` across thickness) plus passive base `E*I`.
    pub fn resisting_moment(&self, kappa: f64) -> f64 {
        // 3-point Gauss-Legendre over [-0.5, 0.5] across wall thickness centered at `wall_offset_m`.
        let xi = [-0.7745966692414834 * 0.5, 0.0, 0.7745966692414834 * 0.5];
        let wi = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0];
        let mut m_wall = 0.0;
        for (&s, &w) in xi.iter().zip(wi.iter()) {
            let y = self.wall_offset_m + s * self.wall_thickness_m;
            let lam = 1.0 + kappa * y;
            let sig = self.material.plane_strain_stress(lam);
            m_wall += w * sig * y * (self.width_m * self.wall_thickness_m);
        }
        m_wall + self.base_ei_nm2 * kappa
    }

    /// Follower pneumatic bending moment `M_p = P_gauge * A_cav * e_arm` (N*m).
    pub fn pressure_moment(&self, gauge_pressure_pa: f64) -> f64 {
        gauge_pressure_pa * self.cavity_area_m2 * self.pressure_moment_arm_m
    }

    /// Solves moment equilibrium `M_el(kappa) = M_p(P_gauge)` via damped Newton-Raphson.
    pub fn solve_equilibrium(&self, gauge_pressure_pa: f64) -> Result<PneumaticEquilibrium, String> {
        let target_m = self.pressure_moment(gauge_pressure_pa);
        let mut kappa = 0.0_f64;
        let k_min = -0.5 / self.length_m.max(1e-4);
        let k_max = 6.0 * std::f64::consts::PI / self.length_m.max(1e-4);

        for _ in 0..80 {
            let r = self.resisting_moment(kappa) - target_m;
            if r.abs() < 1e-11 {
                break;
            }
            let dk = 1e-5;
            let dr = (self.resisting_moment(kappa + dk) - self.resisting_moment(kappa - dk)) / (2.0 * dk);
            if dr <= 1e-12 {
                return Err("Non-positive tangent bending stiffness in pneumatic actuator".into());
            }
            let step = (r / dr).clamp(-20.0, 20.0);
            kappa = (kappa - step).clamp(k_min, k_max);
        }

        let theta = kappa * self.length_m;
        let tip_pos_m = if theta.abs() < 1e-8 {
            [
                self.length_m * (1.0 - theta * theta / 6.0),
                0.5 * self.length_m * theta,
            ]
        } else {
            [
                theta.sin() / kappa,
                (1.0 - theta.cos()) / kappa,
            ]
        };
        let v_cav = self.cavity_volume(kappa);
        let abs_p = (self.p_atm_pa + gauge_pressure_pa).max(1.0);
        let gas_mass = abs_p * v_cav / (self.r_gas * self.temperature_k);
        // Blocked normal force when actuator tip contacts constraint at distance `length_m`:
        let blocked_force_n = (target_m / self.length_m).max(0.0);

        Ok(PneumaticEquilibrium {
            gauge_pressure_pa,
            abs_pressure_pa: abs_p,
            curvature_inv_m: kappa,
            tip_angle_rad: theta,
            tip_pos_m,
            cavity_volume_m3: v_cav,
            gas_mass_kg: gas_mass,
            blocked_force_n,
        })
    }

    /// Simulates transient isothermal ideal-gas charging (`P_cav * V_cav = m * R * T`) from
    /// initial atmospheric pressure against a constant supply pressure `p_supply_gauge_pa` through
    /// valve conductance `orifice_cd_a_m2` (`gamma = 1.4` isentropic choked/subsonic orifice flow).
    pub fn simulate_transient_charging(
        &self,
        p_supply_gauge_pa: f64,
        orifice_cd_a_m2: f64,
        t_end_s: f64,
        dt_s: f64,
    ) -> Result<PneumaticTransientTrace, String> {
        if dt_s <= 0.0 || t_end_s <= 0.0 {
            return Err("t_end_s and dt_s must be positive".into());
        }
        let gamma = 1.4_f64;
        let p_sup_abs = self.p_atm_pa + p_supply_gauge_pa;
        let crit_ratio = (2.0 / (gamma + 1.0)).powf(gamma / (gamma - 1.0)); // ~0.5283

        let n_steps = (t_end_s / dt_s).ceil() as usize;
        let mut mass = self.p_atm_pa * self.rest_volume_m3 / (self.r_gas * self.temperature_k);

        let mut time_s = Vec::with_capacity(n_steps + 1);
        let mut gauge_pressure_pa = Vec::with_capacity(n_steps + 1);
        let mut curvature_inv_m = Vec::with_capacity(n_steps + 1);
        let mut cavity_volume_m3 = Vec::with_capacity(n_steps + 1);
        let mut gas_mass_kg = Vec::with_capacity(n_steps + 1);
        let mut tip_angle_rad = Vec::with_capacity(n_steps + 1);

        let solve_p_from_mass = |m: f64, p_guess: f64| -> Result<PneumaticEquilibrium, String> {
            let mut pg = p_guess;
            for _ in 0..60 {
                let eq = self.solve_equilibrium(pg)?;
                let p_ideal = m * self.r_gas * self.temperature_k / eq.cavity_volume_m3 - self.p_atm_pa;
                if (p_ideal - pg).abs() < 1e-7 {
                    return self.solve_equilibrium(p_ideal);
                }
                pg = 0.5 * (pg + p_ideal);
            }
            self.solve_equilibrium(pg)
        };

        let mdot_valve = |p_cav_abs: f64| -> f64 {
            let (p_hi, p_lo, sign) = if p_sup_abs >= p_cav_abs {
                (p_sup_abs, p_cav_abs, 1.0)
            } else {
                (p_cav_abs, p_sup_abs, -1.0)
            };
            let pr = (p_lo / p_hi).clamp(1e-6, 1.0);
            let flux = if pr <= crit_ratio {
                p_hi * (gamma / (self.r_gas * self.temperature_k)).sqrt()
                    * (2.0 / (gamma + 1.0)).powf((gamma + 1.0) / (2.0 * (gamma - 1.0)))
            } else {
                p_hi * (2.0 * gamma / ((gamma - 1.0) * self.r_gas * self.temperature_k)
                    * (pr.powf(2.0 / gamma) - pr.powf((gamma + 1.0) / gamma)))
                    .max(0.0)
                    .sqrt()
            };
            sign * orifice_cd_a_m2 * flux
        };

        let mut pg_cur = 0.0_f64;
        for step in 0..=n_steps {
            let t = step as f64 * dt_s;
            let eq = solve_p_from_mass(mass, pg_cur)?;
            pg_cur = eq.gauge_pressure_pa;

            time_s.push(t);
            gauge_pressure_pa.push(eq.gauge_pressure_pa);
            curvature_inv_m.push(eq.curvature_inv_m);
            cavity_volume_m3.push(eq.cavity_volume_m3);
            gas_mass_kg.push(mass);
            tip_angle_rad.push(eq.tip_angle_rad);

            if step < n_steps {
                // RK2 midpoint mass integration
                let k1 = mdot_valve(eq.abs_pressure_pa);
                let eq_mid = solve_p_from_mass(mass + 0.5 * dt_s * k1, pg_cur)?;
                let k2 = mdot_valve(eq_mid.abs_pressure_pa);
                mass = (mass + dt_s * k2).max(1e-12);
            }
        }

        Ok(PneumaticTransientTrace {
            time_s,
            gauge_pressure_pa,
            curvature_inv_m,
            cavity_volume_m3,
            gas_mass_kg,
            tip_angle_rad,
        })
    }
}
