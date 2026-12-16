//! Types of the coefficient tables in [`super::data`]: the terms of the multiparameter Helmholtz-energy
//! equations of state, the saturation ancillary equations and the transport correlations, in the form
//! of the JSON fluid files of CoolProp (MIT license; see `THIRD_PARTY_NOTICES.md`),
//! from which the coefficients are taken. All quantities are SI (molar quantities per mol).
//!
//! The reduced Helmholtz energy is α(τ, δ) = α⁰(τ, δ) + αʳ(τ, δ) with τ = T_red/T and δ = ρ/ρ_red
//! (Span 2000, "Multiparameter Equations of State", Springer, Eq. 3.4).

/// A term of the ideal-gas part α⁰.
#[derive(Debug)]
pub enum Ideal {
    /// a₁ + a₂·τ + ln δ
    Lead { a1: f64, a2: f64 },
    /// a·ln τ
    LogTau { a: f64 },
    /// Σ nᵢ·τ^tᵢ
    Power { n: &'static [f64], t: &'static [f64] },
    /// Σ nᵢ·ln(cᵢ + dᵢ·exp(θᵢ·τ)) (Planck–Einstein terms: c = 1, d = −1, θ = −t)
    PlanckEinstein { n: &'static [f64], theta: &'static [f64], c: &'static [f64], d: &'static [f64] },
    /// the integrated ideal-gas heat capacity c_p⁰/R = Σ cᵢ·T^tᵢ (reference temperature T₀)
    Cp0PolyT { c: &'static [f64], t: &'static [f64], tc: f64, t0: f64 },
}

/// A group of terms of the residual part αʳ.
#[derive(Debug)]
pub enum Residual {
    /// Σ nᵢ·δ^dᵢ·τ^tᵢ·exp(−δ^lᵢ) (no exponential for lᵢ = 0)
    Power { n: &'static [f64], d: &'static [f64], t: &'static [f64], l: &'static [f64] },
    /// Σ nᵢ·δ^dᵢ·τ^tᵢ·exp(−ηᵢ(δ − εᵢ)² − βᵢ(τ − γᵢ)²)
    Gaussian {
        n: &'static [f64],
        d: &'static [f64],
        t: &'static [f64],
        eta: &'static [f64],
        epsilon: &'static [f64],
        beta: &'static [f64],
        gamma: &'static [f64],
    },
    /// Gao et al. (2023) ammonia terms: Σ nᵢ·δ^dᵢ·τ^tᵢ·exp(ηᵢ(δ − εᵢ)² + 1/(bᵢ + βᵢ(τ − γᵢ)²))
    GaoB {
        n: &'static [f64],
        d: &'static [f64],
        t: &'static [f64],
        eta: &'static [f64],
        epsilon: &'static [f64],
        beta: &'static [f64],
        gamma: &'static [f64],
        b: &'static [f64],
    },
    /// Non-analytic critical terms of IAPWS-95 and Span–Wagner: Σ nᵢ·Δ^bᵢ·δ·ψ
    NonAnalytic {
        n: &'static [f64],
        a: &'static [f64],
        b: &'static [f64],
        beta: &'static [f64],
        big_a: &'static [f64],
        big_b: &'static [f64],
        big_c: &'static [f64],
        big_d: &'static [f64],
    },
}

/// Form of a saturation ancillary equation, θ = 1 − T/T_r.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AncKind {
    /// y = y_r·(1 + Σ nᵢ θ^tᵢ)
    Lin,
    /// y = y_r·exp(Σ nᵢ θ^tᵢ)
    Exp,
    /// y = y_r·exp(T_r/T·Σ nᵢ θ^tᵢ)
    ExpTauR,
}

/// Saturation ancillary equation (starting values of the phase-equilibrium solver).
#[derive(Debug)]
pub struct Anc {
    pub kind: AncKind,
    pub t_r: f64,
    pub value_r: f64,
    pub n: &'static [f64],
    pub t: &'static [f64],
}

impl Anc {
    pub fn eval(&self, t: f64) -> f64 {
        let th = (1.0 - t / self.t_r).max(0.0);
        let s: f64 = self.n.iter().zip(self.t).map(|(n, e)| n * th.powf(*e)).sum();
        match self.kind {
            AncKind::Lin => self.value_r * (1.0 + s),
            AncKind::Exp => self.value_r * s.exp(),
            AncKind::ExpTauR => self.value_r * (self.t_r / t * s).exp(),
        }
    }
}

/// Surface tension σ = Σ aᵢ·(1 − T/T_c)^nᵢ [N/m].
#[derive(Debug)]
pub struct SurfaceTension {
    pub tc: f64,
    pub a: &'static [f64],
    pub n: &'static [f64],
}

/// Rainwater–Friend initial density dependence of the viscosity: η₁ = η₀·B_η·ρ_molar with
/// B_η = scale·Σ bᵢ·(T/ε)^tᵢ [m³/mol].
#[derive(Debug)]
pub struct RainwaterFriend {
    pub b: &'static [f64],
    pub t: &'static [f64],
    pub eps_k: f64,
    pub scale: f64,
}

/// Dilute-gas viscosity η₀ [Pa·s].
#[derive(Debug)]
pub enum ViscDilute {
    /// η₀ = c·√(mfac·T)/(σ²·exp(Σ aᵢ (ln T*)^tᵢ)), T* = T/(ε/k), σ in nm
    CollisionIntegral { c: f64, mfac: f64, sigma_nm: f64, eps_k: f64, a: &'static [f64], t: &'static [f64] },
    /// η₀ = scale·Σ nᵢ (T/T_r)^npᵢ / Σ mᵢ (T/T_r)^mpᵢ
    Rational { t_r: f64, scale: f64, n: &'static [f64], np: &'static [f64], m: &'static [f64], mp: &'static [f64] },
    /// η₀ = Σ aᵢ T^tᵢ
    PowersOfT { a: &'static [f64], t: &'static [f64] },
    /// Laesecke & Muzny (2017) carbon dioxide, Eq. (4)
    Co2Laesecke,
}

/// Modified Batschinski–Hildebrand higher-order viscosity term (τ = T_r/T, δ = ρ_molar/ρ_r):
/// Σ aᵢ δ^d1ᵢ τ^t1ᵢ exp(γᵢ δ^lᵢ) + F·(1/(δ₀ − δ) − 1/δ₀), F = Σ fᵢ δ^d2ᵢ τ^t2ᵢ, δ₀ = Σ gᵢ τ^hᵢ / Σ pᵢ τ^qᵢ
#[derive(Debug)]
pub struct Mbh {
    pub t_r: f64,
    pub rhom_r: f64,
    pub a: &'static [f64],
    pub d1: &'static [f64],
    pub t1: &'static [f64],
    pub gamma: &'static [f64],
    pub l: &'static [f64],
    pub f: &'static [f64],
    pub d2: &'static [f64],
    pub t2: &'static [f64],
    pub g: &'static [f64],
    pub h: &'static [f64],
    pub p: &'static [f64],
    pub q: &'static [f64],
}

/// Higher-order (residual) viscosity [Pa·s].
#[derive(Debug)]
pub enum ViscHigher {
    None,
    Mbh(Mbh),
    /// 10⁻⁶·τ^pt·δ^pd·Σ cᵢ τ^ctᵢ δ^cdᵢ / Σ qᵢ τ^qtᵢ δ^qdᵢ with τ = T/T_r and δ = ρ_molar/ρ_r (denominator 1
    /// when q is empty)
    Rational {
        t_r: f64,
        rhom_r: f64,
        pt: f64,
        pd: f64,
        c: &'static [f64],
        ct: &'static [f64],
        cd: &'static [f64],
        q: &'static [f64],
        qt: &'static [f64],
        qd: &'static [f64],
    },
    /// Laesecke & Muzny (2017) carbon dioxide, Eqs. (8)–(9)
    Co2Laesecke,
}

/// Viscosity model of a fluid.
#[derive(Debug)]
pub enum Viscosity {
    /// η = η₀ + η₀·B_η·ρ_molar + Δη_h
    Standard { dilute: ViscDilute, initial: Option<RainwaterFriend>, higher: ViscHigher },
    /// IAPWS 2008 (Huber et al. 2009), with the critical enhancement
    WaterIapws2008,
    /// Bell (2016) residual-entropy scaling ("rhosr-CS")
    EntropyScaling { c: f64, c_liq: [f64; 4], c_vap: [f64; 4], rhosr_crit: f64, x_cross: f64 },
    /// Extended corresponding states on propane with the fitted shape factor ψ = Σ aᵢ·(ρ_molar/ρ_r)^tᵢ
    /// (Huber, Laesecke & Perkins 2003) and the Chapman–Enskog dilute gas of the fluid's σ and ε/k
    Ecs { psi: &'static [f64], psi_t: &'static [f64], psi_rhom_r: f64 },
    /// No correlation published: extended corresponding states on propane without fitted corrections
    None,
}

/// Simplified Olchowy–Sengers critical enhancement of the thermal conductivity.
#[derive(Debug, Clone, Copy)]
pub struct OlchowySengers {
    pub r0: f64,
    pub gamma: f64,
    pub nu: f64,
    pub big_gamma: f64,
    pub zeta0: f64,
    pub qd: f64,
    /// reference temperature [K]; 0: 1.5·T_c
    pub t_ref: f64,
}

impl OlchowySengers {
    /// Universal values of Olchowy & Sengers (1989) and Perkins et al. (2013), the defaults of the
    /// coefficient files (CoolProp, MIT).
    pub const DEFAULT: OlchowySengers =
        OlchowySengers { r0: 1.03, gamma: 1.239, nu: 0.63, big_gamma: 0.0496, zeta0: 1.94e-10, qd: 2e9, t_ref: 0.0 };
}

/// Dilute-gas thermal conductivity [W/(m·K)].
#[derive(Debug)]
pub enum CondDilute {
    /// λ₀ = Σ aᵢ (T/T_r)^nᵢ / Σ bᵢ (T/T_r)^mᵢ
    Rational { t_r: f64, a: &'static [f64], n: &'static [f64], b: &'static [f64], m: &'static [f64] },
    /// Huber et al. (2016) carbon dioxide, Eq. (3)
    Co2Huber2016,
}

/// Residual thermal conductivity Σ Bᵢ τ^tᵢ δ^dᵢ with τ = T_r/T and δ = ρ/ρ_r (mass density) [W/(m·K)].
#[derive(Debug)]
pub struct CondResidual {
    pub t_r: f64,
    pub rho_r: f64,
    pub b: &'static [f64],
    pub t: &'static [f64],
    pub d: &'static [f64],
}

/// Extended corresponding states of the thermal conductivity on a reference fluid (Huber, Laesecke &
/// Perkins 2003).
#[derive(Debug)]
pub struct Ecs {
    /// id of the reference fluid
    pub reference: &'static str,
    /// Eucken factor f_int = Σ aᵢ (T/T_r)^tᵢ
    pub f_int: &'static [f64],
    pub f_int_t: &'static [f64],
    pub f_int_tr: f64,
    /// density correction ψ = Σ aᵢ (ρ_molar/ρ_r)^tᵢ
    pub psi: &'static [f64],
    pub psi_t: &'static [f64],
    pub psi_rhom_r: f64,
    pub critical: OlchowySengers,
}

/// Thermal conductivity model of a fluid.
#[derive(Debug)]
pub enum Conductivity {
    /// λ = λ₀ + Δλ_r + Δλ_c
    Standard {
        dilute: CondDilute,
        residual: CondResidual,
        critical: Option<OlchowySengers>,
    },
    /// IAPWS 2011 (Huber et al. 2012), with the critical enhancement
    WaterIapws2011,
    Ecs(Ecs),
    /// No correlation published: extended corresponding states on propane without fitted corrections
    None,
}

/// Coefficients of one fluid.
#[derive(Debug)]
pub struct FluidData {
    /// ASHRAE / short id (R290, R744, R718, ...)
    pub name: &'static str,
    /// name of the fluid in the CoolProp fluid files
    pub coolprop: &'static str,
    pub aliases: &'static [&'static str],
    /// BibTeX keys (of the CoolProp bibliography, MIT) of the equation of state and transport correlations
    pub eos_ref: &'static str,
    pub visc_ref: &'static str,
    pub cond_ref: &'static str,
    /// molar mass [kg/mol]
    pub molar_mass: f64,
    /// molar gas constant of the equation of state [J/(mol·K)]
    pub r_u: f64,
    /// reducing temperature [K] and molar density [mol/m³]
    pub t_red: f64,
    pub rhom_red: f64,
    /// critical point [K], [Pa], [mol/m³]
    pub tc: f64,
    pub pc: f64,
    pub rhom_c: f64,
    pub t_triple: f64,
    /// upper limits of the equation of state [K], [Pa]
    pub t_max: f64,
    pub p_max: f64,
    pub acentric: f64,
    /// pseudo-pure mixture (fixed composition, bubble and dew points nearly coincide)
    pub pseudo_pure: bool,
    pub alpha0: &'static [Ideal],
    pub alphar: &'static [Residual],
    /// saturation pressure [Pa], saturated liquid and vapor densities [mol/m³]
    pub anc_p: Anc,
    pub anc_rhol: Anc,
    pub anc_rhov: Anc,
    pub surface_tension: Option<SurfaceTension>,
    /// Lennard-Jones parameters [m], [K] (of the viscosity correlation, else Chung et al. 1988 estimates)
    pub sigma_eta: f64,
    pub eps_k: f64,
    pub viscosity: Viscosity,
    pub conductivity: Conductivity,
}

/// Coefficients of an incompressible liquid: polynomials Σᵢ Σⱼ c[i][j]·(T − T_base)^i·(x − x_base)^j in
/// temperature [K] and mass fraction x (rows: powers of T, columns: powers of x).
#[derive(Debug)]
pub struct LiquidData {
    pub name: &'static str,
    pub description: &'static str,
    /// a solution with a mass fraction (false: a pure liquid)
    pub mixture: bool,
    pub t_base: f64,
    pub x_base: f64,
    pub t_min: f64,
    pub t_max: f64,
    pub x_min: f64,
    pub x_max: f64,
    /// density [kg/m³]
    pub rho: &'static [&'static [f64]],
    /// specific heat [J/(kg·K)]
    pub cp: &'static [&'static [f64]],
    /// thermal conductivity [W/(m·K)]
    pub k: &'static [&'static [f64]],
    /// natural logarithm of the dynamic viscosity [Pa·s]
    pub ln_mu: &'static [&'static [f64]],
    /// freezing temperature [K] as a polynomial in (x − x_base)
    pub t_freeze: Option<&'static [f64]>,
}

/// Interaction parameters of one binary pair of the multi-fluid mixture model (Kunz & Wagner 2012, GERG-2008
/// form): reducing functions T_r, v_r with β_T, γ_T, β_v, γ_v, and the departure function F·αʳ_ab(τ, δ).
/// The parameters belong to the order (a, b); for the order (b, a) the β are inverted.
#[derive(Debug)]
pub struct BinaryPair {
    pub a: &'static str,
    pub b: &'static str,
    pub beta_t: f64,
    pub gamma_t: f64,
    pub beta_v: f64,
    pub gamma_v: f64,
    pub f: f64,
    pub departure: &'static [Residual],
    pub source: &'static str,
}

/// A refrigerant blend at its nominal composition (mass fractions of the components).
#[derive(Debug)]
pub struct BlendData {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub components: &'static [&'static str],
    pub mass_fractions: &'static [f64],
}
