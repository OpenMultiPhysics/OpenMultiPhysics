//! Real-fluid property library in pure Rust: multiparameter Helmholtz-energy equations of state with the
//! coefficients taken from CoolProp's fluid files (MIT license; no CoolProp code is compiled in, the equations are
//! implemented from the publications; see THIRD_PARTY_NOTICES.md and the references of each fluid in [`data`]),
//! transport properties, surface tension, and incompressible secondary fluids.
//!
//! * [`helmholtz`]: the terms of α⁰ and αʳ and their derivatives;
//! * [`pure`]: single-phase properties, saturation (Maxwell criterion) and flashes (p–T, p–h, p–s, p–q,
//!   T–q, T–ρ);
//! * [`transport`]: viscosity, thermal conductivity, surface tension;
//! * [`mixture`]: multi-fluid mixture model (GERG-2008 form) and phase equilibrium with temperature glide,
//!   for the refrigerant blends R-454B, R-454C, R-513A and R-515B;
//! * [`incomp`]: ethylene / propylene glycol solutions and a dielectric coolant (polynomial correlations);
//! * [`data`]: the coefficient tables (generated), [`coeffs`]: their types.
//!
//! Fluids (ids and the equation of state): R290 propane (Lemmon et al. 2009), R600a isobutane (Bücker &
//! Wagner 2006), R32 (Tillner-Roth & Yokozeki 1997), R1234yf (Lemmon & Akasaka 2022), R1234ze(E) (Thol &
//! Lemmon 2016), R717 ammonia (Gao et al. 2023), R744 carbon dioxide (Span & Wagner 1996), R134a
//! (Tillner-Roth & Baehr 1994), R410A pseudo-pure (Lemmon 2003), R718 water (IAPWS-95, Wagner & Pruß
//! 2002), R1233zd(E) (Akasaka & Lemmon 2022), R1336mzz(Z) (McLinden & Akasaka 2020), R227ea (Lemmon &
//! Span 2016, blend component of R-515B).
//!
//! The refrigeration loops (`refrig::fluid`) tabulate these fluids once per fluid (rows of constant
//! pressure, interpolation in enthalpy), which is the fast path of the transient models.

pub mod coeffs;
pub mod data;
pub mod helmholtz;
pub mod incomp;
pub mod mixture;
pub mod pure;
pub mod transport;

pub use pure::{Phase, Props, PureFluid, Reference, Sat};

use std::sync::OnceLock;

static FLUIDS: OnceLock<Vec<PureFluid>> = OnceLock::new();

/// Default reference state of h and s of a fluid: IIR for the refrigerants, the IAPWS triple-point
/// liquid (u = 0, s = 0) for water.
pub fn default_reference(id: &str) -> Reference {
    if id == "R718" { Reference::TripleLiquid } else { Reference::Iir }
}

fn all() -> &'static [PureFluid] {
    FLUIDS.get_or_init(|| data::FLUIDS.iter().map(|d| PureFluid::new(d, default_reference(d.name))).collect())
}

/// Ids of the pure and pseudo-pure fluids.
pub fn ids() -> Vec<&'static str> {
    data::FLUIDS.iter().map(|d| d.name).collect()
}

/// The fluid with id or alias `name` (case-insensitive; "R-290", "propane", "CO2", "water", ...), with the
/// default reference state.
pub fn pure_fluid(name: &str) -> Result<&'static PureFluid, String> {
    let key = name.trim().to_ascii_lowercase();
    all()
        .iter()
        .find(|f| {
            f.data.name.to_ascii_lowercase() == key
                || f.data.coolprop.to_ascii_lowercase() == key
                || f.data.aliases.iter().any(|a| a.to_ascii_lowercase() == key)
        })
        .ok_or_else(|| format!("unknown fluid '{name}' (available: {})", ids().join(", ")))
}

static BLENDS: OnceLock<Vec<Result<mixture::Mixture, String>>> = OnceLock::new();

/// Ids of the refrigerant blends.
pub fn blend_ids() -> Vec<&'static str> {
    data::BLENDS.iter().map(|b| b.name).collect()
}

/// The refrigerant blend with id or alias `name` ("R454B", "R-454B", ...) at its nominal composition (built
/// on first use with its critical point estimate).
pub fn blend(name: &str) -> Result<&'static mixture::Mixture, String> {
    let key = name.trim().to_ascii_lowercase();
    let i = data::BLENDS
        .iter()
        .position(|b| b.name.to_ascii_lowercase() == key || b.aliases.iter().any(|a| a.to_ascii_lowercase() == key))
        .ok_or_else(|| format!("unknown blend '{name}' (available: {})", blend_ids().join(", ")))?;
    let all = BLENDS.get_or_init(|| {
        data::BLENDS
            .iter()
            .map(|b| {
                let comps = b.components.iter().map(|c| pure_fluid(c)).collect::<Result<Vec<_>, _>>()?;
                mixture::Mixture::from_mass(b.name, comps, b.mass_fractions, data::PAIRS)
            })
            .collect()
    });
    all[i].as_ref().map_err(|e| e.clone())
}
