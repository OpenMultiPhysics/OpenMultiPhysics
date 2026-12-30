//! Which physics a model contains, and therefore which Run Setup settings apply to it.
//!
//! The Run Setup shows only the settings of the physics that are placed on the model map: a pure
//! circuit has no integrator, gravity or contact settings, a chemistry model has no study type at
//! all, and so on. [`RunScope::of`] classifies the components once; the Run Setup, the model check
//! and the MCP tools ask it what applies.

use crate::library::{Cat, Domain};
use crate::model::{Component, MIN_CIRCUIT_STEP, MIN_TIME_STEP, Project, StudyKind};

/// Physics families present in a model and the study settings that follow from them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunScope {
    /// no components at all
    pub empty: bool,
    /// Chrono system parts: bodies, FE parts, joints, shafts, loads, vehicles … (everything that is
    /// not a circuit, heat network, gas, chemistry, magnetics or acoustics component)
    pub mech: bool,
    /// bodies with mass that gravity acts on (rigid / flexible bodies and vehicles; not bare shafts)
    pub bodies: bool,
    /// parts that can touch each other (contact method, force model, collision envelope)
    pub contact: bool,
    /// electrical circuit components (`el_*`)
    pub circuit: bool,
    /// magnetics components (`mag_*`)
    pub magnetic: bool,
    /// lumped heat network components (`th_*`)
    pub thermal: bool,
    /// gas dynamics components (`gas_*`)
    pub gas: bool,
    /// acoustics: the WBM analysis or acoustic model components (`ac_*`)
    pub wbm: bool,
    /// chemistry study components (`chem_*`), and which kinds of them
    pub chem: bool,
    /// chemistry components that integrate a reactor (ignition delay, reactor time history)
    pub chem_reactor: bool,
    pub chem_ignition: bool,
    pub chem_flame: bool,
}

/// Whether a (Chrono) component takes part in contact: the contact method decides how they collide.
pub fn has_contact(c: &Component) -> bool {
    use crate::model::Value;
    let choice = |k: &str| match c.params.get(k) {
        Some(Value::Choice(s)) => s.clone(),
        _ => String::new(),
    };
    matches!(
        c.kind.as_str(),
        "floor" | "heightfield" | "conveyor" | "particle_cloud" | "granular" | "peri_solid" | "feeder"
    ) || (c.kind == "body" && matches!(c.params.get("collide"), Some(Value::Bool(true))))
        || (matches!(c.kind.as_str(), "fe_line" | "fe_shell" | "fe_solid")
            && !choice("contact").is_empty()
            && choice("contact") != "None")
        || crate::vehicle::is_vehicle(&c.kind)
}

impl RunScope {
    pub fn of(p: &Project) -> RunScope {
        let mut s = RunScope { empty: p.components.is_empty(), ..Default::default() };
        for c in &p.components {
            let k = c.kind.as_str();
            if crate::circuit::is_circuit(k) {
                s.circuit = true;
            } else if k.starts_with("mag_") {
                s.magnetic = true;
            } else if crate::electrochem::comps::is_echem(k)
                || crate::mhd::comps::is_mhd(k)
                || crate::pde::rf_topopt_comps::is_rf_topopt(k)
                || crate::rf::is_rf(k)
                || crate::topopt::comps::is_topopt_comp(k)
                || crate::soft::cavity_link::is_soft(k)
                || crate::am::is_am(k)
            {
                // Self-contained vertical study components carry their own sweep/time parameters
                // and do not require Chrono mechanics settings in Run Setup.
                s.chem = true;
            } else if crate::thermal_net::is_thermal(k) {
                s.thermal = true;
            } else if crate::gas::is_gas(k) {
                s.gas = true;
            } else if crate::chem::is_chem(k) {
                s.chem = true;
                s.chem_reactor |= matches!(k, "chem_ignition" | "chem_reactor");
                s.chem_ignition |= k == "chem_ignition";
                s.chem_flame |= k == "chem_flame";
            } else if crate::wbm_link::is_wbm(k) || crate::wbm_link::is_acoustic(k) {
                s.wbm = true;
            } else {
                s.mech = true;
                if let Some(d) = crate::library::def(k) {
                    let massive = matches!(d.cat, Cat::Rigid | Cat::Flexible | Cat::Vehicle)
                        && (d.cat != Cat::Rigid || d.interfaces.iter().any(|x| matches!(x.domain, Domain::Mech)));
                    s.bodies |= massive;
                }
                s.contact |= has_contact(c);
            }
        }
        s
    }

    /// Whether the study (time / frequency / modal / DC sweep) of the Run Setup applies at all: chemistry
    /// components carry their own sweeps and reactors and ignore it.
    pub fn has_study(&self) -> bool {
        self.empty || self.mech || self.circuit || self.magnetic || self.thermal || self.gas || self.wbm
    }

    /// Whether the study kind makes sense for the physics in the model (the union over its families).
    pub fn allows(&self, k: StudyKind) -> bool {
        if self.empty {
            return true;
        }
        match k {
            StudyKind::Transient => self.mech || self.circuit || self.magnetic || self.thermal || self.gas || self.wbm,
            // equilibrium / DC operating point / steady heat balance / magnetostatics; gas dynamics have no static state
            StudyKind::Static => self.mech || self.circuit || self.magnetic || self.thermal || self.wbm,
            // natural frequencies of the Chrono system
            StudyKind::Modal => self.mech,
            // harmonic response: structures, circuit AC sweep, time-harmonic MQS, gas acoustics, acoustic analyses
            StudyKind::Frequency => self.mech || self.circuit || self.magnetic || self.gas || self.wbm,
            // DC parametric sweep of electrical circuits
            StudyKind::DcSweep => self.circuit,
            // critical load factors of the Chrono system's loads
            StudyKind::Buckling => self.mech,
            // base-excited PSD random vibration of the Chrono system
            StudyKind::RandomVibration => self.mech,
        }
    }

    /// The study kinds to offer (in the usual order).
    pub fn study_kinds(&self) -> Vec<StudyKind> {
        StudyKind::ALL.into_iter().filter(|k| self.allows(*k)).collect()
    }

    /// Whether the frequency sweep (range, number, spacing) is used by the study `k`.
    pub fn sweep(&self, k: StudyKind) -> bool {
        match k {
            StudyKind::Frequency => self.mech || self.circuit || self.magnetic || self.gas || self.wbm,
            // acoustic analyses run over the sweep after a static / modal study
            StudyKind::Static | StudyKind::Modal => self.wbm,
            StudyKind::Transient | StudyKind::DcSweep | StudyKind::Buckling | StudyKind::RandomVibration => false,
        }
    }
}

/// Minimum study time step (`dt`, `out_dt`) allowed for `p`: `1e-15 s` for pure non-mechanical
/// electrical/thermal/magnetic models, and `1e-8 s` whenever Chrono mechanics are present.
pub fn min_dt_for(p: &Project) -> f64 {
    let s = RunScope::of(p);
    if !s.mech && (s.circuit || s.thermal || s.magnetic) { MIN_CIRCUIT_STEP } else { MIN_TIME_STEP }
}
