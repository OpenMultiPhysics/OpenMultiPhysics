//! Which commands of the Optimize, Lifecycle, ROM / PINN and Inverse workflows apply to a model right now.
//!
//! Every rule belongs to a [`RibbonAction`], so a command answers the same on its own ribbon tab, in the
//! shortcut groups of the other tabs, in the Run menu and in the command palette. A command that does not
//! fit the physics or study types of the model is irrelevant (the ribbon leaves it out); one that only lacks
//! a setup or a result is blocked (the ribbon shows it disabled with the reason).

use super::doc::Doc;
use super::export_menu::ExportKind;
use super::ribbon::{InverseSubView, LifeSubView, OptSubView, RibbonAction, RomSubView};
use super::rom_explorer;
use omp::library::Physics;
use omp::model::{Project, StudyKind};
use omp::opt::inverse::{BoundarySide, UnknownTarget};
use omp::scope::RunScope;
use std::collections::HashSet;

/// Whether a command can be used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    Ready,
    /// applies to the model, but something has to be set up or run first
    Blocked(&'static str),
    /// does not fit the physics of the model
    Irrelevant(&'static str),
}

impl Gate {
    fn needs(ok: bool, reason: &'static str) -> Gate {
        if ok { Gate::Ready } else { Gate::Blocked(reason) }
    }
}

const RUN_OPT: &str = "Run an optimization or DOE first";
const SOLVE_INVERSE: &str = "Solve the inverse problem first";

/// Component kinds of the whole model: the shown level, the levels above an open sub-assembly, and the
/// sub-assembly definitions.
fn kinds(p: &Project) -> HashSet<&str> {
    p.components
        .iter()
        .chain(p.nav.iter().flat_map(|f| &f.components))
        .chain(p.subs.iter().flat_map(|s| &s.components))
        .map(|c| c.kind.as_str())
        .collect()
}

fn is_topology(kind: &str) -> bool {
    omp::topopt::comps::is_topopt_comp(kind) || kind == omp::pde::rf_topopt_comps::TOPOPT_SIMP_2D
}

/// The model has a topology optimization component.
pub fn has_topology(p: &Project) -> bool {
    kinds(p).into_iter().any(is_topology)
}

/// What the commands depend on, read once from the model, its setups and its results.
pub struct Availability<'a> {
    d: &'a Doc,
    scope: RunScope,
    empty: bool,
    mechanics: bool,
    /// `pde_field_2d` components of the shown level, which the inverse and BC tools work on
    pde_fields: usize,
}

impl<'a> Availability<'a> {
    pub fn of(d: &'a Doc) -> Self {
        let p = &d.project;
        let kinds = kinds(p);
        Self {
            d,
            scope: RunScope::of(p),
            empty: kinds.is_empty(),
            mechanics: kinds
                .iter()
                .any(|k| omp::library::def(k).is_some_and(|c| c.physics().contains(&Physics::Mechanics))),
            pde_fields: p.components.iter().filter(|c| c.kind == omp::pde::field2d::KIND).count(),
        }
    }

    pub fn gate(&self, action: &RibbonAction) -> Gate {
        match action {
            RibbonAction::SetOptSub(sub) => self.optimize(*sub),
            RibbonAction::SetLifeSub(sub) => self.lifecycle(*sub),
            RibbonAction::SetRomSub(RomSubView::Surrogates) => Gate::needs(
                self.d.project.mc.as_ref().is_some_and(|m| !m.vars.is_empty() && !m.outputs.is_empty()),
                "Needs uncertain variables and outputs: define them under Optimize → UQ setup",
            ),
            RibbonAction::SetInverseSub(sub) => self.inverse(*sub),
            RibbonAction::OpenPinoBcLab => self.bc_lab(),
            RibbonAction::ExploreInverseInRom | RibbonAction::ExploreInverseInPino => self.explore_inverse(),
            RibbonAction::ApplyInverseToModel => self.apply_inverse(),
            RibbonAction::OpenExport(ExportKind::Rom) => Gate::needs(
                rom_explorer::has_exportable_rom(self.d.id),
                "Load or train a field ROM in the ROM view first",
            ),
            RibbonAction::SetStudyKind(kind) => self.study(*kind),
            RibbonAction::RunOptimization => Gate::needs(
                self.d.project.opt.as_ref().is_some_and(|o| !o.vars.is_empty() && !o.objectives.is_empty()),
                "Add at least one design variable and one objective first",
            ),
            RibbonAction::RunDoe => Gate::needs(
                self.d.project.opt.as_ref().is_some_and(|o| !o.vars.is_empty()),
                "Add at least one design variable first",
            ),
            RibbonAction::RunMonteCarlo => Gate::needs(
                self.d.project.mc.as_ref().is_some_and(|m| !m.vars.is_empty()),
                "Add at least one uncertain variable first",
            ),
            RibbonAction::RunInverse => Gate::needs(
                self.d.project.inverse.as_ref().is_some_and(|s| !s.sensors.is_empty() && !s.unknowns.is_empty()),
                "Add at least one sensor and one unknown first",
            ),
            _ => Gate::Ready,
        }
    }

    fn study(&self, kind: StudyKind) -> Gate {
        // the scope only covers the shown level, so it says nothing inside an open sub-assembly
        if !self.d.project.nav.is_empty() || self.scope.allows(kind) {
            Gate::Ready
        } else {
            Gate::Irrelevant("This study type does not apply to the physics of the model")
        }
    }

    fn optimize(&self, sub: OptSubView) -> Gate {
        let d = self.d;
        let live = d.opt_live.result.as_ref().filter(|_| d.opt_rx.is_some());
        let mut opt = d.opt_results.iter().chain(live);
        let has_mc = !d.mc_results.is_empty();
        match sub {
            OptSubView::Problem | OptSubView::McSetup => Gate::Ready,
            OptSubView::Calibrate => Gate::Ready,
            OptSubView::Designs | OptSubView::Convergence | OptSubView::Matrix => {
                Gate::needs(opt.next().is_some(), RUN_OPT)
            }
            OptSubView::Compare => Gate::needs(
                opt.map(|r| r.candidates.len()).sum::<usize>() >= 2,
                "Needs at least two design candidates: run an optimization or DOE first",
            ),
            OptSubView::Surface => Gate::needs(
                opt.any(|r| rom_explorer::opt_usable(r)),
                "Needs at least three successful evaluations: run an optimization or DOE first",
            ),
            OptSubView::Sensitivity => {
                Gate::needs(has_mc || opt.next().is_some(), "Run a Monte Carlo, optimization or DOE study first")
            }
            OptSubView::Uncertainty => Gate::needs(has_mc, "Run a Monte Carlo study first"),
            OptSubView::Topology => Gate::Ready,
        }
    }

    fn lifecycle(&self, sub: LifeSubView) -> Gate {
        let d = self.d;
        match sub {
            LifeSubView::ComponentLife | LifeSubView::UqSetup => Gate::Ready,
            LifeSubView::Fatigue => {
                let history = d.results.iter().any(|r| {
                    r.error.is_none() && r.kind == StudyKind::Transient && r.time.len() > 1 && !r.channels.is_empty()
                });
                Gate::needs(
                    history,
                    if d.project.study.kind == StudyKind::Transient {
                        "Fatigue reads a time history: run the transient study first"
                    } else {
                        "Fatigue reads a transient time history (spectral PSD fatigue is not wired in this viewer yet): switch to Transient and run it"
                    },
                )
            }
            LifeSubView::Codes => {
                if self.empty || self.mechanics || d.results.iter().any(|r| !r.stress_tensors.is_empty()) {
                    Gate::Ready
                } else {
                    Gate::Irrelevant("Structural codes need mechanical components in the model")
                }
            }
            LifeSubView::Reliability => Gate::needs(
                d.project.mc.as_ref().is_some_and(|m| !m.vars.is_empty() && !m.constraints.is_empty()),
                "Needs an uncertain variable and a constraint as the limit state: define them under Lifecycle → UQ inputs",
            ),
        }
    }

    /// A PDE that the inverse and BC tools can solve: chosen in the inverse setup or on the model map.
    fn has_pde(&self) -> bool {
        self.pde_fields > 0 || self.d.project.inverse.as_ref().is_some_and(|s| s.pde.is_some())
    }

    /// The inverse problem fits result channels only, so it never has a field.
    fn channels_only(&self) -> bool {
        !self.has_pde()
            && self.d.project.inverse.as_ref().is_some_and(|s| !s.sensors.is_empty() || !s.unknowns.is_empty())
    }

    fn inverse(&self, sub: InverseSubView) -> Gate {
        let result = self.d.inverse_result.as_deref();
        match sub {
            InverseSubView::Setup => Gate::Ready,
            InverseSubView::Results => Gate::needs(result.is_some(), SOLVE_INVERSE),
            InverseSubView::Field => match result {
                Some(r) if !r.field_values.is_empty() && !r.field_grid_x.is_empty() => Gate::Ready,
                _ if self.channels_only() => Gate::Irrelevant("The inverse problem has no PDE field to reconstruct"),
                Some(_) => Gate::Blocked("The inverse solution has no reconstructed field"),
                None => Gate::Blocked(SOLVE_INVERSE),
            },
        }
    }

    fn bc_lab(&self) -> Gate {
        Gate::Ready
    }

    fn explore_inverse(&self) -> Gate {
        if self.channels_only() {
            Gate::Irrelevant("The inverse problem has no PDE field to explore")
        } else if self.d.inverse_result.is_none() {
            Gate::Blocked(SOLVE_INVERSE)
        } else {
            Gate::needs(self.has_pde(), "Choose a PDE under Sensors & unknowns first")
        }
    }

    fn apply_inverse(&self) -> Gate {
        let Some(r) = self.d.inverse_result.as_deref() else { return Gate::Blocked(SOLVE_INVERSE) };
        let is_profile = |t: &UnknownTarget| match t {
            UnknownTarget::BoundaryProfile { side, .. } => *side != BoundarySide::Custom,
            UnknownTarget::InitialProfile { .. } => true,
            _ => false,
        };
        let profiles = r.estimates.iter().filter_map(|e| e.target.as_ref()).any(is_profile);
        let scalars = r.estimates.iter().any(|e| {
            matches!(e.target, None | Some(UnknownTarget::CaseParam(_) | UnknownTarget::ComponentAttr { .. }))
        });
        if profiles && self.pde_fields != 1 {
            Gate::Blocked("The recovered profiles need exactly one 2D PDE field component in the model")
        } else {
            Gate::needs(profiles || scalars, "The estimates belong to a standalone PDE, not to the model")
        }
    }
}
