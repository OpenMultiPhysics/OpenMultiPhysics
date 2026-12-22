use crate::prelude::*;

/// Co-current bubbly upflow in a vertical column with the Eulerian two-fluid model
/// (`fvm_twofluid_2d`): the developed gas hold-up against the drift-flux relation.
///
/// In the developed flow the phase momentum balances reduce to ∂p/∂y = −ρ_m g and
/// K u_r = α_d α_c (ρ_c − ρ_d) g, so the slip is the terminal velocity of a single bubble,
/// ¾ C_D(Re) ρ_c u_r²/d = (ρ_c − ρ_d) g with Schiller–Naumann C_D: u_r = 0.2082 m/s for 2 mm air
/// bubbles in water. Continuity of each phase then gives the hold-up from
/// j_d/α − j_c/(1 − α) = u_r (Zuber & Findlay 1965 with C₀ = 1, no drift velocity): α = 0.06349.
/// Python prototype of the scheme (40 cells): hold-up 0.0634903 (relative error 1.4·10⁻¹⁴).
pub fn build() -> Project {
    let mut b = B::new(
        "Bubble column hold-up - two-fluid model versus the drift-flux relation",
        "Vertical column 0.1 m wide and 1 m high (2 x 40 finite volumes, free-slip side walls) with water flowing upwards at a \
superficial velocity j_c = 0.1 m/s and 2 mm air bubbles injected at j_d = 0.02 m/s with an inlet gas fraction of 0.1 (not in \
equilibrium: the bubbles accelerate and the gas fraction falls along the first centimetres). Eulerian two-fluid model (Two-phase \
flow 2D) with Schiller-Naumann drag, marched in time for 100 s to the developed state. Analytic check: in the developed flow the \
slip equals the terminal velocity of one bubble, 3/4 C_D rho_c u_r^2 / d = (rho_c - rho_d) g, giving u_r = 0.2082 m/s (metric \
'terminal slip (single bubble)'), and each phase conserves its volume flow, so the hold-up solves j_d/alpha - j_c/(1 - alpha) = \
u_r (drift flux, Zuber & Findlay 1965 with C0 = 1): alpha = 0.06349 (metric 'drift-flux hold-up (analytic)'). The metric \
'hold-up / drift-flux hold-up' (upper half of the column) is 1 to about 1e-6, the curve 'slip velocity u_d - u_c along y' \
settles at 0.2082 m/s within a few cells of the inlet, and the phase fractions sum to one to about 1e-12 (log). The CFD Gas Inlet mass flow 0.998 kg/s (rho_c j_c A with A = 0.1 m x 0.1 m) sets the liquid superficial velocity j_c = 0.1 m/s, and the CFD Flow Probe adds the channels of the gas fraction, the phase velocities and the pressure at (0.05, 0.75) m.",
    );
    let inlet = b.add("cfd_inlet", "SpargerInlet", 100.0, 120.0, &[("flow", f(FnSpec::Const { v: 0.998 }))]);
    let probe = b.add("cfd_probe", "ColumnProbe", 100.0, 230.0, &[("pos", v3(0.05, 0.75, 0.0))]);
    let dom = b.add(
        "cfd_domain",
        "ColumnDomain",
        280.0,
        160.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("depth", n(0.1)),
            ("fluid", ch("Water (20 °C)")),
            ("u_inf", f(FnSpec::Const { v: 0.1 })),
            ("dir", v3(0.0, 1.0, 0.0)),
        ],
    );
    b.set_geom(dom, rect_asset("ColumnDomain", [0.05, 0.5], [0.1, 1.0], 0.0));
    b.con(inlet, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");
    let tf = b.add(
        "fvm_twofluid_2d",
        "Bubble column",
        500.0,
        160.0,
        &[
            ("shape", ch("Bubble column")),
            ("width", n(0.1)),
            ("height", n(1.0)),
            ("nx", i(2)),
            ("ny", i(40)),
            ("depth", n(0.1)),
            ("rho_c", n(998.0)),
            ("mu_c", n(1.0e-3)),
            ("rho_d", n(1.2)),
            ("mu_d", n(1.8e-5)),
            ("d_b", n(2.0e-3)),
            ("drag", ch("Schiller-Naumann")),
            ("gravity", v3(0.0, -9.81, 0.0)),
            ("j_c", n(0.1)),
            ("j_d", n(0.02)),
            ("alpha_in", n(0.1)),
            ("side", ch("Free slip")),
            ("p_out", n(0.0)),
            ("boiling", Value::Bool(false)),
        ],
    );
    b.con(tf, "fluid", dom, "objects");
    b.note(280.0, 50.0, "Water upflow 0.1 m/s with 2 mm air bubbles at 0.02 m/s. Developed slip 0.2082 m/s and hold-up 0.0635 (drift flux).");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 100.0;
    s.dt = 0.025;
    s.out_dt = 0.5;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
