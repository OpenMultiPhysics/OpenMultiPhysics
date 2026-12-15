#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Thermoviscous losses of narrow ducts: Kirchhoff wide-duct formula against the linearized Navier-Stokes
/// (Zwikker-Kosten / Stinson) model, in a 0.4 mm tube and a 0.4 mm slit.
pub fn build() -> Project {
    let mut b = B::new(
        "Narrow duct thermoviscous losses - LNS (Zwikker-Kosten / Stinson) versus Kirchhoff",
        "Three 0.1 m ducts with anechoic ends in air at 20 °C: a 0.4 mm diameter tube with the Kirchhoff wide-duct attenuation, the same tube with the LNS model (effective density rho/(1 - F_v), bulk modulus gamma p0/(1 + (gamma - 1) F_t), F = 2 J1(z)/(z J0(z)), exact for narrow tubes), and a slit of 0.4 mm gap and 20 mm width with the LNS slit model (F = tanh(z)/z). Transmission loss of a uniform lossy duct with matched ends: TL ≈ 8.69·Im(k)·L. The boundary layer fills the 0.2 mm radius below ≈ 1 kHz (reduced frequency s = a·sqrt(w/nu) < 3), where the wide-duct formula underestimates the loss: TL at 100 Hz is 3.24 dB (LNS) against 2.09 dB (Kirchhoff); at 10 kHz (s = 20) both approach each other (13.9 dB and 12.9 dB). For wide tubes LNS reduces to the Kirchhoff attenuation alpha = (1/(r c))·sqrt(nu w/2)·(1 + (gamma - 1)/sqrt(Pr)); for a narrow slit, j w rho_eff -> 12 mu/h^2 (Poiseuille).",
    );
    let rows = [
        ("Kirchhoff tube", "Kirchhoff (wide duct)", "Circular", 100.0),
        ("LNS tube", "LNS (narrow duct, Zwikker-Kosten / Stinson)", "Circular", 260.0),
        ("LNS slit", "LNS (narrow duct, Zwikker-Kosten / Stinson)", "Slit (parallel plates)", 420.0),
    ];
    for (name, loss, shape, y) in rows {
        let src = b.add("duct_source", &format!("Source {name}"), 100.0, y, &[("T", n(293.15))]);
        let mut params: Vec<(&str, Value)> = vec![("shape", ch(shape)), ("len", n(0.1)), ("losses", ch(loss))];
        if shape == "Circular" {
            params.push(("d", n(0.0004)));
        } else {
            params.push(("w", n(0.02)));
            params.push(("h", n(0.0004)));
        }
        let pipe = b.add("duct_pipe", name, 320.0, y, &params);
        let end = b.add("duct_end", &format!("End {name}"), 540.0, y, &[("end", ch("Anechoic"))]);
        b.con(src, "out", pipe, "in");
        b.con(pipe, "out", end, "in");
    }
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.gravity = [0.0; 3];
    s.f_min = 100.0;
    s.f_max = 10000.0;
    s.n_freq = 100;
    s.freq_log = true;
    b.p
}
