#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// An induction machine generating from the kinetic energy of a free flywheel: the 2.2 kW preset on a stiff 400 V,
/// 50 Hz grid (2 pole pairs, synchronous speed 2π·50/2 = 157.08 rad/s), flywheel J = 0.5 kg·m² starting 5 % above
/// synchronous speed. Above synchronous speed the slip is negative, the electromagnetic torque brakes the shaft and the
/// machine feeds the grid. Energy: J(ω₀² − ω²)/2 = −∫P_mech dt = (energy fed to the grid) + (copper loss) + (change of
/// the stored magnetic energy, small).
pub fn build() -> Project {
    let mut b = B::new(
        "Induction machine generating on a free flywheel",
        "A 2.2 kW / 400 V / 50 Hz squirrel-cage induction machine (generic preset, 2 pole pairs, synchronous speed 157.08 rad/s) is wired to three ideal 326.6 V peak sine sources (a 400 V line-to-line grid) and turns a free 0.5 kg·m² flywheel that starts at 164.9 rad/s, 5 % above synchronous speed. The slip is negative, so the electromagnetic torque is negative: the machine brakes the flywheel and feeds the grid. The peak braking torque is about 49 N·m. The flywheel decays towards synchronous speed with a 1/e time of about 0.14 s (the rotor time constant) and ends at 157.13 rad/s after 1 s. \
Check: the kinetic energy released, ½J(ω₀² − ω²) = 625.5 J, equals the mechanical work taken from the shaft, −∫P_mech dt = 625.9 J (within 0.1 %), and splits into the energy returned to the grid, 316.4 J (the three sources report 'energy delivered' of −115.1, −105.9 and −95.5 J: negative, they absorb), and the copper loss ∫P_cu dt = 306.1 J; the 3 J left over (0.5 %) is the change of the magnetic energy and the sampling error of the integrals.",
    );
    let g = b.add("el_ground", "GND", 60.0, 260.0, &[]);
    let m = b.add("el_induction", "Machine", 300.0, 140.0, &[]);
    let sh = b.add("shaft", "Flywheel", 520.0, 140.0, &[("inertia", n(0.5)), ("speed0", n(164.9))]);
    b.con(m, "shaft", sh, "shaft");
    for (k, (ph, deg)) in [("a", 90.0), ("b", -30.0), ("c", 210.0)].iter().enumerate() {
        let v = b.add("el_vsource", &format!("Grid{}", ph.to_uppercase()), 60.0, 20.0 + 80.0 * k as f32, &[("wave", ch("Sine")), ("amp", n(326.6)), ("freq", n(50.0)), ("phase", n(*deg))]);
        b.con(v, "p", m, ph);
        b.con(v, "n", g, "p");
    }
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 1.0;
    s.dt = 2e-4;
    s.out_dt = 2e-3;
    b.p
}
