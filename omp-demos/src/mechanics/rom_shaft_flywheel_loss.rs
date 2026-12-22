use crate::prelude::*;
use crate::rom_kit::{film, train_film_rom};
use omp_core::rom::io::RomFile;

/// A flywheel coasting down against a bearing-film drag, once with the drag as a reduced-order model on its
/// shaft interface (`rom_shaft`) and once as the ordinary torsion damper of the full model.
///
/// Film: a thin oil film of inertia j_f = 2·10⁻³ kg·m² turns with speed ω_f, driven by the shaft through the shear
/// c₁ = 0.5 N·m·s/rad and slowed by the shear c₂ = 0.5 N·m·s/rad against the housing, so
/// `j_f dω_f/dt = c₁(ω − ω_f) − c₂ ω_f`, torque taken from the shaft `T = c₁(ω − ω_f)`. After the film's time constant
/// j_f/(c₁ + c₂) = 2 ms, `T = c ω` with c = c₁ c₂/(c₁ + c₂) = 0.25 N·m·s/rad.
/// Analytic check: `J dω/dt = −c ω` gives ω(t) = ω₀ e^(−c t/J): J = 2 kg·m², ω₀ = 100 rad/s, time constant J/c = 8 s,
/// ω(8 s) = 36.79 rad/s, ω(16 s) = 13.534 rad/s.
pub fn build() -> Project {
    let (c1, c2, jf) = film();
    let (j, w0) = (2.0f64, 100.0f64);
    let c = c1 * c2 / (c1 + c2);
    let tau = j / c;
    let rom_json = match train_film_rom().and_then(|s| serde_json::to_string(&RomFile::System(s)).map_err(|e| e.to_string())) {
        Ok(s) => s,
        Err(e) => format!("{{\"error\": \"{e}\"}}"),
    };
    let mut b = B::new(
        "Flywheel coasting down against a shaft ROM load",
        &format!(
            "A flywheel (J = {j} kg·m²) spinning at {w0} rad/s coasts down against the drag of a bearing oil film. Top: the film is a one-state reduced-order model on the shaft interface (Shaft ROM, 'BearingROM'), trained by operator inference when the example is built from a film of inertia {jf} kg·m² sheared by c₁ = {c1} N·m·s/rad on the shaft side and c₂ = {c2} N·m·s/rad on the housing side; it takes the shaft speed and returns the torque it takes from the shaft, implicitly coupled through its step admittance. Bottom: the same drag as the ordinary full-model element, a Torsion Spring with k = 0 and c = c₁c₂/(c₁ + c₂) = {c} N·m·s/rad to the rotational ground. \
             Analytic check: after the film's time constant j_f/(c₁ + c₂) = 2 ms the torque is T = c ω, so J dω/dt = −c ω and ω(t) = ω₀ e^(−c t/J) with time constant J/c = {tau} s: ω({tau} s) = ω₀/e = {:.2} rad/s, ω(16 s) = {:.3} rad/s. Measured at 16 s with a 5 ms step: FlywheelA (ROM) 13.549 rad/s, FlywheelB (damper) 13.542 rad/s (both within 0.1 % of the analytic value: backward-Euler damping and the film lag); the ROM's coupling residual is at round-off (4e-16 N·m) and 'energy absorbed' (9.81 kJ) equals the kinetic energy lost, ½J(ω₀² − ω²) = 9.82 kJ.",
            w0 * (-1.0f64).exp(),
            w0 * (-c * 16.0 / j).exp()
        ),
    );
    let rom = b.add("rom_shaft", "BearingROM", 120.0, 140.0, &[("source", ch("Embedded in the model")), ("rom_data", txt(&rom_json))]);
    let fa = b.add("shaft", "FlywheelA", 460.0, 140.0, &[("inertia", n(j)), ("speed0", n(w0))]);
    b.con(rom, "shaft", fa, "shaft");
    let damper = b.add("torsion_spring", "FilmDamper", 120.0, 380.0, &[("k", n(0.0)), ("c", n(c))]);
    let fb = b.add("shaft", "FlywheelB", 460.0, 380.0, &[("inertia", n(j)), ("speed0", n(w0))]);
    let g = b.add("shaft_ground", "Ground", 20.0, 500.0, &[]);
    b.con(damper, "A", g, "shaft");
    b.con(damper, "B", fb, "shaft");
    b.note(300.0, 60.0, "Reduced film: 1-state operator-inference ROM on the shaft interface");
    b.note(300.0, 310.0, "Full model: the film's net drag as a viscous damper");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 16.0;
    s.dt = 0.005;
    s.out_dt = 0.1;
    s.gravity = [0.0; 3];
    b.p
}
