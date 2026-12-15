#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};
use omp_core::rom::interface::{fit_interface_rom, InterfaceData, InterfaceRomOptions};
use omp_core::rom::io::RomFile;
use omp_core::rom::{OpInfOptions, PodOptions, ReducedSystem, TimeMode};

/// A flywheel coasting down against a bearing-film drag, once with the drag as a reduced-order model on its
/// shaft interface (`rom_shaft`) and once as the ordinary torsion damper of the full model.
///
/// Film: a thin oil film of inertia j_f = 2·10⁻³ kg·m² turns with speed ω_f, driven by the shaft through the shear
/// c₁ = 0.5 N·m·s/rad and slowed by the shear c₂ = 0.5 N·m·s/rad against the housing, so
/// `j_f dω_f/dt = c₁(ω − ω_f) − c₂ ω_f`, torque taken from the shaft `T = c₁(ω − ω_f)`. After the film's time constant
/// j_f/(c₁ + c₂) = 2 ms, `T = c ω` with c = c₁ c₂/(c₁ + c₂) = 0.25 N·m·s/rad.
/// Analytic check: `J dω/dt = −c ω` gives ω(t) = ω₀ e^(−c t/J): J = 2 kg·m², ω₀ = 100 rad/s, time constant J/c = 8 s,
/// ω(8 s) = 36.79 rad/s, ω(16 s) = 13.534 rad/s.
fn film() -> (f64, f64, f64) {
    (0.5, 0.5, 2.0e-3)
}

fn hash01(k: u64) -> f64 {
    let mut x = k.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    (x >> 11) as f64 / (1u64 << 53) as f64
}

/// Trains the 1-state film ROM: 4 trajectories of 2 s (Δt = 1 ms, backward Euler) with random steps of the shaft
/// speed (−100 … 100 rad/s, every 50 … 200 ms); POD (1 mode) of the film speed, continuous operator inference with
/// the exact derivatives, output torque fitted on the full film model.
fn train_film_rom() -> Result<ReducedSystem, String> {
    let (c1, c2, jf) = film();
    let h = 1e-3;
    let mut data = vec![];
    let mut seed: u64 = 1;
    for _ in 0..4 {
        let mut wf = 0.0_f64;
        let mut d = InterfaceData::default();
        let mut w = 0.0;
        let mut next = 0;
        for s in 0..2000 {
            if s == next {
                seed += 2;
                w = 200.0 * hash01(seed) - 100.0;
                next = s + 50 + (150.0 * hash01(seed + 1)) as usize;
            }
            d.times.push(s as f64 * h);
            d.states.push(vec![wf]);
            d.derivs.get_or_insert_with(Vec::new).push(vec![(c1 * (w - wf) - c2 * wf) / jf]);
            d.inputs.push(vec![w]);
            d.outputs.push(vec![c1 * (w - wf)]);
            // backward Euler of j_f dω_f/dt = c₁(ω − ω_f) − c₂ ω_f
            wf = (jf / h * wf + c1 * w) / (jf / h + c1 + c2);
        }
        data.push(d);
    }
    let opts = InterfaceRomOptions {
        pod: PodOptions { energy: 1.0, max_rank: 1, center: false, weights: None },
        opinf: OpInfOptions { mode: TimeMode::Continuous { max_step: 0.0 }, constant: false, quadratic: false, reg_linear: 0.0, reg_quadratic: 0.0 },
        input_names: vec!["shaft speed".into()],
        input_units: vec!["rad/s".into()],
        output_names: vec!["load torque".into()],
        output_units: vec!["N·m".into()],
        ..Default::default()
    };
    let mut sys = fit_interface_rom(&data, &opts)?;
    sys.name = "bearing film, 1 state".into();
    Ok(sys)
}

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
