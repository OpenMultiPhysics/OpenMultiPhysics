#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, Project, Value};

/// Plane-wave scattering by a circular cylinder of radius 0.5 m (2D acoustic wave-based model, unbounded domain) with the obstacle boundary condition as a
/// case parameter: rigid, sound-soft (p = 0) and absorbing (specific impedance rho c).
///
/// Analytic reference: the exact series for scattering of a unit plane wave by a cylinder (Morse and Ingard, Theoretical Acoustics, sec. 8.2), p = sum_n
/// eps_n i^n [J_n(kr) + A_n H_n^(1)(kr)] cos(n theta) with A_n = -J_n'(ka) / H_n'(ka) (rigid), -J_n(ka) / H_n(ka) (soft) and
/// -(J_n'(ka) + i J_n(ka)) / (H_n'(ka) + i H_n(ka)) (impedance rho c, boundary condition dp/dr = -i k p).
pub fn build() -> Project {
    let mut b = B::new(
        "Cylinder in a plane wave - rigid, sound-soft and absorbing boundary conditions against the exact series (2D acoustic WBM, cases)",
        "A circular cylinder of radius 0.5 m in an unbounded 2D fluid (rho = 1.225 kg/m^3, c = 340 m/s) hit by a unit plane wave travelling in +x (Acoustic Fluid Domain, Acoustic Obstacle, \\
Plane Wave and two Microphones at (-1, 0) on the illuminated side and (1, 0) in the shadow, analysed by the Acoustics (WBM) component, 20 to 1000 Hz in 6 steps). The case parameter [bc] sets the obstacle boundary: \\
'Rigid', 'Sound-soft (p = 0)' or 'Absorbing (rho c)'. Analytic check: the exact cylinder series (Morse and Ingard, Theoretical Acoustics, sec. 8.2). SPL at the front / back microphone (re 20 uPa, rms): \\
rigid 93.49 / 87.66 dB at 412 Hz and 94.68 / 84.84 dB at 1000 Hz (series 93.485 / 87.655 and 94.684 / 84.843); sound-soft 91.50 / 73.77 dB at 412 Hz and 84.85 / 69.61 dB at 1000 Hz \\
(series 91.499 / 73.773 and 84.853 / 69.608); absorbing 91.07 / 79.95 dB at 412 Hz and 90.95 / 74.99 dB at 1000 Hz (series 91.068 / 79.947 and 90.952 / 74.990). The deviations are below 0.01 dB. \\
The absorbing cylinder removes the strong front-side interference of the rigid one (3.7 dB less at 1000 Hz) and the shadow behind it is 10 dB deeper than for the rigid cylinder.",
    );
    let dom = b.add("ac_domain", "Fluid", 380.0, 320.0, &[("adim", ch("2D")), ("region", ch("Unbounded (radiation / scattering)")), ("radius", n(0.0))]);
    let cyl = b.add("ac_obstacle", "Cylinder", 80.0, 130.0, &[("bc", Value::Param("bc".into()))]);
    b.set_geom(cyl, circle_asset("Cylinder", [0.0, 0.0], 0.5));
    let wave = b.add("ac_plane_wave", "Plane wave", 380.0, 130.0, &[("dir", v3(1.0, 0.0, 0.0)), ("amp", n(1.0))]);
    let mic = b.add("ac_mic", "Microphones", 680.0, 130.0, &[("layout", ch("Point list")), ("points", Value::Text("-1 0 0; 1 0 0".into()))]);
    for c in [cyl, wave, mic] {
        b.con(c, "domain", dom, "boundaries");
    }
    let ac = b.add("wbm_acoustics", "Acoustics", 640.0, 320.0, &[("mode", ch("Acoustic model built on the map")), ("n_trunc", n(1.5))]);
    b.con(ac, "model", dom, "boundaries");
    super::wbm::acoustic_sweep(&mut b.p, 20.0, 1000.0, 6);
    b.note(380.0, 60.0, "Exact cylinder series: SPL at (-1, 0) / (1, 0) at 1000 Hz: rigid 94.68 / 84.84 dB, soft 84.85 / 69.61, absorbing 90.95 / 74.99.");
    let names = ["Rigid", "Sound-soft", "Absorbing"];
    let vals = ["Rigid", "Sound-soft (p = 0)", "Absorbing (ρc)"];
    b.p.cases.cases = names.iter().map(|s| Case { name: s.to_string(), active: true }).collect();
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "bc".into(),
        description: "boundary condition of the cylinder".into(),
        options: vals.iter().map(|s| s.to_string()).collect(),
        values: vals.iter().map(|s| s.to_string()).collect(),
    }];
    b.p
}
