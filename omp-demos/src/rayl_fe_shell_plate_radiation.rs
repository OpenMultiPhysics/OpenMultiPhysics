#![allow(unused_imports)]
use super::*;
use omp_core::geom::{GeomEntityKind, GeomOp, GeomSelector};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// A free 0.3 m × 0.2 m × 10 mm aluminium plate (1.62 kg) driven by a 10 N sine force at 120 Hz moves almost as a rigid piston (v = F/(m w) = 8.19 mm/s) and
/// radiates into an infinite baffle. Radiation efficiency of a rectangular baffled piston: sigma = W / (rho c A v_rms^2) from the double Rayleigh integral
/// W = (rho c k^2 v^2 / 4 pi) integral integral sin(kR)/(kR) dS dS'.
pub fn build() -> Project {
    let mut b = B::new(
        "Free plate driven by a point force - Rayleigh radiation of an FE shell (Hann window, logarithmic frequencies)",
        "A free (unsupported) aluminium plate of 0.3 m × 0.2 m × 10 mm (Reissner shells, 1.62 kg) is driven at its centre by a 10 N sine force at 120 Hz in a Transient study of 0.1 s (HHT). Well below the elastic resonances that a centre force excites, the plate moves as a rigid piston with the velocity amplitude F/(m w) = 8.19 mm/s. A Rayleigh Radiator on the plate's surface (source 'FE surface of the connected part', faces 'All triangles, normals turned along the direction (shell / plate)') Fourier-transforms the node positions of the run from 0.02 s with a Hann window (the free plate drifts, which a rectangular window would smear over all frequencies) at 9 logarithmically spaced frequencies from 60 to 960 Hz (ratio sqrt 2, containing the 120 Hz drive) and evaluates the Rayleigh integral of the triangles in an infinite rigid baffle (z = 0 plane through the plate); observation points on the axis at 0.5 m and 1 m. Analytic checks for the rigid rectangular baffled piston: radiation efficiency sigma = W/(rho c A v_rms²) from the double Rayleigh integral (0.01147 at 60 Hz, 0.04529 at 120 Hz, 0.1720 at 240 Hz, 0.5603 at 480 Hz, 1.0549 at 960 Hz; run: 0.01147 / 0.04517 / 0.1719 / 0.5582 / 1.0535); at 120 Hz radiated power 3.76e-5 W (75.76 dB re 1 pW; run 75.72 dB) and on-axis SPL 73.83 dB at 0.5 m and 67.94 dB at 1 m from p = (j w rho v/2 pi) integral e^{-jkR}/R dS (run 73.79 dB and 67.91 dB, 0.04 dB low because the run's velocity is 0.4 % below F/(m w)). The surface velocity rms at 120 Hz is 5.77 mm/s (F/(m w sqrt 2) = 5.79 mm/s).",
    );
    let plate = b.add(
        "fe_shell",
        "Plate",
        320.0,
        200.0,
        &[
            ("element", ch("Reissner shell (4-node)")),
            ("t", n(0.01)),
            ("E", n(7e10)),
            ("nu", n(0.33)),
            ("rho", n(2700.0)),
            ("gravity", Value::Bool(false)),
        ],
    );
    b.set_geom(
        plate,
        shell_asset(
            vec![geom_union(GeomOp::Rect {
                center: pv2([0.15, 0.1]),
                size: pv2([0.3, 0.2]),
                angle_deg: pnum(0.0),
            })],
            vec![
                near_iface("centre", [0.15, 0.1, 0.0]),
                geom_iface("surface", GeomEntityKind::Face, GeomSelector::All),
            ],
            0.0125,
        ),
    );
    let shaker = b.add(
        "force",
        "Shaker",
        120.0,
        200.0,
        &[
            ("dir", v3(0.0, 0.0, 10.0)),
            (
                "fn",
                f(FnSpec::Sine {
                    amp: 1.0,
                    freq: 120.0,
                    phase: 0.0,
                    offset: 0.0,
                }),
            ),
        ],
    );
    b.con(shaker, "to", plate, "centre");
    let rad = b.add(
        "rayl_radiator",
        "Radiator",
        560.0,
        200.0,
        &[
            ("source", ch("FE surface of the connected part")),
            (
                "faces",
                ch("All triangles, normals turned along the direction (shell / plate)"),
            ),
            ("obs", txt("0.15 0.1 0.5; 0.15 0.1 1")),
            ("f_min", n(60.0)),
            ("f_max", n(960.0)),
            ("n_freq", i(9)),
            ("spacing", ch("Logarithmic")),
            ("window", ch("Hann")),
            ("t_from", n(0.02)),
        ],
    );
    b.con(rad, "body", plate, "surface");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0; 3];
    s.t_end = 0.1;
    s.dt = 1e-4;
    s.out_dt = 1e-4;
    b.p
}
