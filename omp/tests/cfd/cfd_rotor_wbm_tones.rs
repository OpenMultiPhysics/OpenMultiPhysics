//! A CFD rotor as the source of a wave based acoustic model (the rotor's 'acoustic' interface wired to an Acoustic
//! Fluid Domain): at the blade passing harmonics the loads of the rotor become equivalent point sources
//! (`RotorSource::equivalent_sources`, rings of monopoles and monopole pairs with the azimuthal phase of the
//! rotating source) and the wave based model is solved at those frequencies only.
//!
//! The rotor tones are given to the analysis directly (`TransientSignals::rotors`), so the test needs no CFD run.
//!
//! Expected, and why:
//! * Free field (a rigid sphere of 0.02 m, far from the rotor, is the smallest obstacle the 3D model takes): the wave
//!   based level at an observer outside the near field equals the direct Ffowcs Williams–Hawkings level of the rotor
//!   within 0.5 dB at each of the four tones. The equivalent sources reproduce the compact FW-H field to about 1e-3
//!   (0.01 dB, Python check and unit test of `equivalent_sources`), and the small sphere scatters about −60 dB below the
//!   rotor's field (k·a ≤ 0.4); the wave based solution itself is exact for the sources (particular solutions).
//! * On the rotor axis the steady-loading and thickness tones vanish (J_mB(0) = 0; the ring of sources has no
//!   azimuthal order 0 component): the level there is more than 40 dB below the level at 100°, limited by the
//!   scattering of the small sphere only.
//! * With a rigid floor (an Acoustic Baffle, the sphere becomes a hemisphere on it) the baffle's image sources give
//!   the same level as the FW-H model with a rigid mirror plane within 0.5 dB.
//! * A wave based model that needs more memory than the default 16 GB limit (here a large thin plate of
//!   0.02 × 1.2 × 1.2 m, estimated well above 16 GB at 800 Hz): the analysis must stop with an error naming the
//!   memory before the first solve, not be killed.

use crate::common::*;
use omp::cfd::acoustic::{Element, Mirror, RotorSource, RotorTones, blade_volume, spl};
use omp::wbm_link::{Radiator, TransientSignals};
use std::f64::consts::PI;

/// The 10 × 4.5 in two-blade propeller of the example at 6000 rpm: 12 annuli, T = 2.814 N, Q = 0.03244 N·m (loads
/// with an illustrative distribution, as in the unit tests of `cfd::acoustic`), the hub at the origin, thrust along x.
fn rotor() -> (RotorTones, f64) {
    let (r_tip, r_hub, nb) = (0.127, 0.015, 12);
    let w = (r_tip - r_hub) / nb as f64;
    let (mut sum_s, mut sum_sr) = (0.0, 0.0);
    let mut shape = vec![];
    for i in 0..nb {
        let r = r_hub + (i as f64 + 0.5) * w;
        let s = (r - r_hub) / (r_tip - r_hub);
        let chord = (0.025 + (0.012 - 0.025) * s) * (1.0 - 0.7 * s.powi(8)).max(0.3);
        let sh = chord * r * r * ((1.0 - s.powi(6)).max(0.0) + 1e-3).sqrt();
        sum_s += sh;
        sum_sr += sh * r;
        shape.push((r, chord, sh));
    }
    let elems = shape
        .into_iter()
        .map(|(r, chord, sh)| Element {
            r,
            thrust: 2.814 * sh / sum_s,
            ftan: -0.03244 * sh / sum_sr,
            volume: blade_volume(chord, 0.1, w),
        })
        .collect();
    let src = RotorSource {
        blades: 2,
        hub: [0.0; 3],
        axis: [1.0, 0.0, 0.0],
        ref_dir: [0.0, 1.0, 0.0],
        phase: 0.0,
        spin: 1.0,
        elems,
        c0: 343.0,
        rho0: 1.204,
    };
    let omega = 6000.0 * PI / 30.0;
    (RotorTones { comp: "Prop".into(), src, omega, harmonics: 4 }, omega)
}

/// The acoustic model: rotor, domain, one rigid sphere (a hemisphere on the baffle with `floor`), microphones and the
/// analysis; returns the project and the analysis component.
fn model(floor: Option<f64>, sphere: [f64; 3], radius: f64, mics: &str) -> (Project, u32) {
    let mut bld = B::new("rotor tones", "");
    let rot = bld.add("cfd_rotor", "Prop", 100.0, 100.0, &[]);
    let center = [sphere[0], sphere[1], floor.unwrap_or(sphere[2])];
    let dom = bld.add(
        "ac_domain",
        "Air",
        300.0,
        100.0,
        &[("adim", ch("3D")), ("c", n(343.0)), ("rho", n(1.204)), ("center", v3(center[0], center[1], center[2]))],
    );
    let obs = bld.add("ac_obstacle", "Sphere", 300.0, 250.0, &[]);
    bld.set_geom(obs, sphere_asset("Sphere", center, radius));
    let mic = bld.add(
        "ac_mic",
        "Observers",
        500.0,
        250.0,
        &[("layout", ch("Point list")), ("points", Value::Text(mics.into()))],
    );
    let ac = bld.add(
        "wbm_acoustics",
        "Rotor acoustics",
        500.0,
        100.0,
        &[
            ("mode", ch("Acoustic model built on the map")),
            ("f_min", n(100.0)),
            ("f_max", n(1000.0)),
            ("n_trunc", n(1.5)),
            ("store_fields", Value::Bool(false)),
        ],
    );
    bld.con(rot, "acoustic", dom, "boundaries");
    bld.con(obs, "domain", dom, "boundaries");
    bld.con(mic, "domain", dom, "boundaries");
    bld.con(ac, "model", dom, "boundaries");
    if let Some(z) = floor {
        let bf = bld.add("ac_baffle", "Floor", 100.0, 250.0, &[("offset", n(z))]);
        bld.con(bf, "domain", dom, "boundaries");
    }
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 0.3;
    (p, ac)
}

/// Spectra of the rotor tones: (WBM SPL per microphone, FW-H direct SPL per microphone, frequencies). `stop` raises the
/// cancel flag from the start: the analysis then ends before the first solve (for the checks made before it).
fn solve(
    p: &Project,
    ac: u32,
    tones: &RotorTones,
    stop: bool,
) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>), String> {
    let rotors = [tones.clone()];
    let signals = TransientSignals { time: &[], channels: &[], data: &[], t_end: 0.3, rotors: &rotors };
    let (spectra, _) =
        omp::wbm_link::run(p, 0, ac, Radiator::None, Some(&signals), &AtomicBool::new(stop), &mut |_| {})?;
    let wbm: Vec<&_> = spectra.iter().filter(|s| s.name.starts_with("SPL at (")).collect();
    let direct: Vec<&_> = spectra.iter().filter(|s| s.name.starts_with("FW-H direct SPL at (")).collect();
    assert_eq!(wbm.len(), direct.len(), "one WBM and one direct spectrum per microphone");
    assert!(spectra.iter().all(|s| s.name != "radiated power"), "no radiated power for a source inside the model");
    let freqs = wbm[0].freq.clone();
    Ok((wbm.iter().map(|s| s.data.clone()).collect(), direct.iter().map(|s| s.data.clone()).collect(), freqs))
}

#[test]
fn rotor_tones_in_wave_based_acoustics() {
    let (tones, w) = rotor();
    let bpf = 2.0 * w / (2.0 * PI);
    // observers: 1 m at 100° (the rotor example's microphone), 1.5 m at 60°, 1 m at 53° out of the x–y plane, and on the axis
    let a = [-0.173_648_177_666_930_3, 0.984_807_753_012_208, 0.0];
    let b = [0.75, 1.299_038_105_676_658, 0.0];
    let c = [0.6, 0.0, -0.8];
    let d = [1.0, 0.0, 0.0];
    let mics = "-0.1736481776669303 0.984807753012208 0; 0.75 1.299038105676658 0; 0.6 0 -0.8; 1 0 0";
    let obs = [a, b, c, d];

    // ---- free field: the wave based level is the FW-H level
    let (p, ac) = model(None, [0.0, -1.2, 0.0], 0.02, mics);
    let (wbm, direct, freqs) = solve(&p, ac, &tones, false).expect("free-field rotor tones");
    assert_eq!(freqs.len(), 4, "the four harmonics inside the band 100 to 1000 Hz: {freqs:?}");
    for (m, f) in freqs.iter().enumerate() {
        assert!(
            (f - (m + 1) as f64 * bpf).abs() < 1e-6 * bpf,
            "tone {} at {f} Hz, expected {} Hz",
            m + 1,
            (m + 1) as f64 * bpf
        );
    }
    for (k, x) in obs.iter().enumerate().take(3) {
        let fw = tones.src.harmonics(w, *x, 4, None);
        for m in 0..4 {
            let want = spl(fw[m].norm() / 2f64.sqrt());
            assert!((wbm[k][m] - want).abs() < 0.5, "mic {k}, BPF{}: WBM {} dB vs FW-H {want} dB", m + 1, wbm[k][m]);
            // the reference the analysis reports is the same FW-H level
            assert!(
                (direct[k][m] - want).abs() < 0.01,
                "mic {k}, BPF{}: reported direct {} dB vs {want} dB",
                m + 1,
                direct[k][m]
            );
        }
    }
    // on the axis the steady tones vanish
    for m in 0..4 {
        assert!(wbm[3][m] < wbm[0][m] - 40.0, "BPF{}: axis {} dB, 100° {} dB", m + 1, wbm[3][m], wbm[0][m]);
    }
    // 1 m at 100°: BPF1 is Gutin's far-field value (57.6 dB for these loads) within the near-field and thickness corrections
    assert!((wbm[0][0] - 57.6).abs() < 2.0, "BPF1 at 100°: {} dB", wbm[0][0]);

    // ---- rigid floor 1 m below the hub: the baffle is the mirror plane of the FW-H model
    let (p, ac) = model(Some(-1.0), [0.0, 0.5, -1.0], 0.03, mics);
    let (wbm, _, _) = solve(&p, ac, &tones, false).expect("rotor tones above a floor");
    let mirror = Mirror { point: [0.0, 0.0, -1.0], normal: [0.0, 0.0, 1.0], refl: 1.0 };
    for (k, x) in obs.iter().enumerate().take(3) {
        let fw = tones.src.harmonics(w, *x, 4, Some(&mirror));
        for m in 0..4 {
            let want = spl(fw[m].norm() / 2f64.sqrt());
            assert!(
                (wbm[k][m] - want).abs() < 0.5,
                "floor, mic {k}, BPF{}: WBM {} dB vs FW-H {want} dB",
                m + 1,
                wbm[k][m]
            );
        }
    }

    // ---- a model larger than the default memory limit (16 GB) is refused with an error before the first solve,
    // not a killed process (the cancel flag is raised in case the check lets the model through). Doubling the plate
    // span from 0.6 m to 1.2 m grows the Cartesian wave count by ~4× and the dense-matrix estimate by ~16× (to
    // > 60 GB at 800 Hz), exceeding the default 16 GB cap without mutating process environment variables in parallel tests.
    let mut bld = B::new("plate", "");
    let rot = bld.add("cfd_rotor", "Prop", 100.0, 100.0, &[]);
    let dom = bld.add(
        "ac_domain",
        "Air",
        300.0,
        100.0,
        &[("adim", ch("3D")), ("c", n(343.0)), ("rho", n(1.204)), ("center", v3(0.8, 0.0, 0.0))],
    );
    let plate = bld.add("ac_obstacle", "Plate", 300.0, 250.0, &[]);
    bld.set_geom(plate, box_asset("Plate", [0.8, 0.0, 0.0], [0.02, 1.2, 1.2], [0.0; 3]));
    let mic = bld.add("ac_mic", "Observer", 500.0, 250.0, &[("pos", v3(0.0, 1.0, 0.0))]);
    let ac = bld.add(
        "wbm_acoustics",
        "Rotor acoustics",
        500.0,
        100.0,
        &[
            ("mode", ch("Acoustic model built on the map")),
            ("f_min", n(100.0)),
            ("f_max", n(1000.0)),
            ("store_fields", Value::Bool(false)),
        ],
    );
    bld.con(rot, "acoustic", dom, "boundaries");
    bld.con(plate, "domain", dom, "boundaries");
    bld.con(mic, "domain", dom, "boundaries");
    bld.con(ac, "model", dom, "boundaries");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    let e = solve(&p, ac, &tones, true).expect_err("the plate model must be refused");
    assert!(e.contains("GB"), "error without the memory estimate: {e}");
}
