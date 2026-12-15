#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, Project, Value};

/// Piston-driven 2D duct (L = 2 m) with a rigid or a sound-soft (p = 0) end wall, solved by the acoustic wave based model.
///
/// Below the cut-on frequency c/(2H) = 567 Hz of the first transverse mode only plane waves propagate, so the duct is a 1D
/// problem with a closed form (Kinsler, Frey, Coppens and Sanders, Fundamentals of Acoustics, sec. 9.2 and 9.6). A piston at x = 0
/// with normal velocity v radiates into the fluid; the end wall at x = L is either rigid (v = 0) or soft (p = 0):
///   rigid end  p(x) = -i rho c v cos(k (L - x)) / sin(k L),  resonances f = n c / (2 L) = 85, 170, 255 Hz
///   soft end   p(x) = -i rho c v sin(k (L - x)) / cos(k L),  resonances f = (2n - 1) c / (4 L) = 42.5, 127.5, 212.5, 297.5 Hz
pub fn build() -> Project {
    let mut b = B::new(
        "Piston-driven duct with a rigid or a sound-soft end wall - resonances against the plane-wave solution (2D acoustic WBM, cases)",
        "A 2D rectangular duct of length L = 2.0 m and height H = 0.3 m (rho = 1.225 kg/m^3, c = 340 m/s) closed by a piston at x = 0 that vibrates with the normal velocity v = 1 mm/s, \
and by a wall at x = L whose boundary condition is the case parameter [end]: 'Rigid' or 'Sound-soft (p = 0)' (Acoustic Walls wired to the 'x min' and 'x max' edges of the duct; the long walls are rigid). \
The Acoustics (WBM) component sweeps 20 to 300 Hz in 58 steps (4.91 Hz) and a Microphone component reads the SPL (re 20 uPa, rms) at x = 0.1 m next to the piston and at x = 1.9 m next to the end wall, on the axis y = 0.15 m. \
Below the cut-on frequency c / (2 H) = 567 Hz only plane waves propagate, so the exact solution is the one-dimensional one (Kinsler et al., Fundamentals of Acoustics, sec. 9.2): \
|p(x)| = rho c v |cos(k (L - x)) / sin(k L)| for the rigid end (resonances at f = n c / (2 L) = 85, 170, 255 Hz, the half-wave modes of a closed duct), \
|p(x)| = rho c v |sin(k (L - x)) / cos(k L)| for the sound-soft end (resonances at f = (2 n - 1) c / (4 L) = 42.5, 127.5, 212.5, 297.5 Hz, the quarter-wave modes of a duct that is open to a pressure release surface), with rho c v = 0.4165 Pa. \
The model has no loss, so the peaks are limited only by the sweep grid. The wave based result equals the closed form at every sweep frequency to 0.001 dB (largest deviation 0.0005 dB of the 232 values: two microphones, 58 frequencies, two cases). \
Examples at 20 Hz (SPL at x = 0.1 m / 1.9 m): rigid 84.4 / 86.8 dB, soft 82.2 / 57.3 dB: the rigid end is a pressure antinode and the soft end a pressure node, so at x = 1.9 m the soft duct is 29.4 dB quieter. \
Sweep points just below the resonances (SPL at x = 0.1 m): the soft duct reaches 105.7 dB at 44.6 Hz, 116.7 dB at 128.1 Hz and 111.9 dB at 211.6 Hz; the rigid duct 110.7 dB at 83.9 Hz, 104.6 dB at 172.3 Hz and 113.2 dB at 255.8 Hz (the height of a peak depends on how close the grid point is to the lossless resonance). \
Compare the Plots 'SPL at (0.1, 0.15, 0)' and 'SPL at (1.9, 0.15, 0)' of the two cases: the resonance peaks sit at the multiples of 85 Hz for the rigid end and at the odd multiples of 42.5 Hz for the soft end.",
    );
    let dom = b.add("ac_domain", "Duct", 380.0, 260.0, &[("adim", ch("2D")), ("region", ch("Bounded (cavity)")), ("rho", n(1.225)), ("c", n(340.0))]);
    b.set_geom(dom, super::wbm::rect_cavity_asset("Duct", [0.0, 0.0], [2.0, 0.3]));
    let piston = b.add("ac_wall", "Piston", 120.0, 120.0, &[("bc", ch("Normal velocity (vibrating)")), ("vn", n(1e-3))]);
    let end = b.add("ac_wall", "End wall", 640.0, 120.0, &[("bc", Value::Param("end".into()))]);
    let mics = b.add("ac_mic", "Microphones", 380.0, 90.0, &[("layout", ch("Point list")), ("points", txt("0.1 0.15 0; 1.9 0.15 0"))]);
    let ac = b.add("wbm_acoustics", "Acoustics", 640.0, 260.0, &[("mode", ch("Acoustic model built on the map")), ("n_trunc", n(1.5))]);
    b.con(piston, "domain", dom, "x min");
    b.con(end, "domain", dom, "x max");
    b.con(mics, "domain", dom, "boundaries");
    b.con(ac, "model", dom, "boundaries");
    super::wbm::acoustic_sweep(&mut b.p, 20.0, 300.0, 58);
    b.note(380.0, 20.0, "Plane-wave solution below 567 Hz: rigid end |p| = rho c v |cos k(L-x) / sin kL|, soft end |p| = rho c v |sin k(L-x) / cos kL|.");
    let vals = ["Rigid", "Sound-soft (p = 0)"];
    b.p.cases.cases = vec![Case { name: "Rigid end".into(), active: true }, Case { name: "Sound-soft end".into(), active: true }];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "end".into(),
        description: "boundary condition of the end wall at x = L".into(),
        options: vals.iter().map(|s| s.to_string()).collect(),
        values: vals.iter().map(|s| s.to_string()).collect(),
    }];
    b.p
}
