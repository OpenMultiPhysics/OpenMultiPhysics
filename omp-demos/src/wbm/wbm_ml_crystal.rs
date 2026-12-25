//! Original WBM application example 'Sonic crystal: 5×5 rigid cylinders', built on the model map from acoustic components.
use crate::prelude::*;

pub fn build() -> Project {
    // 5 x 5 array of rigid cylinders (radius 5 cm, lattice constant 15 cm); every cylinder is its own level
    let (r, a) = (0.05, 0.15);
    let mut dom = super::ac_dom2(0.0);
    dom.push(("levels", ch("One level per obstacle (multi-level WBM)")));
    let mut parts = vec![];
    for k in 0..5 {
        for j in 0..5 {
            let (x, y) = ((k as f64 - 2.0) * a, (j as f64 - 2.0) * a);
            parts.push(super::ac_circle2(&format!("Rod {}{}", k + 1, j + 1), [x, y], r, "Rigid"));
        }
    }
    parts.push(super::ac_wave([1.0, 0.0, 0.0]));
    let mut p = super::wbm_map("ml_crystal", dom, parts);
    // the map helper sets 6 frequencies, too coarse to show the effect
    p.study.n_freq = 46;
    p.description = "Does a small array of rods block sound in a band? The pressure at a point behind a 5 x 5 array of rigid cylinders drops where the rows reflect each other in phase (Bragg band gap) while it rises in front of the array.\n\n\
Model: rods of 5 cm radius on a 15 cm lattice, a plane wave of 1 Pa (94 dB) along +x, multi-level wave based method with one level per rod; 46 frequencies from 200 to 2000 Hz; microphones at (±0.6, 0, 0) m.\n\n\
Check: the Bragg frequency c/(2a) is about 1.14 kHz. The run shows the rear microphone at 91-96 dB up to 760 Hz, 81-86 dB from about 900 to 1400 Hz and 90-93 dB again from 1440 to 1720 Hz; the front microphone reaches 97 dB inside the gap.".into();
    p
}
