//! Original WBM application example 'Two square cylinders, one level each', built on the model map from acoustic components.
use crate::prelude::*;

pub fn build() -> Project {
    // two rigid squares far apart; each is a level with sectors (at most 45 degrees) up to its own truncation circle
    let mut dom = super::ac_dom2(0.0);
    dom.push(("levels", ch("One level per obstacle (multi-level WBM)")));
    dom.push(("span", n(45.0)));
    let square = |name: &str, c: [f64; 2], side: f64, trunc: f64| -> super::AcPart {
        let mut p = super::ac_rect2(name, c, [side, side], "Rigid");
        p.params.push(("truncation", n(trunc)));
        p
    };
    let mut p = super::wbm_map("ml_squares", dom, vec![square("Square 1", [-0.8, 0.0], 0.5, 0.32 * 1.6), square("Square 2", [0.8, 0.3], 0.4, 0.26 * 1.6), super::ac_wave([1.0, -0.4, 0.0])]);
    // the map helper sets 6 frequencies, too coarse to show the effect
    p.study.n_freq = 86;
    p.description = "Where do two scatterers cancel a sound wave between them? A plane wave hits two rigid square cylinders and the pressure between them shows deep interference dips.\n\n\
Model: squares of 0.5 and 0.4 m side at (-0.8, 0) and (0.8, 0.3) m, plane wave of 1 Pa (94 dB) along (1, -0.4), multi-level wave based method with one level of angular sectors per square; 86 frequencies from 50 to 900 Hz.\n\n\
Results: at the midpoint between the squares the level falls to 66 dB near 490 Hz and 58 dB near 540 Hz; behind them it stays between 83 and 91 dB.".into();
    p
}
