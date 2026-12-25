//! Original WBM application example 'Three rigid spheres (3D)', built on the model map from acoustic components.
use crate::prelude::*;

pub fn build() -> Project {
    let mut p = super::wbm_map("ml_spheres", super::ac_dom3(0.0), vec![super::ac_sphere3("Sphere 1", [0.0; 3], 0.3, "Rigid"), super::ac_sphere3("Sphere 2", [1.0, 0.0, 0.0], 0.3, "Rigid"), super::ac_sphere3("Sphere 3", [0.5, 0.85, 0.0], 0.3, "Rigid"), super::ac_wave([0.0, 1.0, 0.0])]);
    // the map helper sets 6 frequencies, too coarse to show the effect
    p.study.n_freq = 45;
    p.description = "How do three nearby spheres change a sound field? A plane wave hits three rigid spheres and the pressure between and behind them is swept over frequency.\n\n\
Model: spheres of 0.3 m radius at (0, 0), (1, 0) and (0.5, 0.85) m, plane wave of 1 Pa (94 dB) along +y, three-dimensional wave based method; 45 frequencies from 50 to 600 Hz.\n\n\
Results: the wavelength (0.57 to 6.8 m) is large or comparable to the spheres, so the levels stay between 88 and 93 dB and vary smoothly with frequency.".into();
    p
}
