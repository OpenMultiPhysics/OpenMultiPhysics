//! Validation tests for 3D involute gears (Weber–Banaschek mesh stiffness / PPTE, open ISO 6336
//! bending & Hertzian contact rating, FZG preset, NVH Campbell), parametric 2D electric-machine
//! templates (ORNL 2010 Prius IPM, SynRM, EESM, SRM), nonlinear Klippel audio/LRA transducers,
//! magnetostriction transformer hum / Dowell Litz proximity / SSCB fault interruption, and
//! validation of the 4 flagship demos.

mod demos_validate_zero_errors;
mod gears_iso6336_fzg_life;
mod gears_mesh_stiffness_ppte;
mod mag_magnetostriction_dowell_sscb;
mod mag_templates_ornl_prius;
mod transducer_klippel_directivity;
