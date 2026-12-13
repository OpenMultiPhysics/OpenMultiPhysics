//! S-N curves from built-in material presets (ultimate strength from an alloy table, yield stress at 20 C from the material).
//! S355: S_u = 510 MPa, S_e = 0.5 S_u = 255 MPa at 1e6 cycles, f = 0.9 - 0.00014 (510 - 483) = 0.89622,
//! 457.07 MPa at 1e3 cycles, S_y = 355 MPa. Aluminium 6061-T6: S_u = 310 MPa, no knee, 0.4 S_u = 124 MPa at 5e8 cycles.

use crate::common::*;
use omp::life::sn::*;
use omp::materials::find_builtin_material;

#[test]
fn steel_s355_has_a_knee_at_one_million_cycles() {
    let m = find_builtin_material("steel_s355").unwrap();
    let (c, note) = SnCurve::from_material(&m).unwrap();
    assert!(note.contains("510"), "{note}");
    assert!(rel(c.su, 510e6) < 1e-12);
    assert!(rel(c.se, 255e6) < 1e-12);
    assert!(rel(c.sy, 355e6) < 1e-9);
    let f = 0.9 - 0.00014 * 27.0;
    assert!(rel(c.amplitude_at(1.0e3), f * 510e6) < 1e-9);
    assert!(rel(c.amplitude_at(1.0e6), 255e6) < 1e-9);
}

#[test]
fn aluminium_has_no_endurance_limit() {
    let m = find_builtin_material("al_6061_t6").unwrap();
    let (c, _) = SnCurve::from_material(&m).unwrap();
    assert!(rel(c.su, 310e6) < 1e-12);
    assert!(c.se == 0.0, "{}", c.se);
    assert!(rel(c.amplitude_at(5.0e8), 124e6) < 1e-9);
    assert!(rel(c.amplitude_at(1.0e3), 0.9 * 310e6) < 1e-9);
    assert!(rel(c.sy, 276e6) < 1e-9);
    // the curve keeps falling beyond 5e8 cycles
    assert!(c.cycles_to_failure(100e6) > 5.0e8);
}
