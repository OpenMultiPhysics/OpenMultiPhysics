//! Expected values of the peridynamics examples (topic "Peridynamics").
use super::*;

pub const ENTRIES: &[Expected] = &[
    // --- bond-based elastic peridynamic slab hit by a steel sphere (z0 = 2.9 m, v0 = -5.5 m/s, max_stretch = 0 so no bonds break):
    // before impact (t = 0.1 s) the sphere is in free fall: v_z(0.1) = -5.5 - 9.81 * 0.1 = -6.481 m/s, z(0.1) = 2.9 - 5.5*0.1 - 0.5*9.81*0.01 = 2.30095 m.
    ex(
        "peri_elastic",
        0,
        "Sphere",
        "velocity z",
        Stat::At(0.1),
        -6.481,
        Tol::Rel(2e-3),
        "free fall before impact: v_z(0.1 s) = v0 - g t",
    ),
    ex(
        "peri_elastic",
        0,
        "Sphere",
        "position z",
        Stat::At(0.1),
        2.30095,
        Tol::Rel(2e-3),
        "free fall before impact: z(0.1 s) = z0 + v0 t - g t^2 / 2",
    ),
    ex(
        "peri_elastic",
        0,
        "Slab",
        "broken bonds",
        Stat::Max,
        0.0,
        Tol::Abs(1e-9),
        "elastic slab (max_stretch = 0): zero broken bonds",
    ),
    // --- implicit bond-based peridynamic slab with fracture (v0 = -8.0 m/s, s0 = 0.005):
    // free fall before contact at t = 0.08 s: v_z(0.08) = -8.0 - 9.81 * 0.08 = -8.7848 m/s, and zero bonds break before contact.
    ex(
        "peri_implicit",
        0,
        "Sphere",
        "velocity z",
        Stat::At(0.08),
        -8.7848,
        Tol::Rel(2e-3),
        "free fall before impact: v_z(0.08 s) = -8 - 9.81 * 0.08",
    ),
    ex(
        "peri_implicit",
        0,
        "Slab",
        "broken bonds",
        Stat::At(0.08),
        0.0,
        Tol::Abs(1e-9),
        "no bond fractures before the sphere contacts the slab",
    ),
    // --- 0.8 x 0.8 x 1.0 m peridynamic column falling 5 cm onto a rigid floor:
    // free-fall impact speed sqrt(2 g h) = sqrt(2 * 9.81 * 0.05) = 0.9905 m/s (collision margin cuts drop slightly, so 2 %);
    // state-based linear elastic (case 0) never breaks bonds.
    ex(
        "peri_materials_cases",
        0,
        "Column",
        "mean node speed",
        Stat::Max,
        0.99045,
        Tol::Rel(2e-2),
        "free-fall impact speed sqrt(2 g h) for h = 0.05 m",
    ),
    ex(
        "peri_materials_cases",
        0,
        "Column",
        "broken bonds",
        Stat::Max,
        0.0,
        Tol::Abs(1e-9),
        "linear-elastic state-based peridynamics breaks no bonds",
    ),
];
