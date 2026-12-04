//! A flexible block dropped on the floor lands and rests, for the corotational and for the multiphysics solids alike.
//!
//! A 0.3 × 0.08 × 0.08 m block (ρ = 1000 kg/m³, E = 2 MPa, ν = 0.3, Rayleigh β = 2 ms, contact surface of its faces,
//! SMC Hertz contact with restitution 0.2) is released at rest 5 cm above the floor. It falls for
//! √(2·0.05/9.81) = 0.101 s, hits at 0.99 m/s and comes to rest.
//!
//! Checks (energy and statics, no reference solution needed for the impact itself):
//! * no energy gain: the mean height of the block never rises above its start height after the impact (the mean
//!   displacement of the nodes stays ≤ 0 within 0.1 mm), and the largest nodal displacement stays below 7 cm (the 5 cm
//!   drop plus the squash of the soft block);
//! * rest: the mean floor contact force over the last 0.2 s equals the weight m·g = 18.84 N within 3 % (the block
//!   still breathes a little at 0.8 s), and the block has come down by the 5 cm drop within 5 mm (elastic sag under its
//!   own weight: ρ·g·h²/(2·E) = 0.02 mm; the block rests about the 2 mm contact radius of its surface above the
//!   floor, so it comes down by the drop minus ≈ 2 mm: 5 mm leaves room for that and for the contact compliance);
//! * every result is finite.
//!
//! This file runs the multiphysics field elements with the Neo-Hookean material on tetrahedra and hexahedra. These cases
//! gained energy at the impact (tetrahedra) or diverged (hexahedra) while Chrono's SMC contact container counted the
//! contacts of a mesh surface twice (once per collision model of the two meshes that share the surface). The
//! corotational block is `block_drop_corotational`.

use crate::common::block_drop::drop_blocks;

#[test]
fn block_drop_neo_hookean_multiphysics() {
    drop_blocks(&[
        ("Hyperelastic Neo-Hookean (multiphysics)", "Tetra 4 (corotational)"),
        ("Hyperelastic Neo-Hookean (multiphysics)", "Hexa 8 (corotational)"),
    ]);
}
