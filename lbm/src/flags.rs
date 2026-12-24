//! Per-cell flag word: boundary kind, fixed-temperature bit, free-surface (VOF) phase, porous-zone
//! index, and the object-ownership sentinels of the `owner` array.
//!
//! Layout of the `u32` flag word (internal to the engine; it never crosses the wire protocol):
//!
//! | bits    | field                                                                     |
//! |---------|---------------------------------------------------------------------------|
//! | `0`     | `CELL_TEMP_FIXED`: Dirichlet temperature cell                             |
//! | `1..=2` | free-surface phase (`FS_FLUID`, `FS_INTERFACE`, `FS_GAS`)                 |
//! | `3..=4` | boundary kind (`CELL_FLUID`, `CELL_EQUIL`, `CELL_MOVING`, `CELL_SOLID`)   |
//! | `16..=23` | porous / fan box table index (`0` = none, `1..=255` = entry `idx - 1`)  |
//!
//! The boundary kinds follow the usual lattice Boltzmann cell classes: fluid, bounce-back solid
//! (Ladd, *J. Fluid Mech.* 271, 1994), equilibrium inlet/outlet (Krueger et al., *The Lattice
//! Boltzmann Method*, Springer 2017, ch. 5), and fluid cells adjacent to moving walls (Bouzidi
//! et al., *Phys. Fluids* 13, 2001). The free-surface phases follow the volume-of-fluid scheme of
//! Koerner et al., *J. Stat. Phys.* 121, 2005.

/// Bit shift of the 2-bit boundary-kind field inside `flags`.
pub const BOUNDARY_SHIFT: u32 = 3;

/// 2-bit boundary-kind mask in `flags: Array<u32>`.
pub const MASK_BOUNDARY: u32 = 0x03 << BOUNDARY_SHIFT;

/// Plain fluid cell (`flags & MASK_BOUNDARY == CELL_FLUID`).
pub const CELL_FLUID: u32 = 0;

/// Equilibrium boundary cell (`flags & MASK_BOUNDARY == CELL_EQUIL`), scattering `f_eq(rho_E, u_E)`.
pub const CELL_EQUIL: u32 = 1 << BOUNDARY_SHIFT;

/// Fluid cell adjacent to at least one moving solid neighbor (`flags & MASK_BOUNDARY == CELL_MOVING`).
pub const CELL_MOVING: u32 = 2 << BOUNDARY_SHIFT;

/// Solid no-slip boundary cell (`flags & MASK_BOUNDARY == CELL_SOLID`), excluded from collision.
pub const CELL_SOLID: u32 = 3 << BOUNDARY_SHIFT;

/// Bit shift of the 2-bit `CELL_EQUIL` sub-mode inside `flags`:
/// `0` = standard fixed equilibrium far-field, `1` = Zou–He velocity inlet,
/// `2` = Zou–He pressure outlet, `3` = compressible supersonic outflow.
pub const EQUIL_MODE_SHIFT: u32 = 5;

/// 2-bit `CELL_EQUIL` sub-mode mask inside `flags`.
pub const EQUIL_MODE_MASK: u32 = 0x03 << EQUIL_MODE_SHIFT;

/// Standard equilibrium far-field (`CELL_EQUIL` sub-mode 0).
pub const EQUIL_FARFIELD: u32 = 0 << EQUIL_MODE_SHIFT;

/// Zou–He velocity inlet (`CELL_EQUIL` sub-mode 1): prescribed `u`, density solved from incoming DDFs.
pub const EQUIL_VEL_INLET: u32 = 1 << EQUIL_MODE_SHIFT;

/// Zou–He pressure outlet (`CELL_EQUIL` sub-mode 2): prescribed `rho`, normal velocity solved from incoming DDFs.
pub const EQUIL_PRESS_OUTLET: u32 = 2 << EQUIL_MODE_SHIFT;

/// Compressible supersonic outflow (`CELL_EQUIL` sub-mode 3): zero-gradient extrapolation with
/// subsonic pressure relaxation toward `theta0` when `|u_n| < c`.
pub const EQUIL_SUPERSONIC_OUTFLOW: u32 = 3 << EQUIL_MODE_SHIFT;

/// Bit shift of the 3-bit boundary face index (`0..=5` = `x0, x1, y0, y1, z0, z1`) for Zou–He `CELL_EQUIL` cells.
pub const EQUIL_FACE_SHIFT: u32 = 7;

/// 3-bit boundary face index mask inside `flags`.
pub const EQUIL_FACE_MASK: u32 = 0x07 << EQUIL_FACE_SHIFT;

/// Combined mask of `EQUIL_MODE_MASK | EQUIL_FACE_MASK`.
pub const EQUIL_EXTRA_MASK: u32 = EQUIL_MODE_MASK | EQUIL_FACE_MASK;

/// Cell of the face layer of a free-slip (`slip`) lattice face (with `CELL_SOLID`). An object cell in that layer does
/// not carry it, so the specular exchange of the face leaves the populations sent into the object alone.
pub const CELL_SLIP_LAYER: u32 = 1 << 10;

/// Fixed-temperature Dirichlet thermal cell (`CELL_EQUIL|CELL_TEMP_FIXED`, `twall` layer, or `TWALL` shell).
pub const CELL_TEMP_FIXED: u32 = 1 << 0;

/// Bit shift of the 2-bit free-surface VOF phase field inside `flags`.
pub const FS_SHIFT: u32 = 1;

/// 2-bit free-surface phase mask (`FS_FLUID`, `FS_INTERFACE`, `FS_GAS`).
pub const FS_MASK: u32 = 0x03 << FS_SHIFT;

/// Free-surface liquid cell (`phi = 1`, `m = rho`).
pub const FS_FLUID: u32 = 0 << FS_SHIFT;

/// Free-surface interface cell (`phi in [0, 1]`, `m = phi * rho`).
pub const FS_INTERFACE: u32 = 1 << FS_SHIFT;

/// Free-surface gas/void cell (`phi = 0`, `m = 0`, excluded from collision).
pub const FS_GAS: u32 = 2 << FS_SHIFT;

/// Bit shift of the 8-bit porous/fan box table index inside `flags` (`0` = none, `1..=255` = entry `idx - 1`).
pub const POROUS_SHIFT: u32 = 16;

/// 8-bit porous/fan blockage index mask inside `flags`.
pub const POROUS_MASK: u32 = 0xFF << POROUS_SHIFT;

/// `owner: Array<u16>` sentinel for unowned fluid or free-surface gas cells.
pub const OWNER_NONE: u16 = 0xFFFF;

/// `owner: Array<u16>` sentinel for domain `wall` / `twall` face layers (never overwritten by objects).
pub const OWNER_WALL_FACE: u16 = 0xFFFE;

/// `owner: Array<u16>` sentinel for domain `farfield` (`CELL_EQUIL`) face layers.
pub const OWNER_FARFIELD_FACE: u16 = 0xFFFD;

/// `owner: Array<u16>` sentinel for domain `slip` face layers (objects may cover them; a vacated cell returns to
/// the layer).
pub const OWNER_SLIP_FACE: u16 = 0xFFFC;

/// Maximum valid object id (`0..=255`).
pub const OWNER_MAX_OBJECT_ID: u16 = 255;

#[inline]
pub const fn boundary_type(flags: u32) -> u32 {
    flags & MASK_BOUNDARY
}

#[inline]
pub const fn is_solid(flags: u32) -> bool {
    (flags & MASK_BOUNDARY) == CELL_SOLID
}

#[inline]
pub const fn is_equil(flags: u32) -> bool {
    (flags & MASK_BOUNDARY) == CELL_EQUIL
}

#[inline]
pub const fn is_fluid_or_moving(flags: u32) -> bool {
    let bo = flags & MASK_BOUNDARY;
    bo == CELL_FLUID || bo == CELL_MOVING
}

#[inline]
pub const fn is_fixed_temp(flags: u32) -> bool {
    (flags & CELL_TEMP_FIXED) != 0
}

#[inline]
pub const fn fs_phase(flags: u32) -> u32 {
    flags & FS_MASK
}

#[inline]
pub const fn porous_index(flags: u32) -> u32 {
    (flags & POROUS_MASK) >> POROUS_SHIFT
}
