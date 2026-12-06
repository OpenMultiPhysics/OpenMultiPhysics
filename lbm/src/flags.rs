//! Cell boundary flags, free-surface phase bits, and object ownership sentinels
//! (`docs/design/lbm_engine.md` §§4, 8.2, 9.1).

/// Plain fluid cell (`flags & TYPE_BO == CELL_FLUID`).
pub const CELL_FLUID: u32 = 0;

/// Solid no-slip boundary cell (`flags & TYPE_BO == TYPE_S`), excluded from collision.
pub const TYPE_S: u32 = 1;

/// Equilibrium boundary cell (`flags & TYPE_BO == TYPE_E`), scattering `f_eq(rho_E, u_E)`.
pub const TYPE_E: u32 = 2;

/// Fluid cell adjacent to at least one moving solid neighbor (`flags & TYPE_BO == TYPE_MS`).
pub const TYPE_MS: u32 = 3;

/// 2-bit boundary-type mask in `flags: Array<u32>`.
pub const TYPE_BO: u32 = 0x03;

/// Fixed-temperature Dirichlet thermal cell (`TYPE_E|TYPE_T`, `twall` layer, or `TWALL` shell).
pub const TYPE_T: u32 = 1 << 2;

/// Bit shift of the 2-bit free-surface VOF phase field inside `flags`.
pub const FS_SHIFT: u32 = 3;

/// 2-bit free-surface phase mask (`FS_FLUID`, `FS_INTERFACE`, `FS_GAS`).
pub const FS_MASK: u32 = 0x03 << FS_SHIFT;

/// Free-surface liquid cell (`phi = 1`, `m = rho`).
pub const FS_FLUID: u32 = 0 << FS_SHIFT;

/// Free-surface interface cell (`phi in [0, 1]`, `m = phi * rho`).
pub const FS_INTERFACE: u32 = 1 << FS_SHIFT;

/// Free-surface gas/void cell (`phi = 0`, `m = 0`, excluded from collision).
pub const FS_GAS: u32 = 2 << FS_SHIFT;

/// `owner: Array<u16>` sentinel for unowned fluid or free-surface gas cells.
pub const OWNER_NONE: u16 = 0xFFFF;

/// `owner: Array<u16>` sentinel for domain `wall` / `twall` face layers (never overwritten by objects).
pub const OWNER_WALL_FACE: u16 = 0xFFFE;

/// `owner: Array<u16>` sentinel for domain `farfield` (`TYPE_E`) face layers.
pub const OWNER_FARFIELD_FACE: u16 = 0xFFFD;

/// Maximum valid object id (`0..=255`).
pub const OWNER_MAX_OBJECT_ID: u16 = 255;

#[inline]
pub const fn boundary_type(flags: u32) -> u32 {
    flags & TYPE_BO
}

#[inline]
pub const fn is_solid(flags: u32) -> bool {
    (flags & TYPE_BO) == TYPE_S
}

#[inline]
pub const fn is_equil(flags: u32) -> bool {
    (flags & TYPE_BO) == TYPE_E
}

#[inline]
pub const fn is_fluid_or_ms(flags: u32) -> bool {
    let bo = flags & TYPE_BO;
    bo == CELL_FLUID || bo == TYPE_MS
}

#[inline]
pub const fn is_fixed_temp(flags: u32) -> bool {
    (flags & TYPE_T) != 0
}

#[inline]
pub const fn fs_phase(flags: u32) -> u32 {
    flags & FS_MASK
}
