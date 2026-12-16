//! Domain-owned attribute help overrides and component reference notes for the gas dynamics
//! domain (`gas_*`).

/// Per-attribute help overrides for the gas domain (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for `gas_*` components.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    if super::defs::is_gas(kind) { Some(super::defs::notes(kind)) } else { None }
}
