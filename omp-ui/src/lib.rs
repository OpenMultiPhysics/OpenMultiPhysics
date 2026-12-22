//! Shared zero-C++-dependency UI primitives for OpenMultiPhysics.
//!
//! Used by both the desktop GUI (`omp`) and the single-user browser front end (`omp-web`, WASM):
//! - [`num`]: engineering / scientific number formatting and parsing (no egui required).
//! - [`portal`]: typed `/api/v1` DTO structs and tolerant JSON parsers (no egui required).
//! - [`theme`]: neutral pure-grey light/dark theme tokens, appearance preferences, WCAG contrast
//!   helpers, and plot series palettes (behind the `egui` feature).
//! - [`icons`]: shared 24 × 24 vector icon pen and painter library (behind the `egui` feature).
//! - [`numfield`]: bounded numeric input widgets with deferred validation (behind the `egui` feature).

pub mod num;
pub mod portal;

#[cfg(feature = "egui")]
pub mod icons;
#[cfg(feature = "egui")]
pub mod numfield;
#[cfg(feature = "egui")]
pub mod theme;
