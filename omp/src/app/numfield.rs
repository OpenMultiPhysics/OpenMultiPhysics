//! Bounded numeric inputs with deferred validation, re-exported from [`omp_ui::numfield`].

#![allow(unused_imports)]

pub(super) use omp_ui::numfield::{
    accept, bounded_drag, bounded_range_pair, bounded_sci, checked_aff, checked_aff_unit, clamp_drag, display_range,
    from_display, invalid_aff_message, mark_invalid, range_text, range_text_unit, to_display,
};
pub use omp_ui::numfield::{f64_list_edit, parse_f64_list};
