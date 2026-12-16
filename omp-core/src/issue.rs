//! Model validation issue type.
//!
//! Pure `kernel` layer: zero dependencies on other `omp-core` modules. Inherent helper methods
//! that format component names against a `Project` live in `crate::validate`.

#[derive(Clone, Debug, PartialEq)]
pub struct Issue {
    pub error: bool,
    pub comp: Option<u32>,
    pub conn: Option<usize>,
    pub msg: String,
}
