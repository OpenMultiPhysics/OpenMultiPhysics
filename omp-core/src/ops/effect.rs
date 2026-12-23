//! What an operation does, for approval hints, lane selection and for deciding whether a front end writes the model back.

/// What an operation does to the model and to the machine.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Effect {
    ReadOnly,
    /// changes the model
    Edits,
    /// replaces the open model (load / new)
    Replaces,
    /// reads or writes files
    Files,
    /// runs a simulation
    Runs,
}
