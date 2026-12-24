//! The environment variables of OpenMultiPhysics, in one table.
//!
//! Every variable that the program, its helpers, the build scripts or the tooling read is an entry of [`VARS`]
//! ([`table`]): name, scope, kind, group, purpose, default and documentation class. Old names of renamed variables are
//! entries of [`ALIASES`]: an old name is never read, and when it is set the program warns once per process (on standard
//! error) that it is ignored and names the variable to use. The crate has no dependency besides `std`, so helper processes
//! and build scripts can use it.
//!
//! * [`Reader`] (and the free functions [`get`], [`flag`], [`int`], [`path`], [`is_set`] and the by-name forms [`value`],
//!   [`value_os`], [`present`]) read a variable by its entry. The reads are recorded as names and set / unset only, never
//!   as values, so a secret is never held ([`snapshot`]).
//! * [`scan::scan_process_env`] compares the process environment with the table: set variables, unknown names with a
//!   suggestion, old names in use.
//! * [`build`] reads a variable from a build script and prints the matching `cargo:rerun-if-env-changed` lines.
//!
//! The `OMP_` prefix is also the prefix of the OpenMP standard. The names of the standard ([`EXTERNAL_STANDARD`]) are
//! read by the OpenMP runtimes inside the process, never by this program, and are never reported as unknown.
//!
//! Reading is meant for set-up code: every read takes a lock, so keep the result in a `OnceLock` instead of reading in
//! an inner loop.

pub mod access;
pub mod scan;
mod table;

pub use access::{ReadRecord, Reader};
pub use scan::{EnvScan, OldName, Unknown, scan_names, scan_process_env, suggest};
pub use table::{ALIASES, VARS};

/// Where a variable is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Scope {
    /// the programs at run time
    Run,
    /// cargo build scripts and CMake configure
    Build,
    /// shell and Python tooling
    Script,
    /// the test harness
    Test,
    /// workflow steps and CI helpers
    Ci,
    /// set by the build or by a parent process; users do not set it
    Internal,
}

impl Scope {
    pub const ALL: [Scope; 6] = [Scope::Run, Scope::Build, Scope::Script, Scope::Test, Scope::Ci, Scope::Internal];

    pub const fn label(self) -> &'static str {
        match self {
            Scope::Run => "run",
            Scope::Build => "build",
            Scope::Script => "script",
            Scope::Test => "test",
            Scope::Ci => "ci",
            Scope::Internal => "internal",
        }
    }

    pub fn parse(s: &str) -> Option<Scope> {
        Self::ALL.into_iter().find(|k| k.label() == s)
    }
}

/// How the value is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// on for `1`, `true`, `yes`, `on` (any letter case); everything else, including empty, is off
    Flag,
    /// set is on, whatever the value (even empty or `0`): the behavior of the variables that were read with `is_ok()`
    /// before the registry; changing one to [`Kind::Flag`] is a separate decision
    Presence,
    Int,
    Float,
    Str,
    Path,
    /// one of the listed values, separated by `|`
    Choice(&'static str),
    /// never printed, never recorded: reads are kept as set / unset only
    Secret,
    Url,
}

impl Kind {
    pub fn describe(self) -> String {
        match self {
            Kind::Flag => "flag".into(),
            Kind::Presence => "presence".into(),
            Kind::Int => "integer".into(),
            Kind::Float => "number".into(),
            Kind::Str => "text".into(),
            Kind::Path => "path".into(),
            Kind::Choice(list) => list.to_string(),
            Kind::Secret => "secret".into(),
            Kind::Url => "url".into(),
        }
    }
}

/// Where a variable is documented for people.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Doc {
    /// the user manual (run-scope variables a user sets)
    Manual,
    /// the contributor guide (build, script, test, CI and debugging variables)
    Dev,
    /// nowhere: set by the build or by a parent process
    None,
}

/// One environment variable.
#[derive(Clone, Copy, Debug)]
pub struct Var {
    pub name: &'static str,
    pub scope: Scope,
    pub kind: Kind,
    /// heading of the generated documentation
    pub group: &'static str,
    /// one phrase
    pub purpose: &'static str,
    /// text of the default; empty when there is none worth stating
    pub default: &'static str,
    pub doc: Doc,
    /// the value may appear in saved reports (plain configuration choices, never paths or secrets)
    pub public_value: bool,
    /// removed from the environment of child processes
    pub scrub_child: bool,
    /// the variable that applies when this one is unset (a wider switch, not a renamed one)
    pub fallback: Option<&'static str>,
    /// no code reads this name yet: it is the name its old names will move to, and setting it has no effect today
    pub planned: bool,
}

impl PartialEq for Var {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
    }
}

impl Eq for Var {}

/// An entry with the documentation class of its scope: none for internal names, the contributor guide otherwise.
pub const fn v(name: &'static str, scope: Scope, kind: Kind, group: &'static str, purpose: &'static str) -> Var {
    let doc = match scope {
        Scope::Internal => Doc::None,
        _ => Doc::Dev,
    };
    Var { name, scope, kind, group, purpose, default: "", doc, public_value: false, scrub_child: false, fallback: None, planned: false }
}

impl Var {
    pub const fn default(mut self, text: &'static str) -> Self {
        self.default = text;
        self
    }

    /// Documented in the user manual.
    pub const fn manual(mut self) -> Self {
        self.doc = Doc::Manual;
        self
    }

    pub const fn public_value(mut self) -> Self {
        self.public_value = true;
        self
    }

    pub const fn scrub_child(mut self) -> Self {
        self.scrub_child = true;
        self
    }

    pub const fn fallback(mut self, name: &'static str) -> Self {
        self.fallback = Some(name);
        self
    }

    /// Not read by any code yet (see [`Var::planned`]).
    pub const fn planned(mut self) -> Self {
        self.planned = true;
        self
    }

    pub const fn is_secret(&self) -> bool {
        matches!(self.kind, Kind::Secret)
    }

    /// The old names of this variable.
    pub fn aliases(&self) -> impl Iterator<Item = &'static Alias> + '_ {
        ALIASES.iter().filter(move |a| a.canonical == self.name)
    }
}

/// An old name of a renamed variable. It is not read any more: when it is set, the program warns once per process that it
/// is ignored and names the variable to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Alias {
    pub name: &'static str,
    pub canonical: &'static str,
}

pub const fn alias(name: &'static str, canonical: &'static str) -> Alias {
    Alias { name, canonical }
}

impl Alias {
    /// The warning given once per process when the old name is set.
    pub fn warning(&self) -> String {
        format!("omp: {} is an old name and its value is ignored; use {}", self.name, self.canonical)
    }
}

/// The OpenMP standard variables. The OpenMP runtimes inside the process (Chrono Multicore, the Intel OpenMP runtime next to
/// oneMKL, `libomp`) read them. No entry of [`VARS`] may carry one of these names.
pub const EXTERNAL_STANDARD: &[&str] = &[
    "OMP_AFFINITY_FORMAT",
    "OMP_ALLOCATOR",
    "OMP_CANCELLATION",
    "OMP_DEFAULT_DEVICE",
    "OMP_DISPLAY_AFFINITY",
    "OMP_DISPLAY_ENV",
    "OMP_DYNAMIC",
    "OMP_MAX_ACTIVE_LEVELS",
    "OMP_NESTED",
    "OMP_NUM_TEAMS",
    "OMP_NUM_THREADS",
    "OMP_PLACES",
    "OMP_PROC_BIND",
    "OMP_SCHEDULE",
    "OMP_STACKSIZE",
    "OMP_TARGET_OFFLOAD",
    "OMP_TEAMS_THREAD_LIMIT",
    "OMP_THREAD_LIMIT",
    "OMP_TOOL",
    "OMP_TOOL_LIBRARIES",
    "OMP_TOOL_VERBOSE_INIT",
    "OMP_WAIT_POLICY",
];

/// The release of this crate (`MAJOR.MINOR.PATCH`), which is the release of the program.
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

/// The entry of a canonical name.
pub fn find(name: &str) -> Option<&'static Var> {
    VARS.binary_search_by(|e| e.name.cmp(name)).ok().map(|i| &VARS[i])
}

/// The alias entry of an old name.
pub fn find_alias(name: &str) -> Option<&'static Alias> {
    ALIASES.iter().find(|a| a.name == name)
}

/// Whether `name` is an entry, an old name or an OpenMP standard name.
pub fn is_known(name: &str) -> bool {
    find(name).is_some()
        || find_alias(name).is_some()
        || EXTERNAL_STANDARD.contains(&name)
}

/// Whether the text is `1`, `true`, `yes` or `on` (trimmed, any letter case): the spellings of every flag.
pub fn parse_flag(value: Option<&str>) -> bool {
    value.is_some_and(|v| ["1", "true", "yes", "on"].iter().any(|t| v.trim().eq_ignore_ascii_case(t)))
}

// ---- reading through the process-wide reader ----

/// The entry of `name`; panics for a name that is not an entry (a typo; the test that walks the source finds it).
pub fn var(name: &str) -> &'static Var {
    find(name).unwrap_or_else(|| panic!("{name} is not an entry of the omp-env table"))
}

/// The value of the entry `name` (see [`get`]).
pub fn value(name: &str) -> Option<String> {
    get(var(name))
}

/// The value of the entry `name` without a conversion to text, for paths that are not valid UTF-8.
pub fn value_os(name: &str) -> Option<std::ffi::OsString> {
    Reader::process().get_os(var(name))
}

/// Whether the entry `name` is set at all, even to an empty value (see [`is_set`]).
pub fn present(name: &str) -> bool {
    is_set(var(name))
}

/// The value of `var`, read by its own name only (an old name that is set gives the warning). Records the read.
pub fn get(var: &Var) -> Option<String> {
    Reader::process().get(var)
}

/// Whether `var` is set at all (even to an empty value): the reading of [`Kind::Presence`] variables.
pub fn is_set(var: &Var) -> bool {
    Reader::process().is_set(var)
}

/// Whether `var` is on: `1`, `true`, `yes`, `on`; unset, empty and every other value are off.
pub fn flag(var: &Var) -> bool {
    Reader::process().flag(var)
}

pub fn int(var: &Var) -> Option<i64> {
    Reader::process().int(var)
}

/// The value as a path; an empty value counts as unset.
pub fn path(var: &Var) -> Option<std::path::PathBuf> {
    Reader::process().path(var)
}

/// The reads of this process so far, as names and set / unset only.
pub fn snapshot() -> Vec<ReadRecord> {
    Reader::process().snapshot()
}

/// Warns once about every old name of a run-time variable that is set (see [`Reader::warn_old_names`]).
pub fn warn_old_names() {
    Reader::process().warn_old_names()
}

/// Reading from a build script.
pub mod build {
    use super::{Reader, Var};

    /// The value of `var`, after printing `cargo:rerun-if-env-changed` for the name
    /// and every alias, so the list of names a build script watches is the list it reads.
    pub fn get(var: &Var) -> Option<String> {
        watch(var);
        Reader::process().get(var)
    }

    /// Whether `var` is on (see [`super::flag`]); watches the same names.
    pub fn flag(var: &Var) -> bool {
        watch(var);
        Reader::process().flag(var)
    }

    /// Whether `var` is set at all (see [`super::is_set`]); watches the same names.
    pub fn is_set(var: &Var) -> bool {
        watch(var);
        Reader::process().is_set(var)
    }

    /// The `cargo:rerun-if-env-changed` lines of `var` and its aliases.
    pub fn rerun_lines(var: &Var) -> Vec<String> {
        let mut v = vec![format!("cargo:rerun-if-env-changed={}", var.name)];
        v.extend(var.aliases().map(|a| format!("cargo:rerun-if-env-changed={}", a.name)));
        v
    }

    fn watch(var: &Var) {
        for line in rerun_lines(var) {
            println!("{line}");
        }
    }
}

#[cfg(test)]
mod tests;
