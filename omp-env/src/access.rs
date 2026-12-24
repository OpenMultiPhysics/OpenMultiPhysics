//! Reading variables by their entry; one warning per process for an old name that is set; a record of what was read that
//! never holds a value.

use crate::{ALIASES, Alias, Var, parse_flag};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

type EnvFn = dyn Fn(&str) -> Option<OsString> + Send + Sync;
type WarnFn = dyn Fn(&str) + Send + Sync;

/// What the process read of one variable. There is no value in it: a secret cannot leak through the record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadRecord {
    /// name of the entry
    pub name: &'static str,
    /// a value was set at the last read
    pub present: bool,
    /// an old name of the entry was set (and ignored) at the last read
    pub old_name_set: bool,
    /// number of reads
    pub count: u64,
}

/// Reads variables from an environment (the process environment, or an injected one in tests).
pub struct Reader {
    env: Box<EnvFn>,
    warn: Box<WarnFn>,
    warned: Mutex<BTreeSet<&'static str>>,
    records: Mutex<BTreeMap<&'static str, ReadRecord>>,
}

impl Reader {
    /// A reader over `env`; `warn` receives the warnings, once per old name.
    pub fn new(
        env: impl Fn(&str) -> Option<OsString> + Send + Sync + 'static,
        warn: impl Fn(&str) + Send + Sync + 'static,
    ) -> Self {
        Self {
            env: Box::new(env),
            warn: Box::new(warn),
            warned: Mutex::new(BTreeSet::new()),
            records: Mutex::new(BTreeMap::new()),
        }
    }

    /// A reader over a fixed list of `(name, value)` pairs.
    pub fn from_pairs(pairs: &[(&str, &str)], warn: impl Fn(&str) + Send + Sync + 'static) -> Self {
        let map: BTreeMap<String, OsString> = pairs.iter().map(|(k, v)| (k.to_string(), OsString::from(*v))).collect();
        Self::new(move |n| map.get(n).cloned(), warn)
    }

    /// The reader of this process: the process environment, warnings on standard error (never on standard output, which
    /// carries the protocol of `omp-cli mcp`).
    pub fn process() -> &'static Reader {
        static READER: OnceLock<Reader> = OnceLock::new();
        READER.get_or_init(|| Reader::new(|n| std::env::var_os(n), |msg| eprintln!("{msg}")))
    }

    fn warn_old_name(&self, a: &'static Alias) {
        let first = self.warned.lock().map(|mut w| w.insert(a.name)).unwrap_or(false);
        if first {
            (self.warn)(&a.warning());
        }
    }

    /// Warns about every old name of a run-time variable that is set, whether or not this run reads the variable. A
    /// program calls it once at start, so the warning does not depend on the code path taken. Old names of build-time
    /// variables are left to the build scripts.
    pub fn warn_old_names(&self) {
        for a in ALIASES.iter() {
            let run_time = crate::find(a.canonical).is_some_and(|v| v.scope == crate::Scope::Run);
            if run_time && (self.env)(a.name).is_some() {
                self.warn_old_name(a);
            }
        }
    }

    /// The raw value of `var`, read by its own name only. An old name of the entry that is set is not used; it gives the
    /// warning once per process.
    pub fn get_os(&self, var: &Var) -> Option<OsString> {
        let mut old_set = false;
        for a in ALIASES.iter().filter(|a| a.canonical == var.name) {
            if (self.env)(a.name).is_some() {
                old_set = true;
                self.warn_old_name(a);
            }
        }
        let value = (self.env)(var.name);
        self.record(var, value.is_some(), old_set);
        value
    }

    fn record(&self, var: &Var, present: bool, old_name_set: bool) {
        if let Ok(mut map) = self.records.lock() {
            let rec = map.entry(var.name).or_insert(ReadRecord { name: var.name, present: false, old_name_set: false, count: 0 });
            rec.count += 1;
            rec.present = present;
            rec.old_name_set = old_name_set;
        }
    }

    /// The value of `var` as text (not valid UTF-8 is converted with replacement characters).
    pub fn get(&self, var: &Var) -> Option<String> {
        self.get_os(var).map(|v| v.to_string_lossy().into_owned())
    }

    /// Whether `var` is set at all, even to an empty value.
    pub fn is_set(&self, var: &Var) -> bool {
        self.get_os(var).is_some()
    }

    /// Whether `var` is on by the spellings of [`parse_flag`]. A name that accepts other spellings reads its text with
    /// [`Reader::get`] and decides itself.
    pub fn flag(&self, var: &Var) -> bool {
        parse_flag(self.get(var).as_deref())
    }

    pub fn int(&self, var: &Var) -> Option<i64> {
        self.get(var).and_then(|v| v.trim().parse::<i64>().ok())
    }

    pub fn path(&self, var: &Var) -> Option<PathBuf> {
        self.get_os(var).filter(|v| !v.is_empty()).map(PathBuf::from)
    }

    /// The reads so far, sorted by name.
    pub fn snapshot(&self) -> Vec<ReadRecord> {
        self.records.lock().map(|m| m.values().cloned().collect()).unwrap_or_default()
    }
}
