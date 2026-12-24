//! Reading variables: the canonical name first, then the aliases; one warning per process for an alias in use; a record of
//! what was read that never holds a value.

use crate::{ALIASES, Alias, CURRENT_VERSION, Var, parse_flag};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

type EnvFn = dyn Fn(&str) -> Option<String> + Send + Sync;
type WarnFn = dyn Fn(&str) + Send + Sync;

/// A value found in the environment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    pub value: String,
    /// the name the value was read by (the canonical name or an alias)
    pub read_as: &'static str,
    pub via_alias: bool,
}

/// What the process read of one variable. There is no value in it: a secret cannot leak through the record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadRecord {
    /// canonical name of the entry
    pub name: &'static str,
    /// the name the last found value was read by (the canonical name when nothing was set)
    pub read_as: &'static str,
    /// a value was set at the last read
    pub present: bool,
    pub via_alias: bool,
    /// number of reads
    pub count: u64,
}

/// Reads variables from an environment (the process environment, or an injected one in tests).
pub struct Reader {
    env: Box<EnvFn>,
    version: String,
    warn: Box<WarnFn>,
    warned: Mutex<BTreeSet<String>>,
    records: Mutex<BTreeMap<&'static str, ReadRecord>>,
}

impl Reader {
    /// A reader over `env`; `version` is the release that decides whether an alias already warns; `warn` receives the
    /// warnings (once per message).
    pub fn new(
        env: impl Fn(&str) -> Option<String> + Send + Sync + 'static,
        version: &str,
        warn: impl Fn(&str) + Send + Sync + 'static,
    ) -> Self {
        Self {
            env: Box::new(env),
            version: version.to_string(),
            warn: Box::new(warn),
            warned: Mutex::new(BTreeSet::new()),
            records: Mutex::new(BTreeMap::new()),
        }
    }

    /// A reader over a fixed list of `(name, value)` pairs.
    pub fn from_pairs(
        pairs: &[(&str, &str)],
        version: &str,
        warn: impl Fn(&str) + Send + Sync + 'static,
    ) -> Self {
        let map: BTreeMap<String, String> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        Self::new(move |n| map.get(n).cloned(), version, warn)
    }

    /// The reader of this process: the process environment, warnings on standard error.
    pub fn process() -> &'static Reader {
        static READER: OnceLock<Reader> = OnceLock::new();
        READER.get_or_init(|| {
            Reader::new(
                |n| std::env::var_os(n).map(|v| v.to_string_lossy().into_owned()),
                CURRENT_VERSION,
                |msg| eprintln!("{msg}"),
            )
        })
    }

    fn warn_once(&self, msg: String) {
        let first = self.warned.lock().map(|mut w| w.insert(msg.clone())).unwrap_or(false);
        if first {
            (self.warn)(&msg);
        }
    }

    /// The value of `var` with the name it was read by. The canonical name wins; when an alias is set to a different
    /// value as well, that is reported once. An alias alone works as before and, once its release has come, warns once.
    pub fn lookup(&self, var: &Var) -> Option<Found> {
        let canonical = (self.env)(var.name);
        let set_aliases: Vec<(&'static Alias, String)> =
            ALIASES.iter().filter(|a| a.canonical == var.name).filter_map(|a| (self.env)(a.name).map(|v| (a, v))).collect();
        let found = match canonical {
            Some(value) => {
                for (a, av) in &set_aliases {
                    if *av != value {
                        self.warn_once(format!(
                            "omp: {} and its deprecated alias {} are both set to different values; {} is used",
                            var.name, a.name, var.name
                        ));
                    }
                }
                Some(Found { value, read_as: var.name, via_alias: false })
            }
            None => set_aliases.into_iter().next().map(|(a, value)| {
                if a.deprecated_in(&self.version) {
                    self.warn_once(format!(
                        "omp: {} is deprecated since {} and will be ignored from {}; use {}",
                        a.name, a.since, a.removed, var.name
                    ));
                }
                Found { value, read_as: a.name, via_alias: true }
            }),
        };
        self.record(var, found.as_ref());
        found
    }

    fn record(&self, var: &Var, found: Option<&Found>) {
        if let Ok(mut map) = self.records.lock() {
            let rec = map.entry(var.name).or_insert(ReadRecord {
                name: var.name,
                read_as: var.name,
                present: false,
                via_alias: false,
                count: 0,
            });
            rec.count += 1;
            rec.present = found.is_some();
            rec.read_as = found.map_or(var.name, |f| f.read_as);
            rec.via_alias = found.is_some_and(|f| f.via_alias);
        }
    }

    pub fn get(&self, var: &Var) -> Option<String> {
        self.lookup(var).map(|f| f.value)
    }

    pub fn is_set(&self, var: &Var) -> bool {
        self.lookup(var).is_some()
    }

    pub fn flag(&self, var: &Var) -> bool {
        parse_flag(self.lookup(var).as_ref().map(|f| f.value.as_str()))
    }

    pub fn int(&self, var: &Var) -> Option<i64> {
        self.get(var).and_then(|v| v.trim().parse::<i64>().ok())
    }

    pub fn path(&self, var: &Var) -> Option<PathBuf> {
        self.get(var).filter(|v| !v.is_empty()).map(PathBuf::from)
    }

    /// The reads so far, sorted by name.
    pub fn snapshot(&self) -> Vec<ReadRecord> {
        self.records.lock().map(|m| m.values().cloned().collect()).unwrap_or_default()
    }
}
