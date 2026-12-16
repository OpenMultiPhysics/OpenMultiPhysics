//! WebAssembly backend: the `wasmi` interpreter with fuel metering, a memory limit and no imports.

use super::{ABI_VERSION, Entry, Limits, UserCodeError};
use std::collections::HashMap;
use std::sync::OnceLock;
use wasmi::{Config, Engine, Linker, Memory, Module, Store, StoreLimits, StoreLimitsBuilder, TrapCode, TypedFunc};

/// State of a store: the resource limiter queried when a memory or table grows.
struct Host {
    limits: StoreLimits,
}

type EntryFn = TypedFunc<(i32, i32, i32, i32), i32>;

/// One shared engine: compiling modules is independent of the instances, and fuel metering is a property of the engine.
fn engine() -> &'static Engine {
    static ENGINE: OnceLock<Engine> = OnceLock::new();
    ENGINE.get_or_init(|| {
        let mut config = Config::default();
        config.consume_fuel(true);
        Engine::new(&config)
    })
}

pub(super) struct WasmBackend {
    name: String,
    store: Store<Host>,
    memory: Memory,
    alloc: TypedFunc<i32, i32>,
    funcs: HashMap<Entry, EntryFn>,
    fuel_per_call: u64,
    total_fuel: Option<u64>,
    fuel_used: u64,
    max_io: usize,
}

impl WasmBackend {
    /// Compiles `bytes` (a binary module or WAT text), instantiates it with no imports and checks the ABI.
    pub(super) fn load(name: &str, bytes: &[u8], limits: &Limits) -> Result<WasmBackend, UserCodeError> {
        let fail = |msg: String| UserCodeError::Load { module: name.to_string(), msg };
        let engine = engine();
        let module = Module::new(engine, bytes).map_err(|e| fail(format!("invalid WebAssembly module: {e}")))?;
        if let Some(imp) = module.imports().next() {
            return Err(fail(format!(
                "imports '{}::{}': user code gets no host functions (no WASI, files, network or clock)",
                imp.module(),
                imp.name()
            )));
        }
        let host = Host {
            limits: StoreLimitsBuilder::new()
                .memory_size(limits.memory_bytes)
                .memories(1)
                .tables(4)
                .table_elements(100_000)
                .instances(1)
                .build(),
        };
        let mut store = Store::new(engine, host);
        store.limiter(|h| &mut h.limits);
        // the start function and the data segments run during instantiation: they use fuel as well
        store.set_fuel(limits.fuel_per_call).map_err(|e| fail(e.to_string()))?;
        let linker = Linker::<Host>::new(engine);
        let instance = linker
            .instantiate_and_start(&mut store, &module)
            .map_err(|e| fail(format!("instantiation failed: {e}")))?;
        let memory =
            instance.get_memory(&store, "memory").ok_or_else(|| fail("no exported memory named 'memory'".into()))?;
        if memory.data_size(&store) > limits.memory_bytes {
            return Err(fail(format!(
                "initial memory of {} bytes exceeds the limit of {} bytes",
                memory.data_size(&store),
                limits.memory_bytes
            )));
        }
        let version: TypedFunc<(), i32> = instance
            .get_typed_func(&store, "omp_abi_version")
            .map_err(|_| fail("missing export 'omp_abi_version' (() -> i32)".into()))?;
        let v = version.call(&mut store, ()).map_err(|e| fail(format!("omp_abi_version failed: {e}")))?;
        if v != ABI_VERSION {
            return Err(fail(format!("ABI version {v}, this build supports version {ABI_VERSION}")));
        }
        let alloc: TypedFunc<i32, i32> = instance
            .get_typed_func(&store, "omp_alloc")
            .map_err(|_| fail("missing export 'omp_alloc' ((i32) -> i32)".into()))?;
        let mut funcs = HashMap::new();
        for entry in Entry::ALL {
            if instance.get_export(&store, entry.symbol()).is_some() {
                let f: EntryFn = instance.get_typed_func(&store, entry.symbol()).map_err(|_| {
                    fail(format!("export '{}' must have the signature (i32, i32, i32, i32) -> i32", entry.symbol()))
                })?;
                funcs.insert(entry, f);
            }
        }
        let left = store.get_fuel().unwrap_or(0);
        Ok(WasmBackend {
            name: name.to_string(),
            store,
            memory,
            alloc,
            funcs,
            fuel_per_call: limits.fuel_per_call,
            total_fuel: limits.total_fuel,
            fuel_used: limits.fuel_per_call.saturating_sub(left),
            max_io: limits.max_io,
        })
    }

    pub(super) fn supports(&self, entry: Entry) -> bool {
        self.funcs.contains_key(&entry)
    }

    pub(super) fn fuel_used(&self) -> u64 {
        self.fuel_used
    }

    fn io_err(&self, entry: Entry, msg: String) -> UserCodeError {
        UserCodeError::Io { module: self.name.clone(), entry: entry.symbol(), msg }
    }

    fn map_trap(&self, entry: Entry, e: wasmi::Error, budget: u64) -> UserCodeError {
        match e.as_trap_code() {
            Some(TrapCode::OutOfFuel) => {
                UserCodeError::OutOfFuel { module: self.name.clone(), entry: entry.symbol(), fuel: budget }
            }
            _ => UserCodeError::Trap { module: self.name.clone(), entry: entry.symbol(), msg: e.to_string() },
        }
    }

    pub(super) fn call(&mut self, entry: Entry, input: &[f64], n_out: usize) -> Result<Vec<f64>, UserCodeError> {
        let n_in = input.len();
        let total = n_in + n_out;
        if total > self.max_io {
            return Err(self.io_err(entry, format!("{total} values exceed the limit of {} per call", self.max_io)));
        }
        let budget = match self.total_fuel {
            Some(t) => {
                let left = t.saturating_sub(self.fuel_used);
                if left == 0 {
                    return Err(UserCodeError::BudgetExhausted { module: self.name.clone(), total: t });
                }
                left.min(self.fuel_per_call)
            }
            None => self.fuel_per_call,
        };
        self.store.set_fuel(budget).map_err(|e| self.io_err(entry, e.to_string()))?;
        let result = self.call_armed(entry, input, n_out, budget);
        let left = self.store.get_fuel().unwrap_or(0);
        self.fuel_used = self.fuel_used.saturating_add(budget.saturating_sub(left));
        result
    }

    /// The call itself, with the fuel already set.
    fn call_armed(
        &mut self,
        entry: Entry,
        input: &[f64],
        n_out: usize,
        budget: u64,
    ) -> Result<Vec<f64>, UserCodeError> {
        let n_in = input.len();
        let total = n_in + n_out;
        let ptr = match self.alloc.call(&mut self.store, total as i32) {
            Ok(p) => p,
            Err(e) => return Err(self.map_trap(entry, e, budget)),
        };
        if ptr <= 0 || ptr % 8 != 0 {
            return Err(self.io_err(entry, format!("omp_alloc({total}) returned {ptr}: not an 8-byte aligned address")));
        }
        let base = ptr as usize;
        {
            let mem = self.memory.data_mut(&mut self.store);
            if base.checked_add(8 * total).is_none_or(|end| end > mem.len()) {
                return Err(UserCodeError::Io {
                    module: self.name.clone(),
                    entry: entry.symbol(),
                    msg: format!(
                        "omp_alloc({total}) returned {ptr}: the region lies outside the {} byte memory",
                        mem.len()
                    ),
                });
            }
            for (i, v) in input.iter().enumerate() {
                mem[base + 8 * i..base + 8 * i + 8].copy_from_slice(&v.to_le_bytes());
            }
            mem[base + 8 * n_in..base + 8 * total].fill(0);
        }
        let func = self
            .funcs
            .get(&entry)
            .ok_or_else(|| UserCodeError::Missing { module: self.name.clone(), entry: entry.symbol() })?;
        let args = (ptr, n_in as i32, ptr + 8 * n_in as i32, n_out as i32);
        let status = match func.call(&mut self.store, args) {
            Ok(s) => s,
            Err(e) => return Err(self.map_trap(entry, e, budget)),
        };
        if status != 0 {
            return Err(UserCodeError::Guest { module: self.name.clone(), entry: entry.symbol(), status });
        }
        let mem = self.memory.data(&self.store);
        let start = base + 8 * n_in;
        if start + 8 * n_out > mem.len() {
            return Err(self.io_err(entry, "the module shrank its memory below the output region".into()));
        }
        let out = (0..n_out)
            .map(|i| {
                let mut b = [0u8; 8];
                b.copy_from_slice(&mem[start + 8 * i..start + 8 * i + 8]);
                f64::from_le_bytes(b)
            })
            .collect();
        Ok(out)
    }
}
