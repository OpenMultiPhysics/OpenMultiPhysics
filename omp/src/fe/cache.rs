//! Caches with one lazily computed slot per key, for values that are expensive to build (meshes,
//! imported surfaces, selection results).
//!
//! The map is locked only to find or insert the slot of a key, never while the value is computed:
//! two threads asking for different keys compute in parallel, and two asking for the same key wait
//! for one computation (`OnceLock`) and share its result, so the value is built once. A value that
//! failed is not kept: the next request tries again (the failure may have been fixed outside, e.g.
//! a file that was missing). The computation must not ask the same cache for the same key (the
//! thread would wait for itself), and a computation that itself waits for the other pool threads
//! (rayon) must not run on a thread outside the pool while pool threads wait for its key.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

type Slot<V> = Arc<OnceLock<Result<V, String>>>;

pub struct KeyedOnce<V> {
    map: Mutex<HashMap<String, Slot<V>>>,
    /// number of keys above which the map is emptied before a new key is inserted
    cap: usize,
}

impl<V: Clone> KeyedOnce<V> {
    pub fn new(cap: usize) -> Self {
        KeyedOnce { map: Mutex::new(HashMap::new()), cap }
    }

    fn slot(&self, key: &str) -> Slot<V> {
        let mut m = self.map.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = m.get(key) {
            return s.clone();
        }
        if m.len() >= self.cap {
            // threads that hold a slot keep it alive; later requests for the same key recompute
            m.clear();
        }
        let s: Slot<V> = Arc::new(OnceLock::new());
        m.insert(key.to_string(), s.clone());
        s
    }

    /// The value of `key`, computed by `f` if no thread did yet (or is doing so now).
    pub fn try_get(&self, key: &str, f: impl FnOnce() -> Result<V, String>) -> Result<V, String> {
        let slot = self.slot(key);
        let r = slot.get_or_init(f).clone();
        if r.is_err() {
            let mut m = self.map.lock().unwrap_or_else(|e| e.into_inner());
            if m.get(key).is_some_and(|s| Arc::ptr_eq(s, &slot)) {
                m.remove(key);
            }
        }
        r
    }

    /// The value of `key` if it has been computed, without computing it or waiting for a thread
    /// that does.
    pub fn peek(&self, key: &str) -> Option<V> {
        let m = self.map.lock().unwrap_or_else(|e| e.into_inner());
        m.get(key)?.get()?.as_ref().ok().cloned()
    }

    /// [`try_get`](Self::try_get) for a computation that cannot fail.
    pub fn get(&self, key: &str, f: impl FnOnce() -> V) -> V {
        match self.try_get(key, || Ok(f())) {
            Ok(v) => v,
            Err(_) => unreachable!("infallible computation failed"),
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.lock().unwrap().len()
    }
}

impl<V: Clone> Default for KeyedOnce<V> {
    fn default() -> Self {
        KeyedOnce::new(256)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    #[test]
    fn one_computation_per_key_under_contention() {
        let c: KeyedOnce<Arc<usize>> = KeyedOnce::new(16);
        let runs = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    let v = c.get("a", || {
                        runs.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(30));
                        Arc::new(7)
                    });
                    assert_eq!(*v, 7);
                });
            }
        });
        assert_eq!(runs.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn different_keys_do_not_block_each_other() {
        // each computation waits until the other has started: only possible if both run at once
        let c: KeyedOnce<usize> = KeyedOnce::new(16);
        let started = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for (k, v) in [("a", 1usize), ("b", 2)] {
                let (c, started) = (&c, &started);
                s.spawn(move || {
                    let r = c.get(k, || {
                        started.fetch_add(1, Ordering::SeqCst);
                        let t0 = std::time::Instant::now();
                        while started.load(Ordering::SeqCst) < 2 {
                            assert!(t0.elapsed() < Duration::from_secs(10), "the other key's computation never started: the cache serialises keys");
                            std::thread::yield_now();
                        }
                        v
                    });
                    assert_eq!(r, v);
                });
            }
        });
    }

    #[test]
    fn failures_are_not_kept() {
        let c: KeyedOnce<usize> = KeyedOnce::new(16);
        assert!(c.try_get("k", || Err("missing".into())).is_err());
        assert_eq!(c.len(), 0);
        assert_eq!(c.try_get("k", || Ok(3)), Ok(3));
        // a success is served from the cache
        assert_eq!(c.try_get("k", || Err("not called".into())), Ok(3));
    }

    #[test]
    fn the_map_is_emptied_at_the_cap() {
        let c: KeyedOnce<usize> = KeyedOnce::new(3);
        for i in 0..10 {
            c.get(&i.to_string(), || i);
        }
        assert!(c.len() <= 3);
    }
}
