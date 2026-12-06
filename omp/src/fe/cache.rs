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

struct CacheInner<V> {
    entries: HashMap<String, (Slot<V>, u64)>,
    tick: u64,
}

pub struct KeyedOnce<V> {
    map: Mutex<CacheInner<V>>,
    /// Maximum number of cached keys before oldest-half LRU eviction runs.
    cap: usize,
}

impl<V: Clone> KeyedOnce<V> {
    pub fn new(cap: usize) -> Self {
        KeyedOnce {
            map: Mutex::new(CacheInner {
                entries: HashMap::new(),
                tick: 0,
            }),
            cap,
        }
    }

    fn slot(&self, key: &str) -> Slot<V> {
        let mut inner = self.map.lock().unwrap_or_else(|e| e.into_inner());
        inner.tick = inner.tick.wrapping_add(1);
        let now = inner.tick;
        if let Some((s, last)) = inner.entries.get_mut(key) {
            *last = now;
            return s.clone();
        }
        if self.cap > 0 && inner.entries.len() >= self.cap {
            // Evict the least-recently-used half of entries so hot keys stay cached while
            // threads that already hold a `Slot<V>` keep their `Arc` alive.
            let target_keep = self.cap / 2;
            let to_remove = inner.entries.len().saturating_sub(target_keep).max(1);
            let mut by_age: Vec<(u64, String)> = inner
                .entries
                .iter()
                .map(|(k, (_, t))| (*t, k.clone()))
                .collect();
            by_age.sort_unstable_by_key(|(t, _)| *t);
            for (_, k) in by_age.into_iter().take(to_remove) {
                inner.entries.remove(&k);
            }
        }
        let s: Slot<V> = Arc::new(OnceLock::new());
        if self.cap > 0 {
            inner.entries.insert(key.to_string(), (s.clone(), now));
        }
        s
    }

    /// Removes `key` from the cache so the next request recomputes it.
    pub fn remove(&self, key: &str) {
        let mut inner = self.map.lock().unwrap_or_else(|e| e.into_inner());
        inner.entries.remove(key);
    }

    /// The value of `key`, computed by `f` if no thread did yet (or is doing so now).
    pub fn try_get(&self, key: &str, f: impl FnOnce() -> Result<V, String>) -> Result<V, String> {
        let slot = self.slot(key);
        let r = slot.get_or_init(f).clone();
        if r.is_err() {
            let mut inner = self.map.lock().unwrap_or_else(|e| e.into_inner());
            if inner.entries.get(key).is_some_and(|(s, _)| Arc::ptr_eq(s, &slot)) {
                inner.entries.remove(key);
            }
        }
        r
    }

    /// The value of `key` if it has been computed, without computing it or waiting for a thread
    /// that does.
    pub fn peek(&self, key: &str) -> Option<V> {
        let mut inner = self.map.lock().unwrap_or_else(|e| e.into_inner());
        inner.tick = inner.tick.wrapping_add(1);
        let now = inner.tick;
        let (slot, last) = inner.entries.get_mut(key)?;
        *last = now;
        slot.get()?.as_ref().ok().cloned()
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
        self.map.lock().unwrap().entries.len()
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

    #[test]
    fn lru_evicts_oldest_half_and_remove_invalidates() {
        let c: KeyedOnce<usize> = KeyedOnce::new(4);
        c.get("a", || 1);
        c.get("b", || 2);
        c.get("c", || 3);
        c.get("d", || 4);
        // Touch "a" so "b" and "c" are the oldest two
        assert_eq!(c.peek("a"), Some(1));
        c.get("e", || 5);
        assert!(c.peek("a").is_some(), "recently accessed key should survive LRU eviction");
        assert!(c.peek("e").is_some());
        assert!(c.len() <= 4);
        c.remove("a");
        assert_eq!(c.peek("a"), None);
    }
}
