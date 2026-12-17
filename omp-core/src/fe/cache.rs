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

struct CacheEntry<V> {
    slot: Slot<V>,
    last: u64,
    bytes: usize,
}

struct CacheInner<V> {
    entries: HashMap<String, CacheEntry<V>>,
    tick: u64,
    total_bytes: usize,
}

pub struct KeyedOnce<V> {
    map: Mutex<CacheInner<V>>,
    /// Maximum number of cached keys before oldest-half LRU eviction runs (`0` = disabled).
    cap: usize,
    /// Optional byte budget across cached values (`0` = no byte cap).
    max_bytes: usize,
    /// Optional estimator returning the approximate heap footprint of a cached value.
    size_fn: Option<fn(&V) -> usize>,
}

impl<V: Clone> KeyedOnce<V> {
    pub fn new(cap: usize) -> Self {
        KeyedOnce {
            map: Mutex::new(CacheInner { entries: HashMap::new(), tick: 0, total_bytes: 0 }),
            cap,
            max_bytes: 0,
            size_fn: None,
        }
    }

    /// Creates a cache bounded by both entry count `cap` and approximate heap footprint `max_bytes`
    /// (`max_bytes == 0` disables byte-budget eviction while retaining `cap`).
    pub fn with_byte_budget(cap: usize, max_bytes: usize, size_fn: fn(&V) -> usize) -> Self {
        KeyedOnce {
            map: Mutex::new(CacheInner { entries: HashMap::new(), tick: 0, total_bytes: 0 }),
            cap,
            max_bytes,
            size_fn: Some(size_fn),
        }
    }

    fn slot(&self, key: &str) -> Slot<V> {
        let mut inner = self.map.lock().unwrap_or_else(|e| e.into_inner());
        inner.tick = inner.tick.wrapping_add(1);
        let now = inner.tick;
        if let Some(entry) = inner.entries.get_mut(key) {
            entry.last = now;
            return entry.slot.clone();
        }
        if self.cap > 0 && inner.entries.len() >= self.cap {
            // Evict the least-recently-used half of entries so hot keys stay cached while
            // threads that already hold a `Slot<V>` keep their `Arc` alive.
            let target_keep = self.cap / 2;
            let to_remove = inner.entries.len().saturating_sub(target_keep).max(1);
            let mut by_age: Vec<(u64, String)> =
                inner.entries.iter().map(|(k, e)| (e.last, k.clone())).collect();
            by_age.sort_unstable_by_key(|(t, _)| *t);
            for (_, k) in by_age.into_iter().take(to_remove) {
                if let Some(removed) = inner.entries.remove(&k) {
                    inner.total_bytes = inner.total_bytes.saturating_sub(removed.bytes);
                }
            }
        }
        let s: Slot<V> = Arc::new(OnceLock::new());
        if self.cap > 0 {
            inner.entries.insert(key.to_string(), CacheEntry { slot: s.clone(), last: now, bytes: 0 });
        }
        s
    }

    /// Removes `key` from the cache so the next request recomputes it.
    pub fn remove(&self, key: &str) {
        let mut inner = self.map.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(removed) = inner.entries.remove(key) {
            inner.total_bytes = inner.total_bytes.saturating_sub(removed.bytes);
        }
    }

    /// Approximate total heap bytes tracked across all currently cached entries.
    pub fn total_bytes(&self) -> usize {
        self.map.lock().unwrap_or_else(|e| e.into_inner()).total_bytes
    }

    /// The value of `key`, computed by `f` if no thread did yet (or is doing so now).
    pub fn try_get(&self, key: &str, f: impl FnOnce() -> Result<V, String>) -> Result<V, String> {
        let slot = self.slot(key);
        let r = slot.get_or_init(f).clone();
        match &r {
            Err(_) => {
                let mut inner = self.map.lock().unwrap_or_else(|e| e.into_inner());
                if inner.entries.get(key).is_some_and(|e| Arc::ptr_eq(&e.slot, &slot))
                    && let Some(removed) = inner.entries.remove(key)
                {
                    inner.total_bytes = inner.total_bytes.saturating_sub(removed.bytes);
                }
            }
            Ok(val) => {
                if let Some(size_fn) = self.size_fn {
                    let entry_bytes = size_fn(val);
                    let mut inner = self.map.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(entry) = inner.entries.get_mut(key)
                        && Arc::ptr_eq(&entry.slot, &slot)
                        && entry.bytes != entry_bytes
                    {
                        let old_bytes = entry.bytes;
                        entry.bytes = entry_bytes;
                        inner.total_bytes = inner.total_bytes.saturating_sub(old_bytes).saturating_add(entry_bytes);
                    }
                    if self.max_bytes > 0 && inner.total_bytes > self.max_bytes && inner.entries.len() > 1 {
                        // Evict least-recently-used entries other than the freshly populated key
                        // until the byte budget is satisfied (keeping the active key so repeated
                        // lookups in the same assembly do not thrash).
                        let mut by_age: Vec<(u64, String)> = inner
                            .entries
                            .iter()
                            .filter(|(k, _)| k.as_str() != key)
                            .map(|(k, e)| (e.last, k.clone()))
                            .collect();
                        by_age.sort_unstable_by_key(|(t, _)| *t);
                        for (_, k) in by_age {
                            if inner.total_bytes <= self.max_bytes || inner.entries.len() <= 1 {
                                break;
                            }
                            if let Some(removed) = inner.entries.remove(&k) {
                                inner.total_bytes = inner.total_bytes.saturating_sub(removed.bytes);
                            }
                        }
                    }
                }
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
        let entry = inner.entries.get_mut(key)?;
        entry.last = now;
        entry.slot.get()?.as_ref().ok().cloned()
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
                            assert!(
                                t0.elapsed() < Duration::from_secs(10),
                                "the other key's computation never started: the cache serialises keys"
                            );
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

    #[test]
    fn byte_budget_evicts_lru_entries_and_tracks_removals() {
        let c: KeyedOnce<Vec<u8>> = KeyedOnce::with_byte_budget(64, 250, |v| v.len());
        c.get("a", || vec![1u8; 100]);
        c.get("b", || vec![2u8; 100]);
        assert_eq!(c.total_bytes(), 200);
        // Touch "a" so "b" is the oldest entry.
        assert!(c.peek("a").is_some());
        // Adding "c" (100 B) exceeds 250 B -> evicts "b" (oldest), keeping "a" and "c" (200 B).
        c.get("c", || vec![3u8; 100]);
        assert!(c.peek("a").is_some());
        assert!(c.peek("b").is_none());
        assert!(c.peek("c").is_some());
        assert_eq!(c.total_bytes(), 200);
        // Single oversized entry evicts all others but stays cached itself.
        c.get("big", || vec![9u8; 400]);
        assert_eq!(c.len(), 1);
        assert_eq!(c.total_bytes(), 400);
        assert!(c.peek("big").is_some());
        c.remove("big");
        assert_eq!(c.total_bytes(), 0);
        assert_eq!(c.len(), 0);
    }
}
