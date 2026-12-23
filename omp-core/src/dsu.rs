//! Disjoint sets over the indices `0..n` (union-find).
//!
//! The root of a set is decided by the unions alone: [`Dsu::union`] always links the root of its first
//! argument below the root of its second, and path halving in [`Dsu::find`] never changes which element is
//! the root. Code that numbers sets by root identity therefore gets the same numbers whatever the
//! compression policy is.

/// Disjoint-set forest with path halving.
#[derive(Clone, Debug, Default)]
pub struct Dsu {
    parent: Vec<usize>,
}

impl Dsu {
    /// `n` singleton sets.
    pub fn new(n: usize) -> Dsu {
        Dsu { parent: (0..n).collect() }
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.parent.len()
    }

    pub fn is_empty(&self) -> bool {
        self.parent.is_empty()
    }

    /// Root of the set of `i`.
    pub fn find(&mut self, mut i: usize) -> usize {
        while self.parent[i] != i {
            self.parent[i] = self.parent[self.parent[i]];
            i = self.parent[i];
        }
        i
    }

    /// Links the root of `a` below the root of `b`. True when the two sets were different.
    pub fn union(&mut self, a: usize, b: usize) -> bool {
        let (ra, rb) = (self.find(a), self.find(b));
        self.parent[ra] = rb;
        ra != rb
    }

    /// Whether `a` and `b` are in one set.
    pub fn same(&mut self, a: usize, b: usize) -> bool {
        self.find(a) == self.find(b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn singletons_are_their_own_roots() {
        let mut d = Dsu::new(4);
        assert_eq!(d.len(), 4);
        assert!(!d.is_empty());
        for i in 0..4 {
            assert_eq!(d.find(i), i);
        }
        assert!(Dsu::new(0).is_empty());
    }

    #[test]
    fn union_links_the_first_root_below_the_second() {
        let mut d = Dsu::new(5);
        assert!(d.union(0, 1));
        assert_eq!(d.find(0), 1);
        assert!(d.union(1, 2));
        assert_eq!(d.find(0), 2);
        assert_eq!(d.find(1), 2);
        assert!(!d.union(0, 2), "already one set");
        assert!(d.same(0, 2));
        assert!(!d.same(0, 3));
    }

    #[test]
    fn roots_do_not_depend_on_compression() {
        // a long chain, queried from the far end, then compared with a fresh forest queried from the near end
        let n = 64;
        let mut a = Dsu::new(n);
        let mut b = Dsu::new(n);
        for i in 0..n - 1 {
            a.union(i, i + 1);
            b.union(i, i + 1);
        }
        let ra: Vec<usize> = (0..n).rev().map(|i| a.find(i)).collect();
        let rb: Vec<usize> = (0..n).map(|i| b.find(i)).rev().collect();
        assert_eq!(ra, rb);
        assert!(ra.iter().all(|&r| r == n - 1));
    }
}
