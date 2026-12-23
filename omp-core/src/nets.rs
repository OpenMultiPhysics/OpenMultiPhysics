//! Nets of wired component interfaces: the topology step shared by the lumped-network domains.
//!
//! A net is a group of interfaces of one interface domain that the connections of a [`Project`] wire together.
//! Domains choose which interfaces take part (an interface domain and an optional component filter) and keep
//! everything that is specific to them: reference nodes, floating-net messages, branch tables.
//!
//! Ordering contract. Matrix and node order of the solvers follows from it, so it is fixed:
//! 1. Key order is the order of `project.components`, then the order of [`library::interfaces_of`], after the
//!    filters.
//! 2. A net is numbered by the rank of its smallest key index (first appearance); its members are in key order.
//! 3. A [`Groups`] id is the rank of the smallest net id in the group; the nets of a group are ascending.
//! 4. [`number_with_reference`] gives reference nets node 0 and the others 1, 2, ... in the order given.
//! 5. A `HashMap` is only a lookup here: no output order depends on its iteration.
//!
//! Nets are built on the subgraph induced by the filtered keys: a connection to an interface that is not a key is
//! dropped (it is reported to the edge hook), it never joins two keys. If a component has two interfaces of one
//! name, the later one wins in the lookups.

use crate::comp_types::Domain;
use crate::dsu::Dsu;
use crate::library;
use crate::model::{Component, InterfaceRef, Project};
use std::collections::HashMap;

/// Component id and interface name.
pub type Key = (u32, String);

/// Which interfaces take part in the nets.
pub struct NetSpec<'a> {
    /// interface domain
    pub domain: Domain,
    /// component filter; `None` takes every component
    pub component: Option<&'a dyn Fn(&Project, &Component) -> bool>,
}

impl<'a> NetSpec<'a> {
    /// Every interface of `domain`, of every component.
    pub fn new(domain: Domain) -> NetSpec<'a> {
        NetSpec { domain, component: None }
    }

    /// Restricts the nets to the components for which `f` is true.
    pub fn components(mut self, f: &'a dyn Fn(&Project, &Component) -> bool) -> NetSpec<'a> {
        self.component = Some(f);
        self
    }
}

/// A connection as seen while the nets are built.
pub enum Edge<'a> {
    /// both ends are keys (the two key indices are joined)
    Joined { a: usize, b: usize },
    /// one end is key `key`, the other end `other` is not a key
    Dangling { key: usize, other: &'a InterfaceRef },
}

/// Groups of wired interfaces.
pub struct Nets {
    /// the interfaces that take part, in key order
    pub keys: Vec<Key>,
    /// net of every key
    pub net_of: HashMap<Key, usize>,
    /// the keys of every net, in key order
    pub members: Vec<Vec<Key>>,
}

impl Nets {
    /// Nets of the interfaces selected by `spec`.
    pub fn build(project: &Project, spec: &NetSpec) -> Nets {
        Nets::build_with(project, spec, &mut |_| {})
    }

    /// Like [`Nets::build`], and reports every connection that touches a key to `on_edge`, in connection order.
    pub fn build_with(project: &Project, spec: &NetSpec, on_edge: &mut dyn FnMut(Edge<'_>)) -> Nets {
        let mut keys: Vec<Key> = vec![];
        for c in project.components.iter().filter(|c| spec.component.is_none_or(|f| f(project, *c))) {
            for pt in library::interfaces_of(c) {
                if pt.domain == spec.domain {
                    keys.push((c.id, pt.name.clone()));
                }
            }
        }
        Nets::from_keys_with(project, keys, on_edge)
    }

    /// Nets of every interface of every component, whatever its domain.
    pub fn all_interfaces(project: &Project) -> Nets {
        let mut keys: Vec<Key> = vec![];
        for c in &project.components {
            for pt in library::interfaces_of(c) {
                keys.push((c.id, pt.name.clone()));
            }
        }
        Nets::from_keys(project, keys)
    }

    /// Nets of an explicit key list, in that order.
    pub fn from_keys(project: &Project, keys: Vec<Key>) -> Nets {
        Nets::from_keys_with(project, keys, &mut |_| {})
    }

    /// Like [`Nets::from_keys`], with the edge hook of [`Nets::build_with`].
    pub fn from_keys_with(project: &Project, keys: Vec<Key>, on_edge: &mut dyn FnMut(Edge<'_>)) -> Nets {
        let index: HashMap<Key, usize> = keys.iter().cloned().enumerate().map(|(i, k)| (k, i)).collect();
        let mut dsu = Dsu::new(keys.len());
        for con in &project.connections {
            let ka = (con.a.comp, con.a.interface.clone());
            let kb = (con.b.comp, con.b.interface.clone());
            match (index.get(&ka), index.get(&kb)) {
                (Some(&a), Some(&b)) => {
                    dsu.union(a, b);
                    on_edge(Edge::Joined { a, b });
                }
                (Some(&key), None) => on_edge(Edge::Dangling { key, other: &con.b }),
                (None, Some(&key)) => on_edge(Edge::Dangling { key, other: &con.a }),
                (None, None) => {}
            }
        }
        let mut net_of_root: Vec<usize> = vec![usize::MAX; keys.len()];
        let mut net_of: HashMap<Key, usize> = HashMap::new();
        let mut members: Vec<Vec<Key>> = vec![];
        for (i, k) in keys.iter().enumerate() {
            let r = dsu.find(i);
            if net_of_root[r] == usize::MAX {
                net_of_root[r] = members.len();
                members.push(vec![]);
            }
            let n = net_of_root[r];
            members[n].push(k.clone());
            net_of.insert(k.clone(), n);
        }
        Nets { keys, net_of, members }
    }

    /// Number of nets.
    pub fn len(&self) -> usize {
        self.members.len()
    }

    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// Net of an interface; `None` when it is not a key.
    pub fn net(&self, comp: u32, interface: &str) -> Option<usize> {
        self.net_of.get(&(comp, interface.to_string())).copied()
    }

    /// Whether the interface shares its net with another interface.
    pub fn wired(&self, comp: u32, interface: &str) -> bool {
        self.net(comp, interface).is_some_and(|n| self.members[n].len() > 1)
    }

    /// The other interfaces on the net of an interface.
    pub fn partners(&self, comp: u32, interface: &str) -> Vec<Key> {
        match self.net(comp, interface) {
            Some(n) => self.members[n].iter().filter(|m| !(m.0 == comp && m.1 == interface)).cloned().collect(),
            None => vec![],
        }
    }

    /// Joins nets through branch elements: `pairs` holds the two nets of every branch.
    pub fn join<I: IntoIterator<Item = (usize, usize)>>(&self, pairs: I) -> Groups {
        let n = self.members.len();
        let mut dsu = Dsu::new(n);
        for (a, b) in pairs {
            dsu.union(a, b);
        }
        let mut group_of_root: Vec<usize> = vec![usize::MAX; n];
        let mut id_of: Vec<usize> = vec![0; n];
        let mut root_of: Vec<usize> = vec![0; n];
        let mut nets: Vec<Vec<usize>> = vec![];
        for net in 0..n {
            let r = dsu.find(net);
            root_of[net] = r;
            if group_of_root[r] == usize::MAX {
                group_of_root[r] = nets.len();
                nets.push(vec![]);
            }
            id_of[net] = group_of_root[r];
            nets[group_of_root[r]].push(net);
        }
        Groups { id_of, root_of, nets }
    }
}

/// Groups of nets joined through branch elements.
pub struct Groups {
    id_of: Vec<usize>,
    root_of: Vec<usize>,
    nets: Vec<Vec<usize>>,
}

impl Groups {
    /// Number of groups.
    pub fn len(&self) -> usize {
        self.nets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nets.is_empty()
    }

    /// Group of a net.
    pub fn of(&self, net: usize) -> usize {
        self.id_of[net]
    }

    /// Representative net of the group of `net`: the root of the unions, in `0..nets`. Which net it is depends on
    /// the order and the orientation of the pairs given to [`Nets::join`], so it is not the smallest net. It is
    /// for code that is indexed or ordered by the root of the former per-domain union-find.
    pub fn root(&self, net: usize) -> usize {
        self.root_of[net]
    }

    /// Nets of a group, ascending.
    pub fn nets(&self, group: usize) -> &[usize] {
        &self.nets[group]
    }
}

/// Node numbers for `nets`: reference nets get 0 and the others 1, 2, ... in the order given. Returns the node
/// of every entry and the number of nodes (the largest node plus one, counting node 0 even without a reference).
pub fn number_with_reference(nets: &[usize], is_ref: impl Fn(usize) -> bool) -> (Vec<usize>, usize) {
    let mut next = 1;
    let node = nets
        .iter()
        .map(|&n| {
            if is_ref(n) {
                0
            } else {
                next += 1;
                next - 1
            }
        })
        .collect();
    (node, next)
}

/// `component:interface` of a key, for messages.
pub fn label(project: &Project, k: &Key) -> String {
    format!("{}:{}", project.comp(k.0).map(|c| c.name.as_str()).unwrap_or_default(), k.1)
}

/// Components of the given kinds wired at random: duplicate, reversed and self connections, isolated parts, and
/// half of the wires joining interfaces of the same name so that nets of several components form.
#[cfg(test)]
pub(crate) fn random_wired_project(seed: u64, kinds: &[&str]) -> Project {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = |n: usize| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 33) as usize) % n
    };
    let mut p = Project::default();
    let mut ends: Vec<Key> = vec![];
    for i in 0..2 + next(11) {
        let id = p.add(kinds[next(kinds.len())], [100.0 * i as f32, 0.0]);
        for pt in library::interfaces_of(p.comp(id).unwrap()) {
            ends.push((id, pt.name.clone()));
        }
    }
    if ends.is_empty() {
        return p;
    }
    for _ in 0..next(20) {
        let a = ends[next(ends.len())].clone();
        let same: Vec<&Key> = ends.iter().filter(|e| e.1 == a.1).collect();
        let b = if next(2) == 0 { same[next(same.len())].clone() } else { ends[next(ends.len())].clone() };
        let con = crate::model::Connection {
            a: InterfaceRef { comp: a.0, interface: a.1 },
            b: InterfaceRef { comp: b.0, interface: b.1 },
            pts: vec![],
            ends: None,
            auto_sides: false,
            free_segs: vec![],
        };
        if next(4) == 0 {
            p.connections.push(con.clone());
        }
        p.connections.push(con);
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Former gas net builder, verbatim apart from the component filter being a parameter.
    fn legacy_nets(
        project: &Project,
        domain: Domain,
        keep: &dyn Fn(&Component) -> bool,
    ) -> (HashMap<Key, usize>, Vec<Vec<Key>>) {
        fn find(p: &mut [usize], i: usize) -> usize {
            let mut r = i;
            while p[r] != r {
                r = p[r];
            }
            p[i] = r;
            r
        }
        let mut keys: Vec<(u32, String)> = vec![];
        for c in project.components.iter().filter(|c| keep(c)) {
            for pt in library::interfaces_of(c) {
                if pt.domain == domain {
                    keys.push((c.id, pt.name.clone()));
                }
            }
        }
        let idx: HashMap<(u32, String), usize> = keys.iter().cloned().enumerate().map(|(i, k)| (k, i)).collect();
        let mut parent: Vec<usize> = (0..keys.len()).collect();
        for con in &project.connections {
            if let (Some(&i), Some(&j)) =
                (idx.get(&(con.a.comp, con.a.interface.clone())), idx.get(&(con.b.comp, con.b.interface.clone())))
            {
                let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                parent[ri] = rj;
            }
        }
        let mut root: HashMap<usize, usize> = HashMap::new();
        let mut net_of = HashMap::new();
        let mut members: Vec<Vec<(u32, String)>> = vec![];
        for (i, k) in keys.iter().enumerate() {
            let r = find(&mut parent, i);
            let n = *root.entry(r).or_insert_with(|| {
                members.push(vec![]);
                members.len() - 1
            });
            members[n].push(k.clone());
            net_of.insert(k.clone(), n);
        }
        (net_of, members)
    }

    /// Small deterministic generator (no external crate).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) as usize) % n
        }
    }

    /// Volumes and pipes wired at random, including their heat interfaces.
    fn random_project(seed: u64) -> Project {
        let mut rng = Lcg(seed);
        let mut p = Project::default();
        let mut ends: Vec<(u32, String)> = vec![];
        for i in 0..2 + rng.next(8) {
            let kind = if rng.next(3) == 0 { "gas_volume" } else { "gas_pipe" };
            let id = p.add(kind, [100.0 * i as f32, 0.0]);
            for pt in library::interfaces_of(p.comp(id).unwrap()) {
                ends.push((id, pt.name.clone()));
            }
        }
        for _ in 0..rng.next(14) {
            let (a, b) = (ends[rng.next(ends.len())].clone(), ends[rng.next(ends.len())].clone());
            p.connect((a.0, &a.1), (b.0, &b.1));
        }
        p
    }

    fn gas(project: &Project) -> Vec<(u32, String)> {
        Nets::build(project, &NetSpec::new(Domain::Gas)).keys
    }

    #[test]
    fn nets_are_numbered_by_first_appearance() {
        let mut p = Project::default();
        let v1 = p.add("gas_volume", [0.0, 0.0]);
        let q = p.add("gas_pipe", [100.0, 0.0]);
        let v2 = p.add("gas_volume", [200.0, 0.0]);
        // wire the last volume to the first pipe end, and the first volume to the second pipe end
        p.connect((v2, "a"), (q, "a"));
        p.connect((v1, "a"), (q, "b"));
        let nets = Nets::build(&p, &NetSpec::new(Domain::Gas));
        assert_eq!(nets.keys.len(), 3 + 2 + 3);
        // v1.a, v1.b, v1.c, q.a, q.b, v2.a, ...: v1.a and q.b are net 0, v1.b is 1, v1.c is 2, q.a and v2.a are net 3
        assert_eq!(nets.net(v1, "a"), Some(0));
        assert_eq!(nets.net(q, "b"), Some(0));
        assert_eq!(nets.net(v1, "b"), Some(1));
        assert_eq!(nets.net(v1, "c"), Some(2));
        assert_eq!(nets.net(q, "a"), Some(3));
        assert_eq!(nets.net(v2, "a"), Some(3));
        assert_eq!(nets.net(v2, "b"), Some(4));
        assert_eq!(nets.net(v2, "c"), Some(5));
        assert_eq!(nets.len(), 6);
        assert_eq!(nets.members[0], vec![(v1, "a".to_string()), (q, "b".to_string())]);
        assert!(nets.wired(v1, "a") && !nets.wired(v1, "b"));
        assert_eq!(nets.partners(v1, "a"), vec![(q, "b".to_string())]);
        assert_eq!(nets.net(v1, "heat"), None, "heat is not a gas interface");
        assert_eq!(label(&p, &(v1, "a".into())), format!("{}:a", p.comp(v1).unwrap().name));
    }

    #[test]
    fn nets_are_built_on_the_filtered_keys() {
        let mut p = Project::default();
        let v1 = p.add("gas_volume", [0.0, 0.0]);
        let q = p.add("gas_pipe", [100.0, 0.0]);
        let v2 = p.add("gas_volume", [200.0, 0.0]);
        p.connect((v1, "a"), (q, "a"));
        p.connect((q, "b"), (v2, "a"));
        let all = Nets::build(&p, &NetSpec::new(Domain::Gas));
        assert_eq!(all.net(v1, "a"), all.net(q, "a"));
        // without the pipe the two volumes are not joined through it
        let only_vols = |_: &Project, c: &Component| c.kind == "gas_volume";
        let vols = Nets::build(&p, &NetSpec::new(Domain::Gas).components(&only_vols));
        assert_eq!(vols.keys.len(), 6);
        assert_ne!(vols.net(v1, "a"), vols.net(v2, "a"));
        assert_eq!(vols.net(q, "a"), None);
        assert!(!vols.wired(v1, "a"));
    }

    #[test]
    fn dangling_connections_are_reported_in_connection_order() {
        let mut p = Project::default();
        let v = p.add("gas_volume", [0.0, 0.0]);
        let q = p.add("gas_pipe", [100.0, 0.0]);
        p.connect((v, "heat"), (q, "a"));
        p.connect((v, "a"), (q, "b"));
        p.connect((q, "heat"), (v, "c"));
        let mut seen: Vec<String> = vec![];
        let nets = Nets::build_with(&p, &NetSpec::new(Domain::Gas), &mut |e| match e {
            Edge::Joined { a, b } => seen.push(format!("joined {a} {b}")),
            Edge::Dangling { key, other } => seen.push(format!("dangling {key} {}.{}", other.comp, other.interface)),
        });
        assert_eq!(nets.keys[3], (q, "a".to_string()));
        let expected = vec![format!("dangling 3 {v}.heat"), "joined 0 4".to_string(), format!("dangling 2 {q}.heat")];
        assert_eq!(seen, expected);
    }

    #[test]
    fn join_numbers_groups_by_smallest_net() {
        let mut p = Project::default();
        for i in 0..3 {
            p.add("gas_volume", [100.0 * i as f32, 0.0]);
        }
        let nets = Nets::build(&p, &NetSpec::new(Domain::Gas));
        assert_eq!(nets.len(), 9);
        // nets 8 and 0 are one group, 5 and 2, then 2 and 7; the rest stay alone
        let groups = nets.join([(8, 0), (5, 2), (2, 7)]);
        assert_eq!(groups.of(0), 0);
        assert_eq!(groups.of(8), 0);
        assert_eq!(groups.of(1), 1);
        assert_eq!(groups.of(2), 2);
        assert_eq!(groups.of(5), 2);
        assert_eq!(groups.of(7), 2);
        assert_eq!(groups.of(3), 3);
        assert_eq!(groups.len(), 6);
        assert_eq!(groups.nets(0), &[0, 8]);
        assert_eq!(groups.nets(2), &[2, 5, 7]);
        assert_eq!(nets.join(std::iter::empty()).len(), 9);
    }

    #[test]
    fn group_roots_follow_the_unions() {
        let mut p = Project::default();
        for i in 0..4 {
            p.add("gas_volume", [100.0 * i as f32, 0.0]);
        }
        let nets = Nets::build(&p, &NetSpec::new(Domain::Gas));
        let n = nets.len();
        let mut rng = Lcg(7);
        for _ in 0..200 {
            let pairs: Vec<(usize, usize)> = (0..rng.next(n + 3)).map(|_| (rng.next(n), rng.next(n))).collect();
            // plain union-find with the same orientation, as the per-domain copies did
            let mut parent: Vec<usize> = (0..n).collect();
            fn find(p: &mut [usize], i: usize) -> usize {
                let mut r = i;
                while p[r] != r {
                    r = p[r];
                }
                r
            }
            for &(a, b) in &pairs {
                let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                parent[ra] = rb;
            }
            let groups = nets.join(pairs);
            for net in 0..n {
                assert_eq!(groups.root(net), find(&mut parent, net));
                assert_eq!(groups.root(net) == groups.root(0), groups.of(net) == groups.of(0));
            }
        }
    }

    #[test]
    fn all_interfaces_match_the_former_validation_groups_on_generated_graphs() {
        let kinds = ["gas_volume", "gas_pipe", "th_mass", "th_conduction", "el_resistor", "el_ground", "body"];
        for seed in 0..300u64 {
            let p = random_wired_project(seed, &kinds);
            let nets = Nets::all_interfaces(&p);
            // the former construction: own union-find over every interface, groups numbered by first appearance
            let mut keys: Vec<Key> = vec![];
            for c in &p.components {
                for interface in library::interfaces_of(c) {
                    keys.push((c.id, interface.name.clone()));
                }
            }
            let idx: HashMap<Key, usize> = keys.iter().cloned().enumerate().map(|(i, k)| (k, i)).collect();
            let mut parent: Vec<usize> = (0..keys.len()).collect();
            fn find(p: &mut [usize], i: usize) -> usize {
                let mut r = i;
                while p[r] != r {
                    r = p[r];
                }
                p[i] = r;
                r
            }
            for con in &p.connections {
                if let (Some(&a), Some(&b)) =
                    (idx.get(&(con.a.comp, con.a.interface.clone())), idx.get(&(con.b.comp, con.b.interface.clone())))
                {
                    let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                    parent[ra] = rb;
                }
            }
            let mut map: HashMap<usize, usize> = HashMap::new();
            let mut members: Vec<Vec<Key>> = vec![];
            let mut group_of = HashMap::new();
            for (i, k) in keys.iter().enumerate() {
                let r = find(&mut parent, i);
                let g = *map.entry(r).or_insert_with(|| {
                    members.push(vec![]);
                    members.len() - 1
                });
                members[g].push(k.clone());
                group_of.insert(k.clone(), g);
            }
            assert_eq!(nets.net_of, group_of, "seed {seed}");
            assert_eq!(nets.members, members, "seed {seed}");
        }
    }

    #[test]
    fn reference_nets_are_node_zero() {
        let (node, n) = number_with_reference(&[4, 7, 2, 9, 3], |net| net == 7 || net == 3);
        assert_eq!(node, vec![1, 0, 2, 3, 0]);
        assert_eq!(n, 4);
        let (node, n) = number_with_reference(&[5, 6], |_| false);
        assert_eq!(node, vec![1, 2]);
        assert_eq!(n, 3);
        assert_eq!(number_with_reference(&[], |_| true), (vec![], 1));
    }

    #[test]
    fn matches_the_former_gas_builder_on_generated_graphs() {
        let all = |c: &Component| c.kind.starts_with("gas_");
        let vols = |c: &Component| c.kind == "gas_volume";
        let all_f = |_: &Project, c: &Component| c.kind.starts_with("gas_");
        let vols_f = |_: &Project, c: &Component| c.kind == "gas_volume";
        let cases: [(Domain, &dyn Fn(&Component) -> bool, &dyn Fn(&Project, &Component) -> bool); 4] =
            [
                (Domain::Gas, &all, &all_f),
                (Domain::Gas, &vols, &vols_f),
                (Domain::Heat, &all, &all_f),
                (Domain::Signal, &all, &all_f),
            ];
        for seed in 0..300u64 {
            let p = random_project(seed);
            for (domain, keep, keep_f) in cases {
                let (net_of, members) = legacy_nets(&p, domain, keep);
                let nets = Nets::build(&p, &NetSpec::new(domain).components(keep_f));
                assert_eq!(nets.net_of, net_of, "seed {seed} {domain:?}");
                assert_eq!(nets.members, members, "seed {seed} {domain:?}");
                // contract: members are in key order and net numbers rise with the first member
                let flat: Vec<&Key> = nets.members.iter().flatten().collect();
                assert_eq!(flat.len(), nets.keys.len());
                let firsts: Vec<usize> =
                    nets.members.iter().map(|m| nets.keys.iter().position(|k| k == &m[0]).unwrap()).collect();
                assert!(firsts.windows(2).all(|w| w[0] < w[1]), "seed {seed}");
            }
            // all gas interfaces of the generated projects are keys
            assert!(!gas(&p).is_empty());
        }
    }
}
