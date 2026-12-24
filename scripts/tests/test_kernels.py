"""Tests of the duplicate-helper check (scripts/omp_dev/kernels.py)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omp_dev.kernels import audit_kernels, audit_union_find, kernel_forms, scan_kernel_copies, scan_union_find_copies  # noqa: E402

MATH = """
/// Dot product.
#[inline]
pub fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn v3_norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

#[inline]
pub fn dot_slices(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn not_a_kernel(a: f64) -> f64 {
    a + 1.0
}
"""

USER = """
type V3 = [f64; 3];

// Same arithmetic under another name and other parameter names.
fn dot3(u: V3, v: V3) -> f64 {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
}

fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

pub(crate) fn dotp(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum::<f64>()
}

// kernel-exempt: kept for the example below
#[inline]
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

// Different operand order: not a copy.
fn dot_rev(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[2] * b[2] + a[1] * b[1] + a[0] * b[0]
}

// Guarded: not a copy.
fn unit(a: [f64; 3]) -> [f64; 3] {
    let l = dot3(a, a).sqrt();
    if l > 0.0 { [a[0] / l, a[1] / l, a[2] / l] } else { a }
}

struct S;
impl S {
    fn dot(&self, a: [f64; 3], b: [f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }
}

/* fn commented(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
} */
"""


class TestKernelCopies(unittest.TestCase):
    def _tree(self, user: str = USER) -> Path:
        root = Path(tempfile.mkdtemp())
        (root / "omp-core" / "src" / "fe").mkdir(parents=True)
        (root / "omp" / "src").mkdir(parents=True)
        (root / "omp-core" / "src" / "math.rs").write_text(MATH, encoding="utf-8")
        (root / "omp-core" / "src" / "fe" / "geom.rs").write_text(user, encoding="utf-8")
        (root / "omp" / "src" / "view.rs").write_text(
            "fn d(a: [f64; 3], b: [f64; 3]) -> f64 {\n    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]\n}\n", encoding="utf-8"
        )
        return root

    def test_forms_come_from_the_kernel_file(self) -> None:
        names = set(kernel_forms(self._tree()).values())
        self.assertEqual(names, {"v3_dot", "v3_sub", "v3_norm", "dot_slices"})

    def test_copies_are_found_by_body_not_by_name(self) -> None:
        found = {(c["file"], c["name"]): c for c in scan_kernel_copies(self._tree())}
        self.assertEqual(found[("omp-core/src/fe/geom.rs", "dot3")]["kernel"], "v3_dot")
        self.assertEqual(found[("omp-core/src/fe/geom.rs", "len3")]["kernel"], "v3_norm")
        self.assertEqual(found[("omp-core/src/fe/geom.rs", "dotp")]["kernel"], "dot_slices")
        self.assertEqual(found[("omp/src/view.rs", "d")]["kernel"], "v3_dot")
        self.assertEqual(found[("omp-core/src/fe/geom.rs", "dot3")]["line"], 5)
        self.assertNotIn(("omp-core/src/math.rs", "v3_dot"), found)

    def test_variants_methods_and_comments_are_not_reported(self) -> None:
        names = {c["name"] for c in scan_kernel_copies(self._tree())}
        for absent in ("dot_rev", "unit", "dot", "commented", "not_a_kernel"):
            self.assertNotIn(absent, names)

    def test_exemption_needs_the_marker_above_the_function(self) -> None:
        root = self._tree()
        sub = [c for c in scan_kernel_copies(root) if c["name"] == "sub"][0]
        self.assertEqual(sub["exempt"], "kept for the example below")
        errors, notes = audit_kernels(root)
        self.assertEqual(len(notes), 1)
        self.assertEqual(len(errors), 4)
        self.assertTrue(any("use crate::math::v3_dot as dot3;" in e for e in errors))
        self.assertTrue(any("use omp_core::math::v3_dot as d;" in e for e in errors))

    def test_clean_tree_reports_nothing(self) -> None:
        errors, notes = audit_kernels(self._tree("fn f(a: f64) -> f64 {\n    a * 2.0\n}\n"))
        self.assertEqual((len(errors), notes), (1, []))  # only omp/src/view.rs


UNION_FIND = """
fn group(n: usize, edges: &[(usize, usize)]) -> Vec<usize> {
    let mut p: Vec<usize> = (0..n).collect();
    fn root_of(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for &(a, b) in edges {
        let (ra, rb) = (root_of(&mut p, a), root_of(&mut p, b));
        p[ra] = rb;
    }
    p
}

fn labels(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        i = parent[i as usize];
    }
    i
}

// while p[x] != x { a comment is not code }
fn not_a_walk(p: &[usize], x: usize, y: usize) -> usize {
    let mut k = 0;
    while p[x] != y {
        k += 1;
    }
    k
}
"""


class TestUnionFindCopies(unittest.TestCase):
    def _tree(self) -> Path:
        root = Path(tempfile.mkdtemp())
        (root / "omp-core" / "src" / "fe").mkdir(parents=True)
        (root / "omp-core" / "src" / "math.rs").write_text(MATH, encoding="utf-8")
        (root / "omp-core" / "src" / "dsu.rs").write_text(UNION_FIND, encoding="utf-8")
        (root / "omp-core" / "src" / "fe" / "patch.rs").write_text(UNION_FIND, encoding="utf-8")
        (root / "omp-core" / "src" / "fe" / "mesh.rs").write_text(UNION_FIND, encoding="utf-8")
        return root

    def test_walks_are_found_with_their_function_and_line(self) -> None:
        found = {(c["file"], c["name"]): c["line"] for c in scan_union_find_copies(self._tree())}
        self.assertEqual(found[("omp-core/src/fe/mesh.rs", "root_of")], 5)
        self.assertEqual(found[("omp-core/src/fe/mesh.rs", "labels")], 19)
        self.assertNotIn(("omp-core/src/fe/mesh.rs", "not_a_walk"), found)

    def test_the_shared_type_is_not_reported(self) -> None:
        files = {c["file"] for c in scan_union_find_copies(self._tree())}
        self.assertNotIn("omp-core/src/dsu.rs", files)

    def test_only_listed_sites_are_kept(self) -> None:
        errors, notes = audit_union_find(self._tree())
        # No function of the sample is on the allow-list, in a listed file (fe/patch.rs) or elsewhere.
        self.assertEqual((len(errors), notes), (4, []))
        self.assertTrue(all("crate::dsu::Dsu" in e for e in errors))
        self.assertEqual(audit_kernels(self._tree())[0], errors)


if __name__ == "__main__":
    unittest.main()
