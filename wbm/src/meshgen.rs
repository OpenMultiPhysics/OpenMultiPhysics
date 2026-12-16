//! Procedural triangle surface meshes of complex 3D objects (closed shells with named
//! patches), used by the hybrid FE–WB examples and exported as OBJ files.

use crate::fe::SurfaceMesh;
use crate::geom::V3;
use std::f64::consts::PI;

/// Incrementally builds a [`SurfaceMesh`] made of closed shells.
#[derive(Default)]
pub struct MeshBuilder {
    pub mesh: SurfaceMesh,
}

impl MeshBuilder {
    fn patch(&mut self, name: &str) -> usize {
        if let Some(i) = self.mesh.patch_names.iter().position(|n| n == name) {
            return i;
        }
        self.mesh.patch_names.push(name.into());
        self.mesh.patch_names.len() - 1
    }

    fn add_shell(&mut self, verts: Vec<V3>, tris: Vec<[usize; 3]>, patch: &str) {
        let pid = self.patch(patch);
        let base = self.mesh.verts.len();
        self.mesh.verts.extend(verts);
        let mut shell = Vec::new();
        for t in tris {
            self.mesh.tris.push([t[0] + base, t[1] + base, t[2] + base]);
            self.mesh.tri_patch.push(pid);
            shell.push(self.mesh.tris.len() - 1);
        }
        self.mesh.shells.push(shell);
    }

    /// Axis-aligned box.
    pub fn add_box(&mut self, min: [f64; 3], max: [f64; 3], patch: &str) -> &mut Self {
        let v = |i: usize| {
            V3::new(
                if i & 1 == 0 { min[0] } else { max[0] },
                if i & 2 == 0 { min[1] } else { max[1] },
                if i & 4 == 0 { min[2] } else { max[2] },
            )
        };
        let verts: Vec<V3> = (0..8).map(v).collect();
        let quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let tris = quads.iter().flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]).collect();
        self.add_shell(verts, tris, patch);
        self
    }

    /// Closed cylinder with axis `a → b`, radius `r`, `n` segments.
    pub fn add_cylinder(&mut self, a: [f64; 3], b: [f64; 3], r: f64, n: usize, patch: &str) -> &mut Self {
        let (a, b) = (V3::from_arr(a), V3::from_arr(b));
        let ax = (b - a).normalized();
        let helper = if ax.x.abs() < 0.9 { V3::new(1.0, 0.0, 0.0) } else { V3::new(0.0, 1.0, 0.0) };
        let u = ax.cross(helper).normalized();
        let w = ax.cross(u);
        let mut verts = vec![a, b];
        for end in [a, b] {
            for i in 0..n {
                let t = 2.0 * PI * i as f64 / n as f64;
                verts.push(end + (u * t.cos() + w * t.sin()) * r);
            }
        }
        let mut tris = Vec::new();
        for i in 0..n {
            let (i0, i1) = (2 + i, 2 + (i + 1) % n);
            let (j0, j1) = (2 + n + i, 2 + n + (i + 1) % n);
            tris.push([0, i1, i0]);
            tris.push([1, j0, j1]);
            tris.push([i0, i1, j1]);
            tris.push([i0, j1, j0]);
        }
        self.add_shell(verts, tris, patch);
        self
    }

    pub fn build(self) -> SurfaceMesh {
        self.mesh
    }
}

/// An inline-four engine: cylinder block and crankcase, cylinder head, valve cover, oil
/// pan, timing cover with crank pulley, bell housing, intake plenum with runners, exhaust
/// manifold with collector and down-pipe, alternator and engine mounts. Dimensions in m,
/// crankshaft along `x`. Patches: block, oil_pan, head, valve_cover, timing_cover, pulley,
/// bell_housing, intake, exhaust, alternator.
pub fn engine_block() -> SurfaceMesh {
    let mut b = MeshBuilder::default();
    let n = 24;
    b.add_box([-0.25, -0.13, -0.05], [0.25, 0.13, 0.20], "block");
    b.add_box([-0.25, -0.15, -0.15], [0.25, 0.15, -0.05], "block");
    b.add_box([-0.22, -0.12, -0.26], [0.18, 0.12, -0.15], "oil_pan");
    b.add_box([-0.25, -0.12, 0.20], [0.25, 0.12, 0.28], "head");
    b.add_box([-0.23, -0.09, 0.28], [0.23, 0.09, 0.33], "valve_cover");
    b.add_box([0.25, -0.12, -0.12], [0.29, 0.12, 0.25], "timing_cover");
    b.add_cylinder([0.29, 0.0, -0.05], [0.33, 0.0, -0.05], 0.08, n, "pulley");
    b.add_cylinder([-0.25, 0.0, -0.03], [-0.33, 0.0, -0.03], 0.17, n, "bell_housing");
    for x in [-0.18, -0.06, 0.06, 0.18] {
        b.add_cylinder([x, 0.10, 0.24], [x, 0.21, 0.24], 0.03, 12, "intake");
        b.add_cylinder([x, -0.10, 0.23], [x, -0.19, 0.23], 0.028, 12, "exhaust");
    }
    b.add_box([-0.24, 0.19, 0.17], [0.24, 0.26, 0.29], "intake");
    b.add_cylinder([-0.22, -0.20, 0.20], [0.22, -0.20, 0.20], 0.04, n, "exhaust");
    b.add_cylinder([0.21, -0.20, 0.20], [0.21, -0.20, -0.10], 0.035, n, "exhaust");
    b.add_cylinder([0.12, 0.20, 0.05], [0.26, 0.20, 0.05], 0.06, n, "alternator");
    b.add_box([0.12, 0.13, 0.0], [0.26, 0.16, 0.10], "block");
    b.add_box([0.0, 0.15, -0.10], [0.08, 0.19, 0.0], "block");
    b.add_box([0.0, -0.19, -0.10], [0.08, -0.15, 0.0], "block");
    b.build()
}

/// A gearbox housing: main casing with stiffening ribs, bearing bosses, input and output
/// shafts and a top inspection cover. Patches: casing, cover, ribs, bosses, shafts.
pub fn gearbox() -> SurfaceMesh {
    let mut b = MeshBuilder::default();
    b.add_box([-0.20, -0.14, -0.15], [0.20, 0.14, 0.12], "casing");
    b.add_box([-0.12, -0.09, 0.12], [0.12, 0.09, 0.16], "cover");
    for x in [-0.16, -0.08, 0.0, 0.08, 0.16] {
        b.add_box([x - 0.012, 0.14, -0.13], [x + 0.012, 0.18, 0.10], "ribs");
        b.add_box([x - 0.012, -0.18, -0.13], [x + 0.012, -0.14, 0.10], "ribs");
    }
    b.add_cylinder([-0.10, -0.14, 0.02], [-0.10, -0.21, 0.02], 0.065, 24, "bosses");
    b.add_cylinder([0.10, 0.14, -0.05], [0.10, 0.21, -0.05], 0.075, 24, "bosses");
    b.add_cylinder([-0.10, -0.21, 0.02], [-0.10, -0.30, 0.02], 0.025, 16, "shafts");
    b.add_cylinder([0.10, 0.21, -0.05], [0.10, 0.31, -0.05], 0.03, 16, "shafts");
    b.add_box([-0.22, -0.16, -0.19], [0.22, 0.16, -0.15], "casing");
    b.build()
}

/// Built-in meshes by name.
pub fn builtin(name: &str) -> Option<SurfaceMesh> {
    match name {
        "engine_block" => Some(engine_block()),
        "gearbox" => Some(gearbox()),
        _ => None,
    }
}
