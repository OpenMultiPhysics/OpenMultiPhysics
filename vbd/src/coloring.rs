//! Greedy vertex graph coloring over element cliques for atomic-free parallel VBD passes.
//!
//! Every vertex pair sharing an element stencil (stretch edge, cloth dihedral hinge,
//! tetrahedral element, or cable/rod bending triplet) receives distinct colors so all
//! vertices within one color class can be updated simultaneously without data races.

use crate::constraints::{DihedralBend, RodBend, StretchEdge, TetElement};

/// Partition of mesh vertices into independent color classes.
#[derive(Clone, Debug)]
pub struct Coloring {
    /// Assigned color index `[0..num_colors)` per vertex.
    pub colors: Vec<u32>,
    /// Total number of distinct colors.
    pub num_colors: usize,
    /// Contiguous vertex indices grouped by color (`len == num_verts`).
    pub color_verts: Vec<u32>,
    /// CSR offsets into `color_verts` (`len == num_colors + 1`).
    pub color_offsets: Vec<u32>,
}

/// Computes a greedy largest-degree-first vertex graph coloring over all active constraints.
pub fn build_coloring(
    num_verts: usize,
    edges: &[StretchEdge],
    bends: &[DihedralBend],
    tets: &[TetElement],
    rods: &[RodBend],
) -> Coloring {
    if num_verts == 0 {
        return Coloring {
            colors: Vec::new(),
            num_colors: 0,
            color_verts: Vec::new(),
            color_offsets: vec![0],
        };
    }

    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); num_verts];

    let mut add_clique = |verts: &[u32]| {
        for i in 0..verts.len() {
            let u = verts[i] as usize;
            for j in (i + 1)..verts.len() {
                let v = verts[j] as usize;
                if u != v {
                    adj[u].push(v as u32);
                    adj[v].push(u as u32);
                }
            }
        }
    };

    for e in edges {
        add_clique(&[e.a, e.b]);
    }
    for b in bends {
        add_clique(&[b.v0, b.v1, b.v2, b.v3]);
    }
    for t in tets {
        add_clique(&t.v);
    }
    for r in rods {
        add_clique(&r.v);
    }

    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }

    // Welsh-Powell ordering: descending vertex degree, tie-break by vertex index.
    let mut order: Vec<usize> = (0..num_verts).collect();
    order.sort_unstable_by(|&a, &b| adj[b].len().cmp(&adj[a].len()).then_with(|| a.cmp(&b)));

    let mut colors = vec![u32::MAX; num_verts];
    let mut used_stamp = vec![0u32; num_verts + 1];
    let mut stamp: u32 = 0;
    let mut max_color = 0usize;

    for &v in &order {
        stamp += 1;
        let mut max_nb_color = 0usize;
        for &nb in &adj[v] {
            let c = colors[nb as usize];
            if c != u32::MAX {
                let cu = c as usize;
                if cu < used_stamp.len() {
                    used_stamp[cu] = stamp;
                }
                max_nb_color = max_nb_color.max(cu + 1);
            }
        }
        let mut chosen = 0usize;
        while chosen < used_stamp.len() && used_stamp[chosen] == stamp {
            chosen += 1;
        }
        if chosen >= used_stamp.len() {
            used_stamp.resize(chosen + 16, 0);
        }
        colors[v] = chosen as u32;
        max_color = max_color.max(chosen + 1);
    }

    let num_colors = max_color;
    let mut counts = vec![0u32; num_colors];
    for &c in &colors {
        counts[c as usize] += 1;
    }

    let mut color_offsets = Vec::with_capacity(num_colors + 1);
    let mut acc = 0u32;
    color_offsets.push(0);
    for cnt in counts {
        acc += cnt;
        color_offsets.push(acc);
    }

    let mut cursor = color_offsets[..num_colors].to_vec();
    let mut color_verts = vec![0u32; num_verts];
    for (v, &c) in colors.iter().enumerate() {
        let pos = cursor[c as usize] as usize;
        color_verts[pos] = v as u32;
        cursor[c as usize] += 1;
    }

    Coloring {
        colors,
        num_colors,
        color_verts,
        color_offsets,
    }
}

/// Verifies that no two distinct vertices in any constraint element share the same color.
pub fn verify_coloring(
    coloring: &Coloring,
    edges: &[StretchEdge],
    bends: &[DihedralBend],
    tets: &[TetElement],
    rods: &[RodBend],
) -> Result<(), String> {
    let check = |kind: &str, verts: &[u32]| -> Result<(), String> {
        for i in 0..verts.len() {
            let u = verts[i] as usize;
            for j in (i + 1)..verts.len() {
                let v = verts[j] as usize;
                if u != v && coloring.colors[u] == coloring.colors[v] {
                    return Err(format!(
                        "{kind} vertices {u} and {v} share color {}",
                        coloring.colors[u]
                    ));
                }
            }
        }
        Ok(())
    };

    for e in edges {
        check("edge", &[e.a, e.b])?;
    }
    for b in bends {
        check("dihedral_bend", &[b.v0, b.v1, b.v2, b.v3])?;
    }
    for t in tets {
        check("tet", &t.v)?;
    }
    for r in rods {
        check("rod_bend", &r.v)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constraints::{BodyKind, PinMode, VbdConfig, VbdProblem};

    #[test]
    fn graph_coloring_is_independent_for_all_body_kinds() {
        let configs = [
            VbdConfig {
                kind: BodyKind::Cloth,
                dims: [1.0, 1.0, 0.002],
                pos: [0.0, 0.0, 1.0],
                nx: 8,
                ny: 8,
                nz: 1,
                rho: 400.0,
                young: 1.0e5,
                nu: 0.3,
                bending: 1.0e-3,
                damping: 1.0e-3,
                substeps: 4,
                iterations: 10,
                pin_mode: PinMode::TwoCorners,
                friction: 0.3,
                floor_z: 0.0,
                self_collision: false,
                contact_thickness: 0.008,
            },
            VbdConfig {
                kind: BodyKind::SoftTet,
                dims: [0.3, 0.3, 0.3],
                pos: [0.0, 0.0, 0.5],
                nx: 4,
                ny: 4,
                nz: 4,
                rho: 1000.0,
                young: 5.0e4,
                nu: 0.35,
                bending: 0.0,
                damping: 1.0e-3,
                substeps: 4,
                iterations: 10,
                pin_mode: PinMode::None,
                friction: 0.3,
                floor_z: 0.0,
                self_collision: false,
                contact_thickness: 0.008,
            },
            VbdConfig {
                kind: BodyKind::CableRod,
                dims: [1.2, 0.02, 0.02],
                pos: [0.0, 0.0, 1.0],
                nx: 16,
                ny: 1,
                nz: 1,
                rho: 1200.0,
                young: 1.0e6,
                nu: 0.3,
                bending: 0.02,
                damping: 1.0e-3,
                substeps: 4,
                iterations: 10,
                pin_mode: PinMode::BothEnds,
                friction: 0.2,
                floor_z: 0.0,
                self_collision: true,
                contact_thickness: 0.008,
            },
        ];

        for cfg in &configs {
            let prob = VbdProblem::from_config(cfg).expect("valid config");
            verify_coloring(
                &prob.coloring,
                &prob.edges,
                &prob.bends,
                &prob.tets,
                &prob.rods,
            )
            .expect("coloring must have zero same-color neighbors");
            assert!(prob.coloring.num_colors >= 2);
            assert_eq!(prob.coloring.color_verts.len(), prob.num_verts());
        }
    }
}
