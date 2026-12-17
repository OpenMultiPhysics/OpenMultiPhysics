//! Sequential axis-by-axis Esoteric Pull halo exchange schedule metadata.

use crate::domain::decomp::DomainGrid;
use crate::kernels::core::InteriorBox;

/// Disjoint partition of a sub-domain interior box `ibox` into thin boundary shell slabs along
/// every split axis (`split_axes[ax] == true`) and an optional strictly interior core box shrunk
/// by `margin` cells on each split axis.
///
/// Invariants:
/// - Every cell in `ibox` belongs to **exactly one** box in `shells ∪ core` (zero overlap, zero
///   missed cells).
/// - When no axis is split (`split_axes == [false; 3]`), or `margin == 0`, or any split axis has
///   interior extent `<= 2 * margin`, returns `(vec![ibox], None)` (monolithic fallback).
pub fn split_halo_and_interior(
    ibox: InteriorBox,
    split_axes: [bool; 3],
    margin: u32,
) -> (Vec<InteriorBox>, Option<InteriorBox>) {
    if margin == 0 || !split_axes.iter().any(|&s| s) {
        return (vec![ibox], None);
    }
    let min_span = margin.saturating_mul(2);
    if (split_axes[0] && ibox.inx <= min_span)
        || (split_axes[1] && ibox.iny <= min_span)
        || (split_axes[2] && ibox.inz <= min_span)
    {
        return (vec![ibox], None);
    }

    let mut shells = Vec::with_capacity(6);
    let mut rem = ibox;

    if split_axes[0] {
        shells.push(InteriorBox { inx: margin, ..rem });
        shells.push(InteriorBox { hx: rem.hx + rem.inx - margin, inx: margin, ..rem });
        rem.hx += margin;
        rem.inx -= min_span;
    }
    if split_axes[1] {
        shells.push(InteriorBox { iny: margin, ..rem });
        shells.push(InteriorBox { hy: rem.hy + rem.iny - margin, iny: margin, ..rem });
        rem.hy += margin;
        rem.iny -= min_span;
    }
    if split_axes[2] {
        shells.push(InteriorBox { inz: margin, ..rem });
        shells.push(InteriorBox { hz: rem.hz + rem.inz - margin, inz: margin, ..rem });
        rem.hz += margin;
        rem.inz -= min_span;
    }

    (shells, Some(rem))
}

/// One directed face halo copy between two neighbor sub-domains along an axis sweep.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FaceTransfer {
    /// Sender sub-domain index `0..S-1`.
    pub src_sid: usize,
    /// Receiver sub-domain index `0..S-1`.
    pub dst_sid: usize,
    /// Sweep axis: `0` = X, `1` = Y, `2` = Z.
    pub axis: u8,
    /// Neighbor offset sign of `src` relative to `dst` along `axis` (`-1` or `+1`):
    /// - `dir_sign = -1`: `src` is `dst`'s `-axis` neighbor (fills `dst`'s `-axis` halo from `src`'s `+axis` boundary).
    /// - `dir_sign = +1`: `src` is `dst`'s `+axis` neighbor (fills `dst`'s `+axis` halo from `src`'s `-axis` boundary).
    pub dir_sign: i8,
    /// Sender device slot `0..K-1`.
    pub src_device_slot: usize,
    /// Receiver device slot `0..K-1`.
    pub dst_device_slot: usize,
    /// `true` when both sub-domains live on the same device (`src_device_slot == dst_device_slot`).
    pub same_device: bool,
    /// Transfer slab dimensions `[sx, sy, sz]` (`span[axis] = halo_width`, non-`axis` dims match
    /// padded cross-section including already-exchanged prior-axis halos).
    pub span: [u32; 3],
}

impl FaceTransfer {
    /// Number of cells in this face slab (`span[0] * span[1] * span[2]`).
    #[inline]
    pub fn slab_cells(&self) -> usize {
        (self.span[0] as usize) * (self.span[1] as usize) * (self.span[2] as usize)
    }

    /// Required staging buffer size in bytes for `values_per_cell` scalars of `elem_bytes` each.
    #[inline]
    pub fn bytes_for(&self, values_per_cell: usize, elem_bytes: usize) -> usize {
        self.slab_cells() * values_per_cell * elem_bytes
    }
}

/// Ordered list of all face halo transfers along one Cartesian axis (`X`, `Y`, or `Z`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AxisSweep {
    /// Axis index (`0` = X, `1` = Y, `2` = Z).
    pub axis: u8,
    /// Deterministic transfers ordered by `(dst_sid, dir_sign)`.
    pub transfers: Vec<FaceTransfer>,
}

/// Complete three-axis sequential halo schedule (`X -> Y -> Z`) derived from a [`DomainGrid`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HaloPlan {
    pub axes: [AxisSweep; 3],
}

impl HaloPlan {
    /// Constructs the sequential `X -> Y -> Z` halo transfer plan for `grid`.
    /// Unsplit axes (`split[axis] == 1`) produce empty transfer lists.
    pub fn from_grid(grid: &DomainGrid) -> Self {
        let mut axes = [
            AxisSweep { axis: 0, transfers: Vec::new() },
            AxisSweep { axis: 1, transfers: Vec::new() },
            AxisSweep { axis: 2, transfers: Vec::new() },
        ];

        for axis in 0..3_usize {
            if grid.split[axis] <= 1 {
                continue;
            }
            let mut transfers = Vec::with_capacity(grid.subdomains.len() * 2);
            for dst in &grid.subdomains {
                for (slot_offset, dir_sign) in [(0_usize, -1_i8), (1_usize, 1_i8)] {
                    let src_sid = dst.neighbors[axis * 2 + slot_offset];
                    let src = &grid.subdomains[src_sid];
                    let mut span = dst.padded;
                    span[axis] = dst.halo[axis];
                    transfers.push(FaceTransfer {
                        src_sid,
                        dst_sid: dst.sid,
                        axis: axis as u8,
                        dir_sign,
                        src_device_slot: src.device_slot,
                        dst_device_slot: dst.device_slot,
                        same_device: src.device_slot == dst.device_slot,
                        span,
                    });
                }
            }
            axes[axis].transfers = transfers;
        }

        Self { axes }
    }

    /// Total number of directed face transfers across all axes.
    pub fn total_transfers(&self) -> usize {
        self.axes.iter().map(|a| a.transfers.len()).sum()
    }

    /// Largest single transfer staging size in bytes across all transfers.
    pub fn max_transfer_bytes(&self, values_per_cell: usize, elem_bytes: usize) -> usize {
        self.axes
            .iter()
            .flat_map(|a| a.transfers.iter())
            .map(|t| t.bytes_for(values_per_cell, elem_bytes))
            .max()
            .unwrap_or(0)
    }

    /// Largest cross-device transfer staging size in bytes (returns `0` when all sub-domains
    /// share a single device).
    pub fn max_cross_device_bytes(&self, values_per_cell: usize, elem_bytes: usize) -> usize {
        self.axes
            .iter()
            .flat_map(|a| a.transfers.iter())
            .filter(|t| !t.same_device)
            .map(|t| t.bytes_for(values_per_cell, elem_bytes))
            .max()
            .unwrap_or(0)
    }

    /// Returns `true` when at least one face transfer crosses between distinct GPU devices.
    #[inline]
    pub fn has_cross_device_transfers(&self) -> bool {
        self.axes.iter().any(|a| a.transfers.iter().any(|t| !t.same_device))
    }

    /// Returns the highest axis index (`0..3`) that has at least one scheduled transfer.
    #[inline]
    pub fn last_active_axis(&self) -> Option<usize> {
        (0..3_usize).rev().find(|&ax| !self.axes[ax].transfers.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::decomp::plan_decomposition;
    use crate::lattice::LatticeKind;

    #[test]
    fn split_2x1x1_generates_x_sweep_only() {
        let grid = plan_decomposition(16, 10, 8, LatticeKind::D3Q19, true, 1, 2, Some([2, 1, 1]), 1 << 32, 1 << 32)
            .expect("2x1x1");
        let plan = HaloPlan::from_grid(&grid);
        assert_eq!(plan.axes[0].transfers.len(), 4);
        assert!(plan.axes[1].transfers.is_empty());
        assert!(plan.axes[2].transfers.is_empty());
        assert_eq!(plan.total_transfers(), 4);

        for t in &plan.axes[0].transfers {
            assert_eq!(t.span, [1, 10, 8]);
            assert!(!t.same_device);
            assert_ne!(t.src_sid, t.dst_sid);
        }
        assert_eq!(plan.max_cross_device_bytes(5, 2), 80 * 5 * 2);
    }

    #[test]
    fn split_2x2x1_carries_x_halos_into_y_spans() {
        let grid = plan_decomposition(20, 16, 1, LatticeKind::D2Q9, false, 1, 2, Some([2, 2, 1]), 1 << 32, 1 << 32)
            .expect("2x2x1");
        let plan = HaloPlan::from_grid(&grid);
        assert_eq!(plan.axes[0].transfers.len(), 8);
        assert_eq!(plan.axes[1].transfers.len(), 8);
        assert!(plan.axes[2].transfers.is_empty());

        // Each interior is 10x8x1, padded 12x10x1.
        for t in &plan.axes[0].transfers {
            assert_eq!(t.span, [1, 10, 1]);
            // Device mapping is contiguous: (0,1)->dev 0, (2,3)->dev 1, so X-neighbors share a device.
            assert!(t.same_device);
        }
        for t in &plan.axes[1].transfers {
            assert_eq!(t.span, [12, 1, 1]);
            // Y-neighbors cross between dev 0 and dev 1.
            assert!(!t.same_device);
        }
    }

    #[test]
    fn split_2x2x2_covers_all_three_axes_and_spans() {
        let grid = plan_decomposition(16, 12, 8, LatticeKind::D3Q19, true, 2, 4, Some([2, 2, 2]), 1 << 32, 1 << 32)
            .expect("2x2x2");
        let plan = HaloPlan::from_grid(&grid);
        assert_eq!(plan.axes[0].transfers.len(), 16);
        assert_eq!(plan.axes[1].transfers.len(), 16);
        assert_eq!(plan.axes[2].transfers.len(), 16);
        assert_eq!(plan.total_transfers(), 48);

        // Interiors are 8x6x4, halo=2 -> padded 12x10x8.
        for t in &plan.axes[0].transfers {
            assert_eq!(t.span, [2, 10, 8]);
        }
        for t in &plan.axes[1].transfers {
            assert_eq!(t.span, [12, 2, 8]);
        }
        for t in &plan.axes[2].transfers {
            assert_eq!(t.span, [12, 10, 2]);
        }
        assert!(plan.has_cross_device_transfers());
        assert_eq!(plan.last_active_axis(), Some(2));
    }

    fn verify_exact_partition(ibox: InteriorBox, split_axes: [bool; 3], margin: u32) {
        let (shells, core) = split_halo_and_interior(ibox, split_axes, margin);
        let nx = (ibox.hx + ibox.inx) as usize;
        let ny = (ibox.hy + ibox.iny) as usize;
        let nz = (ibox.hz + ibox.inz) as usize;
        let mut counts = vec![0u8; nx * ny * nz];

        let mut mark = |b: InteriorBox| {
            for z in b.hz..(b.hz + b.inz) {
                for y in b.hy..(b.hy + b.iny) {
                    for x in b.hx..(b.hx + b.inx) {
                        let idx = ((z as usize) * ny + (y as usize)) * nx + (x as usize);
                        counts[idx] += 1;
                    }
                }
            }
        };
        for &s in &shells {
            mark(s);
        }
        if let Some(c) = core {
            mark(c);
        }

        // Every cell inside `ibox` must be visited exactly once; outside `ibox` zero times.
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let idx = (z * ny + y) * nx + x;
                    let inside = x >= (ibox.hx as usize)
                        && x < ((ibox.hx + ibox.inx) as usize)
                        && y >= (ibox.hy as usize)
                        && y < ((ibox.hy + ibox.iny) as usize)
                        && z >= (ibox.hz as usize)
                        && z < ((ibox.hz + ibox.inz) as usize);
                    let expected = u8::from(inside);
                    assert_eq!(
                        counts[idx], expected,
                        "partition mismatch at ({x},{y},{z}) for split={split_axes:?} margin={margin}"
                    );
                }
            }
        }

        // When core exists, verify every split boundary face cell is exclusively in `shells`.
        if let Some(c) = core {
            for ax in 0..3 {
                if split_axes[ax] {
                    let (ch, cin, ih, iin) = match ax {
                        0 => (c.hx, c.inx, ibox.hx, ibox.inx),
                        1 => (c.hy, c.iny, ibox.hy, ibox.iny),
                        _ => (c.hz, c.inz, ibox.hz, ibox.inz),
                    };
                    assert_eq!(ch, ih + margin);
                    assert_eq!(cin, iin - 2 * margin);
                }
            }
        }
    }

    #[test]
    fn halo_interior_split_is_exact_disjoint_partition() {
        let ibox_3d = InteriorBox { hx: 1, hy: 1, hz: 1, inx: 10, iny: 8, inz: 6 };
        // Single-GPU / unsplit pass-through
        let (shells0, core0) = split_halo_and_interior(ibox_3d, [false, false, false], 1);
        assert_eq!(shells0, vec![ibox_3d]);
        assert_eq!(core0, None);

        // 1D, 2D, and 3D splits
        verify_exact_partition(ibox_3d, [true, false, false], 1);
        verify_exact_partition(ibox_3d, [false, true, false], 1);
        verify_exact_partition(ibox_3d, [true, true, false], 1);
        verify_exact_partition(ibox_3d, [true, true, true], 1);
        verify_exact_partition(ibox_3d, [true, true, true], 2);

        // 2D domain (inz = 1) split along X and Y
        let ibox_2d = InteriorBox { hx: 2, hy: 2, hz: 0, inx: 12, iny: 9, inz: 1 };
        verify_exact_partition(ibox_2d, [true, true, false], 1);

        // Too-thin interior along split axis falls back cleanly to monolithic box
        let thin = InteriorBox { hx: 1, hy: 0, hz: 0, inx: 2, iny: 8, inz: 1 };
        let (s_thin, c_thin) = split_halo_and_interior(thin, [true, false, false], 1);
        assert_eq!(s_thin, vec![thin]);
        assert_eq!(c_thin, None);
    }
}
