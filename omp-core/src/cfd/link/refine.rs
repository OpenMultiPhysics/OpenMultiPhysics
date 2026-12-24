//! Grid refinement of a `cfd_domain` (`LEVEL` of `omp-lbm`): which parts of the domain get a box that runs at
//! half the cell size and half the time step, and the one box that is sent to the helper.
//!
//! The helper takes one refinement box per lattice, aligned to whole base cells (the 2D box spans `z = 0 .. 1`). It
//! wants every cell within 3 cells of the box to be plain fluid; the layer of cells next to a wall, far-field, inlet
//! or outlet face is flagged, so a box keeps 4 cells from a closed face (3 from a periodic one, whose faces carry no
//! flags). A helper that announces objects on levels simulates static objects that lie wholly inside the box, 3 cells
//! from its faces (it refuses a solid that the box cuts or that lies in the 3-cell band around it); an older helper
//! keeps every solid, inlet and wall cell 3 cells away from the box, so a box cannot hold an object. From the third
//! level on, objects on a level may also move and turn there. From the fourth level on the box of one object may
//! follow it (`plan_following`: the helper shifts it by whole cells), and then needs no room for the travel; otherwise
//! the box does not follow: it has to hold the volume an object sweeps (`Sweep`), and an object that comes within 3
//! cells of a face of the box switches the refinement off. This module decides from the geometry only; the model
//! features that the helper refuses a level for (heat transfer, free surface, ...) are checked by the caller.
//!
//! Rules, all in base-lattice cells with `D` the number of lattice dimensions:
//! * An object (body, rotor) asks for a box when its own `refine` choice is "Refine", or when it is "Domain
//!   setting" and the object spans fewer than `refine_target` cells (smallest extent of its bounding box; rotor:
//!   the diameter).
//! * The box of an object is its bounding box grown on every side by `max(refine_margin · size, 4)` cells. For an
//!   object that may move or turn, with a helper that moves objects on a level, the bounding box is the volume the
//!   object sweeps (its start pose, the sphere it can turn in or the cylinder of revolution of a rotor, and the travel
//!   it may have from its start in every direction).
//! * A probe asks for a box only with "Refine": a cube about the probe point with half-width
//!   `max(refine_margin · refine_target / 2, 4)` cells.
//! * Boxes are cut to whole cells and clipped to the face margin inside the domain faces; a box that no longer
//!   holds its object or probe is dropped.
//! * One box per lattice: the boxes are merged into their bounding box. A solid that the box cuts or that lies in its
//!   band is held by growing the box (3 cells to spare, within the face margin); while the box needs more fine cells
//!   (`2^D` per base cell) than `refine_budget` times the base lattice or a solid cannot be held, the largest
//!   remaining box is dropped (one note each). A budget of 0 sends no box.

/// Base cells of plain fluid the helper wants around a box (also the clearance of an object from the box).
pub(super) const MIN_CELLS: f64 = 3.0;
/// Base cells between an object and the faces of its box: the helper's 3, and one more for the voxel footprint of the
/// solid, which reaches about a cell beyond its bounding box.
const OBJECT_CLEARANCE: f64 = MIN_CELLS + 1.0;
/// Smallest half-width of the box of a probe [cells].
const PROBE_MIN_HALF: f64 = 4.0;

/// The `refine` choice of an object or probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RefineChoice {
    Domain,
    Refine,
    Off,
}

impl RefineChoice {
    pub(super) fn parse(s: &str) -> Self {
        use crate::cfd::defs::REFINE_MODES;
        if s == REFINE_MODES[1] {
            Self::Refine
        } else if s == REFINE_MODES[2] {
            Self::Off
        } else {
            Self::Domain
        }
    }
}

/// What asks for a box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CandKind {
    /// Body, rotor or inlet: the box surrounds the object.
    Object,
    /// Point probe.
    Probe,
}

/// A component that may get a box. Coordinates are base-lattice cells from the lattice origin.
#[derive(Clone, Debug)]
pub(super) struct RefineCand {
    pub(super) name: String,
    pub(super) kind: CandKind,
    pub(super) choice: RefineChoice,
    pub(super) lo: [f64; 3],
    pub(super) hi: [f64; 3],
    /// size of the object in cells that is compared with the target and sets the margin
    pub(super) size: f64,
    /// the volume the object sweeps when it may move or turn (base cells); used with a helper that moves objects on a
    /// level, else `lo` / `hi` (its start pose) hold
    pub(super) swept: Option<([f64; 3], [f64; 3])>,
    /// the volume the object sweeps without any travel (base cells): set when it may translate away from its start with
    /// an automatic travel, so that a level that follows it needs no room for the travel
    pub(super) follow: Option<([f64; 3], [f64; 3])>,
}

impl RefineCand {
    /// Bounding box the box must hold with this helper.
    fn extent(&self, level: u32) -> ([f64; 3], [f64; 3]) {
        match self.swept {
            Some(sw) if level >= 3 => sw,
            _ => (self.lo, self.hi),
        }
    }
}

/// A voxelized solid (bounding box in base cells).
#[derive(Clone, Debug)]
pub(super) struct SolidBox {
    pub(super) name: String,
    pub(super) lo: [f64; 3],
    pub(super) hi: [f64; 3],
    /// the volume the solid sweeps when it may move or turn (see `RefineCand::swept`)
    pub(super) swept: Option<([f64; 3], [f64; 3])>,
}

impl SolidBox {
    fn extent(&self, level: u32) -> ([f64; 3], [f64; 3]) {
        match self.swept {
            Some(sw) if level >= 3 => sw,
            _ => (self.lo, self.hi),
        }
    }
}

/// How an object moves: the volume it can sweep, in base cells from the lattice origin.
#[derive(Clone, Copy, Debug)]
pub(super) enum Sweep {
    /// It may translate and turn about the point `centre` (the reference point of the body it follows): the sphere of
    /// `radius` (the distance of the object's origin from `centre` plus its reach from the origin). In 2D the circle.
    Sphere { centre: [f64; 3], radius: f64 },
    /// It turns about one axis only, through `centre` along the unit vector `axis` (a rotor on a fixed mount): a solid of
    /// revolution with the shape's range `z` along the axis from the centre and its largest distance `rho` from it.
    Revolution { centre: [f64; 3], axis: [f64; 3], z: (f64, f64), rho: f64 },
}

/// The bounding box of the volume swept by `sweep` when the object may also move `travel` cells away from its start in
/// every direction, on the first `nd` axes (a 2D box spans `z = 0 .. 1`).
///
/// A solid of revolution about the unit axis `a` with axial range `[z0, z1]` and radius `rho` reaches, along the axis
/// `e_k` of the lattice, from `min(a_k z0, a_k z1) - rho sqrt(1 - a_k^2)` to `max(a_k z0, a_k z1) + rho sqrt(1 - a_k^2)`.
pub(super) fn swept_box(sweep: &Sweep, travel: f64, nd: usize) -> ([f64; 3], [f64; 3]) {
    let (mut lo, mut hi) = ([0.0; 3], [1.0; 3]);
    for k in 0..nd {
        let (a, b) = match *sweep {
            Sweep::Sphere { centre, radius } => (centre[k] - radius, centre[k] + radius),
            Sweep::Revolution { centre, axis, z, rho } => {
                let s = (1.0 - axis[k] * axis[k]).max(0.0).sqrt();
                let (p, q) = (axis[k] * z.0, axis[k] * z.1);
                (centre[k] + p.min(q) - rho * s, centre[k] + p.max(q) + rho * s)
            }
        };
        lo[k] = a - travel;
        hi[k] = b + travel;
    }
    (lo, hi)
}

/// Settings of the domain and the helper.
#[derive(Clone, Copy, Debug)]
pub(super) struct RefineSettings {
    pub(super) target: f64,
    pub(super) margin: f64,
    pub(super) budget: f64,
    /// protocol level of the helper (`level=N` of HELLO): 0 none, 1 keeps objects out of the box, from 2 static objects
    /// stand inside it, from 3 they may move and turn there
    pub(super) level: u32,
    /// base cells between a box and the lattice faces per axis: 4 on closed faces (their cell layer is flagged), 3 on a
    /// periodic axis
    pub(super) face: [f64; 3],
    pub(super) n: [usize; 3],
    pub(super) dim3: bool,
}

/// The box to send and why there is none.
#[derive(Clone, Debug, Default)]
pub(super) struct RefinePlan {
    /// `[x0, y0, z0]`, `[x1, y1, z1]` in base cells (half-open)
    pub(super) bx: Option<([u32; 3], [u32; 3])>,
    /// fine cells of the box
    pub(super) fine_cells: u64,
    /// components whose box is in it
    pub(super) used: Vec<String>,
    /// one line per box that was dropped
    pub(super) notes: Vec<String>,
    /// number of components that asked for a box (an object below the target, a component set to "Refine")
    pub(super) asked: usize,
    /// why no box is sent although something asked (empty with a box)
    pub(super) reason: String,
}

/// The `N` of `level=N` in the HELLO line (0: no refinement).
pub(super) fn hello_level(ver: &str) -> u32 {
    ver.split_whitespace()
        .find_map(|t| t.strip_prefix("level="))
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(0)
}

type Box3 = ([u32; 3], [u32; 3]);

fn axes(s: &RefineSettings) -> usize {
    if s.dim3 { 3 } else { 2 }
}

fn volume(b: &Box3, s: &RefineSettings) -> u64 {
    (0..axes(s)).map(|a| (b.1[a] - b.0[a]) as u64).product()
}

fn fine_cells(b: &Box3, s: &RefineSettings) -> u64 {
    volume(b, s) << axes(s)
}

/// The box of a candidate: grown, cut to whole cells and clipped; `None` when it does not hold the candidate.
fn cand_box(c: &RefineCand, s: &RefineSettings) -> Result<Box3, String> {
    let grow = match c.kind {
        CandKind::Probe => (0.5 * s.margin * s.target).max(PROBE_MIN_HALF),
        CandKind::Object => (s.margin * c.size).max(OBJECT_CLEARANCE),
    };
    let (elo, ehi) = c.extent(s.level);
    let (mut lo, mut hi) = ([0u32; 3], [1u32; 3]);
    for a in 0..axes(s) {
        let n = s.n[a] as f64;
        let l = (elo[a] - grow).floor().max(s.face[a]);
        let h = (ehi[a] + grow).ceil().min(n - s.face[a]);
        if h - l < 2.0 {
            return Err(format!("{}: the box would be thinner than 2 cells on axis {a} (too close to a domain face)", c.name));
        }
        // the clipped box must still hold the component (a probe, or the object with the helper's margin of cells)
        let need = if c.kind == CandKind::Probe { 0.0 } else { OBJECT_CLEARANCE };
        if l > elo[a].floor() - need || h < ehi[a].ceil() + need {
            return Err(format!(
                "{}: it lies closer than {} cells to a domain face on axis {a}, so its box does not hold it",
                c.name, need + s.face[a]
            ));
        }
        lo[a] = l as u32;
        hi[a] = h as u32;
    }
    Ok((lo, hi))
}

fn bounding(boxes: &[Box3], s: &RefineSettings) -> Box3 {
    let (mut lo, mut hi) = ([0u32; 3], [1u32; 3]);
    for a in 0..axes(s) {
        lo[a] = boxes.iter().map(|b| b.0[a]).min().unwrap_or(0);
        hi[a] = boxes.iter().map(|b| b.1[a]).max().unwrap_or(1);
    }
    (lo, hi)
}

/// The cells of a solid: its bounding box (the volume it sweeps with a helper that moves objects on a level), one cell
/// larger on every side (the voxel footprint).
fn footprint(sd: &SolidBox, level: u32) -> ([f64; 3], [f64; 3]) {
    let (lo, hi) = sd.extent(level);
    (lo.map(|v| v - 1.0), hi.map(|v| v + 1.0))
}

/// Whether the solid is a problem for the box. The helper wants every cell within 3 cells of the box (inside and
/// outside its faces) to be plain fluid, except the cells of objects that lie inside the box with 3 cells to spare.
/// With a helper that cannot hold objects any solid within 3 cells of the box is a problem; otherwise a solid that is
/// not wholly inside (3 cells from the faces) is one when it touches the band of 3 cells around the box.
fn collides(b: &Box3, sd: &SolidBox, s: &RefineSettings) -> bool {
    let k = axes(s);
    let (slo, shi) = footprint(sd, s.level);
    let overlaps = |g: f64| (0..k).all(|a| slo[a] < b.1[a] as f64 + g && shi[a] > b.0[a] as f64 - g);
    if s.level < 2 {
        overlaps(MIN_CELLS)
    } else {
        let inside = (0..k).all(|a| slo[a] >= b.0[a] as f64 + MIN_CELLS && shi[a] <= b.1[a] as f64 - MIN_CELLS);
        overlaps(MIN_CELLS) && !inside
    }
}

/// The box `b` grown so that it holds the solid with 3 cells to spare; `None` when that reaches into the face margin of
/// the lattice.
fn grown_to_hold(b: &Box3, sd: &SolidBox, s: &RefineSettings) -> Option<Box3> {
    let (slo, shi) = footprint(sd, s.level);
    let (mut lo, mut hi) = (b.0, b.1);
    for a in 0..axes(s) {
        let l = (slo[a].floor() - MIN_CELLS).min(lo[a] as f64);
        let h = (shi[a].ceil() + MIN_CELLS).max(hi[a] as f64);
        if l < s.face[a] || h > s.n[a] as f64 - s.face[a] {
            return None;
        }
        lo[a] = l as u32;
        hi[a] = h as u32;
    }
    Some((lo, hi))
}

/// Chooses the box for the candidates `cands` among the solids `solids` (every voxelized solid of the domain).
pub(super) fn plan_refinement(cands: &[RefineCand], solids: &[SolidBox], s: &RefineSettings) -> RefinePlan {
    let mut plan = RefinePlan::default();
    let mut members: Vec<(String, Box3)> = vec![];
    let mut asked = 0usize;
    let mut held_back: Vec<&str> = vec![];
    for c in cands.iter().filter(|c| c.choice != RefineChoice::Off) {
        let wants = match c.kind {
            CandKind::Probe => c.choice == RefineChoice::Refine,
            CandKind::Object => c.choice == RefineChoice::Refine || c.size < s.target,
        };
        if !wants {
            continue;
        }
        asked += 1;
        if s.level == 0 {
            continue;
        }
        if c.kind == CandKind::Object && s.level < 2 {
            held_back.push(&c.name);
            continue;
        }
        match cand_box(c, s) {
            Ok(b) => members.push((c.name.clone(), b)),
            Err(e) => plan.notes.push(format!("no refinement box: {e}")),
        }
    }
    if !held_back.is_empty() {
        plan.notes.push(format!(
            "no refinement box around {}: this omp-lbm keeps objects out of a box (it refines around probes only)",
            held_back.join(", ")
        ));
    }
    plan.asked = asked;
    let budget_cells = s.budget * (s.n[0] * s.n[1] * s.n[2]) as f64;
    let mut last_drop = String::new();
    while !members.is_empty() {
        let mut bb = bounding(&members.iter().map(|m| m.1).collect::<Vec<_>>(), s);
        let mut hit = solids.iter().find(|sd| collides(&bb, sd, s));
        // a solid that the box cuts or that lies in its band: let the box hold it (levels that hold objects), one
        // solid after the other
        let mut grew: Vec<String> = vec![];
        while let Some(sd) = hit {
            if s.level < 2 || grew.len() > solids.len() {
                break;
            }
            let Some(nb) = grown_to_hold(&bb, sd, s) else { break };
            grew.push(format!("the refinement box grows to hold {} with 3 cells to spare", sd.name));
            bb = nb;
            hit = solids.iter().find(|sd| collides(&bb, sd, s));
        }
        let fine = fine_cells(&bb, s);
        if hit.is_none() && fine as f64 <= budget_cells {
            plan.bx = Some(bb);
            plan.notes.extend(grew);
            plan.fine_cells = fine;
            plan.used = members.iter().map(|m| m.0.clone()).collect();
            return plan;
        }
        // drop the largest box
        let (k, _) = members.iter().enumerate().max_by_key(|(_, m)| volume(&m.1, s)).expect("members is not empty");
        let (name, _) = members.remove(k);
        let why = match hit {
            Some(sd) if s.level < 2 => {
                format!("{} lies within 3 cells of the box, and this omp-lbm keeps objects out of it", sd.name)
            }
            Some(sd) => format!("{} would have to be held by the box, which then reaches into the margin to a lattice face", sd.name),
            None => format!(
                "the boxes need {fine} fine cells, above the budget of {} (refinement budget × {} base cells)",
                budget_cells.floor(),
                s.n[0] * s.n[1] * s.n[2]
            ),
        };
        plan.notes.push(format!("the refinement box of {name} is dropped: {why}"));
        last_drop = why;
    }
    plan.reason = if asked == 0 {
        String::new()
    } else if s.level == 0 {
        "this omp-lbm has no grid refinement".to_string()
    } else if last_drop.is_empty() && !held_back.is_empty() && plan.notes.len() == 1 {
        "this omp-lbm keeps objects out of a box (it refines around probes only)".to_string()
    } else {
        "every requested box was dropped (see the notes above)".to_string()
    };
    plan
}

/// Whether a candidate asks for a box.
fn asks(c: &RefineCand, s: &RefineSettings) -> bool {
    c.choice != RefineChoice::Off
        && match c.kind {
            CandKind::Probe => c.choice == RefineChoice::Refine,
            CandKind::Object => c.choice == RefineChoice::Refine || c.size < s.target,
        }
}

/// The box of a level that follows one object (`LEVEL FOLLOW` of a helper with `level=4`): the box holds the volume
/// the object sweeps by turning, with the usual margin and clearances, and needs no room for a travel, because the
/// helper shifts it by whole cells with the object. The object of the following level must be the only one in it.
///
/// `Err` holds the reason when the box cannot follow, in one line, and is empty when no object that may translate asks
/// for a box with an automatic travel (nothing to follow); the caller then plans a fixed box with `plan_refinement`.
/// The box follows when
/// * the helper moves levels (`level >= 4`),
/// * exactly one component asks for a box, an object with a `follow` extent (a probe asking too makes it a shared
///   box, which cannot follow),
/// * no other solid lies in the box or within 3 cells of it (also not by the volume it sweeps), and
/// * the box needs no more fine cells than the budget.
pub(super) fn plan_following(cands: &[RefineCand], solids: &[SolidBox], s: &RefineSettings) -> Result<RefinePlan, String> {
    let askers: Vec<&RefineCand> = cands.iter().filter(|c| asks(c, s)).collect();
    if !askers.iter().any(|c| c.follow.is_some()) {
        return Err(String::new());
    }
    let obj = askers.iter().find(|c| c.follow.is_some()).expect("one asker follows");
    if s.level < 4 {
        return Err("this omp-lbm cannot move a level (it holds the volume the object may travel through instead)".into());
    }
    if let Some(other) = askers.iter().find(|c| c.name != obj.name) {
        return Err(format!("{} asks for a box too, and one box cannot follow two components", other.name));
    }
    let moving = RefineCand { swept: obj.follow, ..(*obj).clone() };
    let b = cand_box(&moving, s)?;
    if let Some(sd) = solids.iter().filter(|sd| sd.name != obj.name).find(|sd| {
        let (slo, shi) = footprint(sd, s.level);
        (0..axes(s)).all(|a| slo[a] < b.1[a] as f64 + MIN_CELLS && shi[a] > b.0[a] as f64 - MIN_CELLS)
    }) {
        return Err(format!("{} lies in the box or within 3 cells of it, and a following box holds only its own object", sd.name));
    }
    let fine = fine_cells(&b, s);
    let budget_cells = s.budget * (s.n[0] * s.n[1] * s.n[2]) as f64;
    if fine as f64 > budget_cells {
        return Err(format!("the box needs {fine} fine cells, above the budget of {}", budget_cells.floor()));
    }
    Ok(RefinePlan { bx: Some(b), fine_cells: fine, used: vec![obj.name.clone()], notes: vec![], asked: 1, reason: String::new() })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st(level: u32) -> RefineSettings {
        RefineSettings { target: 40.0, margin: 0.5, budget: 2.0, level, face: [4.0, 4.0, 0.0], n: [160, 80, 1], dim3: false }
    }

    fn body(name: &str, lo: [f64; 3], hi: [f64; 3], choice: RefineChoice) -> RefineCand {
        let size = (hi[0] - lo[0]).min(hi[1] - lo[1]);
        RefineCand { name: name.into(), kind: CandKind::Object, choice, lo, hi, size, swept: None, follow: None }
    }

    #[test]
    fn hello_level_is_read_from_the_flag() {
        assert_eq!(hello_level("proto=3 probe=2 level=1"), 1);
        assert_eq!(hello_level("proto=3 level=3 ibb=2"), 3);
        assert_eq!(hello_level("proto=3 ibb=2"), 0);
        assert_eq!(hello_level("proto=3 sublevel=2"), 0);
    }

    #[test]
    fn small_object_gets_a_grown_box_from_a_later_level() {
        // 10 cells across (< 40): margin = max(0.5 * 10, 4) = 5 cells
        let c = body("Cyl", [60.0, 35.0, 0.0], [70.0, 45.0, 1.0], RefineChoice::Domain);
        let p = plan_refinement(&[c.clone()], &[], &st(2));
        assert_eq!(p.bx, Some(([55, 30, 0], [75, 50, 1])));
        assert_eq!(p.fine_cells, 20 * 20 * 4);
        assert_eq!(p.used, vec!["Cyl".to_string()]);
        // an object spanning the target needs none; "No refinement" never gets one; "Refine" forces it
        let big = body("Big", [20.0, 10.0, 0.0], [80.0, 60.0, 1.0], RefineChoice::Domain);
        assert!(plan_refinement(&[big.clone()], &[], &st(2)).bx.is_none());
        let off = body("Off", [60.0, 35.0, 0.0], [70.0, 45.0, 1.0], RefineChoice::Off);
        assert!(plan_refinement(&[off], &[], &st(2)).bx.is_none());
        let forced = RefineCand { choice: RefineChoice::Refine, ..big };
        let mut wide = st(2);
        wide.budget = 5.0;
        assert!(plan_refinement(&[forced], &[], &wide).bx.is_some());
    }

    #[test]
    fn first_level_sends_no_box_around_an_object_but_around_a_free_probe() {
        let c = body("Cyl", [60.0, 35.0, 0.0], [70.0, 45.0, 1.0], RefineChoice::Domain);
        let solid = SolidBox { name: "Cyl".into(), lo: c.lo, hi: c.hi, swept: None };
        let probe = RefineCand {
            name: "P".into(),
            kind: CandKind::Probe,
            choice: RefineChoice::Refine,
            lo: [120.5, 20.5, 0.5],
            hi: [120.5, 20.5, 0.5],
            size: 0.0,
            swept: None,
            follow: None,
        };
        let p = plan_refinement(&[c.clone(), probe.clone()], &[solid.clone()], &st(1));
        // probe half-width max(0.5 * 40 / 2, 4) = 10
        assert_eq!(p.bx, Some(([110, 10, 0], [131, 31, 1])));
        assert!(p.notes.iter().any(|n| n.contains("Cyl") && n.contains("keeps objects out")), "{:?}", p.notes);
        // the object alone: no box and a reason
        let q = plan_refinement(&[c], &[solid], &st(1));
        assert!(q.bx.is_none() && !q.reason.is_empty());
    }

    #[test]
    fn probe_box_near_a_solid_is_dropped_in_the_first_level() {
        let solid = SolidBox { name: "Wall block".into(), lo: [100.0, 15.0, 0.0], hi: [112.0, 25.0, 1.0], swept: None };
        let probe = RefineCand {
            name: "P".into(),
            kind: CandKind::Probe,
            choice: RefineChoice::Refine,
            lo: [120.5, 20.5, 0.5],
            hi: [120.5, 20.5, 0.5],
            size: 0.0,
            swept: None,
            follow: None,
        };
        let p = plan_refinement(&[probe], &[solid], &st(1));
        assert!(p.bx.is_none());
        assert!(p.notes.iter().any(|n| n.contains("Wall block")), "{:?}", p.notes);
    }

    #[test]
    fn boxes_are_clipped_and_the_budget_drops_the_largest_first() {
        // near the left face: clipped to 4 cells inside; the object must still be held with its clearance
        let near = body("Near", [4.0, 35.0, 0.0], [14.0, 45.0, 1.0], RefineChoice::Domain);
        assert!(plan_refinement(&[near], &[], &st(2)).bx.is_none());
        // two far apart objects: the bounding box is above the budget (1 * 12800 base cells), the larger box goes
        let a = body("A", [20.0, 20.0, 0.0], [40.0, 40.0, 1.0], RefineChoice::Domain);
        let b = body("B", [120.0, 50.0, 0.0], [126.0, 56.0, 1.0], RefineChoice::Domain);
        let mut s = st(2);
        s.budget = 1.0;
        let p = plan_refinement(&[a, b], &[], &s);
        assert_eq!(p.used, vec!["B".to_string()]);
        assert!(p.notes.iter().any(|n| n.contains("A is dropped") && n.contains("budget")), "{:?}", p.notes);
        assert!(p.fine_cells as f64 <= 1.0 * 160.0 * 80.0);
    }

    #[test]
    fn box_grows_to_hold_a_solid_it_cuts_or_that_lies_in_its_band() {
        let c = body("Cyl", [60.0, 35.0, 0.0], [70.0, 45.0, 1.0], RefineChoice::Domain);
        let own = SolidBox { name: "Cyl".into(), lo: c.lo, hi: c.hi, swept: None };
        // the box of Cyl is 55..75 x 30..50; a rod that it cuts through is held with 3 cells to spare
        let rod = SolidBox { name: "Rod".into(), lo: [72.0, 20.0, 0.0], hi: [90.0, 40.0, 1.0], swept: None };
        let p = plan_refinement(&[c.clone()], &[own.clone(), rod], &st(2));
        assert_eq!(p.bx, Some(([55, 16, 0], [94, 50, 1])), "{:?}", p.notes);
        assert!(p.notes.iter().any(|n| n.contains("grows to hold Rod")), "{:?}", p.notes);
        // a post just outside the face, in the band of 3 cells: held as well
        let post = SolidBox { name: "Post".into(), lo: [77.0, 38.0, 0.0], hi: [80.0, 42.0, 1.0], swept: None };
        let q = plan_refinement(&[c.clone()], &[own.clone(), post], &st(2));
        assert_eq!(q.bx, Some(([55, 30, 0], [84, 50, 1])), "{:?}", q.notes);
        // a solid beyond the band does not matter
        let far = SolidBox { name: "Far".into(), lo: [90.0, 38.0, 0.0], hi: [95.0, 42.0, 1.0], swept: None };
        let r = plan_refinement(&[c], &[own, far], &st(2));
        assert_eq!(r.bx, Some(([55, 30, 0], [75, 50, 1])));
        assert!(r.notes.is_empty());
    }

    #[test]
    fn solid_that_the_box_cannot_hold_drops_the_box() {
        // Cyl near the right face: its box is 135..155; a wall block at 152..158 would need the box to reach 162,
        // into the 4-cell margin of the lattice face (156)
        let c = body("Cyl", [140.0, 35.0, 0.0], [150.0, 45.0, 1.0], RefineChoice::Domain);
        let own = SolidBox { name: "Cyl".into(), lo: c.lo, hi: c.hi, swept: None };
        let wall = SolidBox { name: "Wall".into(), lo: [152.0, 35.0, 0.0], hi: [158.0, 45.0, 1.0], swept: None };
        let p = plan_refinement(&[c.clone()], &[own.clone(), wall], &st(2));
        assert!(p.bx.is_none());
        assert!(p.notes.iter().any(|n| n.contains("Wall")), "{:?}", p.notes);
        assert!(plan_refinement(&[c], &[own], &st(2)).bx.is_some());
        // the first protocol level never holds a solid: the box of a probe next to it is dropped
        let probe = RefineCand {
            name: "P".into(),
            kind: CandKind::Probe,
            choice: RefineChoice::Refine,
            lo: [120.5, 20.5, 0.5],
            hi: [120.5, 20.5, 0.5],
            size: 0.0,
            swept: None,
            follow: None,
        };
        let block = SolidBox { name: "Block".into(), lo: [128.0, 15.0, 0.0], hi: [135.0, 25.0, 1.0], swept: None };
        assert!(plan_refinement(&[probe], &[block], &st(1)).bx.is_none());
    }

    #[test]
    fn box_keeps_four_cells_from_a_closed_face_and_three_from_a_periodic_one() {
        // a probe 5 cells from the left and bottom faces: its box would reach to -5, so it is clipped
        let probe = RefineCand {
            name: "P".into(),
            kind: CandKind::Probe,
            choice: RefineChoice::Refine,
            lo: [5.5, 5.5, 0.5],
            hi: [5.5, 5.5, 0.5],
            size: 0.0,
            swept: None,
            follow: None,
        };
        let closed = plan_refinement(&[probe.clone()], &[], &st(1));
        assert_eq!(closed.bx, Some(([4, 4, 0], [16, 16, 1])));
        // the far faces: 160 and 80 cells, the box stops 4 cells short
        let far = RefineCand { lo: [155.5, 75.5, 0.5], hi: [155.5, 75.5, 0.5], ..probe.clone() };
        assert_eq!(plan_refinement(&[far], &[], &st(1)).bx, Some(([145, 65, 0], [156, 76, 1])));
        // a periodic x axis: 3 cells
        let mut per = st(1);
        per.face = [3.0, 4.0, 0.0];
        assert_eq!(plan_refinement(&[probe], &[], &per).bx, Some(([3, 4, 0], [16, 16, 1])));
    }

    #[test]
    fn small_object_keeps_its_own_solid_inside_the_box() {
        // 6 cells across: the solid (padded by a cell) must not collide with the box that grows around it
        let c = body("Tiny", [60.0, 38.0, 0.0], [66.0, 44.0, 1.0], RefineChoice::Domain);
        let own = SolidBox { name: "Tiny".into(), lo: c.lo, hi: c.hi, swept: None };
        let p = plan_refinement(&[c], &[own], &st(2));
        assert_eq!(p.bx, Some(([56, 34, 0], [70, 48, 1])), "{:?}", p.notes);
    }

    #[test]
    fn only_a_request_counts_and_no_helper_level_gives_a_plain_reason() {
        // nothing asks (a big object, a probe without "Refine")
        let big = body("Big", [20.0, 10.0, 0.0], [80.0, 60.0, 1.0], RefineChoice::Domain);
        let probe = RefineCand {
            name: "P".into(),
            kind: CandKind::Probe,
            choice: RefineChoice::Domain,
            lo: [100.5, 40.5, 0.5],
            hi: [100.5, 40.5, 0.5],
            size: 0.0,
            swept: None,
            follow: None,
        };
        let p = plan_refinement(&[big, probe.clone()], &[], &st(1));
        assert_eq!(p.asked, 0);
        assert!(p.reason.is_empty());
        // a helper without refinement: the request is counted, the reason does not name a level
        let ask = RefineCand { choice: RefineChoice::Refine, ..probe };
        let q = plan_refinement(&[ask], &[], &st(0));
        assert_eq!(q.asked, 1);
        assert!(q.bx.is_none() && q.notes.is_empty() && q.reason.contains("no grid refinement"), "{q:?}");
    }

    /// A square body of 10 cells (centre (100, 40), reach 5 sqrt 2 from its centre) that may turn: its box holds the circle.
    fn turning(name: &str, travel: f64) -> RefineCand {
        let c = body(name, [95.0, 35.0, 0.0], [105.0, 45.0, 1.0], RefineChoice::Domain);
        let sphere = Sweep::Sphere { centre: [100.0, 40.0, 0.5], radius: 50.0_f64.sqrt() };
        RefineCand { swept: Some(swept_box(&sphere, travel, 2)), ..c }
    }

    #[test]
    fn swept_boxes_of_a_sphere_and_of_a_solid_of_revolution() {
        let r = 50.0_f64.sqrt();
        let (lo, hi) = swept_box(&Sweep::Sphere { centre: [100.0, 40.0, 0.5], radius: r }, 6.0, 2);
        assert!((lo[0] - (100.0 - r - 6.0)).abs() < 1e-12 && (hi[1] - (40.0 + r + 6.0)).abs() < 1e-12);
        assert_eq!((lo[2], hi[2]), (0.0, 1.0), "a 2D box spans one cell in z");
        // a rotor about z: the disk of radius 20 and thickness 2 at (80, 40, 40)
        let disk = Sweep::Revolution { centre: [80.0, 40.0, 40.0], axis: [0.0, 0.0, 1.0], z: (-1.0, 1.0), rho: 20.0 };
        assert_eq!(swept_box(&disk, 0.0, 3), ([60.0, 20.0, 39.0], [100.0, 60.0, 41.0]));
        // the same about x with 1 cell of travel: the range along the axis stays short, the radius reaches over y and z
        let rod = Sweep::Revolution { centre: [50.0, 50.0, 50.0], axis: [1.0, 0.0, 0.0], z: (-2.0, 2.0), rho: 10.0 };
        assert_eq!(swept_box(&rod, 1.0, 3), ([47.0, 39.0, 39.0], [53.0, 61.0, 61.0]));
        // an inclined axis (0.6, 0.8, 0): x reaches 0.6 z + 0.8 rho, y 0.8 z + 0.6 rho
        let tilt = Sweep::Revolution { centre: [0.0; 3], axis: [0.6, 0.8, 0.0], z: (0.0, 10.0), rho: 5.0 };
        let (lo, hi) = swept_box(&tilt, 0.0, 3);
        assert!((hi[0] - (6.0 + 4.0)).abs() < 1e-12 && (hi[1] - (8.0 + 3.0)).abs() < 1e-12 && (lo[0] + 4.0).abs() < 1e-12);
    }

    #[test]
    fn rotating_solid_gets_a_box_that_holds_the_circle_it_turns_in() {
        // the box of the static pose: 95 - 5 .. 105 + 5 on x and 35 - 5 .. 45 + 5 on y
        let p = plan_refinement(&[turning("Spin", 0.0)], &[], &st(2));
        assert_eq!(p.bx, Some(([90, 30, 0], [110, 50, 1])), "{:?}", p.notes);
        // from the third level on: the circle of radius 7.07 about (100, 40) plus the margin of max(0.5 * 10, 4) = 5
        let q = plan_refinement(&[turning("Spin", 0.0)], &[], &st(3));
        assert_eq!(q.bx, Some(([87, 27, 0], [113, 53, 1])), "{:?}", q.notes);
        assert_eq!(q.fine_cells, 26 * 26 * 4);
    }

    #[test]
    fn travel_adds_to_every_side_of_the_box() {
        let p = plan_refinement(&[turning("Mover", 6.0)], &[], &st(3));
        // 92.93 - 6 - 5 = 81.93, 107.07 + 6 + 5 = 118.07 and 32.93 - 11 = 21.93, 47.07 + 11 = 58.07
        assert_eq!(p.bx, Some(([81, 21, 0], [119, 59, 1])), "{:?}", p.notes);
        // an older helper keeps the box of the start pose (the model's moving solids are refused there)
        assert_eq!(plan_refinement(&[turning("Mover", 6.0)], &[], &st(2)).bx, Some(([90, 30, 0], [110, 50, 1])));
    }

    #[test]
    fn path_that_reaches_a_lattice_face_leaves_no_box() {
        // a body at x = 25 that may travel 20 cells: the box would reach to -7, inside the 4-cell margin of the face
        let c = body("Mover", [20.0, 35.0, 0.0], [30.0, 45.0, 1.0], RefineChoice::Domain);
        let sphere = Sweep::Sphere { centre: [25.0, 40.0, 0.5], radius: 50.0_f64.sqrt() };
        let moving = RefineCand { swept: Some(swept_box(&sphere, 20.0, 2)), ..c.clone() };
        let p = plan_refinement(&[moving], &[], &st(3));
        assert!(p.bx.is_none() && p.asked == 1);
        assert!(p.notes.iter().any(|n| n.contains("Mover") && n.contains("does not hold it")), "{:?}", p.notes);
        // at rest it gets its box
        assert!(plan_refinement(&[c], &[], &st(3)).bx.is_some());
    }

    #[test]
    fn moving_solid_without_a_box_of_its_own_is_held_by_the_box_with_its_swept_extent() {
        let c = body("Cyl", [60.0, 35.0, 0.0], [70.0, 45.0, 1.0], RefineChoice::Domain);
        // a rod far to the right at rest (99 .. 105), whose swept extent reaches 77 .. 85 x 32 .. 48
        let rod = SolidBox {
            name: "Rod".into(),
            lo: [100.0, 36.0, 0.0],
            hi: [104.0, 44.0, 1.0],
            swept: Some(([77.0, 32.0, 0.0], [85.0, 48.0, 1.0])),
        };
        let p = plan_refinement(&[c.clone()], &[rod.clone()], &st(3));
        // the band of 3 cells around 55 .. 75 x 30 .. 50 meets the padded extent 76 .. 86 x 31 .. 49: the box holds it
        assert_eq!(p.bx, Some(([55, 28, 0], [89, 52, 1])), "{:?}", p.notes);
        assert!(p.notes.iter().any(|n| n.contains("grows to hold Rod")), "{:?}", p.notes);
        // with a helper that keeps solids on the lattice the rod stays where it starts, clear of the box
        let q = plan_refinement(&[c], &[rod], &st(2));
        assert_eq!(q.bx, Some(([55, 30, 0], [75, 50, 1])));
        assert!(q.notes.is_empty(), "{:?}", q.notes);
    }

    /// The square body of `turning` that may also translate: the following extent is the circle it turns in.
    fn mover(name: &str) -> RefineCand {
        let c = turning(name, 6.0);
        let sphere = Sweep::Sphere { centre: [100.0, 40.0, 0.5], radius: 50.0_f64.sqrt() };
        RefineCand { follow: Some(swept_box(&sphere, 0.0, 2)), ..c }
    }

    #[test]
    fn following_box_needs_no_travel() {
        // the box of the circle of radius 7.07 about (100, 40) with the margin 5: the one of a body that only turns
        let p = plan_following(&[mover("Mover")], &[], &st(4)).expect("follows");
        assert_eq!(p.bx, Some(([87, 27, 0], [113, 53, 1])));
        assert_eq!((p.fine_cells, p.used, p.asked), (26 * 26 * 4, vec!["Mover".to_string()], 1));
        // the fixed box of the same body holds 6 cells of travel on every side: larger
        let fixed = plan_refinement(&[mover("Mover")], &[], &st(4)).bx.expect("fixed box");
        assert!(fixed.0[0] < 87 && fixed.1[0] > 113 && fixed.0[1] < 27 && fixed.1[1] > 53, "{fixed:?}");
    }

    #[test]
    fn following_needs_a_translating_object_and_a_helper_that_moves_levels() {
        // a body that only turns (no follow extent) or no component asking: nothing to follow, no reason given
        assert_eq!(plan_following(&[turning("Spin", 0.0)], &[], &st(4)).unwrap_err(), "");
        assert_eq!(plan_following(&[], &[], &st(4)).unwrap_err(), "");
        // an object that does not ask (large, not "Refine") is not followed either
        let big = RefineCand { size: 80.0, ..mover("Big") };
        assert_eq!(plan_following(&[big], &[], &st(4)).unwrap_err(), "");
        // an older helper: the reason says so
        let e = plan_following(&[mover("Mover")], &[], &st(3)).unwrap_err();
        assert!(e.contains("cannot move a level"), "{e}");
    }

    #[test]
    fn following_box_gives_way_to_a_second_asker_and_to_another_solid() {
        let probe = RefineCand {
            name: "P".into(),
            kind: CandKind::Probe,
            choice: RefineChoice::Refine,
            lo: [130.0, 40.0, 0.5],
            hi: [130.0, 40.0, 0.5],
            size: 0.0,
            swept: None,
            follow: None,
        };
        let e = plan_following(&[mover("Mover"), probe], &[], &st(4)).unwrap_err();
        assert!(e.contains("P asks for a box too"), "{e}");
        // a second moving body that asks as well
        let e = plan_following(&[mover("A"), mover("B")], &[], &st(4)).unwrap_err();
        assert!(e.contains("B asks for a box too"), "{e}");
        // a post inside the box, one within the 3-cell band (box edge 113, post from 115), one beyond the band
        let post = |lo: f64| SolidBox { name: "Post".into(), lo: [lo, 38.0, 0.0], hi: [lo + 2.0, 42.0, 1.0], swept: None };
        assert!(plan_following(&[mover("Mover")], &[post(108.0)], &st(4)).unwrap_err().contains("Post lies"));
        assert!(plan_following(&[mover("Mover")], &[post(115.0)], &st(4)).unwrap_err().contains("Post lies"));
        assert!(plan_following(&[mover("Mover")], &[post(120.0)], &st(4)).is_ok());
        // the solid of the object itself does not count, and a box above the budget does not follow
        let own = SolidBox { name: "Mover".into(), lo: [95.0, 35.0, 0.0], hi: [105.0, 45.0, 1.0], swept: None };
        assert!(plan_following(&[mover("Mover")], &[own], &st(4)).is_ok());
        let tight = RefineSettings { budget: 0.1, ..st(4) };
        assert!(plan_following(&[mover("Mover")], &[], &tight).unwrap_err().contains("budget"));
    }

    #[test]
    fn following_box_near_a_lattice_face_does_not_follow() {
        // a body at x = 25 has room for its box; one at x = 11 would need a box into the 4-cell margin of the face
        let c = body("Mover", [20.0, 35.0, 0.0], [30.0, 45.0, 1.0], RefineChoice::Domain);
        let sphere = Sweep::Sphere { centre: [25.0, 40.0, 0.5], radius: 50.0_f64.sqrt() };
        let near = RefineCand { follow: Some(swept_box(&sphere, 0.0, 2)), swept: Some(swept_box(&sphere, 6.0, 2)), ..c };
        assert!(plan_following(&[near.clone()], &[], &st(4)).is_ok());
        let on_face = RefineCand { lo: [6.0, 35.0, 0.0], hi: [16.0, 45.0, 1.0], follow: Some(([5.0, 30.0, 0.0], [17.0, 50.0, 1.0])), ..near };
        let e = plan_following(&[on_face], &[], &st(4)).unwrap_err();
        assert!(e.contains("Mover"), "{e}");
    }
}
