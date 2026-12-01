//! The wave based model of an acoustic model built on the model map.
//!
//! The acoustic components wired to an Acoustics (WBM) component describe the problem:
//!
//! * an **Acoustic Fluid Domain** (fluid, region: unbounded, unbounded with a finite element
//!   near field, or a bounded cavity),
//! * **obstacles** (circle / sphere, box, regular polygon, polygon given by its vertices) and
//!   **blocks** (box, hexahedron or polygon outline of a cavity) with **walls** wired to them that
//!   set the boundary condition of a face, of polygon edges or of a strip of a baffle,
//! * an **Acoustic Baffle** (semi-unbounded domain, optionally with a slit), **Transparent Levels**
//!   (extra levels of a multi-level model) and **Mesh Cut-outs** (hybrid FE–WB models),
//! * **sources**, an **incident plane wave** and **microphones**,
//! * **CFD rotors** wired to the domain's boundaries: at the end of a transient run each blade passing
//!   harmonic becomes a set of equivalent point sources ([`build_model_with_sources`]; the harmonics are
//!   solved by `wbm::link`, not swept).
//!
//! The model is assembled from the same builders as the example models of the WBM application
//! (`wbm::build2d`, `wbm::build3d`): partitioning of the fluid into convex subdomains, outgoing
//! wave functions on the truncation circle / sphere, multi-level expansions for separate
//! obstacles, baffle (image) symmetry for semi-unbounded problems and the hybrid FE–WB model.
//! Units are SI; angles of attributes are in degrees.

use super::{FACE_EDGES, FACE_STRIP, LEVELS_MULTI, PARTITION_SECTORS, REGION_CAVITY, REGION_FE, SHAPE_BOX, SHAPE_CIRCLE, SHAPE_NGON, SHAPE_POLY, WALL_FACES, BLOCK_BOX, BLOCK_HEX, BLOCK_POLY, acoustic_comps, mic_points};
use crate::assemble::P;
use crate::model::{Component, Project};
use num_complex::Complex64 as C64;
use std::f64::consts::PI;
use wbm::build2d::{self, Poly2, Region2, rect, regular_polygon};
use wbm::build3d::{self, BoxSpec, ConvexObstacle};
use wbm::geom::FaceGeom;
use wbm::model::{Baffle, Bc, Defaults, Dim as WDim, Exterior, Face, Fluid, Model, PlaneWave, Source, SourceKind, Subdomain};

/// Complex amplitude of an excitation attribute (`vn`, `strength`, `amp`) of a component.
type Excite<'a> = &'a dyn Fn(&Component, &str) -> Result<C64, String>;

/// Builds the WBM model of the acoustic components wired to `comp`'s "model" interface (constant
/// excitation amplitudes); returns the model and the microphone positions.
pub fn build_model(project: &Project, case: usize, comp: &Component) -> Result<(Model, Vec<[f64; 3]>), String> {
    build_model_with(project, case, comp, &|c, key| P { comp: c, project, case }.num(key).map(|v| C64::new(v, 0.0)))
}

fn pq<'a>(c: &'a Component, project: &'a Project, case: usize) -> P<'a> {
    P { comp: c, project, case }
}

/// Rows of numbers separated by `;` or new lines (numbers separated by commas or blanks).
fn rows(t: &str) -> Vec<Vec<f64>> {
    t.split(|c: char| c == ';' || c == '\n')
        .map(|s| s.split(|c: char| c == ',' || c.is_whitespace()).filter(|x| !x.is_empty()).filter_map(|x| x.parse::<f64>().ok()).collect::<Vec<f64>>())
        .filter(|v| !v.is_empty())
        .collect()
}

/// Whether two vertex loops describe the same planar face.
fn same_loop(a: &[[f64; 3]], b: &[[f64; 3]]) -> bool {
    a.len() == b.len() && a.iter().all(|p| b.iter().any(|q| (0..3).all(|k| (p[k] - q[k]).abs() < 1e-9)))
}

/// Faces of different hexahedra with the same corners become coupling interfaces.
fn mark_interfaces(subs: &mut [Subdomain]) {
    for i in 0..subs.len() {
        for j in (i + 1)..subs.len() {
            let (left, right) = subs.split_at_mut(j);
            for fa in left[i].faces.iter_mut() {
                for fb in right[0].faces.iter_mut() {
                    let hit = match (&fa.geom, &fb.geom) {
                        (FaceGeom::Polygon { verts: va }, FaceGeom::Polygon { verts: vb }) => same_loop(va, vb),
                        _ => false,
                    };
                    if hit {
                        fa.bc = Bc::Interface;
                        fb.bc = Bc::Interface;
                    }
                }
            }
        }
    }
}

/// The components of kind `kind` among `comps`.
fn of<'a>(comps: &[&'a Component], kind: &str) -> Vec<&'a Component> {
    comps.iter().filter(|c| c.kind == kind).copied().collect()
}

/// Everything the builders of one model share.
struct Env<'a> {
    project: &'a Project,
    case: usize,
    ex: Excite<'a>,
    /// characteristic impedance ρc of the fluid
    zc: f64,
    dim3: bool,
}

impl<'a> Env<'a> {
    fn q(&self, c: &'a Component) -> P<'a> {
        pq(c, self.project, self.case)
    }

    /// Boundary condition of an obstacle or wall component.
    fn bc(&self, c: &'a Component) -> Result<Bc, String> {
        let q = self.q(c);
        Ok(match q.choice("bc").as_str() {
            "Sound-soft (p = 0)" => Bc::Pressure { p: C64::new(0.0, 0.0) },
            "Impedance" => Bc::Impedance { z: C64::new(q.num("z_rel")? * self.zc, q.num("z_im")? * self.zc) },
            "Normal velocity (vibrating)" => Bc::Velocity { vn: (self.ex)(c, "vn")? },
            "Absorbing (ρc)" => Bc::Absorbing,
            _ => Bc::Rigid,
        })
    }

    /// The Acoustic Walls wired to `interface` of component `parent` (creation order).
    fn walls(&self, parent: &Component, interface: &str) -> Vec<&'a Component> {
        let mut ids: Vec<u32> = vec![];
        for c in &self.project.connections {
            if c.a.comp == parent.id && c.a.interface == interface {
                ids.push(c.b.comp);
            }
            if c.b.comp == parent.id && c.b.interface == interface {
                ids.push(c.a.comp);
            }
        }
        ids.sort_unstable();
        ids.dedup();
        ids.iter().filter_map(|i| self.project.comp(*i)).filter(|c| c.kind == "ac_wall").collect()
    }

    /// Boundary conditions of the six faces of a box (x−, x+, y−, y+, z−, z+; the first six
    /// entries of the wall faces) or of a hexahedron (its six faces, entries 7 to 12) from the walls
    /// wired to `parent`'s `interface`.
    fn face_bcs(&self, parent: &'a Component, interface: &str, hex: bool) -> Result<[Bc; 6], String> {
        let mut bcs: [Bc; 6] = std::array::from_fn(|_| Bc::Rigid);
        let off = if hex { 6 } else { 0 };
        for w in self.walls(parent, interface) {
            let f = self.q(w).choice("face");
            let k = WALL_FACES.iter().position(|x| *x == f).filter(|k| *k >= off && *k < off + 6).ok_or_else(|| format!("{}: choose a {} face of {}", w.name, if hex { "hexahedron (hex …)" } else { "box (x min … z max)" }, parent.name))?;
            bcs[k - off] = self.bc(w)?;
        }
        Ok(bcs)
    }

    /// Boundary conditions of the edges of a polygon with `n` edges: `base` everywhere, the walls
    /// wired to `parent`'s `interface` on their edges. `None` when no wall is wired.
    fn edge_bcs(&self, parent: &'a Component, interface: &str, n: usize, base: &Bc) -> Result<Option<Vec<Bc>>, String> {
        let walls = self.walls(parent, interface);
        if walls.is_empty() {
            return Ok(None);
        }
        let mut bcs = vec![base.clone(); n];
        for w in walls {
            let q = self.q(w);
            if q.choice("face") != FACE_EDGES {
                return Err(format!("{}: a wall on the polygon {} sets 'Polygon edges (2D)'", w.name, parent.name));
            }
            let a = q.int("edge")?;
            let b = match q.int("edge_last")? {
                l if l <= 0 => a,
                l => l,
            };
            if a < 1 || b < a || b as usize > n {
                return Err(format!("{}: polygon edges {a}..{b} do not exist ({} has {n} edges)", w.name, parent.name));
            }
            let bc = self.bc(w)?;
            for e in (a as usize - 1)..(b as usize) {
                bcs[e] = bc.clone();
            }
        }
        Ok(Some(bcs))
    }

    /// Vertices of a `x y; x y; …` list attribute.
    fn vertices(&self, c: &'a Component, key: &str) -> Result<Vec<[f64; 2]>, String> {
        let r = rows(&self.q(c).text(key));
        if r.len() < 3 || r.iter().any(|v| v.len() < 2) {
            return Err(format!("{}: the polygon needs at least three vertices 'x y; x y; …'", c.name));
        }
        Ok(r.iter().map(|v| [v[0], v[1]]).collect())
    }

    /// The 2D polygon of an obstacle (circles as 16-gons) with its boundary conditions per edge.
    fn polygon(&self, o: &'a Component) -> Result<Poly2, String> {
        let q = self.q(o);
        let c = q.vec3("center")?;
        let pts: Vec<[f64; 2]> = match q.choice("shape").as_str() {
            SHAPE_BOX => {
                let s = q.vec3("size")?;
                rect(c[0] - s[0] / 2.0, c[1] - s[1] / 2.0, c[0] + s[0] / 2.0, c[1] + s[1] / 2.0)
            }
            SHAPE_NGON => regular_polygon([c[0], c[1]], q.num("radius")?, (q.num("sides")? as usize).max(3), q.num("phase")?.to_radians()),
            SHAPE_POLY => self.vertices(o, "vertices")?.iter().map(|v| [c[0] + v[0], c[1] + v[1]]).collect(),
            _ => regular_polygon([c[0], c[1]], q.num("radius")?, 16, 0.0),
        };
        let base = self.bc(o)?;
        Ok(match self.edge_bcs(o, "walls", pts.len(), &base)? {
            Some(bcs) => Poly2 { pts, bcs },
            None => Poly2::uniform(pts, base),
        })
    }

    /// Radius of the smallest circle / sphere around the center of an obstacle that contains it.
    fn extent(&self, o: &'a Component) -> Result<f64, String> {
        let q = self.q(o);
        Ok(match q.choice("shape").as_str() {
            SHAPE_BOX => {
                let s = q.vec3("size")?;
                0.5 * (s[0] * s[0] + s[1] * s[1] + if self.dim3 { s[2] * s[2] } else { 0.0 }).sqrt()
            }
            SHAPE_POLY => self.vertices(o, "vertices")?.iter().map(|v| (v[0] * v[0] + v[1] * v[1]).sqrt()).fold(0.0, f64::max),
            _ => q.num("radius")?,
        })
    }
}

/// Builds the WBM model of the acoustic components wired to `comp`'s "model" interface with the
/// complex excitation amplitudes given by `ex(component, attribute)` ("vn" of vibrating obstacles
/// and walls, "strength" of sources, "amp" of plane waves); returns the model and the microphone
/// positions.
pub fn build_model_with(project: &Project, case: usize, comp: &Component, ex: Excite<'_>) -> Result<(Model, Vec<[f64; 3]>), String> {
    build_model_with_sources(project, case, comp, ex, &[])
}

/// [`build_model_with`] plus point sources that do not come from components: the equivalent sources of a
/// CFD rotor at one blade passing harmonic ([`crate::cfd::acoustic::RotorSource::equivalent_sources`]).
pub fn build_model_with_sources(project: &Project, case: usize, comp: &Component, ex: Excite<'_>, extra: &[Source]) -> Result<(Model, Vec<[f64; 3]>), String> {
    // deterministic order (component ids, i.e. creation order)
    let comps: Vec<&Component> = acoustic_comps(project, comp);
    let d = match of(&comps, "ac_domain").as_slice() {
        [d] => *d,
        [] => return Err("wire an Acoustic Fluid Domain to the model interface".into()),
        _ => return Err("only one Acoustic Fluid Domain per model".into()),
    };
    let dp = pq(d, project, case);
    let dim3 = dp.choice("adim") == "3D";
    let fluid = Fluid { c: dp.num("c")?, rho: dp.num("rho")?, eta: dp.num("eta")? };
    let env = Env { project, case, ex, zc: fluid.c * fluid.rho, dim3 };
    let mut m = Model {
        name: d.name.clone(),
        description: String::new(),
        dim: if dim3 { WDim::Three } else { WDim::Two },
        fluid,
        subdomains: vec![],
        exterior: None,
        exteriors: vec![],
        baffle: None,
        fe: None,
        sources: vec![],
        incident: None,
        probes: vec![],
        analytic: None,
        defaults: Defaults::default(),
    };
    let (obstacles, blocks, baffles, levels, cutouts) = (of(&comps, "ac_obstacle"), of(&comps, "ac_block"), of(&comps, "ac_baffle"), of(&comps, "ac_level"), of(&comps, "ac_cutout"));
    let region = dp.choice("region");
    if baffles.len() > 1 {
        return Err("only one Acoustic Baffle per model".into());
    }
    if region != REGION_CAVITY && !blocks.is_empty() {
        return Err("Acoustic Blocks are the cells of a bounded cavity: set the domain region to 'Bounded (cavity)'".into());
    }
    if region == REGION_CAVITY && (!baffles.is_empty() || !levels.is_empty() || !cutouts.is_empty()) {
        return Err("a baffle, transparent levels and mesh cut-outs belong to an unbounded domain".into());
    }
    if region != REGION_FE && !cutouts.is_empty() {
        return Err("a Mesh Cut-out belongs to a hybrid FE–WB domain ('Unbounded with FE near field')".into());
    }
    let plane = comps.iter().find(|c| c.kind == "ac_plane_wave").copied();
    if region == REGION_FE {
        env.fe_region(&mut m, d, &obstacles, &cutouts, &baffles, &levels)?;
    } else if region == REGION_CAVITY {
        env.cavity(&mut m, d, &obstacles, &blocks)?;
    } else if let Some(b) = baffles.first() {
        let dir = match plane {
            Some(c) => Some(pq(c, project, case).vec3("dir")?),
            None => None,
        };
        env.baffled(&mut m, d, b, &obstacles, &levels, dir)?;
    } else {
        env.unbounded(&mut m, d, &obstacles, &levels)?;
    }
    for c in comps.iter().filter(|c| c.kind == "ac_source") {
        let q = pq(c, project, case);
        let kind = if q.choice("skind").starts_with("Volume") { SourceKind::VolumeVelocity } else { SourceKind::Amplitude };
        m.sources.push(Source { pos: q.vec3("pos")?, strength: (env.ex)(c, "strength")?, kind });
    }
    m.sources.extend(extra.iter().cloned());
    if let Some(c) = plane {
        let q = pq(c, project, case);
        let dv = q.vec3("dir")?;
        let l = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt().max(1e-12);
        m.incident = Some(PlaneWave { dir: [dv[0] / l, dv[1] / l, dv[2] / l], amp: (env.ex)(c, "amp")? });
    }
    let mut mics: Vec<[f64; 3]> = vec![];
    for c in comps.iter().filter(|c| c.kind == "ac_mic") {
        mics.extend(mic_points(&pq(c, project, case))?);
    }
    m.probes = mics.clone();
    Ok((m, mics))
}

impl<'a> Env<'a> {
    /// Truncation radius of an unbounded domain: the given one, else the obstacles enclosed with a
    /// 20 % margin. Also returns how far the obstacles reach from the center.
    fn truncation(&self, d: &'a Component, obstacles: &[&'a Component], center: [f64; 3]) -> Result<(f64, f64), String> {
        let mut reach: f64 = 0.0;
        for o in obstacles {
            let c = self.q(o).vec3("center")?;
            let dist = ((c[0] - center[0]).powi(2) + (c[1] - center[1]).powi(2) + if self.dim3 { (c[2] - center[2]).powi(2) } else { 0.0 }).sqrt();
            reach = reach.max(dist + self.extent(o)?);
        }
        let given = self.q(d).num("radius")?;
        Ok((if given > 0.0 { given } else { (reach * 1.2).max(0.2) }, reach))
    }

    /// Unbounded domain without baffle: outgoing waves outside the truncation circle / sphere,
    /// the obstacles inside it, each obstacle its own level in a multi-level model.
    fn unbounded(&self, m: &mut Model, d: &'a Component, obstacles: &[&'a Component], levels: &[&'a Component]) -> Result<(), String> {
        let dp = self.q(d);
        let center = dp.vec3("center")?;
        let (r, reach) = self.truncation(d, obstacles, center)?;
        let multi = dp.choice("levels") == LEVELS_MULTI || !levels.is_empty();
        let is_circle = |o: &&'a Component| self.q(o).choice("shape") == SHAPE_CIRCLE;
        let circles: Vec<&'a Component> = obstacles.iter().copied().filter(|o| is_circle(o)).collect();
        if self.dim3 {
            if !levels.is_empty() {
                return Err("a Transparent Level is a 2D element".into());
            }
            if !obstacles.is_empty() && circles.len() == obstacles.len() {
                // spheres: each its own unbounded subdomain (multi-level WBM), exact on the surface
                let mut exts = vec![];
                for o in &circles {
                    let q = self.q(o);
                    let (c, a) = (q.vec3("center")?, q.num("radius")?);
                    exts.push(Exterior::new(c, a).with_faces(vec![Face { geom: FaceGeom::Sphere { c, r: a }, bc: self.bc(o)? }]));
                }
                m.exterior = Some(exts.remove(0));
                m.exteriors = exts;
            } else if obstacles.len() == 1 && self.q(obstacles[0]).choice("shape") == SHAPE_BOX {
                let q = self.q(obstacles[0]);
                let (c, s) = (q.vec3("center")?, q.vec3("size")?);
                // the sectors are cones from the domain center through the box faces: they fill the fluid only
                // when the center lies strictly inside the box
                if (0..3).any(|k| (center[k] - c[k]).abs() >= 0.5 * s[k]) {
                    return Err(format!(
                        "{}: the center of the Acoustic Fluid Domain ({}, {}, {}) must lie inside the box obstacle (set it to the box center {}, {}, {})",
                        obstacles[0].name, center[0], center[1], center[2], c[0], c[1], c[2]
                    ));
                }
                let obs = ConvexObstacle::cuboid([c[0] - s[0] / 2.0, c[1] - s[1] / 2.0, c[2] - s[2] / 2.0], [c[0] + s[0] / 2.0, c[1] + s[1] / 2.0, c[2] + s[2] / 2.0], self.bc(obstacles[0])?, 1);
                m.subdomains = build3d::sector_partition(&obs, center, r)?;
                m.exterior = Some(Exterior::new(center, r));
            } else {
                return Err("3D unbounded acoustic models take spheres or one box as obstacles".into());
            }
            let v = 2.5 * r.max(reach);
            m.defaults.view = vec![center[0] - v, center[1] - v, center[2] - v, center[0] + v, center[1] + v, center[2] + v];
            return Ok(());
        }
        if multi {
            // one level per obstacle: exact outgoing expansion on a circle, sectors around other shapes
            let span = (dp.num("span")?.max(1.0)) / 180.0 * PI;
            let (mut subs, mut exts) = (vec![], vec![]);
            for o in obstacles {
                let q = self.q(o);
                let c = q.vec3("center")?;
                if is_circle(o) {
                    let a = q.num("radius")?;
                    exts.push(Exterior::new([c[0], c[1], 0.0], a).with_faces(vec![Face { geom: FaceGeom::Arc { c: [c[0], c[1]], r: a, t0: 0.0, t1: 2.0 * PI }, bc: self.bc(o)? }]));
                } else {
                    let given = q.num("truncation")?;
                    let rt = if given > 0.0 { given } else { 1.5 * self.extent(o)? };
                    subs.extend(build2d::sector_partition(&self.polygon(o)?, [c[0], c[1]], rt, span).map_err(|e| format!("{}: {e}", o.name))?);
                    exts.push(Exterior::new([c[0], c[1], 0.0], rt));
                }
            }
            for l in levels {
                let q = self.q(l);
                let (c, a) = (q.vec3("center")?, q.num("radius")?);
                subs.push(Subdomain { faces: vec![Face { geom: FaceGeom::Arc { c: [c[0], c[1]], r: a, t0: 0.0, t1: 2.0 * PI }, bc: Bc::Interface }] });
                exts.push(Exterior::new([c[0], c[1], 0.0], a));
            }
            if exts.is_empty() {
                return Err("a multi-level model needs obstacles or Transparent Levels".into());
            }
            // plot window around all levels
            let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
            for e in &exts {
                for k in 0..2 {
                    lo[k] = lo[k].min(e.center[k] - e.radius);
                    hi[k] = hi[k].max(e.center[k] + e.radius);
                }
            }
            let pad = 0.5 * (hi[0] - lo[0]).max(hi[1] - lo[1]);
            m.defaults.view = vec![lo[0] - pad, lo[1] - 0.8 * pad, hi[0] + pad, hi[1] + 0.8 * pad];
            m.subdomains = subs;
            m.exterior = Some(exts.remove(0));
            m.exteriors = exts;
            return Ok(());
        }
        if obstacles.len() == 1 && circles.len() == 1 && {
            let c = self.q(circles[0]).vec3("center")?;
            (c[0] - center[0]).abs() < 1e-12 && (c[1] - center[1]).abs() < 1e-12
        } {
            // a single centered circle: outgoing Hankel waves directly on its surface (exact)
            let a = self.q(circles[0]).num("radius")?;
            m.exterior = Some(Exterior::new(center, a).with_faces(vec![Face { geom: FaceGeom::Arc { c: [center[0], center[1]], r: a, t0: 0.0, t1: 2.0 * PI }, bc: self.bc(circles[0])? }]));
        } else if dp.choice("partition") == PARTITION_SECTORS {
            if obstacles.len() != 1 {
                return Err("the sector partition takes one convex obstacle around the center".into());
            }
            let span = dp.num("span")?.max(1.0) / 180.0 * PI;
            m.subdomains = build2d::sector_partition(&self.polygon(obstacles[0])?, [center[0], center[1]], r, span).map_err(|e| format!("{}: {e}", obstacles[0].name))?;
            m.exterior = Some(Exterior::new(center, r));
        } else {
            let mut holes = vec![];
            for o in obstacles {
                holes.push(self.polygon(o)?);
            }
            let segs = (dp.num("segments").unwrap_or(24.0) as usize).max(8);
            m.subdomains = build2d::auto_partition(&Region2 { outer: None, holes, circle: Some(([center[0], center[1]], r, segs)) })?;
            m.exterior = Some(Exterior::new(center, r));
        }
        let v = 2.5 * r.max(reach);
        m.defaults.view = vec![center[0] - v, center[1] - v * 0.8, center[0] + v, center[1] + v * 0.8];
        Ok(())
    }

    /// Semi-unbounded domain above a rigid baffle (`y = offset`, 2D; `z = offset`, 3D): the half
    /// space outside the truncation circle / sphere uses baffle-symmetric wave functions.
    fn baffled(&self, m: &mut Model, d: &'a Component, baffle: &'a Component, obstacles: &[&'a Component], levels: &[&'a Component], dir: Option<[f64; 3]>) -> Result<(), String> {
        if !levels.is_empty() {
            return Err("Transparent Levels cannot be combined with a baffle".into());
        }
        let dp = self.q(d);
        let bq = self.q(baffle);
        let (off, opening) = (bq.num("offset")?, bq.num("opening")?);
        let center = dp.vec3("center")?;
        let ax = if self.dim3 { 2 } else { 1 };
        if (center[ax] - off).abs() > 1e-9 {
            return Err(format!("the center of the Acoustic Fluid Domain must lie on the baffle ({} = {off})", if self.dim3 { "z" } else { "y" }));
        }
        let strips = self.walls(baffle, "walls");
        m.baffle = Some(Baffle { offset: off });
        if self.dim3 {
            if !strips.is_empty() || opening > 0.0 {
                return Err("baffle strips and slits are 2D elements".into());
            }
            let ok = obstacles.len() == 1 && self.q(obstacles[0]).choice("shape") == SHAPE_CIRCLE && (self.q(obstacles[0]).vec3("center")?[2] - off).abs() < 1e-9;
            if !ok {
                return Err("a 3D baffle model takes one sphere centered on the baffle (a hemisphere)".into());
            }
            let q = self.q(obstacles[0]);
            let (c, a) = (q.vec3("center")?, q.num("radius")?);
            let mut ext = Exterior::new(c, a).with_faces(vec![Face { geom: FaceGeom::HalfSphere { c, r: a, sign: 1.0 }, bc: self.bc(obstacles[0])? }]);
            ext.half = Some(1.0);
            m.exterior = Some(ext);
            let v = 2.5 * a;
            m.defaults.view = vec![c[0] - v, c[1] - v, off, c[0] + v, c[1] + v, off + v];
            return Ok(());
        }
        let cx = center[0];
        if opening > 0.0 {
            // slit: two half spaces coupled through the bounded disc filling the opening
            if !obstacles.is_empty() || !strips.is_empty() {
                return Err("a baffle with a slit takes no obstacles or strips".into());
            }
            let r = opening / 2.0;
            m.subdomains = vec![Subdomain {
                faces: vec![
                    Face { geom: FaceGeom::Arc { c: [cx, off], r, t0: 0.0, t1: PI }, bc: Bc::Interface },
                    Face { geom: FaceGeom::Arc { c: [cx, off], r, t0: PI, t1: 2.0 * PI }, bc: Bc::Interface },
                ],
            }];
            // the incident wave exists on the side it arrives from
            let from_above = dir.map(|v| v[1] < 0.0).unwrap_or(true);
            let mut up = Exterior::new(center, r);
            up.half = Some(1.0);
            up.incident = from_above;
            let mut down = Exterior::new(center, r);
            down.half = Some(-1.0);
            down.group = 1;
            down.incident = !from_above;
            m.exterior = Some(up);
            m.exteriors = vec![down];
            let v = (6.5 * r).max(0.5);
            m.defaults.view = vec![cx - v, off - 0.8 * v, cx + v, off + 0.6 * v];
            return Ok(());
        }
        let mut strip_list: Vec<(f64, f64, Bc)> = vec![];
        for w in &strips {
            let q = self.q(w);
            if q.choice("face") != FACE_STRIP {
                return Err(format!("{}: a wall on a baffle sets 'Baffle strip (2D)'", w.name));
            }
            strip_list.push((q.num("s0")?, q.num("s1")?, self.bc(w)?));
        }
        strip_list.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut reach: f64 = 0.0;
        for s in &strip_list {
            reach = reach.max((s.0 - cx).abs()).max((s.1 - cx).abs());
        }
        let given = dp.num("radius")?;
        let seg = |a: [f64; 2], b: [f64; 2], bc: Bc| Face { geom: FaceGeom::Segment { a, b }, bc };
        let mut ext;
        let r;
        if let Some(o) = obstacles.first() {
            // a box standing on the baffle: subdomains in front of, above and behind it
            let q = self.q(o);
            if obstacles.len() != 1 || !strip_list.is_empty() || q.choice("shape") != SHAPE_BOX {
                return Err("a 2D baffle model takes one box standing on the baffle, or strips of the baffle".into());
            }
            let (c, s) = (q.vec3("center")?, q.vec3("size")?);
            let (xl, xr, y1) = (c[0] - s[0] / 2.0, c[0] + s[0] / 2.0, c[1] + s[1] / 2.0);
            if (c[1] - s[1] / 2.0 - off).abs() > 1e-9 {
                return Err(format!("{}: the box must stand on the baffle (its lower side at y = {off})", o.name));
            }
            let h = y1 - off;
            r = if given > 0.0 { given } else { 1.6 * ((xl - cx).abs().max((xr - cx).abs()).powi(2) + h * h).sqrt() };
            let yl2 = r * r - (xl - cx) * (xl - cx);
            let yr2 = r * r - (xr - cx) * (xr - cx);
            if yl2 <= h * h || yr2 <= h * h {
                return Err(format!("{}: the box reaches beyond the truncation circle (radius {r})", o.name));
            }
            let (ytl, ytr) = (off + yl2.sqrt(), off + yr2.sqrt());
            let ang = |x: f64, y: f64| (y - off).atan2(x - cx);
            let rg = Bc::Rigid;
            let arc = |t0: f64, t1: f64| Face { geom: FaceGeom::Arc { c: [cx, off], r, t0, t1 }, bc: Bc::Interface };
            let bc = self.bc(o)?;
            m.subdomains = vec![
                Subdomain {
                    faces: vec![
                        seg([cx - r, off], [xl, off], rg.clone()),
                        seg([xl, off], [xl, off + h], bc.clone()),
                        seg([xl, off + h], [xl, ytl], Bc::Interface),
                        arc(ang(xl, ytl), PI),
                    ],
                },
                Subdomain {
                    faces: vec![
                        seg([xl, off + h], [xr, off + h], bc.clone()),
                        seg([xr, off + h], [xr, ytr], Bc::Interface),
                        arc(ang(xr, ytr), ang(xl, ytl)),
                        seg([xl, ytl], [xl, off + h], Bc::Interface),
                    ],
                },
                Subdomain {
                    faces: vec![
                        seg([xr, off], [cx + r, off], rg),
                        arc(0.0, ang(xr, ytr)),
                        seg([xr, ytr], [xr, off + h], Bc::Interface),
                        seg([xr, off + h], [xr, off], bc),
                    ],
                },
            ];
            ext = Exterior::new(center, r);
        } else {
            // strips of the baffle (pistons, absorbing panels) in one bounded half disc
            r = if given > 0.0 { given } else { (reach * 1.2).max(0.2) };
            let mut faces = vec![];
            let mut x = cx - r;
            for (s0, s1, bc) in strip_list {
                if s0 < x - 1e-12 || s1 <= s0 || s1 > cx + r + 1e-12 {
                    return Err(format!("baffle strips must not overlap and must lie within the truncation circle (x from {} to {})", cx - r, cx + r));
                }
                if s0 > x + 1e-12 {
                    faces.push(seg([x, off], [s0, off], Bc::Rigid));
                }
                faces.push(seg([s0, off], [s1, off], bc));
                x = s1;
            }
            if x < cx + r - 1e-12 {
                faces.push(seg([x, off], [cx + r, off], Bc::Rigid));
            }
            if !faces.is_empty() {
                faces.push(Face { geom: FaceGeom::Arc { c: [cx, off], r, t0: 0.0, t1: PI }, bc: Bc::Interface });
                m.subdomains = vec![Subdomain { faces }];
            }
            ext = Exterior::new(center, r);
        }
        ext.half = Some(1.0);
        m.exterior = Some(ext);
        let v = 2.5 * r;
        m.defaults.view = vec![cx - v, off - 0.05, cx + v, off + 0.8 * v];
        Ok(())
    }

    /// Hybrid FE–WB domain: spheres and boxes are meshed with finite elements (minus the
    /// cut-outs) inside a core box around the center, coupled to outgoing waves on the truncation sphere.
    fn fe_region(&self, m: &mut Model, d: &'a Component, obstacles: &[&'a Component], cutouts: &[&'a Component], baffles: &[&'a Component], levels: &[&'a Component]) -> Result<(), String> {
        use wbm::fe::{FeSpec, Part, PatchBc, Primitive};
        if !self.dim3 {
            return Err("the FE near field is a 3D model: set the dimension of the domain to 3D".into());
        }
        if !baffles.is_empty() || !levels.is_empty() {
            return Err("a hybrid FE–WB domain takes no baffle or Transparent Levels".into());
        }
        let dp = self.q(d);
        let center = dp.vec3("center")?;
        let core = dp.vec3("fe_core")?;
        let bx = |q: &P| -> Result<Primitive, String> {
            let (c, s) = (q.vec3("center")?, q.vec3("size")?);
            Ok(Primitive::Box { min: [c[0] - s[0] / 2.0, c[1] - s[1] / 2.0, c[2] - s[2] / 2.0], max: [c[0] + s[0] / 2.0, c[1] + s[1] / 2.0, c[2] + s[2] / 2.0] })
        };
        let (mut parts, mut patches) = (vec![], vec![]);
        for o in obstacles {
            let q = self.q(o);
            let shape = match q.choice("shape").as_str() {
                SHAPE_CIRCLE => Primitive::Sphere { c: q.vec3("center")?, r: q.num("radius")? },
                SHAPE_BOX => bx(&q)?,
                _ => return Err(format!("{}: a hybrid FE–WB domain meshes spheres and boxes", o.name)),
            };
            parts.push(Part { shape, patch: o.name.clone() });
            let bc = self.bc(o)?;
            if bc != Bc::Rigid {
                patches.push(PatchBc { name: o.name.clone(), bc, vel: None });
            }
        }
        let mut cuts = vec![];
        for c in cutouts {
            cuts.push(bx(&self.q(c))?);
        }
        let given = dp.num("radius")?;
        let r = if given > 0.0 { given } else { 1.05 * (core[0] * core[0] + core[1] * core[1] + core[2] * core[2]).sqrt() };
        m.fe = Some(FeSpec { parts, cuts, mesh: None, mesh_scale: 1.0, mesh_offset: [0.0; 3], patches, core_half: core, h: dp.num("fe_h")?, layers: dp.int("fe_layers")?.max(1) as usize });
        m.exterior = Some(Exterior::new(center, r));
        let v = 2.5 * r;
        m.defaults.view = vec![center[0] - v, center[1] - v, center[2] - v, center[0] + v, center[1] + v, center[2] + v];
        Ok(())
    }

    /// Bounded cavity: the box of the domain (walls wired to the domain), or the wired blocks
    /// (boxes, hexahedra, or the polygon outline in 2D) with obstacles inside (2D).
    fn cavity(&self, m: &mut Model, d: &'a Component, obstacles: &[&'a Component], blocks: &[&'a Component]) -> Result<(), String> {
        let dp = self.q(d);
        if !blocks.is_empty() && !self.walls(d, "boundaries").is_empty() {
            return Err("with Acoustic Blocks, wire the walls to the blocks, not to the domain".into());
        }
        if self.dim3 {
            if !obstacles.is_empty() {
                return Err("3D cavities do not take obstacles in the map builder".into());
            }
            let shapes: Vec<String> = blocks.iter().map(|b| self.q(b).choice("shape")).collect();
            let (lo, hi): ([f64; 3], [f64; 3]) = if blocks.is_empty() {
                let (l, h) = (dp.vec3("lo")?, dp.vec3("hi")?);
                m.subdomains = build3d::boxes(&[BoxSpec { min: l, max: h, bcs: self.face_bcs(d, "boundaries", false)? }]);
                (l, h)
            } else if shapes.iter().all(|s| s == BLOCK_BOX) {
                let mut specs = vec![];
                for b in blocks {
                    let q = self.q(b);
                    specs.push(BoxSpec { min: q.vec3("lo")?, max: q.vec3("hi")?, bcs: self.face_bcs(b, "walls", false)? });
                }
                let mut l = [f64::INFINITY; 3];
                let mut h = [f64::NEG_INFINITY; 3];
                for s in &specs {
                    for k in 0..3 {
                        l[k] = l[k].min(s.min[k]);
                        h[k] = h[k].max(s.max[k]);
                    }
                }
                m.subdomains = build3d::boxes(&specs);
                (l, h)
            } else if shapes.iter().all(|s| s == BLOCK_HEX) {
                let mut subs = vec![];
                let mut l = [f64::INFINITY; 3];
                let mut h = [f64::NEG_INFINITY; 3];
                for b in blocks {
                    let r = rows(&self.q(b).text("corners"));
                    if r.len() != 8 || r.iter().any(|v| v.len() < 3) {
                        return Err(format!("{}: a hexahedron needs eight corners 'x y z; …'", b.name));
                    }
                    let p: [[f64; 3]; 8] = std::array::from_fn(|i| [r[i][0], r[i][1], r[i][2]]);
                    for c in &p {
                        for k in 0..3 {
                            l[k] = l[k].min(c[k]);
                            h[k] = h[k].max(c[k]);
                        }
                    }
                    subs.push(build3d::hexahedron(p, self.face_bcs(b, "walls", true)?));
                }
                mark_interfaces(&mut subs);
                m.subdomains = subs;
                (l, h)
            } else {
                return Err("3D cavity blocks must all be boxes or all hexahedra".into());
            };
            m.defaults.view = vec![lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]];
            return Ok(());
        }
        // 2D: polygon outline of a block, or the rectangle of the domain
        let (outer, polygon_cell) = match blocks {
            [] => {
                let (lo, hi) = (dp.vec3("lo")?, dp.vec3("hi")?);
                let b = self.face_bcs(d, "boundaries", false)?;
                // rect edges: bottom (y min), right (x max), top (y max), left (x min)
                (Poly2 { pts: rect(lo[0], lo[1], hi[0], hi[1]), bcs: vec![b[2].clone(), b[1].clone(), b[3].clone(), b[0].clone()] }, false)
            }
            [b] if self.q(b).choice("shape") == BLOCK_POLY => {
                let pts = self.vertices(b, "vertices")?;
                let n = pts.len();
                let bcs = self.edge_bcs(b, "walls", n, &Bc::Rigid)?.unwrap_or_else(|| vec![Bc::Rigid; n]);
                (Poly2 { pts, bcs }, true)
            }
            _ => return Err("a 2D cavity takes one Acoustic Block with the 'Polygon outline (2D)' shape".into()),
        };
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for p in &outer.pts {
            for k in 0..2 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        if obstacles.is_empty() && !polygon_cell {
            m.subdomains = vec![build2d::convex_polygon(&outer)];
        } else {
            let mut holes = vec![];
            for o in obstacles {
                holes.push(self.polygon(o)?);
            }
            m.subdomains = build2d::auto_partition(&Region2 { outer: Some(outer), holes, circle: None })?;
        }
        let pad = 0.05 * (hi[0] - lo[0]).max(hi[1] - lo[1]);
        m.defaults.view = vec![lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad];
        Ok(())
    }
}
