//! CAD designs of the parts of the examples.
//!
//! The parts of an example open as native CAD designs in the Geometry workspace: each is a [`CadDocument`] to which its
//! geometry is linked. Making a design takes up to some seconds, so the designs are made ahead of time
//! (`cargo run --release -p omp --example update_cad_designs`) and kept in `cad_designs.json.gz`. A geometry keeps the
//! shape that the example gives it until the design is edited.
//!
//! A part has a design if only its shape matters to the model: rigid bodies without contact, and the solid parts in
//! [`FE_PARTS`]. Contact and structured meshes depend on which primitive a shape is.

use omp_core::geom::eval::case_env;
use omp_core::geom::solidcraft_bridge::geom_asset_to_cad_document;
use omp_core::geom::{CadDocument, CadSourceRef, CadSourceTarget, GeomDim, GeomOp, GeomSelector, GeometryAsset};
use omp_core::model::{Component, Project, Value};
use serde::{Deserialize, Serialize};
use solidcraft_embed::SolidCraftHost;
use std::collections::{BTreeMap, HashSet};
use std::io::{Read, Write};
use std::sync::OnceLock;

/// Examples whose finite-element parts have a design, too: tetrahedral meshes of solids with holes, ribs or bores.
const FE_PARTS: [&str; 3] = ["csg_bracket", "wbm_engine_block", "wbm_gearbox"];

/// The design of one geometry.
#[derive(Clone, Serialize, Deserialize)]
struct PartDesign {
    /// Fingerprint of the geometry from which the design was made.
    of: u64,
    body: String,
    occurrence_id: u64,
    design_json: String,
}

/// Designs by example ID and geometry name.
type Designs = BTreeMap<String, BTreeMap<String, PartDesign>>;

fn designs() -> &'static Designs {
    static DESIGNS: OnceLock<Designs> = OnceLock::new();
    DESIGNS.get_or_init(|| {
        let mut text = String::new();
        let mut file = flate2::read::GzDecoder::new(include_bytes!("cad_designs.json.gz").as_slice());
        match file.read_to_string(&mut text) {
            Ok(_) => serde_json::from_str(&text).unwrap_or_default(),
            Err(_) => Designs::new(),
        }
    })
}

/// FNV-1a hash of everything that determines the shape.
fn fingerprint(asset: &GeometryAsset) -> u64 {
    let text = serde_json::to_string(&(&asset.name, &asset.plane, &asset.features)).unwrap_or_default();
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// Whether `asset` gets a design (see the module description).
fn has_design(id: &str, p: &Project, asset: &GeometryAsset) -> bool {
    let shape_only = |c: &Component| match c.kind.as_str() {
        "body" => !matches!(c.params.get("collide"), Some(Value::Bool(true) | Value::Param(_))),
        "fe_solid" => FE_PARTS.contains(&id),
        _ => false,
    };
    let mut users = p.components.iter().filter(|c| c.geom.as_ref().is_some_and(|g| g.asset_id == asset.id)).peekable();
    let regions: HashSet<_> = asset.features.iter().filter(|f| f.enabled).map(|f| &f.region).collect();
    let on_numbered_face =
        asset.interfaces.iter().flat_map(|i| &i.selectors).any(|s| matches!(s, GeomSelector::CadFace { .. }));
    let imported = asset.features.iter().any(|f| matches!(f.shape, GeomOp::SurfaceImport { .. }));
    asset.cad_source.is_none()
        && !imported
        && asset.dim == GeomDim::D3
        && regions.len() == 1
        && !on_numbered_face
        && users.peek().is_some()
        && users.all(shape_only)
}

/// Links the geometries of example `id` to their designs.
pub fn link(id: &str, mut p: Project) -> Project {
    let Some(parts) = designs().get(id) else { return p };
    for i in 0..p.geometries.len() {
        let asset = &p.geometries[i];
        let Some(part) = parts.get(&asset.name).filter(|d| d.of == fingerprint(asset)) else { continue };
        let material = p
            .components
            .iter()
            .filter(|c| c.geom.as_ref().is_some_and(|g| g.asset_id == asset.id))
            .find_map(|c| c.material.clone());
        let doc = CadDocument {
            name: asset.name.clone(),
            design_json: part.design_json.clone(),
            default_material_id: material,
            ..Default::default()
        };
        let doc_id = p.add_cad_document(doc);
        let target = CadSourceTarget::Body { name: part.body.clone(), occurrence_id: part.occurrence_id };
        p.geometries[i].cad_source = Some(CadSourceRef { doc_id, target });
    }
    p
}

/// Makes the designs of all examples: the contents for `cad_designs.json.gz`, and one line for each part that should
/// have a design but can't. A design that is up to date is kept.
pub fn make() -> Result<(Vec<u8>, Vec<String>), String> {
    let mut all = Designs::new();
    let mut left_out = Vec::new();
    for e in super::all_entries() {
        let p = super::layout::arrange_demo(e.id, (e.build_raw)());
        let mut names = HashSet::new();
        for asset in p.geometries.iter().filter(|a| has_design(e.id, &p, a)) {
            if !names.insert(&asset.name) {
                left_out.push(format!("{}: there are several geometries '{}'", e.id, asset.name));
                continue;
            }
            let of = fingerprint(asset);
            let made = match designs().get(e.id).and_then(|d| d.get(&asset.name)).filter(|d| d.of == of) {
                Some(current) => Ok(current.clone()),
                None => design_of(&p, asset, of),
            };
            match made {
                Ok(d) => {
                    all.entry(e.id.to_string()).or_default().insert(asset.name.clone(), d);
                }
                Err(why) => left_out.push(format!("{}: {}: {why}", e.id, asset.name)),
            }
        }
    }
    let text = serde_json::to_vec(&all).map_err(|e| e.to_string())?;
    let mut file = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
    file.write_all(&text).map_err(|e| e.to_string())?;
    Ok((file.finish().map_err(|e| e.to_string())?, left_out))
}

fn design_of(p: &Project, asset: &GeometryAsset, of: u64) -> Result<PartDesign, String> {
    let design_json = geom_asset_to_cad_document(asset, &case_env(&p.cases, 0))?.design_json;
    let bodies = SolidCraftHost::from_design_json(&design_json)?.bodies_si();
    let [body] = bodies.as_slice() else {
        return Err(format!("'{}' makes {} separate bodies in CAD", asset.name, bodies.len()));
    };
    Ok(PartDesign { of, body: body.name.clone(), occurrence_id: body.occurrence_id, design_json })
}

/// Geometries whose design was made from another shape than they have now.
pub fn outdated() -> Vec<String> {
    let mut out = Vec::new();
    for e in super::all_entries() {
        let p = super::layout::arrange_demo(e.id, (e.build_raw)());
        for asset in &p.geometries {
            let made = designs().get(e.id).and_then(|d| d.get(&asset.name));
            if made.is_some_and(|d| d.of != fingerprint(asset)) {
                out.push(format!("{}: {}", e.id, asset.name));
            }
        }
    }
    out
}
