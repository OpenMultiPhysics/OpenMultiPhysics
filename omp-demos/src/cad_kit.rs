//! Building blocks of the examples that are made as a CAD assembly: parts (one component each), joints between them
//! and motors, converted to a model as "Convert to model" in the Geometry workspace does it.
//!
//! Lengths and positions are in millimeters, as in the design.

use omp_core::geom::CadDocument;
use omp_core::geom::solidcraft_bridge::convert_cad_document_with_notes;
use omp_core::model::Project;
use omp_cad::{JointMotorKind, JointMotorSpec};
use serde_json::{Value as Json, json};
use solidcraft_embed::SolidCraftHost;

pub struct CadAssembly {
    host: SolidCraftHost,
    doc: CadDocument,
}

impl CadAssembly {
    /// An empty design whose parts are of the library material `material`.
    pub fn new(name: &str, material: &str) -> Self {
        let doc = CadDocument { name: name.into(), default_material_id: Some(material.into()), ..Default::default() };
        Self { host: SolidCraftHost::new(name), doc }
    }

    pub fn run(&mut self, command: &str, params: Json) -> Result<Json, String> {
        self.host.execute(command, params).map_err(|e| format!("{command}: {e}"))
    }

    /// A named dimension, which is a case parameter of the model.
    pub fn parameter(&mut self, name: &str, value: &str, comment: &str) -> Result<(), String> {
        self.host.add_parameter(name, value, "mm", comment).map(|_| ())
    }

    /// The component `name`, whose shape is made by `shape`. The first part is grounded.
    pub fn part(
        &mut self,
        name: &str,
        shape: impl FnOnce(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        self.run("component.create", json!({ "name": name }))?;
        shape(self)?;
        self.run("component.activate", json!({ "component": "root" }))?;
        Ok(())
    }

    /// Adds a joint of `kind` at `point` with its axis along `axis`. `moving` moves relative to `base`.
    pub fn joint(
        &mut self,
        kind: &str,
        name: &str,
        [base, moving]: [&str; 2],
        point: Json,
        axis: [f64; 3],
    ) -> Result<u64, String> {
        let side = |part: &str| json!({ "occurrence": format!("{part}:1"), "point": point, "z": axis });
        let params = json!({
            "type": kind, "name": name, "flip": true, "a": side(base), "b": side(moving), "quiet": true
        });
        self.run("joint.create", params)?["joint"].as_u64().ok_or_else(|| format!("joint '{name}' has no ID"))
    }

    /// Turns revolute joint `joint` at a constant speed in rad/s.
    pub fn speed_motor(&mut self, joint: u64, speed: f64) {
        let motor = JointMotorSpec { kind: JointMotorKind::Rotational, mode: "Speed".into(), value: speed };
        self.doc.joint_motors.insert(joint, motor);
    }

    /// The model of the design.
    pub fn model(mut self) -> Result<Project, String> {
        self.doc.design_json = self.host.to_design_json()?;
        let (p, notes) = convert_cad_document_with_notes(&self.doc, &Project::default())?;
        if notes.is_empty() { Ok(p) } else { Err(notes.join(" ")) }
    }
}

/// The example `name`; if its design can't be made, an empty model that says why.
pub fn example(name: &str, description: &str, made: Result<Project, String>) -> Project {
    let (mut p, description) = match made {
        Ok(p) => (p, description.to_string()),
        Err(e) => (Project::default(), format!("The CAD design of this example can't be made: {e}")),
    };
    p.name = name.into();
    p.description = description;
    p
}
