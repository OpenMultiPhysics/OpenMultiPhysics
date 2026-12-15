#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::geom::{GeomDim, GeomOp, GeometryAsset, ImportSource};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

const L: f64 = 0.5;
const H: f64 = 0.05;
const NX: usize = 40;
const NY: usize = 4;
const P: f64 = 1000.0;

/// Nastran bulk data of a solid cantilever of `NX × NY × NY` CHEXA elements: MAT1 (E = 210 GPa, ν = 0.3,
/// ρ = 7850 kg/m³), the root nodes clamped by SPC1 (123) and a total tip force of 1 kN in -z as FORCE cards.
fn deck_text() -> String {
    let id = |i: usize, j: usize, k: usize| 1 + i + (NX + 1) * (j + (NY + 1) * k);
    let mut s = String::from("$ cantilever of CHEXA elements: MAT1, SPC1 at the root, FORCE at the tip\nBEGIN BULK\n");
    for k in 0..=NY {
        for j in 0..=NY {
            for i in 0..=NX {
                s.push_str(&format!("GRID,{},,{:.9},{:.9},{:.9}\n", id(i, j, k), L * i as f64 / NX as f64, H * j as f64 / NY as f64, H * k as f64 / NY as f64));
            }
        }
    }
    let mut eid = 1;
    for k in 0..NY {
        for j in 0..NY {
            for i in 0..NX {
                let g = [id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k), id(i, j, k + 1), id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1)];
                s.push_str(&format!("{:<8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}+E{:<6}\n", "CHEXA", eid, 1, g[0], g[1], g[2], g[3], g[4], g[5], eid));
                s.push_str(&format!("{:<8}{:>8}{:>8}\n", format!("+E{eid}"), g[6], g[7]));
                eid += 1;
            }
        }
    }
    s.push_str("PSOLID,1,7\nMAT1,7,2.1+11,,.3,7850.\n");
    for k in 0..=NY {
        for j in 0..=NY {
            s.push_str(&format!("SPC1,1,123,{}\n", id(0, j, k)));
            s.push_str(&format!("FORCE,2,{},0,{},0.,0.,-1.\n", id(NX, j, k), P / ((NY + 1) * (NY + 1)) as f64));
        }
    }
    s.push_str("ENDDATA\n");
    s
}

pub fn build() -> Project {
    let mut b = B::new(
        "Nastran deck import - cantilever with SPC and FORCE cards",
        "A solid cantilever (0.5 × 0.05 × 0.05 m, 40 × 4 × 4 CHEXA) read from a Nastran bulk data deck that is embedded in the model. The deck's constraint set (SPC1, DOFs 123 on the root nodes), \
         its 25 FORCE cards (1 kN in -z in total on the tip nodes) and its MAT1 material (E = 210 GPa, ν = 0.3, ρ = 7850 kg/m³) are applied to the FE part by fe::deck::apply_deck: \
         two connection areas listing the deck's nodes, a fixed support (translations only) and a force, and the part's material. Check: Timoshenko beam, δ = P L³/(3 E I) + P L/(κ G A) with I = h⁴/12, κ = 5/6: \
         0.381 mm bending + 0.003 mm shear; the Hexa 8 mesh is within 6 % of it (see the test fea_deck_apply_matches_beam).",
    );
    let text = deck_text();
    let mut src = ImportSource { path: "cantilever.bdf".into(), ..Default::default() };
    src.embed_bytes(text.as_bytes());
    let part = b.add("fe_solid", "Deck part", 400.0, 200.0, &[("element", ch("Hexa 8 (corotational)")), ("gravity", Value::Bool(false))]);
    let asset = GeometryAsset { name: "cantilever.bdf".into(), dim: GeomDim::D3, features: vec![geom_union(GeomOp::VolumeImport { src })], ..Default::default() };
    b.set_geom_mesh(part, asset, ElemShape::Hex8, H / NY as f64, H / NY as f64, 1.0);
    let model = omp_core::fe::nastran::parse(&text).and_then(|d| d.to_model()).expect("deck parses");
    omp_core::fe::deck::apply_deck(&mut b.p, part, &model).expect("deck applies");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = false;
    s.gravity = [0.0; 3];
    b.p
}
