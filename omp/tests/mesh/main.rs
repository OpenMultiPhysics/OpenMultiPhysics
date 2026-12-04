//! Finite-element meshing and CAD import integration tests.

#[path = "../common/mod.rs"]
mod common;

mod cad_step_import;
mod graded_line_mesh;
mod hex_mesh_curved_boundary;
mod mesh2d_outline_conforming;
mod mesh_boundary_not_jagged;
mod mesh_curved_face_load_equilibrium;
mod mesh_line_on_curve;
mod quadratic_and_hex_meshes;
mod shell_with_hole_meshes_quickly;
mod tet_mesh_bore_area_selection;
mod tet_mesh_curved_boundary_on_surface;
mod tet_mesh_of_csg_is_valid;
