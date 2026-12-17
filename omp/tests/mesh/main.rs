//! Finite-element meshing and CAD import integration tests.

#[path = "../common/mod.rs"]
mod common;

mod cad_assembly_joints_become_constraints;
mod cad_batch_topology_relations_and_sweeps;
mod cad_documents_keep_model_links;
mod cad_rework_v5_facename_and_params;
mod cad_step_import;
mod csg_bracket_mesh_cases_and_cancel;
mod geom_boolean_ops;
mod geom_cache_invalidation;
mod geom_determinism;
mod geom_interface_persistence;
mod geom_migrate_v2_to_v3;
mod geom_multiregion_mesh;
mod geom_node_override;
mod geom_subassembly;
mod graded_line_mesh;
mod hex_mesh_curved_boundary;
mod mesh2d_outline_conforming;
mod mesh_boundary_layer_inflation;
mod mesh_boundary_not_jagged;
mod mesh_curvature_proximity_sizing;
mod mesh_curved_face_load_equilibrium;
mod mesh_demo_options;
mod mesh_line_on_curve;
mod mesh_periodic_pairing;
mod mesh_quality_metrics;
mod mesh_rivara_amr_l_shape;
mod mesh_spec_options;
mod mesh_swept_hex_mesh;
mod mesh_virtual_topology;
mod quadratic_and_hex_meshes;
mod shell_with_hole_meshes_quickly;
mod solidcraft_cad_assembly_and_conversion;
mod tet_mesh_bore_area_selection;
mod tet_mesh_curved_boundary_on_surface;
mod tet_mesh_of_csg_is_valid;
