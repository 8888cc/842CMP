//! Bounded FBX geometry import using the pure-Rust fbx-rs reader.
//!
//! Node and geometric transforms are baked into imported vertex positions.
//! The current editor scene stores polygon geometry only, so FBX materials,
//! UVs, normals, skins, blend shapes, and animation are reported as omitted.

use atefortussi_mesh_core::{Mesh, Transform};
use atefortussi_scene_core::Scene;
use glam::Vec3;

use super::{AssetIoError, ImportReport};

const MAX_VERTICES: usize = 2_000_000;
const MAX_TRIANGLES: usize = 2_000_000;
const MAX_FBX_ALLOCATION: usize = 256 * 1024 * 1024;
const MAX_FBX_DECOMPRESSED: usize = 128 * 1024 * 1024;

/// Import binary or ASCII FBX geometry from memory.
///
/// The parser is pure Rust and accepts FBX 5.8/6.x and 7.1–7.7. Mesh instances
/// become separate scene objects, with node and geometric transforms baked
/// into their vertices. Unsupported data is reported in the returned report.
pub fn import_fbx(scene: &mut Scene, input: &[u8]) -> Result<ImportReport, AssetIoError> {
    if input.len() > super::MAX_INPUT_BYTES {
        return Err(AssetIoError::InputTooLarge);
    }

    let mut limits = fbx_rs::Limits::default();
    limits.max_input_bytes = super::MAX_INPUT_BYTES;
    limits.max_allocation = MAX_FBX_ALLOCATION;
    limits.max_decompressed_bytes = MAX_FBX_DECOMPRESSED;
    limits.max_array_elements = 6_000_000;
    limits.max_nodes = 1_000_000;
    limits.max_properties = 2_000_000;
    limits.max_objects = 100_000;
    limits.max_connections = 500_000;
    limits.max_string_length = 1024 * 1024;
    limits.max_animation_keys = 1_000_000;
    limits.max_deformer_work = 4_000_000;
    limits.max_animation_work = 4_000_000;
    limits.max_meshes = 20_000;
    limits.max_layers = 100_000;
    limits.max_face_vertices = 100_000;
    limits.max_triangulation_work = 4_000_000;

    let imported = fbx_rs::load_with_limits(
        input,
        &fbx_rs::LoadOptions::default(),
        &limits,
    )
    .map_err(|error| AssetIoError::Fbx(error.to_string()))?;

    let mut pending = Vec::<(String, Mesh)>::new();
    let mut warnings = imported.warnings().to_vec();
    let mut vertex_count = 0usize;
    let mut triangle_count = 0usize;

    for node in imported.nodes() {
        let Some(mesh_index) = node.mesh() else {
            continue;
        };
        let source_mesh = imported
            .meshes()
            .get(mesh_index)
            .ok_or_else(|| AssetIoError::Fbx("node references a missing mesh".into()))?;

        let source_positions = source_mesh.positions().values();
        let corner_positions = source_mesh.positions().indices();
        let source_triangles = source_mesh.triangles();

        if source_positions.is_empty() || source_triangles.is_empty() {
            warnings.push(format!(
                "Skipped empty FBX mesh '{}'.",
                source_mesh.name()
            ));
            continue;
        }
        if source_triangles.len() % 3 != 0 || corner_positions.is_empty() {
            return Err(AssetIoError::Fbx(format!(
                "mesh '{}' has an invalid triangulated index buffer",
                source_mesh.name()
            )));
        }

        vertex_count = vertex_count
            .checked_add(source_positions.len())
            .ok_or(AssetIoError::GeometryLimit)?;
        triangle_count = triangle_count
            .checked_add(source_triangles.len() / 3)
            .ok_or(AssetIoError::GeometryLimit)?;
        if vertex_count > MAX_VERTICES || triangle_count > MAX_TRIANGLES {
            return Err(AssetIoError::GeometryLimit);
        }

        let world = node.geometry_to_world();
        let mut vertices = Vec::with_capacity(source_positions.len());
        for &position in source_positions {
            let world_position = world.transform_point(position);
            if world_position.iter().any(|value| !value.is_finite()) {
                return Err(AssetIoError::Fbx(
                    "FBX transform produced a non-finite vertex".into(),
                ));
            }
            let vertex = Vec3::new(
                to_editor_coordinate(world_position[0])?,
                to_editor_coordinate(world_position[1])?,
                to_editor_coordinate(world_position[2])?,
            );
            vertices.push(vertex);
        }

        let mut faces = Vec::with_capacity(source_triangles.len() / 3);
        for triangle in source_triangles.chunks_exact(3) {
            let mut face = Vec::with_capacity(3);
            for &corner in triangle {
                let corner_index = usize::try_from(corner)
                    .map_err(|_| AssetIoError::GeometryLimit)?;
                let position_index = *corner_positions
                    .get(corner_index)
                    .ok_or_else(|| {
                        AssetIoError::Fbx("triangle references a missing polygon corner".into())
                    })?;
                let position_index_usize = usize::try_from(position_index)
                    .map_err(|_| AssetIoError::GeometryLimit)?;
                if position_index_usize >= vertices.len() {
                    return Err(AssetIoError::Fbx(
                        "polygon corner references a missing control point".into(),
                    ));
                }
                face.push(position_index);
            }
            faces.push(face);
        }

        let mesh = Mesh::new(vertices, faces)?;
        let name = if !node.name().trim().is_empty() {
            node.name()
        } else if !source_mesh.name().trim().is_empty() {
            source_mesh.name()
        } else {
            "FBX Object"
        };
        pending.push((name.to_owned(), mesh));
    }

    if pending.is_empty() {
        return Err(AssetIoError::EmptyGeometry);
    }

    if !imported.materials().is_empty()
        || imported.meshes().iter().any(|mesh| {
            mesh.normals().is_some() || !mesh.uv_sets().is_empty() || !mesh.color_sets().is_empty()
        })
    {
        warnings.push(
            "FBX materials, normals, UVs, and vertex colors are not retained by the current scene model."
                .into(),
        );
    }
    if !imported.skin_deformers().is_empty()
        || !imported.blend_deformers().is_empty()
        || !imported.animation_stacks().is_empty()
    {
        warnings.push(
            "FBX rigging, skin weights, blend shapes, and animation are parsed by the format library but are not yet transferred into the editor scene."
                .into(),
        );
    }
    if !imported.unsupported().is_empty() {
        warnings.push(format!(
            "The FBX file contains {} unsupported non-mesh scene element(s).",
            imported.unsupported().len()
        ));
    }

    // Stage all objects before replacing the destination so malformed meshes
    // or exhausted object IDs cannot leave a partially imported scene.
    let mut staged = scene.clone();
    let mut object_ids = Vec::with_capacity(pending.len());
    for (name, mesh) in pending {
        object_ids.push(staged.add_object(name, mesh, Transform::default())?);
    }
    *scene = staged;

    Ok(ImportReport {
        object_ids,
        warnings,
    })
}

fn to_editor_coordinate(value: f64) -> Result<f32, AssetIoError> {
    if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
        return Err(AssetIoError::Fbx(
            "FBX vertex exceeds the editor's coordinate range".into(),
        ));
    }
    #[allow(clippy::cast_possible_truncation)]
    let converted = value as f32;
    if !converted.is_finite() {
        return Err(AssetIoError::Fbx(
            "FBX vertex exceeds the editor's coordinate range".into(),
        ));
    }
    Ok(converted)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRIANGLE_FBX: &[u8] = br#"; FBX 7.4.0 project file
FBXHeaderExtension: {
    FBXVersion: 7400
}
Objects: {
    Geometry: 1, "Geometry::Tri", "Mesh" {
        Vertices: *9 { a: 0,0,0, 1,0,0, 0,1,0 }
        PolygonVertexIndex: *3 { a: 0,1,-3 }
    }
    Model: 2, "Model::Tri", "Mesh" {
    }
}
Connections: {
    C: "OO",1,2
    C: "OO",2,0
}
"#;

    #[test]
    fn imports_ascii_fbx_triangle_and_bakes_world_geometry() {
        let mut scene = Scene::default();
        let report = import_fbx(&mut scene, TRIANGLE_FBX).unwrap();
        assert_eq!(report.object_ids.len(), 1);
        let object = scene.object(report.object_ids[0]).unwrap();
        assert_eq!(object.name(), "Tri");
        assert_eq!(object.mesh().vertices.len(), 3);
        assert_eq!(object.mesh().faces, vec![vec![0, 1, 2]]);
    }

    #[test]
    fn rejects_invalid_fbx_without_mutating_scene() {
        let mut scene = Scene::default();
        let original_id = scene
            .add_object(
                "Existing",
                Mesh::cube(1.0).unwrap(),
                Transform::default(),
            )
            .unwrap();
        let before = scene.clone();

        assert!(import_fbx(&mut scene, b"not an FBX file").is_err());
        assert_eq!(scene.len(), before.len());
        assert_eq!(scene.object(original_id).unwrap().name(), "Existing");
    }

    #[test]
    fn rejects_oversized_input_before_parsing() {
        let mut scene = Scene::default();
        let input = vec![0; super::super::MAX_INPUT_BYTES + 1];
        assert!(matches!(
            import_fbx(&mut scene, &input),
            Err(AssetIoError::InputTooLarge)
        ));
        assert!(scene.is_empty());
    }
}
