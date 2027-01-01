//! Bounded, renderer-independent 3D asset import and export.
//!
//! The first adapter is Wavefront OBJ. Other formats are deliberately exposed
//! as recognized-but-not-yet-supported instead of silently accepting files.

use std::collections::HashMap;
use std::io::{self, Write};

use atefortussi_mesh_core::{Mesh, Transform, TransformError};
use atefortussi_scene_core::{Scene, SceneError};
use glam::Vec3;
use thiserror::Error;

mod dff;
mod fbx;
mod glb;
pub use dff::import_dff;
pub use fbx::import_fbx;
pub use glb::{export_glb, import_gltf};

const MAX_INPUT_BYTES: usize = 64 * 1024 * 1024;
const MAX_VERTICES: usize = 2_000_000;
const MAX_FACES: usize = 2_000_000;
const MAX_FACE_VERTICES: usize = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetFormat {
    Obj,
    Gltf,
    Glb,
    Fbx,
    Dff,
    Ply,
    Stl,
}

impl AssetFormat {
    pub fn from_extension(extension: &str) -> Option<Self> {
        match extension
            .trim_start_matches('.')
            .to_ascii_lowercase()
            .as_str()
        {
            "obj" => Some(Self::Obj),
            "gltf" => Some(Self::Gltf),
            "glb" => Some(Self::Glb),
            "fbx" => Some(Self::Fbx),
            "dff" => Some(Self::Dff),
            "ply" => Some(Self::Ply),
            "stl" => Some(Self::Stl),
            _ => None,
        }
    }

    pub fn can_import(self) -> bool {
        matches!(
            self,
            Self::Obj | Self::Gltf | Self::Glb | Self::Fbx | Self::Dff
        )
    }

    pub fn can_export(self) -> bool {
        matches!(self, Self::Obj | Self::Glb)
    }
}

#[derive(Debug, Error)]
pub enum AssetIoError {
    #[error("unsupported or not-yet-implemented format: {0:?}")]
    UnsupportedFormat(AssetFormat),
    #[error("input exceeds the {MAX_INPUT_BYTES}-byte safety limit")]
    InputTooLarge,
    #[error("OBJ line {line}: {message}")]
    ObjSyntax { line: usize, message: String },
    #[error("OBJ exceeds the configured geometry limits")]
    GeometryLimit,
    #[error("OBJ contains no polygonal geometry")]
    EmptyGeometry,
    #[error("glTF error: {0}")]
    Gltf(String),
    #[error("FBX error: {0}")]
    Fbx(String),
    #[error("DFF error: {0}")]
    Dff(String),
    #[error("export exceeds the configured asset size limit")]
    OutputTooLarge,
    #[error(transparent)]
    Mesh(#[from] atefortussi_mesh_core::MeshError),
    #[error(transparent)]
    Transform(#[from] TransformError),
    #[error(transparent)]
    Scene(#[from] SceneError),
    #[error(transparent)]
    Io(#[from] io::Error),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportReport {
    pub object_ids: Vec<u64>,
    pub warnings: Vec<String>,
}

/// Import Wavefront OBJ text. Faces may use positive or negative vertex indices;
/// texture and normal indices are accepted but intentionally not retained yet.
pub fn import_obj(scene: &mut Scene, input: &str) -> Result<ImportReport, AssetIoError> {
    if input.len() > MAX_INPUT_BYTES {
        return Err(AssetIoError::InputTooLarge);
    }

    let mut vertices = Vec::<Vec3>::new();
    let mut groups = Vec::<(String, Vec<Vec<u32>>)>::new();
    let mut current_name = "Object".to_owned();
    let mut current_faces = Vec::<Vec<u32>>::new();
    let mut face_count = 0usize;

    for (line_index, raw_line) in input.lines().enumerate() {
        let line_number = line_index + 1;
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(kind) = parts.next() else { continue };
        match kind {
            "v" => {
                let values = parse_floats(parts, 3, line_number)?;
                if vertices.len() >= MAX_VERTICES {
                    return Err(AssetIoError::GeometryLimit);
                }
                vertices.push(Vec3::new(values[0], values[1], values[2]));
            }
            "o" | "g" => {
                if !current_faces.is_empty() {
                    groups.push((current_name, std::mem::take(&mut current_faces)));
                }
                let name = parts.collect::<Vec<_>>().join(" ");
                current_name = if name.is_empty() {
                    format!("Object {}", groups.len() + 1)
                } else {
                    name
                };
            }
            "f" => {
                let tokens = parts.collect::<Vec<_>>();
                if tokens.len() < 3 {
                    return Err(obj_error(line_number, "face needs at least three vertices"));
                }
                if tokens.len() > MAX_FACE_VERTICES || face_count >= MAX_FACES {
                    return Err(AssetIoError::GeometryLimit);
                }
                let mut face = Vec::with_capacity(tokens.len());
                for token in tokens {
                    let vertex_token = token.split('/').next().unwrap_or("");
                    let raw_index = vertex_token
                        .parse::<i64>()
                        .map_err(|_| obj_error(line_number, "invalid face vertex index"))?;
                    if raw_index == 0 {
                        return Err(obj_error(
                            line_number,
                            "OBJ indices are one-based; zero is invalid",
                        ));
                    }
                    let resolved = if raw_index > 0 {
                        raw_index - 1
                    } else {
                        i64::try_from(vertices.len()).unwrap_or(i64::MAX) + raw_index
                    };
                    if resolved < 0
                        || usize::try_from(resolved).map_or(true, |i| i >= vertices.len())
                    {
                        return Err(obj_error(
                            line_number,
                            "face references a vertex that has not been defined",
                        ));
                    }
                    face.push(u32::try_from(resolved).map_err(|_| AssetIoError::GeometryLimit)?);
                }
                current_faces.push(face);
                face_count += 1;
            }
            _ => {
                // Materials, UVs, normals, smoothing and free-form statements are
                // ignored explicitly for this geometry-only first adapter.
            }
        }
    }
    if !current_faces.is_empty() {
        groups.push((current_name, current_faces));
    }
    if vertices.is_empty() || groups.is_empty() {
        return Err(AssetIoError::EmptyGeometry);
    }

    // Validate every mesh before mutating the destination scene.
    let mut pending = Vec::with_capacity(groups.len());
    for (name, faces) in groups {
        // Remap only referenced vertices per object. Cloning the entire global
        // vertex table for every OBJ group can multiply memory use dramatically.
        let mut remap = HashMap::<u32, u32>::new();
        let mut local_vertices = Vec::new();
        let mut local_faces = Vec::with_capacity(faces.len());
        for face in faces {
            let mut local_face = Vec::with_capacity(face.len());
            for source_index in face {
                let local_index = *remap.entry(source_index).or_insert_with(|| {
                    let local_index = u32::try_from(local_vertices.len())
                        .expect("local vertex count is bounded by the input vertex limit");
                    local_vertices.push(vertices[source_index as usize]);
                    local_index
                });
                local_face.push(local_index);
            }
            local_faces.push(local_face);
        }
        pending.push((name, Mesh::new(local_vertices, local_faces)?));
    }

    let mut staged_scene = scene.clone();
    let mut object_ids = Vec::with_capacity(pending.len());
    for (name, mesh) in pending {
        object_ids.push(staged_scene.add_object(name, mesh, Transform::default())?);
    }
    *scene = staged_scene;

    Ok(ImportReport {
        object_ids,
        warnings: vec![
            "OBJ materials, UV coordinates, normals, and smoothing groups are not imported yet."
                .to_owned(),
        ],
    })
}

fn parse_floats<'a>(
    parts: impl Iterator<Item = &'a str>,
    required: usize,
    line: usize,
) -> Result<Vec<f32>, AssetIoError> {
    let values = parts
        .take(required)
        .map(|part| {
            part.parse::<f32>()
                .map_err(|_| obj_error(line, "invalid vertex coordinate"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if values.len() != required || values.iter().any(|value| !value.is_finite()) {
        return Err(obj_error(line, "vertex needs three finite coordinates"));
    }
    Ok(values)
}

fn obj_error(line: usize, message: &str) -> AssetIoError {
    AssetIoError::ObjSyntax {
        line,
        message: message.to_owned(),
    }
}

/// Export all scene objects as world-space Wavefront OBJ geometry.
pub fn export_obj<W: Write>(scene: &Scene, mut output: W) -> Result<(), AssetIoError> {
    let mut vertex_offset = 1u64;
    for object in scene.objects() {
        let matrix = object.transform().matrix()?;
        writeln!(output, "o {}", safe_obj_name(object.name()))?;
        for vertex in &object.mesh().vertices {
            let world = matrix.transform_point3(*vertex);
            if !world.is_finite() {
                return Err(AssetIoError::Mesh(
                    atefortussi_mesh_core::MeshError::NonFiniteResult,
                ));
            }
            writeln!(output, "v {:.9} {:.9} {:.9}", world.x, world.y, world.z)?;
        }
        for face in &object.mesh().faces {
            write!(output, "f")?;
            for index in face {
                let global = vertex_offset
                    .checked_add(u64::from(*index))
                    .ok_or(AssetIoError::GeometryLimit)?;
                write!(output, " {global}")?;
            }
            writeln!(output)?;
        }
        vertex_offset = vertex_offset
            .checked_add(
                u64::try_from(object.mesh().vertices.len())
                    .map_err(|_| AssetIoError::GeometryLimit)?,
            )
            .ok_or(AssetIoError::GeometryLimit)?;
    }
    Ok(())
}

fn safe_obj_name(name: &str) -> String {
    let cleaned = name
        .chars()
        .map(|ch| if ch.is_control() { '_' } else { ch })
        .collect::<String>();
    if cleaned.trim().is_empty() {
        "Object".to_owned()
    } else {
        cleaned
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_common_interchange_extensions_case_insensitively() {
        assert_eq!(AssetFormat::from_extension(".GLB"), Some(AssetFormat::Glb));
        assert_eq!(AssetFormat::from_extension("fbx"), Some(AssetFormat::Fbx));
        assert_eq!(AssetFormat::from_extension("dff"), Some(AssetFormat::Dff));
        assert_eq!(AssetFormat::from_extension("unknown"), None);
        assert!(AssetFormat::Fbx.can_import());
        assert!(AssetFormat::Dff.can_import());
        assert!(!AssetFormat::Dff.can_export());
        assert!(AssetFormat::Gltf.can_import());
        assert!(AssetFormat::Glb.can_import());
        assert!(AssetFormat::Glb.can_export());
        assert!(!AssetFormat::Gltf.can_export());
    }

    #[test]
    fn imports_objects_and_negative_indices() {
        let input = "o Triangle\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\n";
        let mut scene = Scene::default();
        let report = import_obj(&mut scene, input).unwrap();
        assert_eq!(report.object_ids.len(), 1);
        let object = scene.object(report.object_ids[0]).unwrap();
        assert_eq!(object.name(), "Triangle");
        assert_eq!(object.mesh().faces, vec![vec![0, 1, 2]]);
    }

    #[test]
    fn groups_only_copy_the_vertices_their_faces_use() {
        let input = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 5 5 5\no First\nf 1 2 3\no Second\nf 2 3 4\n";
        let mut scene = Scene::default();
        let report = import_obj(&mut scene, input).unwrap();
        assert_eq!(
            scene
                .object(report.object_ids[0])
                .unwrap()
                .mesh()
                .vertices
                .len(),
            3
        );
        assert_eq!(
            scene
                .object(report.object_ids[1])
                .unwrap()
                .mesh()
                .vertices
                .len(),
            3
        );
    }

    #[test]
    fn rejects_zero_forward_and_non_finite_indices_or_coordinates_atomically() {
        for input in [
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 2 3",
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4",
            "v NaN 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3",
        ] {
            let mut scene = Scene::default();
            assert!(import_obj(&mut scene, input).is_err());
            assert!(scene.is_empty());
        }
    }

    #[test]
    fn export_import_round_trip_preserves_world_geometry() {
        let mut source = Scene::default();
        let mesh = Mesh::cube(2.0).unwrap();
        let id = source
            .add_object("Cube", mesh, Transform::default())
            .unwrap();
        let mut transform = source.object(id).unwrap().transform();
        transform.set_position(Vec3::new(3.0, 2.0, 1.0)).unwrap();
        source.set_transform(id, transform).unwrap();

        let mut bytes = Vec::new();
        export_obj(&source, &mut bytes).unwrap();
        let mut loaded = Scene::default();
        let report = import_obj(&mut loaded, std::str::from_utf8(&bytes).unwrap()).unwrap();
        let imported = loaded.object(report.object_ids[0]).unwrap();
        assert_eq!(imported.mesh().vertices[0], Vec3::new(2.0, 1.0, 0.0));
    }

    #[test]
    fn export_offsets_indices_between_objects() {
        let mut scene = Scene::default();
        for name in ["A", "B"] {
            scene
                .add_object(name, Mesh::cube(1.0).unwrap(), Transform::default())
                .unwrap();
        }
        let mut output = Vec::new();
        export_obj(&scene, &mut output).unwrap();
        let text = String::from_utf8(output).unwrap();
        assert!(text.contains("f 9 12 11 10"));
    }
}
