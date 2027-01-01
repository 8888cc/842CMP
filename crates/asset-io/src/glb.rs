//! In-memory glTF 2.0 import and GLB export.
//!
//! External buffer paths are rejected for safe Android in-memory operation.
//! Geometry is flattened; materials, skins, animation and textures are not retained.

use std::io::Write;

use atefortussi_mesh_core::{Mesh, Transform};
use atefortussi_scene_core::Scene;
use glam::{Mat4, Vec3};
use serde_json::{Value, json};

use super::{AssetIoError, ImportReport};

const GLB_MAGIC: u32 = 0x4654_6C67;
const JSON_CHUNK: u32 = 0x4E4F_534A;
const BIN_CHUNK: u32 = 0x004E_4942;
const MAX_VERTICES: usize = 2_000_000;
const MAX_TRIANGLES: usize = 2_000_000;
const MAX_NODES: usize = 2_000_000;
const MAX_NODE_DEPTH: usize = 256;

/// Import a GLB or self-contained glTF JSON document from memory.
pub fn import_gltf(scene: &mut Scene, input: &[u8]) -> Result<ImportReport, AssetIoError> {
    if input.len() > super::MAX_INPUT_BYTES {
        return Err(AssetIoError::InputTooLarge);
    }

    let parsed =
        gltf::Gltf::from_slice(input).map_err(|error| AssetIoError::Gltf(error.to_string()))?;
    for buffer in parsed.document.buffers() {
        if let gltf::buffer::Source::Uri(uri) = buffer.source() {
            if !uri.starts_with("data:") {
                return Err(AssetIoError::Gltf(
                    "external buffer URIs are not supported by in-memory import".into(),
                ));
            }
        }
        if buffer.length() > super::MAX_INPUT_BYTES {
            return Err(AssetIoError::InputTooLarge);
        }
    }

    let buffers = gltf::import_buffers(&parsed.document, None, parsed.blob)
        .map_err(|error| AssetIoError::Gltf(error.to_string()))?;
    let mut build = ImportBuild::new(&buffers);

    if let Some(active_scene) = parsed
        .document
        .default_scene()
        .or_else(|| parsed.document.scenes().next())
    {
        for node in active_scene.nodes() {
            build.visit_node(node, Mat4::IDENTITY)?;
        }
    } else {
        build.warnings.push(
            "No glTF scene was defined; mesh definitions were imported without node transforms."
                .into(),
        );
        for mesh in parsed.document.meshes() {
            for primitive in mesh.primitives() {
                build.append_primitive(
                    &primitive,
                    Mat4::IDENTITY,
                    mesh.name().unwrap_or("Mesh"),
                )?;
            }
        }
    }

    if build.pending.is_empty() {
        return Err(AssetIoError::EmptyGeometry);
    }

    let mut staged = scene.clone();
    let mut object_ids = Vec::with_capacity(build.pending.len());
    for (name, mesh) in build.pending {
        object_ids.push(staged.add_object(name, mesh, Transform::default())?);
    }
    *scene = staged;

    build.warnings.push(
        "Materials, textures, UVs, normals, skins, and animations are not retained yet.".into(),
    );
    Ok(ImportReport {
        object_ids,
        warnings: build.warnings,
    })
}

struct ImportBuild<'a> {
    buffers: &'a [gltf::buffer::Data],
    pending: Vec<(String, Mesh)>,
    warnings: Vec<String>,
    vertex_count: usize,
    triangle_count: usize,
    node_count: usize,
}

impl<'a> ImportBuild<'a> {
    fn new(buffers: &'a [gltf::buffer::Data]) -> Self {
        Self {
            buffers,
            pending: Vec::new(),
            warnings: Vec::new(),
            vertex_count: 0,
            triangle_count: 0,
            node_count: 0,
        }
    }

    fn visit_node(
        &mut self,
        root: gltf::Node<'_>,
        parent: Mat4,
    ) -> Result<(), AssetIoError> {
        let mut stack = vec![(root, parent, 0usize)];
        while let Some((node, parent_transform, depth)) = stack.pop() {
            self.node_count = self
                .node_count
                .checked_add(1)
                .ok_or(AssetIoError::GeometryLimit)?;
            if self.node_count > MAX_NODES || depth > MAX_NODE_DEPTH {
                return Err(AssetIoError::GeometryLimit);
            }

            let world = parent_transform * Mat4::from_cols_array_2d(&node.transform().matrix());
            if !world.is_finite() {
                return Err(AssetIoError::Gltf(
                    "node transform is non-finite".into(),
                ));
            }

            if let Some(mesh) = node.mesh() {
                let name = node.name().or(mesh.name()).unwrap_or("Mesh");
                for primitive in mesh.primitives() {
                    self.append_primitive(&primitive, world, name)?;
                }
            }

            let children = node.children().collect::<Vec<_>>();
            for child in children.into_iter().rev() {
                stack.push((child, world, depth + 1));
            }
        }
        Ok(())
    }

    fn append_primitive(
        &mut self,
        primitive: &gltf::Primitive<'_>,
        transform: Mat4,
        name: &str,
    ) -> Result<(), AssetIoError> {
        let mode = primitive.mode();
        if !matches!(
            mode,
            gltf::mesh::Mode::Triangles
                | gltf::mesh::Mode::TriangleStrip
                | gltf::mesh::Mode::TriangleFan
        ) {
            self.warnings
                .push(format!("Skipped non-triangle primitive in '{name}'."));
            return Ok(());
        }

        let reader =
            primitive.reader(|buffer| self.buffers.get(buffer.index()).map(|data| &data[..]));
        let Some(positions) = reader.read_positions() else {
            self.warnings
                .push(format!("Skipped primitive without POSITION data in '{name}'."));
            return Ok(());
        };
        let source_positions = positions.collect::<Vec<_>>();
        if source_positions.is_empty() {
            return Ok(());
        }

        self.vertex_count = self
            .vertex_count
            .checked_add(source_positions.len())
            .ok_or(AssetIoError::GeometryLimit)?;
        if self.vertex_count > MAX_VERTICES {
            return Err(AssetIoError::GeometryLimit);
        }

        let vertices = source_positions
            .into_iter()
            .map(|position| transform.transform_point3(Vec3::from(position)))
            .collect::<Vec<_>>();
        if vertices.iter().any(|vertex| !vertex.is_finite()) {
            return Err(AssetIoError::Gltf(
                "transformed vertex is non-finite".into(),
            ));
        }

        let indices = reader
            .read_indices()
            .map(|values| values.into_u32().collect::<Vec<_>>())
            .unwrap_or_else(|| (0..vertices.len() as u32).collect());
        if indices
            .iter()
            .any(|&index| index as usize >= vertices.len())
        {
            return Err(AssetIoError::Gltf(
                "primitive index is outside POSITION data".into(),
            ));
        }

        let mut faces = Vec::new();
        match mode {
            gltf::mesh::Mode::Triangles => {
                if indices.len() % 3 != 0 {
                    return Err(AssetIoError::Gltf(
                        "TRIANGLES index count is not divisible by three".into(),
                    ));
                }
                for triangle in indices.chunks_exact(3) {
                    if triangle[0] != triangle[1]
                        && triangle[1] != triangle[2]
                        && triangle[0] != triangle[2]
                    {
                        faces.push(triangle.to_vec());
                    }
                }
            }
            gltf::mesh::Mode::TriangleStrip => {
                for index in 0..indices.len().saturating_sub(2) {
                    let (a, b) = if index % 2 == 0 {
                        (indices[index], indices[index + 1])
                    } else {
                        (indices[index + 1], indices[index])
                    };
                    let c = indices[index + 2];
                    if a != b && b != c && a != c {
                        faces.push(vec![a, b, c]);
                    }
                }
            }
            gltf::mesh::Mode::TriangleFan => {
                for index in 1..indices.len().saturating_sub(1) {
                    let (a, b, c) = (indices[0], indices[index], indices[index + 1]);
                    if a != b && b != c && a != c {
                        faces.push(vec![a, b, c]);
                    }
                }
            }
            _ => unreachable!("primitive mode was checked above"),
        }

        if faces.is_empty() {
            self.warnings
                .push(format!("Skipped primitive without complete triangles in '{name}'."));
            return Ok(());
        }
        self.triangle_count = self
            .triangle_count
            .checked_add(faces.len())
            .ok_or(AssetIoError::GeometryLimit)?;
        if self.triangle_count > MAX_TRIANGLES {
            return Err(AssetIoError::GeometryLimit);
        }

        let mesh = Mesh::new(vertices, faces)?;
        self.pending
            .push((format!("{name} {}", self.pending.len() + 1), mesh));
        Ok(())
    }
}

/// Export the complete scene to a self-contained GLB 2.0 byte stream.
pub fn export_glb<W: Write>(scene: &Scene, mut output: W) -> Result<(), AssetIoError> {
    if scene.is_empty() {
        return Err(AssetIoError::EmptyGeometry);
    }

    let mut binary = Vec::<u8>::new();
    let (mut views, mut accessors, mut meshes, mut nodes) = (
        Vec::<Value>::new(),
        Vec::<Value>::new(),
        Vec::<Value>::new(),
        Vec::<Value>::new(),
    );
    let (mut vertex_count, mut index_count) = (0usize, 0usize);

    for (object_index, object) in scene.objects().enumerate() {
        let matrix = object.transform().matrix()?;
        let positions = object
            .mesh()
            .vertices
            .iter()
            .map(|vertex| matrix.transform_point3(*vertex))
            .collect::<Vec<_>>();
        if positions.iter().any(|vertex| !vertex.is_finite()) {
            return Err(AssetIoError::Gltf(
                "world-space vertex is non-finite".into(),
            ));
        }

        vertex_count = vertex_count
            .checked_add(positions.len())
            .ok_or(AssetIoError::GeometryLimit)?;
        if vertex_count > MAX_VERTICES {
            return Err(AssetIoError::GeometryLimit);
        }

        let mut indices = Vec::<u32>::new();
        for face in &object.mesh().faces {
            if face.len() < 3 {
                return Err(AssetIoError::GeometryLimit);
            }
            for index in 1..face.len() - 1 {
                indices.extend_from_slice(&[face[0], face[index], face[index + 1]]);
            }
        }
        if indices
            .iter()
            .any(|&index| index as usize >= positions.len())
        {
            return Err(AssetIoError::Gltf(
                "face index is outside vertex data".into(),
            ));
        }
        index_count = index_count
            .checked_add(indices.len())
            .ok_or(AssetIoError::GeometryLimit)?;
        if index_count / 3 > MAX_TRIANGLES {
            return Err(AssetIoError::GeometryLimit);
        }

        align_four(&mut binary);
        let position_offset = binary.len();
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for vertex in &positions {
            let values = vertex.to_array();
            for (axis, value) in values.into_iter().enumerate() {
                min[axis] = min[axis].min(value);
                max[axis] = max[axis].max(value);
                binary.extend_from_slice(&value.to_le_bytes());
            }
        }
        let position_view = views.len();
        views.push(json!({
            "buffer": 0,
            "byteOffset": position_offset,
            "byteLength": binary.len() - position_offset,
            "target": 34962
        }));
        let position_accessor = accessors.len();
        accessors.push(json!({
            "bufferView": position_view,
            "byteOffset": 0,
            "componentType": 5126,
            "count": positions.len(),
            "type": "VEC3",
            "min": min,
            "max": max
        }));

        align_four(&mut binary);
        let index_offset = binary.len();
        for index in &indices {
            binary.extend_from_slice(&index.to_le_bytes());
        }
        let index_view = views.len();
        views.push(json!({
            "buffer": 0,
            "byteOffset": index_offset,
            "byteLength": binary.len() - index_offset,
            "target": 34963
        }));
        let index_accessor = accessors.len();
        accessors.push(json!({
            "bufferView": index_view,
            "byteOffset": 0,
            "componentType": 5125,
            "count": indices.len(),
            "type": "SCALAR"
        }));
        meshes.push(json!({
            "name": object.name(),
            "primitives": [{
                "attributes": { "POSITION": position_accessor },
                "indices": index_accessor,
                "mode": 4
            }]
        }));
        nodes.push(json!({
            "name": object.name(),
            "mesh": object_index
        }));
    }

    let document = json!({
        "asset": {
            "version": "2.0",
            "generator": "Atefortussi Blender"
        },
        "scene": 0,
        "scenes": [{ "nodes": (0..nodes.len()).collect::<Vec<_>>() }],
        "nodes": nodes,
        "meshes": meshes,
        "buffers": [{ "byteLength": binary.len() }],
        "bufferViews": views,
        "accessors": accessors
    });
    let mut json_bytes =
        serde_json::to_vec(&document).map_err(|error| AssetIoError::Gltf(error.to_string()))?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    align_four(&mut binary);

    let total_length = 12usize
        .checked_add(8 + json_bytes.len())
        .and_then(|length| length.checked_add(8 + binary.len()))
        .ok_or(AssetIoError::OutputTooLarge)?;
    if total_length > super::MAX_INPUT_BYTES || total_length > u32::MAX as usize {
        return Err(AssetIoError::OutputTooLarge);
    }

    let mut glb = Vec::with_capacity(total_length);
    push_u32(&mut glb, GLB_MAGIC);
    push_u32(&mut glb, 2);
    push_u32(&mut glb, total_length as u32);
    push_u32(&mut glb, json_bytes.len() as u32);
    push_u32(&mut glb, JSON_CHUNK);
    glb.extend_from_slice(&json_bytes);
    push_u32(&mut glb, binary.len() as u32);
    push_u32(&mut glb, BIN_CHUNK);
    glb.extend_from_slice(&binary);

    output.write_all(&glb)?;
    Ok(())
}

fn align_four(bytes: &mut Vec<u8>) {
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
}

fn push_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use atefortussi_mesh_core::TransformAxis;

    #[test]
    fn glb_round_trip_preserves_baked_world_positions() {
        let mut source = Scene::default();
        let id = source
            .add_object(
                "Triangle",
                Mesh::new(
                    vec![Vec3::ZERO, Vec3::X, Vec3::Y],
                    vec![vec![0, 1, 2]],
                )
                .unwrap(),
                Transform::default(),
            )
            .unwrap();
        let mut transform = source.object(id).unwrap().transform();
        transform
            .move_along_axis(TransformAxis::Z, 4.0)
            .unwrap();
        source.set_transform(id, transform).unwrap();

        let mut bytes = Vec::new();
        export_glb(&source, &mut bytes).unwrap();
        assert_eq!(
            u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            GLB_MAGIC
        );
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 2);
        assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
            bytes.len()
        );

        let mut loaded = Scene::default();
        let report = import_gltf(&mut loaded, &bytes).unwrap();
        assert_eq!(report.object_ids.len(), 1);
        let mesh = loaded.object(report.object_ids[0]).unwrap().mesh();
        assert_eq!(mesh.vertices[0], Vec3::new(0.0, 0.0, 4.0));
        assert_eq!(mesh.faces, vec![vec![0, 1, 2]]);
    }

    #[test]
    fn rejects_external_buffer_paths_atomically() {
        let input =
            br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"../../private.bin","byteLength":4}]}"#;
        let mut scene = Scene::default();
        assert!(import_gltf(&mut scene, input).is_err());
        assert!(scene.is_empty());
    }

    #[test]
    fn rejects_invalid_bytes_atomically() {
        let mut scene = Scene::default();
        assert!(import_gltf(&mut scene, b"not a glb").is_err());
        assert!(scene.is_empty());
    }
}
