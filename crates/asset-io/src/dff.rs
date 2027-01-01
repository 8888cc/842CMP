//! Strict, bounded RenderWare DFF geometry import.
//!
//! This first adapter supports standard RenderWare geometry chunks with
//! triangle lists and position morph targets. It intentionally drops materials,
//! UVs, vertex colors, and normals. Unsupported or malformed layouts fail
//! rather than producing partially decoded meshes.

use atefortussi_mesh_core::{Mesh, Transform};
use atefortussi_scene_core::Scene;
use glam::Vec3;

use super::{AssetIoError, ImportReport};

const CHUNK_STRUCT: u32 = 0x01;
const CHUNK_CLUMP: u32 = 0x10;
const CHUNK_FRAME_LIST: u32 = 0x0e;
const CHUNK_GEOMETRY: u32 = 0x0f;
const CHUNK_GEOMETRY_LIST: u32 = 0x1a;
const CHUNK_ATOMIC: u32 = 0x14;
const CHUNK_MATERIAL_LIST: u32 = 0x08;
const CHUNK_EXTENSION: u32 = 0x03;
const MAX_DEPTH: usize = 32;
const MAX_CHUNKS: usize = 200_000;
const MAX_VERTICES: usize = 2_000_000;
const MAX_TRIANGLES: usize = 2_000_000;
const MAX_MORPH_TARGETS: usize = 64;

#[derive(Clone, Copy)]
struct Chunk<'a> {
    kind: u32,
    payload: &'a [u8],
    library_id: u32,
}

struct Parser {
    chunks: usize,
    vertices: usize,
    triangles: usize,
}

pub fn import_dff(scene: &mut Scene, input: &[u8]) -> Result<ImportReport, AssetIoError> {
    if input.len() > super::MAX_INPUT_BYTES {
        return Err(AssetIoError::InputTooLarge);
    }
    if input.is_empty() {
        return Err(dff_error("empty input"));
    }

    let mut parser = Parser {
        chunks: 0,
        vertices: 0,
        triangles: 0,
    };
    let roots = parse_chunks(input, &mut parser, 0)?;
    let mut pending = Vec::new();
    collect_geometries(&roots, &mut parser, &mut pending, 0)?;

    if pending.is_empty() {
        return Err(dff_error("no supported geometry chunks found"));
    }

    let mut staged = scene.clone();
    let mut object_ids = Vec::with_capacity(pending.len());
    for (index, mesh) in pending.into_iter().enumerate() {
        let name = format!("DFF Geometry {}", index + 1);
        object_ids.push(staged.add_object(name, mesh, Transform::default())?);
    }
    *scene = staged;

    Ok(ImportReport {
        object_ids,
        warnings: vec![
            "DFF materials, UVs, vertex colors, normals, skinning, and animation are not imported yet.".to_owned(),
        ],
    })
}

fn parse_chunks<'a>(
    bytes: &'a [u8],
    parser: &mut Parser,
    depth: usize,
) -> Result<Vec<Chunk<'a>>, AssetIoError> {
    if depth > MAX_DEPTH {
        return Err(dff_error("chunk nesting exceeds safety limit"));
    }
    let mut chunks = Vec::new();
    let mut offset = 0usize;
    while offset < bytes.len() {
        let header_end = offset
            .checked_add(12)
            .ok_or_else(|| dff_error("chunk offset overflow"))?;
        if header_end > bytes.len() {
            return Err(dff_error("truncated chunk header"));
        }
        let kind = read_u32(bytes, offset)?;
        let size = usize::try_from(read_u32(bytes, offset + 4)?)
            .map_err(|_| dff_error("chunk size does not fit this platform"))?;
        let payload_end = header_end
            .checked_add(size)
            .ok_or_else(|| dff_error("chunk size overflow"))?;
        if payload_end > bytes.len() {
            return Err(dff_error("chunk extends beyond its parent"));
        }
        parser.chunks = parser
            .chunks
            .checked_add(1)
            .ok_or_else(|| dff_error("chunk count overflow"))?;
        if parser.chunks > MAX_CHUNKS {
            return Err(dff_error("too many chunks"));
        }
        chunks.push(Chunk {
            kind,
            payload: &bytes[header_end..payload_end],
            library_id: read_u32(bytes, offset + 8)?,
        });
        offset = payload_end;
    }
    Ok(chunks)
}

fn collect_geometries(
    chunks: &[Chunk<'_>],
    parser: &mut Parser,
    pending: &mut Vec<Mesh>,
    depth: usize,
) -> Result<(), AssetIoError> {
    if depth > MAX_DEPTH {
        return Err(dff_error("chunk nesting exceeds safety limit"));
    }
    for chunk in chunks {
        if chunk.kind == CHUNK_GEOMETRY {
            let children = parse_chunks(chunk.payload, parser, depth + 1)?;
            let structure = children
                .iter()
                .find(|child| child.kind == CHUNK_STRUCT)
                .ok_or_else(|| dff_error("geometry is missing its struct chunk"))?;
            pending.push(parse_geometry(
                structure.payload,
                structure.library_id,
                parser,
            )?);
        } else if matches!(
            chunk.kind,
            CHUNK_CLUMP
                | CHUNK_FRAME_LIST
                | CHUNK_GEOMETRY_LIST
                | CHUNK_ATOMIC
                | CHUNK_MATERIAL_LIST
                | CHUNK_EXTENSION
        ) {
            let children = parse_chunks(chunk.payload, parser, 1)?;
            collect_geometries(&children, parser, pending, depth + 1)?;
        }
    }
    Ok(())
}

fn parse_geometry(
    bytes: &[u8],
    library_id: u32,
    parser: &mut Parser,
) -> Result<Mesh, AssetIoError> {
    let mut cursor = Cursor::new(bytes);
    let flags = cursor.u16()?;
    let uv_sets = usize::from(cursor.u16()?);
    let triangle_count =
        usize::try_from(cursor.u32()?).map_err(|_| dff_error("triangle count overflow"))?;
    let vertex_count =
        usize::try_from(cursor.u32()?).map_err(|_| dff_error("vertex count overflow"))?;
    let morph_count =
        usize::try_from(cursor.u32()?).map_err(|_| dff_error("morph target count overflow"))?;

    if vertex_count == 0 || triangle_count == 0 || morph_count == 0 {
        return Err(dff_error(
            "geometry has no vertices, triangles, or morph targets",
        ));
    }
    if morph_count > MAX_MORPH_TARGETS {
        return Err(dff_error("morph target count exceeds safety limit"));
    }
    if flags & 0x0100 != 0 {
        return Err(dff_error(
            "native-platform geometry is not supported by this importer",
        ));
    }
    parser.vertices = parser
        .vertices
        .checked_add(vertex_count)
        .ok_or_else(|| dff_error("vertex count overflow"))?;
    parser.triangles = parser
        .triangles
        .checked_add(triangle_count)
        .ok_or_else(|| dff_error("triangle count overflow"))?;
    if parser.vertices > MAX_VERTICES || parser.triangles > MAX_TRIANGLES {
        return Err(dff_error("geometry exceeds configured limits"));
    }

    if decode_version(library_id) < 0x34001 {
        cursor.skip(12)?; // Legacy geometry bounding sphere.
    }
    if flags & 0x08 != 0 {
        cursor.skip(
            vertex_count
                .checked_mul(4)
                .ok_or_else(|| dff_error("prelight size overflow"))?,
        )?;
    }
    if uv_sets > 8 {
        return Err(dff_error("UV set count exceeds supported limits"));
    }
    let uv_bytes = vertex_count
        .checked_mul(uv_sets)
        .and_then(|n| n.checked_mul(8))
        .ok_or_else(|| dff_error("UV size overflow"))?;
    cursor.skip(uv_bytes)?;

    let triangle_bytes = triangle_count
        .checked_mul(8)
        .ok_or_else(|| dff_error("triangle data size overflow"))?;
    let triangle_data = cursor.take(triangle_bytes)?;
    let mut faces = Vec::with_capacity(triangle_count);
    for triangle in triangle_data.chunks_exact(8) {
        let second = u16::from_le_bytes([triangle[0], triangle[1]]) as usize;
        let first = u16::from_le_bytes([triangle[2], triangle[3]]) as usize;
        let third = u16::from_le_bytes([triangle[6], triangle[7]]) as usize;
        if first >= vertex_count || second >= vertex_count || third >= vertex_count {
            return Err(dff_error(
                "triangle references a vertex outside the geometry",
            ));
        }
        faces.push(vec![
            u32::try_from(first).map_err(|_| dff_error("vertex index overflow"))?,
            u32::try_from(second).map_err(|_| dff_error("vertex index overflow"))?,
            u32::try_from(third).map_err(|_| dff_error("vertex index overflow"))?,
        ]);
    }

    let mut vertices = None;
    for _ in 0..morph_count {
        cursor.skip(16)?; // Bounding sphere.
        let has_vertices = cursor.u32()? != 0;
        let has_normals = cursor.u32()? != 0;
        if has_vertices {
            let byte_count = vertex_count
                .checked_mul(12)
                .ok_or_else(|| dff_error("position data size overflow"))?;
            let raw = cursor.take(byte_count)?;
            if vertices.is_none() {
                let mut positions = Vec::with_capacity(vertex_count);
                for point in raw.chunks_exact(12) {
                    let x = f32::from_le_bytes(
                        point[0..4]
                            .try_into()
                            .map_err(|_| dff_error("bad position"))?,
                    );
                    let y = f32::from_le_bytes(
                        point[4..8]
                            .try_into()
                            .map_err(|_| dff_error("bad position"))?,
                    );
                    let z = f32::from_le_bytes(
                        point[8..12]
                            .try_into()
                            .map_err(|_| dff_error("bad position"))?,
                    );
                    let position = Vec3::new(x, y, z);
                    if !position.is_finite() {
                        return Err(dff_error("non-finite vertex coordinate"));
                    }
                    positions.push(position);
                }
                vertices = Some(positions);
            }
        }
        if has_normals {
            cursor.skip(
                vertex_count
                    .checked_mul(12)
                    .ok_or_else(|| dff_error("normal data size overflow"))?,
            )?;
        }
    }

    let vertices = vertices.ok_or_else(|| dff_error("geometry has no position morph target"))?;
    Mesh::new(vertices, faces).map_err(AssetIoError::from)
}

struct Cursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], AssetIoError> {
        let end = self
            .offset
            .checked_add(count)
            .ok_or_else(|| dff_error("geometry offset overflow"))?;
        if end > self.bytes.len() {
            return Err(dff_error("truncated geometry struct"));
        }
        let result = &self.bytes[self.offset..end];
        self.offset = end;
        Ok(result)
    }

    fn skip(&mut self, count: usize) -> Result<(), AssetIoError> {
        self.take(count).map(|_| ())
    }

    fn u16(&mut self) -> Result<u16, AssetIoError> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes(
            bytes
                .try_into()
                .map_err(|_| dff_error("truncated integer"))?,
        ))
    }

    fn u32(&mut self) -> Result<u32, AssetIoError> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes(
            bytes
                .try_into()
                .map_err(|_| dff_error("truncated integer"))?,
        ))
    }
}

fn decode_version(library_id: u32) -> u32 {
    if library_id & 0xffff_0000 == 0 {
        library_id >> 8
    } else {
        (((library_id >> 14) & 0x3ff00) + 0x30000) | ((library_id >> 16) & 0x3f)
    }
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, AssetIoError> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| dff_error("integer offset overflow"))?;
    let value = bytes
        .get(offset..end)
        .ok_or_else(|| dff_error("truncated chunk header"))?;
    Ok(u32::from_le_bytes(
        value.try_into().map_err(|_| dff_error("invalid integer"))?,
    ))
}

fn dff_error(message: &str) -> AssetIoError {
    AssetIoError::Dff(message.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(kind: u32, payload: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&kind.to_le_bytes());
        bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&0x1803ffffu32.to_le_bytes());
        bytes.extend_from_slice(payload);
        bytes
    }

    fn simple_dff() -> Vec<u8> {
        let mut geometry = Vec::new();
        for value in [0u16, 0] {
            geometry.extend_from_slice(&value.to_le_bytes());
        }
        for value in [1u32, 3, 1] {
            geometry.extend_from_slice(&value.to_le_bytes());
        }
        // RenderWare triangle fields: vertex2, vertex1, material, vertex3.
        for value in [1u16, 0, 0, 2] {
            geometry.extend_from_slice(&value.to_le_bytes());
        }
        geometry.extend_from_slice(&[0; 16]); // Bounding sphere.
        geometry.extend_from_slice(&1u32.to_le_bytes()); // Has vertices.
        geometry.extend_from_slice(&0u32.to_le_bytes()); // No normals.
        for value in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            geometry.extend_from_slice(&value.to_le_bytes());
        }
        let structure = chunk(CHUNK_STRUCT, &geometry);
        chunk(CHUNK_GEOMETRY, &structure)
    }

    #[test]
    fn imports_minimal_triangle_and_preserves_existing_scene() {
        let mut scene = Scene::default();
        let report = import_dff(&mut scene, &simple_dff()).unwrap();
        assert_eq!(report.object_ids.len(), 1);
        let mesh = scene.object(report.object_ids[0]).unwrap().mesh();
        assert_eq!(mesh.vertices, vec![Vec3::ZERO, Vec3::X, Vec3::Y]);
        assert_eq!(mesh.faces, vec![vec![0, 1, 2]]);
    }

    #[test]
    fn rejects_truncated_and_out_of_bounds_chunks_atomically() {
        let mut scene = Scene::default();
        assert!(import_dff(&mut scene, &[0x10, 0, 0]).is_err());
        let mut invalid = chunk(CHUNK_GEOMETRY, &[]);
        invalid[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(import_dff(&mut scene, &invalid).is_err());
        assert!(scene.is_empty());
    }

    #[test]
    fn rejects_invalid_vertex_indices_and_non_finite_positions() {
        let mut invalid = simple_dff();
        // Geometry struct starts after outer + inner chunk headers.
        let index_offset = 12 + 12 + 16;
        invalid[index_offset..index_offset + 2].copy_from_slice(&99u16.to_le_bytes());
        let mut scene = Scene::default();
        assert!(import_dff(&mut scene, &invalid).is_err());
        assert!(scene.is_empty());

        let mut invalid = simple_dff();
        let position_offset = 12 + 12 + 16 + 8 + 16 + 8;
        invalid[position_offset..position_offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(import_dff(&mut scene, &invalid).is_err());
        assert!(scene.is_empty());
    }

    #[test]
    fn rejects_empty_geometry_and_excessive_nesting() {
        let mut empty = Vec::new();
        for value in [0u16, 0] {
            empty.extend_from_slice(&value.to_le_bytes());
        }
        for value in [0u32, 0, 1] {
            empty.extend_from_slice(&value.to_le_bytes());
        }
        let mut scene = Scene::default();
        assert!(
            import_dff(
                &mut scene,
                &chunk(CHUNK_GEOMETRY, &chunk(CHUNK_STRUCT, &empty))
            )
            .is_err()
        );

        let mut nested = Vec::new();
        for _ in 0..(MAX_DEPTH + 2) {
            nested = chunk(CHUNK_CLUMP, &nested);
        }
        assert!(import_dff(&mut scene, &nested).is_err());
        assert!(scene.is_empty());
    }
}
