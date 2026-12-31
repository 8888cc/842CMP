//! Lightweight, renderer-independent mesh primitives and editing operations.
//! The core intentionally avoids GPU/UI dependencies so it can run on low-end Android.

use glam::{Mat4, Vec3};
use thiserror::Error;

#[derive(Debug, Clone, PartialEq)]
pub struct Mesh {
    /// Vertex positions in object-local coordinates.
    pub vertices: Vec<Vec3>,
    /// Polygon faces as indices into vertices (three or more indices).
    pub faces: Vec<Vec<u32>>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum MeshError {
    #[error("a mesh must contain at least one vertex")]
    EmptyVertices,
    #[error("a mesh must contain at least one face")]
    EmptyFaces,
    #[error("face {face} has fewer than three vertices")]
    DegenerateFace { face: usize },
    #[error("face {face} references missing vertex {vertex}")]
    InvalidIndex { face: usize, vertex: u32 },
    #[error("mesh contains a non-finite vertex coordinate")]
    NonFiniteVertex,
}

impl Mesh {
    pub fn new(vertices: Vec<Vec3>, faces: Vec<Vec<u32>>) -> Result<Self, MeshError> {
        let mesh = Self { vertices, faces };
        mesh.validate()?;
        Ok(mesh)
    }

    pub fn cube(size: f32) -> Result<Self, MeshError> {
        let h = size.abs() * 0.5;
        let vertices = vec![
            Vec3::new(-h, -h, -h), Vec3::new(h, -h, -h),
            Vec3::new(h, h, -h), Vec3::new(-h, h, -h),
            Vec3::new(-h, -h, h), Vec3::new(h, -h, h),
            Vec3::new(h, h, h), Vec3::new(-h, h, h),
        ];
        let faces = vec![
            vec![0, 3, 2, 1], vec![4, 5, 6, 7],
            vec![0, 1, 5, 4], vec![1, 2, 6, 5],
            vec![2, 3, 7, 6], vec![3, 0, 4, 7],
        ];
        Self::new(vertices, faces)
    }

    pub fn validate(&self) -> Result<(), MeshError> {
        if self.vertices.is_empty() { return Err(MeshError::EmptyVertices); }
        if self.faces.is_empty() { return Err(MeshError::EmptyFaces); }
        if self.vertices.iter().any(|v| !v.is_finite()) {
            return Err(MeshError::NonFiniteVertex);
        }
        for (face_index, face) in self.faces.iter().enumerate() {
            if face.len() < 3 {
                return Err(MeshError::DegenerateFace { face: face_index });
            }
            for &vertex in face {
                if vertex as usize >= self.vertices.len() {
                    return Err(MeshError::InvalidIndex { face: face_index, vertex });
                }
            }
        }
        Ok(())
    }

    pub fn transform(&mut self, matrix: Mat4) {
        for vertex in &mut self.vertices {
            *vertex = matrix.transform_point3(*vertex);
        }
    }

    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let first = *self.vertices.first()?;
        let (mut min, mut max) = (first, first);
        for &vertex in self.vertices.iter().skip(1) {
            min = min.min(vertex);
            max = max.max(vertex);
        }
        Some((min, max))
    }

    /// Fan-triangulate convex polygon faces. Use a tessellator for concave polygons.
    pub fn triangulate(&self) -> Vec<[u32; 3]> {
        let mut triangles = Vec::new();
        for face in &self.faces {
            for i in 1..face.len().saturating_sub(1) {
                triangles.push([face[0], face[i], face[i + 1]]);
            }
        }
        triangles
    }

    pub fn translate(&mut self, offset: Vec3) {
        for vertex in &mut self.vertices { *vertex += offset; }
    }

    pub fn scale(&mut self, factors: Vec3) {
        for vertex in &mut self.vertices { *vertex *= factors; }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cube_has_expected_topology() {
        let cube = Mesh::cube(2.0).unwrap();
        assert_eq!(cube.vertices.len(), 8);
        assert_eq!(cube.faces.len(), 6);
        assert_eq!(cube.triangulate().len(), 12);
    }

    #[test]
    fn cube_bounds_match_size() {
        let cube = Mesh::cube(4.0).unwrap();
        let (min, max) = cube.bounds().unwrap();
        assert_eq!(min, Vec3::splat(-2.0));
        assert_eq!(max, Vec3::splat(2.0));
    }

    #[test]
    fn transform_updates_vertices() {
        let mut cube = Mesh::cube(2.0).unwrap();
        cube.translate(Vec3::new(3.0, 0.0, 0.0));
        let (min, max) = cube.bounds().unwrap();
        assert_eq!(min.x, 2.0);
        assert_eq!(max.x, 4.0);
    }

    #[test]
    fn invalid_face_index_is_rejected() {
        let result = Mesh::new(vec![Vec3::ZERO; 3], vec![vec![0, 1, 3]]);
        assert_eq!(result.unwrap_err(), MeshError::InvalidIndex { face: 0, vertex: 3 });
    }
}
