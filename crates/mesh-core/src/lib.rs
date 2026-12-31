//! Lightweight, renderer-independent mesh primitives and editing operations.
//! The core intentionally avoids GPU/UI dependencies so it can run on low-end Android.

use glam::{Mat4, Quat, Vec3};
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

#[derive(Debug, Error, PartialEq, Eq)]
pub enum TransformError {
    #[error("rotation axis must be finite and non-zero")]
    InvalidAxis,
    #[error("transform values must be finite")]
    NonFiniteValue,
}

/// Non-destructive object transform. Geometry remains in local space until
/// `matrix()` is applied by the renderer or an explicit bake operation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    pub position: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

impl Transform {
    /// Move in world-space units.
    pub fn move_by(&mut self, delta: Vec3) -> Result<(), TransformError> {
        if !delta.is_finite() {
            return Err(TransformError::NonFiniteValue);
        }
        self.position += delta;
        Ok(())
    }

    /// Rotate around a world-space axis by radians.
    pub fn rotate_world(&mut self, axis: Vec3, radians: f32) -> Result<(), TransformError> {
        if !radians.is_finite() || !axis.is_finite() || axis.length_squared() <= f32::EPSILON {
            return Err(TransformError::InvalidAxis);
        }
        let delta = Quat::from_axis_angle(axis.normalize(), radians);
        self.rotation = (delta * self.rotation).normalize();
        Ok(())
    }

    /// Rotate around an object-local axis by radians.
    pub fn rotate_local(&mut self, axis: Vec3, radians: f32) -> Result<(), TransformError> {
        if !radians.is_finite() || !axis.is_finite() || axis.length_squared() <= f32::EPSILON {
            return Err(TransformError::InvalidAxis);
        }
        let delta = Quat::from_axis_angle(axis.normalize(), radians);
        self.rotation = (self.rotation * delta).normalize();
        Ok(())
    }

    /// Scale each local axis multiplicatively.
    pub fn scale_by(&mut self, factors: Vec3) -> Result<(), TransformError> {
        if !factors.is_finite() {
            return Err(TransformError::NonFiniteValue);
        }
        self.scale *= factors;
        Ok(())
    }

    /// Compose a column-major model matrix in scale-rotate-translate order.
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            self.scale,
            self.rotation.normalize(),
            self.position,
        )
    }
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
            Vec3::new(-h, -h, -h),
            Vec3::new(h, -h, -h),
            Vec3::new(h, h, -h),
            Vec3::new(-h, h, -h),
            Vec3::new(-h, -h, h),
            Vec3::new(h, -h, h),
            Vec3::new(h, h, h),
            Vec3::new(-h, h, h),
        ];
        let faces = vec![
            vec![0, 3, 2, 1],
            vec![4, 5, 6, 7],
            vec![0, 1, 5, 4],
            vec![1, 2, 6, 5],
            vec![2, 3, 7, 6],
            vec![3, 0, 4, 7],
        ];
        Self::new(vertices, faces)
    }

    pub fn validate(&self) -> Result<(), MeshError> {
        if self.vertices.is_empty() {
            return Err(MeshError::EmptyVertices);
        }
        if self.faces.is_empty() {
            return Err(MeshError::EmptyFaces);
        }
        if self.vertices.iter().any(|v| !v.is_finite()) {
            return Err(MeshError::NonFiniteVertex);
        }
        for (face_index, face) in self.faces.iter().enumerate() {
            if face.len() < 3 {
                return Err(MeshError::DegenerateFace { face: face_index });
            }
            for &vertex in face {
                if vertex as usize >= self.vertices.len() {
                    return Err(MeshError::InvalidIndex {
                        face: face_index,
                        vertex,
                    });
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
        for vertex in &mut self.vertices {
            *vertex += offset;
        }
    }

    pub fn scale(&mut self, factors: Vec3) {
        for vertex in &mut self.vertices {
            *vertex *= factors;
        }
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
        assert_eq!(
            result.unwrap_err(),
            MeshError::InvalidIndex { face: 0, vertex: 3 }
        );
    }

    #[test]
    fn object_transform_moves_rotates_and_scales() {
        let mut transform = Transform::default();
        transform.move_by(Vec3::X).unwrap();
        transform.rotate_world(Vec3::Z, std::f32::consts::FRAC_PI_2).unwrap();
        transform.scale_by(Vec3::splat(2.0)).unwrap();

        let point = transform.matrix().transform_point3(Vec3::X);
        assert!((point - Vec3::new(1.0, 2.0, 0.0)).length() < 1.0e-5);
    }

    #[test]
    fn zero_rotation_axis_is_rejected() {
        let mut transform = Transform::default();
        assert_eq!(
            transform.rotate_world(Vec3::ZERO, 1.0),
            Err(TransformError::InvalidAxis)
        );
    }
}
