//! Lightweight, renderer-independent mesh primitives and editing operations.
//! The core intentionally avoids GPU/UI dependencies so it can run on low-end Android.

use std::collections::HashSet;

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
    #[error("cube size must be finite and greater than zero")]
    InvalidSize,
    #[error("face {face} has fewer than three vertices")]
    DegenerateFace { face: usize },
    #[error("face {face} references vertex {vertex} more than once")]
    RepeatedVertex { face: usize, vertex: u32 },
    #[error("face {face} references missing vertex {vertex}")]
    InvalidIndex { face: usize, vertex: u32 },
    #[error("mesh contains a non-finite vertex coordinate")]
    NonFiniteVertex,
    #[error("mesh transform matrix contains a non-finite value")]
    NonFiniteMatrix,
    #[error("mesh operation input contains a non-finite value")]
    NonFiniteInput,
    #[error("mesh operation would produce a non-finite vertex")]
    NonFiniteResult,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum TransformError {
    #[error("rotation axis must be finite and non-zero")]
    InvalidAxis,
    #[error("rotation quaternion must be finite and non-zero")]
    InvalidRotation,
    #[error("transform values must be finite")]
    NonFiniteValue,
    #[error("transform operation would produce a non-finite value")]
    NonFiniteResult,
    #[error("snap increment must be finite and greater than zero")]
    InvalidSnapIncrement,
}

fn normalize_vec3(value: Vec3) -> Option<Vec3> {
    if !value.is_finite() {
        return None;
    }
    let largest = value.abs().max_element();
    if largest == 0.0 {
        return None;
    }
    let scaled = value / largest;
    Some(scaled / scaled.length())
}

fn normalize_quat(value: Quat) -> Option<Quat> {
    if !value.is_finite() {
        return None;
    }
    let largest = value
        .to_array()
        .into_iter()
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    if largest == 0.0 {
        return None;
    }
    let scaled = Quat::from_xyzw(
        value.x / largest,
        value.y / largest,
        value.z / largest,
        value.w / largest,
    );
    let length = scaled.length();
    if !length.is_finite() || length == 0.0 {
        return None;
    }
    Some(scaled / length)
}

/// A principal object axis used by numeric and gizmo transform operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransformAxis {
    X,
    Y,
    Z,
}

impl TransformAxis {
    fn vector(self) -> Vec3 {
        match self {
            Self::X => Vec3::X,
            Self::Y => Vec3::Y,
            Self::Z => Vec3::Z,
        }
    }

    fn component(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }
}

/// Non-destructive object transform. Geometry remains in local space until
/// matrix() is applied by the renderer or an explicit bake operation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    position: Vec3,
    rotation: Quat,
    scale: Vec3,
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
    pub fn position(&self) -> Vec3 {
        self.position
    }

    pub fn rotation(&self) -> Quat {
        self.rotation
    }

    pub fn scale(&self) -> Vec3 {
        self.scale
    }

    pub fn set_position(&mut self, position: Vec3) -> Result<(), TransformError> {
        if !position.is_finite() {
            return Err(TransformError::NonFiniteValue);
        }
        self.position = position;
        Ok(())
    }

    pub fn set_rotation(&mut self, rotation: Quat) -> Result<(), TransformError> {
        self.rotation = normalize_quat(rotation).ok_or(TransformError::InvalidRotation)?;
        Ok(())
    }

    pub fn set_scale(&mut self, scale: Vec3) -> Result<(), TransformError> {
        if !scale.is_finite() {
            return Err(TransformError::NonFiniteValue);
        }
        self.scale = scale;
        Ok(())
    }

    /// Move in world-space units. The operation is atomic on failure.
    pub fn move_by(&mut self, delta: Vec3) -> Result<(), TransformError> {
        if !delta.is_finite() {
            return Err(TransformError::NonFiniteValue);
        }
        let next = self.position + delta;
        if !next.is_finite() {
            return Err(TransformError::NonFiniteResult);
        }
        self.position = next;
        Ok(())
    }

    /// Move relative to the object's current orientation.
    pub fn move_local(&mut self, delta: Vec3) -> Result<(), TransformError> {
        if !delta.is_finite() {
            return Err(TransformError::NonFiniteValue);
        }
        let rotation = normalize_quat(self.rotation).ok_or(TransformError::InvalidRotation)?;
        self.move_by(rotation * delta)
    }

    /// Move along one world-space principal axis.
    pub fn move_along_axis(
        &mut self,
        axis: TransformAxis,
        distance: f32,
    ) -> Result<(), TransformError> {
        if !distance.is_finite() {
            return Err(TransformError::NonFiniteValue);
        }
        self.move_by(axis.vector() * distance)
    }

    /// Snap the resulting world position to a positive grid increment.
    pub fn move_by_snapped(&mut self, delta: Vec3, increment: f32) -> Result<(), TransformError> {
        if !increment.is_finite() || increment <= 0.0 {
            return Err(TransformError::InvalidSnapIncrement);
        }
        if !delta.is_finite() {
            return Err(TransformError::NonFiniteValue);
        }
        let next = (self.position + delta) / increment;
        if !next.is_finite() {
            return Err(TransformError::NonFiniteResult);
        }
        let snapped = next.round() * increment;
        if !snapped.is_finite() {
            return Err(TransformError::NonFiniteResult);
        }
        self.set_position(snapped)
    }

    pub fn rotate_world(&mut self, axis: Vec3, radians: f32) -> Result<(), TransformError> {
        self.rotate(axis, radians, true)
    }

    pub fn rotate_local(&mut self, axis: Vec3, radians: f32) -> Result<(), TransformError> {
        self.rotate(axis, radians, false)
    }

    fn rotate(
        &mut self,
        axis: Vec3,
        radians: f32,
        world_space: bool,
    ) -> Result<(), TransformError> {
        if !radians.is_finite() {
            return Err(TransformError::NonFiniteValue);
        }
        let axis = normalize_vec3(axis).ok_or(TransformError::InvalidAxis)?;
        let rotation = normalize_quat(self.rotation).ok_or(TransformError::InvalidRotation)?;
        let delta = Quat::from_axis_angle(axis, radians);
        let next = if world_space {
            delta * rotation
        } else {
            rotation * delta
        };
        self.rotation = normalize_quat(next).ok_or(TransformError::NonFiniteResult)?;
        Ok(())
    }

    /// Rotate by degrees, avoiding UI-side degree/radian conversion mistakes.
    pub fn rotate_world_degrees(&mut self, axis: Vec3, degrees: f32) -> Result<(), TransformError> {
        if !degrees.is_finite() {
            return Err(TransformError::NonFiniteValue);
        }
        self.rotate_world(axis, degrees.to_radians())
    }

    pub fn rotate_local_degrees(&mut self, axis: Vec3, degrees: f32) -> Result<(), TransformError> {
        if !degrees.is_finite() {
            return Err(TransformError::NonFiniteValue);
        }
        self.rotate_local(axis, degrees.to_radians())
    }

    /// Rotate by the nearest multiple of a positive angular increment in radians.
    pub fn rotate_world_snapped(
        &mut self,
        axis: Vec3,
        radians: f32,
        increment: f32,
    ) -> Result<(), TransformError> {
        if !increment.is_finite() || increment <= 0.0 {
            return Err(TransformError::InvalidSnapIncrement);
        }
        if !radians.is_finite() {
            return Err(TransformError::NonFiniteValue);
        }
        self.rotate_world(axis, (radians / increment).round() * increment)
    }

    pub fn scale_by(&mut self, factors: Vec3) -> Result<(), TransformError> {
        if !factors.is_finite() {
            return Err(TransformError::NonFiniteValue);
        }
        let next = self.scale * factors;
        if !next.is_finite() {
            return Err(TransformError::NonFiniteResult);
        }
        self.scale = next;
        Ok(())
    }

    /// Scale one local object axis without changing the other scale components.
    pub fn scale_axis(&mut self, axis: TransformAxis, factor: f32) -> Result<(), TransformError> {
        if !factor.is_finite() {
            return Err(TransformError::NonFiniteValue);
        }
        let mut next = self.scale;
        next[axis.component()] *= factor;
        if !next.is_finite() {
            return Err(TransformError::NonFiniteResult);
        }
        self.scale = next;
        Ok(())
    }

    pub fn matrix(&self) -> Result<Mat4, TransformError> {
        if !self.position.is_finite() || !self.scale.is_finite() {
            return Err(TransformError::NonFiniteValue);
        }
        let rotation = normalize_quat(self.rotation).ok_or(TransformError::InvalidRotation)?;
        let matrix = Mat4::from_scale_rotation_translation(self.scale, rotation, self.position);
        if !matrix.is_finite() {
            return Err(TransformError::NonFiniteResult);
        }
        Ok(matrix)
    }
}

impl Mesh {
    pub fn new(vertices: Vec<Vec3>, faces: Vec<Vec<u32>>) -> Result<Self, MeshError> {
        let mesh = Self { vertices, faces };
        mesh.validate()?;
        Ok(mesh)
    }

    pub fn cube(size: f32) -> Result<Self, MeshError> {
        if !size.is_finite() || size <= 0.0 {
            return Err(MeshError::InvalidSize);
        }
        let h = size * 0.5;
        if h == 0.0 {
            return Err(MeshError::InvalidSize);
        }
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
        if self.vertices.iter().any(|vertex| !vertex.is_finite()) {
            return Err(MeshError::NonFiniteVertex);
        }
        for (face_index, face) in self.faces.iter().enumerate() {
            if face.len() < 3 {
                return Err(MeshError::DegenerateFace { face: face_index });
            }
            let mut seen = HashSet::with_capacity(face.len());
            for &vertex in face {
                let vertex_index =
                    usize::try_from(vertex).map_err(|_| MeshError::InvalidIndex {
                        face: face_index,
                        vertex,
                    })?;
                if vertex_index >= self.vertices.len() {
                    return Err(MeshError::InvalidIndex {
                        face: face_index,
                        vertex,
                    });
                }
                if !seen.insert(vertex) {
                    return Err(MeshError::RepeatedVertex {
                        face: face_index,
                        vertex,
                    });
                }
            }
        }
        Ok(())
    }

    /// Apply a matrix atomically. Invalid matrices or results leave the mesh unchanged.
    pub fn transform(&mut self, matrix: Mat4) -> Result<(), MeshError> {
        self.validate()?;
        if !matrix.is_finite() {
            return Err(MeshError::NonFiniteMatrix);
        }
        let transformed: Vec<Vec3> = self
            .vertices
            .iter()
            .map(|&vertex| matrix.transform_point3(vertex))
            .collect();
        if transformed.iter().any(|vertex| !vertex.is_finite()) {
            return Err(MeshError::NonFiniteResult);
        }
        self.vertices = transformed;
        Ok(())
    }

    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let first = *self.vertices.first()?;
        if !first.is_finite() || self.vertices.iter().any(|vertex| !vertex.is_finite()) {
            return None;
        }
        let (mut min, mut max) = (first, first);
        for &vertex in self.vertices.iter().skip(1) {
            min = min.min(vertex);
            max = max.max(vertex);
        }
        Some((min, max))
    }

    /// Fan-triangulate convex polygon faces. Use a tessellator for concave polygons.
    pub fn triangulate(&self) -> Result<Vec<[u32; 3]>, MeshError> {
        self.validate()?;
        let mut triangles = Vec::new();
        for face in &self.faces {
            for i in 1..face.len().saturating_sub(1) {
                triangles.push([face[0], face[i], face[i + 1]]);
            }
        }
        Ok(triangles)
    }

    pub fn translate(&mut self, offset: Vec3) -> Result<(), MeshError> {
        self.validate()?;
        if !offset.is_finite() {
            return Err(MeshError::NonFiniteInput);
        }
        let transformed: Vec<Vec3> = self
            .vertices
            .iter()
            .map(|&vertex| vertex + offset)
            .collect();
        if transformed.iter().any(|vertex| !vertex.is_finite()) {
            return Err(MeshError::NonFiniteResult);
        }
        self.vertices = transformed;
        Ok(())
    }

    pub fn scale(&mut self, factors: Vec3) -> Result<(), MeshError> {
        self.validate()?;
        if !factors.is_finite() {
            return Err(MeshError::NonFiniteInput);
        }
        let transformed: Vec<Vec3> = self
            .vertices
            .iter()
            .map(|&vertex| vertex * factors)
            .collect();
        if transformed.iter().any(|vertex| !vertex.is_finite()) {
            return Err(MeshError::NonFiniteResult);
        }
        self.vertices = transformed;
        Ok(())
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
        assert_eq!(cube.triangulate().unwrap().len(), 12);
    }

    #[test]
    fn cube_bounds_match_size() {
        let cube = Mesh::cube(4.0).unwrap();
        let (min, max) = cube.bounds().unwrap();
        assert_eq!(min, Vec3::splat(-2.0));
        assert_eq!(max, Vec3::splat(2.0));
    }

    #[test]
    fn cube_rejects_invalid_sizes() {
        for size in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::from_bits(1)] {
            assert_eq!(Mesh::cube(size).unwrap_err(), MeshError::InvalidSize);
        }
    }

    #[test]
    fn translate_updates_vertices() {
        let mut cube = Mesh::cube(2.0).unwrap();
        cube.translate(Vec3::new(3.0, 0.0, 0.0)).unwrap();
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
        transform
            .rotate_world(Vec3::Z, std::f32::consts::FRAC_PI_2)
            .unwrap();
        transform.scale_by(Vec3::splat(2.0)).unwrap();
        let point = transform.matrix().unwrap().transform_point3(Vec3::X);
        assert!((point - Vec3::new(1.0, 2.0, 0.0)).length() < 1.0e-5);
    }

    #[test]
    fn transform_rejects_invalid_rotation() {
        let mut transform = Transform::default();
        assert_eq!(
            transform.set_rotation(Quat::from_xyzw(0.0, 0.0, 0.0, 0.0)),
            Err(TransformError::InvalidRotation)
        );
    }

    #[test]
    fn transform_operations_are_atomic_on_overflow() {
        let mut transform = Transform::default();
        transform.set_position(Vec3::splat(f32::MAX)).unwrap();
        assert_eq!(
            transform.move_by(Vec3::splat(f32::MAX)),
            Err(TransformError::NonFiniteResult)
        );
        assert_eq!(transform.position(), Vec3::splat(f32::MAX));
        transform.set_scale(Vec3::splat(f32::MAX)).unwrap();
        assert_eq!(
            transform.scale_by(Vec3::splat(2.0)),
            Err(TransformError::NonFiniteResult)
        );
        assert_eq!(transform.scale(), Vec3::splat(f32::MAX));
    }

    #[test]
    fn zero_rotation_axis_is_rejected() {
        let mut transform = Transform::default();
        assert_eq!(
            transform.rotate_world(Vec3::ZERO, 1.0),
            Err(TransformError::InvalidAxis)
        );
    }

    #[test]
    fn large_finite_rotation_inputs_are_normalized_safely() {
        let mut transform = Transform::default();
        transform
            .set_rotation(Quat::from_xyzw(f32::MAX, f32::MAX, 0.0, 0.0))
            .unwrap();
        transform.rotate_world(Vec3::splat(f32::MAX), 0.25).unwrap();
        assert!(transform.matrix().unwrap().is_finite());
    }

    #[test]
    fn mesh_transform_rejects_non_finite_matrix_without_mutation() {
        let mut mesh = Mesh::cube(2.0).unwrap();
        let before = mesh.clone();
        let matrix = Mat4::from_cols_array(&[f32::NAN; 16]);
        assert_eq!(mesh.transform(matrix), Err(MeshError::NonFiniteMatrix));
        assert_eq!(mesh, before);
    }

    #[test]
    fn translate_rejects_overflow_without_mutation() {
        let mut mesh = Mesh::cube(2.0).unwrap();
        mesh.vertices[0].x = f32::MAX;
        let before = mesh.clone();
        assert_eq!(
            mesh.translate(Vec3::splat(f32::MAX)),
            Err(MeshError::NonFiniteResult)
        );
        assert_eq!(mesh, before);
    }

    #[test]
    fn invalid_public_mesh_data_is_rejected_before_mutation() {
        let mut mesh = Mesh {
            vertices: vec![Vec3::ZERO; 3],
            faces: vec![vec![0, 1, 99]],
        };
        let before = mesh.clone();
        assert!(matches!(
            mesh.translate(Vec3::X),
            Err(MeshError::InvalidIndex { .. })
        ));
        assert_eq!(mesh, before);
    }
    #[test]
    fn non_finite_rotation_angle_reports_invalid_value() {
        let mut transform = Transform::default();
        assert_eq!(
            transform.rotate_world(Vec3::Z, f32::NAN),
            Err(TransformError::NonFiniteValue)
        );
    }

    #[test]
    fn invalid_mesh_queries_are_rejected() {
        let mesh = Mesh {
            vertices: vec![Vec3::ZERO; 3],
            faces: vec![vec![0, 1, 99]],
        };
        assert!(mesh.bounds().is_some());
        assert!(matches!(
            mesh.triangulate(),
            Err(MeshError::InvalidIndex {
                face: 0,
                vertex: 99
            })
        ));
    }

    #[test]
    fn non_finite_mesh_operation_inputs_are_distinguished() {
        let mut mesh = Mesh::cube(1.0).unwrap();
        let before = mesh.clone();
        assert_eq!(
            mesh.translate(Vec3::splat(f32::NAN)),
            Err(MeshError::NonFiniteInput)
        );
        assert_eq!(
            mesh.scale(Vec3::splat(f32::INFINITY)),
            Err(MeshError::NonFiniteInput)
        );
        assert_eq!(mesh, before);
    }

    #[test]
    fn repeated_face_vertices_are_rejected() {
        let result = Mesh::new(vec![Vec3::ZERO, Vec3::X, Vec3::Y], vec![vec![0, 1, 0]]);
        assert_eq!(
            result.unwrap_err(),
            MeshError::RepeatedVertex { face: 0, vertex: 0 }
        );
    }

    #[test]
    fn bounds_only_requires_valid_vertices_not_faces() {
        let mesh = Mesh {
            vertices: vec![Vec3::ZERO, Vec3::ONE],
            faces: Vec::new(),
        };
        assert_eq!(mesh.bounds(), Some((Vec3::ZERO, Vec3::ONE)));
    }

    #[test]
    fn bounds_rejects_non_finite_vertices() {
        let mesh = Mesh {
            vertices: vec![Vec3::ZERO, Vec3::new(f32::NAN, 0.0, 0.0)],
            faces: vec![vec![0, 1, 0]],
        };
        assert_eq!(mesh.bounds(), None);
    }
    #[test]
    fn local_move_follows_object_orientation() {
        let mut transform = Transform::default();
        transform
            .rotate_world(Vec3::Z, std::f32::consts::FRAC_PI_2)
            .unwrap();
        transform.move_local(Vec3::X).unwrap();
        assert!((transform.position() - Vec3::Y).length() < 1.0e-5);
    }

    #[test]
    fn axis_move_and_scale_only_change_selected_axis() {
        let mut transform = Transform::default();
        transform.move_along_axis(TransformAxis::Y, 3.0).unwrap();
        transform.scale_axis(TransformAxis::Z, 2.5).unwrap();
        assert_eq!(transform.position(), Vec3::new(0.0, 3.0, 0.0));
        assert_eq!(transform.scale(), Vec3::new(1.0, 1.0, 2.5));
    }

    #[test]
    fn degree_rotation_and_snapping_are_deterministic() {
        let mut transform = Transform::default();
        transform.rotate_world_degrees(Vec3::Z, 89.0).unwrap();
        transform.rotate_world_snapped(Vec3::Z, 0.2, 0.5).unwrap();
        // 0.2 radians rounds to zero at a 0.5-radian snap increment.
        let expected = Quat::from_rotation_z(89.0_f32.to_radians());
        assert!(transform.rotation().abs_diff_eq(expected, 1.0e-5));
    }

    #[test]
    fn snapped_move_validates_increment_and_is_atomic() {
        let mut transform = Transform::default();
        assert_eq!(
            transform.move_by_snapped(Vec3::X, 0.0),
            Err(TransformError::InvalidSnapIncrement)
        );
        assert_eq!(transform.position(), Vec3::ZERO);
        transform
            .move_by_snapped(Vec3::new(0.62, 1.24, -0.61), 0.5)
            .unwrap();
        assert_eq!(transform.position(), Vec3::new(0.5, 1.0, -0.5));
    }

    #[test]
    fn axis_and_degree_operations_reject_non_finite_inputs() {
        let mut transform = Transform::default();
        assert_eq!(
            transform.move_along_axis(TransformAxis::X, f32::NAN),
            Err(TransformError::NonFiniteValue)
        );
        assert_eq!(
            transform.rotate_local_degrees(Vec3::Z, f32::INFINITY),
            Err(TransformError::NonFiniteValue)
        );
        assert_eq!(
            transform.scale_axis(TransformAxis::Y, f32::NAN),
            Err(TransformError::NonFiniteValue)
        );
        assert_eq!(transform, Transform::default());
    }
}
