//! Renderer-independent viewport interaction primitives.
//! This crate contains pointer/ray math and drag state, not rendering or UI code.

use atefortussi_mesh_core::{Transform, TransformAxis, TransformError};
use glam::Vec3;
use thiserror::Error;

/// A normalized, forward-facing ray in world space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    origin: Vec3,
    direction: Vec3,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum InteractionError {
    #[error("ray origin and direction must be finite")]
    NonFiniteRay,
    #[error("ray direction must be non-zero")]
    ZeroRayDirection,
    #[error("gizmo axis must be finite and non-zero")]
    InvalidAxis,
    #[error("ray is parallel to the gizmo axis")]
    ParallelRay,
    #[error("ray does not reach the closest point in front of its origin")]
    NoForwardIntersection,
    #[error("snap increment must be finite and greater than zero")]
    InvalidSnapIncrement,
    #[error(transparent)]
    Transform(#[from] TransformError),
}

impl Ray {
    pub fn new(origin: Vec3, direction: Vec3) -> Result<Self, InteractionError> {
        if !origin.is_finite() || !direction.is_finite() {
            return Err(InteractionError::NonFiniteRay);
        }
        let largest = direction.abs().max_element();
        if largest == 0.0 {
            return Err(InteractionError::ZeroRayDirection);
        }
        let scaled = direction / largest;
        let length = scaled.length();
        if !length.is_finite() || length == 0.0 {
            return Err(InteractionError::ZeroRayDirection);
        }
        Ok(Self {\n            origin,\n            direction: scaled / length,\n        })
    }

    pub fn origin(self) -> Vec3 {
        self.origin
    }

    pub fn direction(self) -> Vec3 {
        self.direction
    }
}

/// Return the signed coordinate along an infinite gizmo axis nearest to a ray.
/// The ray is a half-line: a closest point behind its origin is clamped to the
/// ray origin. Nearly parallel configurations are rejected instead of producing
/// unstable, enormous drag distances.
pub fn closest_axis_parameter(
    ray: Ray,
    axis_origin: Vec3,
    axis_direction: Vec3,
) -> Result<f32, InteractionError> {
    if !axis_origin.is_finite() || !axis_direction.is_finite() {
        return Err(InteractionError::InvalidAxis);
    }
    let largest = axis_direction.abs().max_element();
    if largest == 0.0 {
        return Err(InteractionError::InvalidAxis);
    }
    let scaled = axis_direction / largest;
    let axis_length = scaled.length();
    if !axis_length.is_finite() || axis_length == 0.0 {
        return Err(InteractionError::InvalidAxis);
    }
    let axis = scaled / axis_length;
    let offset = ray.origin - axis_origin;
    let alignment = ray.direction.dot(axis);
    let ray_offset = ray.direction.dot(offset);
    let axis_offset = axis.dot(offset);
    let denominator = 1.0 - alignment * alignment;
    if denominator <= 1.0e-6 {
        return Err(InteractionError::ParallelRay);
    }

    let mut parameter = (axis_offset - alignment * ray_offset) / denominator;
    let ray_parameter = alignment * parameter - ray_offset;
    if ray_parameter < 0.0 {
        parameter = axis_offset;
    }
    if !parameter.is_finite() {
        return Err(InteractionError::NoForwardIntersection);
    }
    Ok(parameter)
}

/// The editor's active transform tool. Rendering code can map these to icons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GizmoMode {
    Select,
    Move,
    Rotate,
    Scale,
}

/// Minimal selection state independent of any scene-graph implementation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SelectionState {
    active_object: Option<u64>,
    mode: GizmoMode,
}

impl Default for GizmoMode {
    fn default() -> Self {
        Self::Select
    }
}

impl SelectionState {
    pub fn active_object(self) -> Option<u64> {
        self.active_object
    }

    pub fn mode(self) -> GizmoMode {
        self.mode
    }

    pub fn select(&mut self, object_id: Option<u64>) {
        self.active_object = object_id;
    }

    pub fn set_mode(&mut self, mode: GizmoMode) {
        self.mode = mode;
    }

    pub fn clear(&mut self) {
        self.active_object = None;
    }
}

/// A transactional axis-constrained move gesture. Every update is calculated
/// from the transform captured at begin(), so pointer jitter cannot accumulate
/// floating-point drift. Dropping/cancelling a gesture does not mutate anything;
/// call cancel() to explicitly restore the starting transform.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AxisMoveDrag {
    start_transform: Transform,
    axis: TransformAxis,
    axis_origin: Vec3,
    start_parameter: f32,
    snap_increment: Option<f32>,
}

impl AxisMoveDrag {
    pub fn begin(
        transform: Transform,
        axis: TransformAxis,
        axis_origin: Vec3,
        pointer_ray: Ray,
        snap_increment: Option<f32>,
    ) -> Result<Self, InteractionError> {
        if let Some(increment) = snap_increment {
            if !increment.is_finite() || increment <= 0.0 {
                return Err(InteractionError::InvalidSnapIncrement);
            }
        }
        let direction = axis_vector(axis);
        let start_parameter = closest_axis_parameter(pointer_ray, axis_origin, direction)?;
        Ok(Self {
            start_transform: transform,
            axis,
            axis_origin,
            start_parameter,
            snap_increment,
        })
    }

    /// Apply the current pointer position to a transform. The transform is
    /// reset to its captured start state before applying the new displacement.
    pub fn update(
        &self,
        transform: &mut Transform,
        pointer_ray: Ray,
    ) -> Result<f32, InteractionError> {
        let parameter =\n            closest_axis_parameter(pointer_ray, self.axis_origin, axis_vector(self.axis))?;
        let mut delta = parameter - self.start_parameter;
        if let Some(increment) = self.snap_increment {
            delta = (delta / increment).round() * increment;
        }
        let mut next = self.start_transform;
        next.move_along_axis(self.axis, delta)?;
        *transform = next;
        Ok(delta)
    }

    pub fn cancel(self, transform: &mut Transform) {
        *transform = self.start_transform;
    }

    pub fn start_parameter(self) -> f32 {
        self.start_parameter
    }
}

fn axis_vector(axis: TransformAxis) -> Vec3 {
    match axis {
        TransformAxis::X => Vec3::X,
        TransformAxis::Y => Vec3::Y,
        TransformAxis::Z => Vec3::Z,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ray(origin: Vec3, direction: Vec3) -> Ray {
        Ray::new(origin, direction).unwrap()
    }

    #[test]
    fn ray_normalizes_direction_and_rejects_invalid_inputs() {
        let value = ray(Vec3::ZERO, Vec3::new(0.0, 0.0, -4.0));
        assert_eq!(value.direction(), Vec3::NEG_Z);
        assert_eq!(\n            Ray::new(Vec3::ZERO, Vec3::ZERO),\n            Err(InteractionError::ZeroRayDirection)\n        );
        assert_eq!(\n            Ray::new(Vec3::NAN, Vec3::X),\n            Err(InteractionError::NonFiniteRay)\n        );
    }

    #[test]
    fn closest_axis_parameter_finds_nearest_point() {
        let value = ray(Vec3::new(2.0, 0.0, 5.0), Vec3::NEG_Z);
        assert!((closest_axis_parameter(value, Vec3::ZERO, Vec3::X).unwrap() - 2.0).abs() < 1.0e-5);
    }

    #[test]
    fn closest_axis_parameter_clamps_ray_behind_origin() {
        let value = ray(Vec3::new(2.0, 0.0, 0.0), Vec3::X);
        assert!((closest_axis_parameter(value, Vec3::ZERO, Vec3::Y).unwrap()).abs() < 1.0e-5);
    }

    #[test]
    fn closest_axis_parameter_rejects_parallel_and_zero_axes() {
        let value = ray(Vec3::ZERO, Vec3::X);
        assert_eq!(\n            closest_axis_parameter(value, Vec3::ZERO, Vec3::X),\n            Err(InteractionError::ParallelRay)\n        );
        assert_eq!(\n            closest_axis_parameter(value, Vec3::ZERO, Vec3::ZERO),\n            Err(InteractionError::InvalidAxis)\n        );
    }

    #[test]
    fn move_drag_updates_from_initial_state_and_snaps() {
        let mut transform = Transform::default();
        transform.set_position(Vec3::new(0.1, 2.0, 3.0)).unwrap();
        let start = ray(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z);
        let drag =\n            AxisMoveDrag::begin(transform, TransformAxis::X, Vec3::ZERO, start, Some(0.5)).unwrap();
        let moved = ray(Vec3::new(1.24, 0.0, 5.0), Vec3::NEG_Z);
        assert!((drag.update(&mut transform, moved).unwrap() - 1.0).abs() < 1.0e-5);
        assert_eq!(transform.position(), Vec3::new(1.1, 2.0, 3.0));

        let moved_again = ray(Vec3::new(1.26, 0.0, 5.0), Vec3::NEG_Z);
        drag.update(&mut transform, moved_again).unwrap();
        assert_eq!(transform.position(), Vec3::new(1.1, 2.0, 3.0));
    }

    #[test]
    fn move_drag_cancel_restores_starting_transform() {
        let mut transform = Transform::default();
        transform.set_position(Vec3::new(4.0, 0.0, 0.0)).unwrap();
        let drag = AxisMoveDrag::begin(
            transform,
            TransformAxis::X,
            Vec3::ZERO,
            ray(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z),
            None,
        ).unwrap();
        transform.move_by(Vec3::splat(9.0)).unwrap();
        drag.cancel(&mut transform);
        assert_eq!(transform.position(), Vec3::new(4.0, 0.0, 0.0));
    }

    #[test]
    fn selection_tracks_active_object_and_tool() {
        let mut selection = SelectionState::default();
        assert_eq!(selection.mode(), GizmoMode::Select);
        selection.select(Some(42));
        selection.set_mode(GizmoMode::Move);
        assert_eq!(selection.active_object(), Some(42));
        assert_eq!(selection.mode(), GizmoMode::Move);
        selection.clear();
        assert_eq!(selection.active_object(), None);
    }

    #[test]
    fn move_drag_rejects_invalid_snap_increment() {
        let result = AxisMoveDrag::begin(
            Transform::default(),
            TransformAxis::X,
            Vec3::ZERO,
            ray(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z),
            Some(f32::NAN),
        );
        assert_eq!(result.unwrap_err(), InteractionError::InvalidSnapIncrement);
    }
}
