//! Transactional axis rotation and scale gestures.
//!
//! Gestures capture the initial transform and derive every update from that
//! snapshot. Pointer updates are therefore repeatable and failed updates are
//! atomic. Angles and angular snap increments are expressed in radians.
use atefortussi_mesh_core::{Transform, TransformAxis, TransformError};
use glam::{Quat, Vec3};
use thiserror::Error;

use crate::{InteractionError, Ray, closest_axis_parameter};

const MIN_PLANE_DENOMINATOR: f32 = 1.0e-6;
const MIN_ROTATION_RADIUS_SQUARED: f32 = 1.0e-12;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum GestureError {
    #[error(transparent)]
    Interaction(#[from] InteractionError),
    #[error(transparent)]
    Transform(#[from] TransformError),
    #[error("rotation pointer ray is parallel to the rotation plane")]
    ParallelRotationPlane,
    #[error("rotation pointer ray does not intersect the forward rotation plane")]
    NoRotationPlaneHit,
    #[error("rotation pointer is too close to the rotation pivot")]
    RotationPointerAtPivot,
    #[error("scale factor must be finite")]
    NonFiniteScaleFactor,
}

/// Intersect a forward ray with a plane and return the hit point.
fn ray_plane_hit(ray: Ray, point: Vec3, normal: Vec3) -> Result<Vec3, GestureError> {
    if !point.is_finite() || !normal.is_finite() {
        return Err(GestureError::NoRotationPlaneHit);
    }
    let denominator = ray.direction().dot(normal);
    if denominator.abs() <= MIN_PLANE_DENOMINATOR {
        return Err(GestureError::ParallelRotationPlane);
    }
    let distance = (point - ray.origin()).dot(normal) / denominator;
    if !distance.is_finite() || distance < 0.0 {
        return Err(GestureError::NoRotationPlaneHit);
    }
    let hit = ray.origin() + ray.direction() * distance;
    if !hit.is_finite() {
        return Err(GestureError::NoRotationPlaneHit);
    }
    Ok(hit)
}

fn axis_vector(axis: TransformAxis) -> Vec3 {
    match axis {
        TransformAxis::X => Vec3::X,
        TransformAxis::Y => Vec3::Y,
        TransformAxis::Z => Vec3::Z,
    }
}

fn validate_snap(increment: Option<f32>) -> Result<(), GestureError> {
    if increment.is_some_and(|value| !value.is_finite() || value <= 0.0) {
        return Err(InteractionError::InvalidSnapIncrement.into());
    }
    Ok(())
}

/// Axis-constrained rotation around a world-space pivot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AxisRotateDrag {
    start_transform: Transform,
    axis: TransformAxis,
    pivot: Vec3,
    start_vector: Vec3,
    snap_increment: Option<f32>,
}

impl AxisRotateDrag {
    pub fn begin(
        transform: Transform,
        axis: TransformAxis,
        pivot: Vec3,
        pointer_ray: Ray,
        snap_increment: Option<f32>,
    ) -> Result<Self, GestureError> {
        validate_snap(snap_increment)?;
        if !pivot.is_finite() {
            return Err(GestureError::NoRotationPlaneHit);
        }
        let normal = axis_vector(axis);
        let hit = ray_plane_hit(pointer_ray, pivot, normal)?;
        let vector = hit - pivot;
        if vector.length_squared() <= MIN_ROTATION_RADIUS_SQUARED {
            return Err(GestureError::RotationPointerAtPivot);
        }
        Ok(Self {
            start_transform: transform,
            axis,
            pivot,
            start_vector: vector.normalize(),
            snap_increment,
        })
    }

    /// Apply the signed angle from the initial pointer vector.
    pub fn update(&self, transform: &mut Transform, pointer_ray: Ray) -> Result<f32, GestureError> {
        let axis = axis_vector(self.axis);
        let hit = ray_plane_hit(pointer_ray, self.pivot, axis)?;
        let vector = hit - self.pivot;
        if vector.length_squared() <= MIN_ROTATION_RADIUS_SQUARED {
            return Err(GestureError::RotationPointerAtPivot);
        }
        let current = vector.normalize();
        let mut angle = axis
            .dot(self.start_vector.cross(current))
            .atan2(self.start_vector.dot(current));
        if let Some(increment) = self.snap_increment {
            angle = (angle / increment).round() * increment;
        }
        let mut next = self.start_transform;
        let delta = Quat::from_axis_angle(axis, angle);
        next.set_position(self.pivot + delta * (self.start_transform.position() - self.pivot))?;
        next.rotate_world(axis, angle)?;
        *transform = next;
        Ok(angle)
    }

    pub fn cancel(self, transform: &mut Transform) {
        *transform = self.start_transform;
    }
}

/// Axis-constrained multiplicative scale gesture.
///
/// Pointer movement along the selected world axis is interpreted as a
/// dimensionless additive change to the starting scale factor: a displacement
/// of +1 produces a factor of 2, and -1 produces a factor of 0. Snapping is
/// applied to that factor, not to the pointer's world-space coordinate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AxisScaleDrag {
    start_transform: Transform,
    axis: TransformAxis,
    axis_origin: Vec3,
    start_parameter: f32,
    world_axis: Vec3,
    snap_increment: Option<f32>,
}

impl AxisScaleDrag {
    pub fn begin(
        transform: Transform,
        axis: TransformAxis,
        axis_origin: Vec3,
        pointer_ray: Ray,
        snap_increment: Option<f32>,
    ) -> Result<Self, GestureError> {
        validate_snap(snap_increment)?;
        let world_axis = transform.rotation() * axis_vector(axis);
        let start_parameter = closest_axis_parameter(pointer_ray, axis_origin, world_axis)?;
        Ok(Self {
            start_transform: transform,
            axis,
            axis_origin,
            start_parameter,
            world_axis,
            snap_increment,
        })
    }

    pub fn update(&self, transform: &mut Transform, pointer_ray: Ray) -> Result<f32, GestureError> {
        let parameter = closest_axis_parameter(pointer_ray, self.axis_origin, self.world_axis)?;
        let mut factor = 1.0 + (parameter - self.start_parameter);
        if !factor.is_finite() {
            return Err(GestureError::NonFiniteScaleFactor);
        }
        if let Some(increment) = self.snap_increment {
            factor = (factor / increment).round() * increment;
        }
        if !factor.is_finite() {
            return Err(GestureError::NonFiniteScaleFactor);
        }
        let mut next = self.start_transform;
        next.scale_axis(self.axis, factor)?;
        *transform = next;
        Ok(factor)
    }

    pub fn cancel(self, transform: &mut Transform) {
        *transform = self.start_transform;
    }

    pub fn start_parameter(self) -> f32 {
        self.start_parameter
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;

    fn ray(origin: Vec3, direction: Vec3) -> Ray {
        Ray::new(origin, direction).unwrap()
    }

    fn rotation_ray(angle: f32) -> Ray {
        let point = Vec3::new(angle.cos() * 5.0, angle.sin() * 5.0, 5.0);
        ray(point, Vec3::NEG_Z)
    }

    #[test]
    fn rotation_drag_applies_signed_angle_and_is_repeatable() {
        let mut transform = Transform::default();
        let drag = AxisRotateDrag::begin(
            transform,
            TransformAxis::Z,
            Vec3::ZERO,
            rotation_ray(0.0),
            None,
        )
        .unwrap();
        let angle = drag.update(&mut transform, rotation_ray(1.0)).unwrap();
        assert!((angle - 1.0).abs() < 1.0e-5);
        let first = transform.rotation();
        drag.update(&mut transform, rotation_ray(1.0)).unwrap();
        assert_eq!(transform.rotation(), first);
        drag.update(&mut transform, rotation_ray(-0.5)).unwrap();
        assert!((transform.rotation().dot(Quat::from_rotation_z(-0.5)).abs() - 1.0).abs() < 1.0e-5);
    }

    #[test]
    fn rotation_drag_moves_object_position_around_world_pivot() {
        let mut transform = Transform::default();
        transform.set_position(Vec3::X * 2.0).unwrap();
        let drag = AxisRotateDrag::begin(
            transform,
            TransformAxis::Z,
            Vec3::ZERO,
            rotation_ray(0.0),
            None,
        )
        .unwrap();

        drag.update(&mut transform, rotation_ray(std::f32::consts::FRAC_PI_2))
            .unwrap();

        assert!((transform.position() - Vec3::Y * 2.0).length() < 1.0e-5);
    }

    #[test]
    fn scale_drag_tracks_rotated_local_axis_in_world_space() {
        let mut transform = Transform::default();
        transform
            .rotate_world(Vec3::Z, std::f32::consts::FRAC_PI_2)
            .unwrap();
        let drag = AxisScaleDrag::begin(
            transform,
            TransformAxis::X,
            Vec3::ZERO,
            ray(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z),
            None,
        )
        .unwrap();

        let pointer = ray(Vec3::new(0.0, 0.5, 5.0), Vec3::NEG_Z);
        let factor = drag.update(&mut transform, pointer).unwrap();

        assert!((factor - 1.5).abs() < 1.0e-5);
        assert!((transform.scale().x - 1.5).abs() < 1.0e-5);
        assert_eq!(transform.scale().y, 1.0);
        assert_eq!(transform.scale().z, 1.0);
    }

    #[test]
    fn rotation_drag_snaps_and_handles_angle_wraparound() {
        let mut transform = Transform::default();
        let drag = AxisRotateDrag::begin(
            transform,
            TransformAxis::Z,
            Vec3::ZERO,
            rotation_ray(3.0),
            Some(0.5),
        )
        .unwrap();
        let angle = drag.update(&mut transform, rotation_ray(-3.0)).unwrap();
        assert!((angle - 0.5).abs() < 1.0e-5);
    }

    #[test]
    fn rotation_drag_rejects_invalid_plane_and_pivot_pointer() {
        assert_eq!(
            AxisRotateDrag::begin(
                Transform::default(),
                TransformAxis::Z,
                Vec3::ZERO,
                ray(Vec3::new(1.0, 0.0, 0.0), Vec3::X),
                None,
            )
            .unwrap_err(),
            GestureError::ParallelRotationPlane
        );
        assert_eq!(
            AxisRotateDrag::begin(
                Transform::default(),
                TransformAxis::Z,
                Vec3::ZERO,
                ray(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z),
                None,
            )
            .unwrap_err(),
            GestureError::RotationPointerAtPivot
        );
    }

    #[test]
    fn rotation_drag_cancel_restores_starting_transform() {
        let mut transform = Transform::default();
        transform.rotate_world(Vec3::X, 0.25).unwrap();
        let start = transform;
        let drag = AxisRotateDrag::begin(
            transform,
            TransformAxis::Z,
            Vec3::ZERO,
            rotation_ray(0.0),
            None,
        )
        .unwrap();
        drag.update(&mut transform, rotation_ray(1.0)).unwrap();
        drag.cancel(&mut transform);
        assert_eq!(transform, start);
    }

    #[test]
    fn scale_drag_is_repeatable_snapped_and_axis_constrained() {
        let mut transform = Transform::default();
        transform.set_scale(Vec3::new(2.0, 3.0, 4.0)).unwrap();
        let drag = AxisScaleDrag::begin(
            transform,
            TransformAxis::X,
            Vec3::ZERO,
            ray(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z),
            Some(0.5),
        )
        .unwrap();
        let pointer = ray(Vec3::new(0.74, 0.0, 5.0), Vec3::NEG_Z);
        assert!((drag.update(&mut transform, pointer).unwrap() - 1.5).abs() < 1.0e-5);
        assert_eq!(transform.scale(), Vec3::new(3.0, 3.0, 4.0));
        drag.update(&mut transform, pointer).unwrap();
        assert_eq!(transform.scale(), Vec3::new(3.0, 3.0, 4.0));
    }

    #[test]
    fn scale_drag_allows_mirroring_and_cancel_restores_state() {
        let mut transform = Transform::default();
        let drag = AxisScaleDrag::begin(
            transform,
            TransformAxis::Y,
            Vec3::ZERO,
            ray(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z),
            None,
        )
        .unwrap();
        let pointer = ray(Vec3::new(0.0, -3.0, 5.0), Vec3::NEG_Z);
        assert!((drag.update(&mut transform, pointer).unwrap() + 2.0).abs() < 1.0e-5);
        assert_eq!(transform.scale().y, -2.0);
        drag.cancel(&mut transform);
        assert_eq!(transform.scale(), Vec3::ONE);
    }

    #[test]
    fn gestures_reject_invalid_snap_and_failed_updates_are_atomic() {
        let start_ray = rotation_ray(0.0);
        assert_eq!(
            AxisRotateDrag::begin(
                Transform::default(),
                TransformAxis::Z,
                Vec3::ZERO,
                start_ray,
                Some(0.0),
            )
            .unwrap_err(),
            GestureError::Interaction(InteractionError::InvalidSnapIncrement)
        );

        let mut transform = Transform::default();
        let drag = AxisRotateDrag::begin(transform, TransformAxis::Z, Vec3::ZERO, start_ray, None)
            .unwrap();
        let before = transform;
        assert!(
            drag.update(&mut transform, ray(Vec3::new(1.0, 0.0, 0.0), Vec3::X),)
                .is_err()
        );
        assert_eq!(transform, before);
    }
}
