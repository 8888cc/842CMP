//! Renderer-independent scene and object management.
//!
//! Meshes are shared through Arc, so bounded undo/redo snapshots copy scene
//! metadata and references rather than duplicating vertex and face buffers.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use atefortussi_mesh_core::{Mesh, MeshError, Transform, TransformError};
use thiserror::Error;

const DEFAULT_HISTORY_LIMIT: usize = 128;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum SceneError {
    #[error("object name must not be empty")]
    EmptyName,
    #[error("object ID space is exhausted")]
    IdExhausted,
    #[error("object {0} does not exist")]
    UnknownObject(u64),
    #[error("scene history limit must be greater than zero")]
    InvalidHistoryLimit,
    #[error(transparent)]
    Mesh(#[from] MeshError),
    #[error(transparent)]
    Transform(#[from] TransformError),
}

#[derive(Debug, Clone, PartialEq)]
pub struct SceneObject {
    id: u64,
    name: String,
    mesh: Arc<Mesh>,
    transform: Transform,
}

impl SceneObject {
    pub fn id(&self) -> u64 {
        self.id
    }
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }
    pub fn transform(&self) -> Transform {
        self.transform
    }
}

#[derive(Debug, Clone, PartialEq)]
struct SceneState {
    objects: BTreeMap<u64, SceneObject>,
    selected: BTreeSet<u64>,
    active: Option<u64>,
    next_id: u64,
}

impl Default for SceneState {
    fn default() -> Self {
        Self {
            objects: BTreeMap::new(),
            selected: BTreeSet::new(),
            active: None,
            next_id: 1,
        }
    }
}

/// An editable scene with stable object IDs and bounded snapshot history.
#[derive(Debug, Clone)]
pub struct Scene {
    state: SceneState,
    undo: Vec<SceneState>,
    redo: Vec<SceneState>,
    history_limit: usize,
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            state: SceneState::default(),
            undo: Vec::new(),
            redo: Vec::new(),
            history_limit: DEFAULT_HISTORY_LIMIT,
        }
    }
}

impl Scene {
    pub fn with_history_limit(limit: usize) -> Result<Self, SceneError> {
        if limit == 0 {
            return Err(SceneError::InvalidHistoryLimit);
        }
        Ok(Self {
            history_limit: limit,
            ..Self::default()
        })
    }

    pub fn len(&self) -> usize {
        self.state.objects.len()
    }
    pub fn is_empty(&self) -> bool {
        self.state.objects.is_empty()
    }
    pub fn objects(&self) -> impl Iterator<Item = &SceneObject> {
        self.state.objects.values()
    }
    pub fn object(&self, id: u64) -> Option<&SceneObject> {
        self.state.objects.get(&id)
    }
    pub fn active_object(&self) -> Option<&SceneObject> {
        self.state.active.and_then(|id| self.object(id))
    }
    pub fn active_id(&self) -> Option<u64> {
        self.state.active
    }
    pub fn selected_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.state.selected.iter().copied()
    }
    pub fn is_selected(&self, id: u64) -> bool {
        self.state.selected.contains(&id)
    }
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    fn save_undo(&mut self) {
        self.undo.push(self.state.clone());
        if self.undo.len() > self.history_limit {
            self.undo.remove(0);
        }
        self.redo.clear();
    }

    fn clean_name(name: &str) -> Result<String, SceneError> {
        let name = name.trim();
        if name.is_empty() {
            return Err(SceneError::EmptyName);
        }
        Ok(name.to_owned())
    }

    fn allocate_id(&self) -> Result<(u64, u64), SceneError> {
        let id = self.state.next_id;
        let next = id.checked_add(1).ok_or(SceneError::IdExhausted)?;
        Ok((id, next))
    }

    pub fn add_object(
        &mut self,
        name: impl AsRef<str>,
        mesh: Mesh,
        transform: Transform,
    ) -> Result<u64, SceneError> {
        let name = Self::clean_name(name.as_ref())?;
        mesh.validate()?;
        transform.matrix()?;
        let (id, next_id) = self.allocate_id()?;
        self.save_undo();
        self.state.next_id = next_id;
        self.state.objects.insert(
            id,
            SceneObject {
                id,
                name,
                mesh: Arc::new(mesh),
                transform,
            },
        );
        self.state.selected.clear();
        self.state.selected.insert(id);
        self.state.active = Some(id);
        Ok(id)
    }

    /// Duplicate an object, including its mesh and transform, and select the copy.
    pub fn duplicate_object(&mut self, id: u64) -> Result<u64, SceneError> {
        let source = self
            .state
            .objects
            .get(&id)
            .cloned()
            .ok_or(SceneError::UnknownObject(id))?;
        let (new_id, next_id) = self.allocate_id()?;
        let duplicate = SceneObject {
            id: new_id,
            name: format!("{} Copy", source.name),
            mesh: Arc::clone(&source.mesh),
            transform: source.transform,
        };
        self.save_undo();
        self.state.next_id = next_id;
        self.state.objects.insert(new_id, duplicate);
        self.state.selected.clear();
        self.state.selected.insert(new_id);
        self.state.active = Some(new_id);
        Ok(new_id)
    }

    pub fn rename_object(&mut self, id: u64, name: impl AsRef<str>) -> Result<(), SceneError> {
        let name = Self::clean_name(name.as_ref())?;
        let object = self
            .state
            .objects
            .get(&id)
            .ok_or(SceneError::UnknownObject(id))?;
        if object.name == name {
            return Ok(());
        }
        self.save_undo();
        self.state
            .objects
            .get_mut(&id)
            .expect("validated object")
            .name = name;
        Ok(())
    }

    pub fn set_transform(&mut self, id: u64, transform: Transform) -> Result<(), SceneError> {
        transform.matrix()?;
        let object = self
            .state
            .objects
            .get(&id)
            .ok_or(SceneError::UnknownObject(id))?;
        if object.transform == transform {
            return Ok(());
        }
        self.save_undo();
        self.state
            .objects
            .get_mut(&id)
            .expect("validated object")
            .transform = transform;
        Ok(())
    }

    pub fn replace_mesh(&mut self, id: u64, mesh: Mesh) -> Result<(), SceneError> {
        mesh.validate()?;
        let object = self
            .state
            .objects
            .get(&id)
            .ok_or(SceneError::UnknownObject(id))?;
        if object.mesh.as_ref() == &mesh {
            return Ok(());
        }
        self.save_undo();
        self.state
            .objects
            .get_mut(&id)
            .expect("validated object")
            .mesh = Arc::new(mesh);
        Ok(())
    }

    pub fn remove_object(&mut self, id: u64) -> Result<SceneObject, SceneError> {
        if !self.state.objects.contains_key(&id) {
            return Err(SceneError::UnknownObject(id));
        }
        self.save_undo();
        let removed = self.state.objects.remove(&id).expect("validated object");
        self.state.selected.remove(&id);
        if self.state.active == Some(id) {
            self.state.active = self.state.selected.iter().next_back().copied();
        }
        Ok(removed)
    }

    pub fn remove_selected(&mut self) -> usize {
        if self.state.selected.is_empty() {
            return 0;
        }
        self.save_undo();
        let selected = std::mem::take(&mut self.state.selected);
        let count = selected.len();
        for id in selected {
            self.state.objects.remove(&id);
        }
        self.state.active = None;
        count
    }

    /// Replace selection with one object. None clears selection.
    pub fn select(&mut self, id: Option<u64>) -> Result<(), SceneError> {
        if let Some(id) = id {
            if !self.state.objects.contains_key(&id) {
                return Err(SceneError::UnknownObject(id));
            }
            self.state.selected.clear();
            self.state.selected.insert(id);
            self.state.active = Some(id);
        } else {
            self.state.selected.clear();
            self.state.active = None;
        }
        Ok(())
    }

    /// Add an object to the selection and make it active.
    pub fn add_to_selection(&mut self, id: u64) -> Result<(), SceneError> {
        if !self.state.objects.contains_key(&id) {
            return Err(SceneError::UnknownObject(id));
        }
        self.state.selected.insert(id);
        self.state.active = Some(id);
        Ok(())
    }

    /// Toggle membership. Deselecting the active object chooses the highest
    /// remaining stable ID as the next active object.
    pub fn toggle_selection(&mut self, id: u64) -> Result<bool, SceneError> {
        if !self.state.objects.contains_key(&id) {
            return Err(SceneError::UnknownObject(id));
        }
        if self.state.selected.remove(&id) {
            if self.state.active == Some(id) {
                self.state.active = self.state.selected.iter().next_back().copied();
            }
            Ok(false)
        } else {
            self.state.selected.insert(id);
            self.state.active = Some(id);
            Ok(true)
        }
    }

    pub fn clear_selection(&mut self) {
        self.state.selected.clear();
        self.state.active = None;
    }

    pub fn undo(&mut self) -> bool {
        let Some(previous) = self.undo.pop() else {
            return false;
        };
        self.redo.push(self.state.clone());
        self.state = previous;
        true
    }

    pub fn redo(&mut self) -> bool {
        let Some(next) = self.redo.pop() else {
            return false;
        };
        self.undo.push(self.state.clone());
        if self.undo.len() > self.history_limit {
            self.undo.remove(0);
        }
        self.state = next;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use atefortussi_mesh_core::TransformAxis;
    use glam::Vec3;

    fn cube() -> Mesh {
        Mesh::cube(2.0).unwrap()
    }
    fn add(scene: &mut Scene, name: &str) -> u64 {
        scene
            .add_object(name, cube(), Transform::default())
            .unwrap()
    }

    #[test]
    fn add_assigns_stable_ids_and_selects_new_object() {
        let mut scene = Scene::default();
        let first = add(&mut scene, "Cube");
        let second = add(&mut scene, "Sphere");
        assert_eq!((first, second), (1, 2));
        assert_eq!(scene.len(), 2);
        assert_eq!(scene.active_id(), Some(second));
        assert!(scene.is_selected(second));
        assert_eq!(scene.object(first).unwrap().name(), "Cube");
    }

    #[test]
    fn rejects_empty_names_invalid_meshes_and_unknown_ids_without_mutation() {
        let mut scene = Scene::default();
        assert_eq!(
            scene.add_object("  ", cube(), Transform::default()),
            Err(SceneError::EmptyName)
        );
        assert!(Mesh::new(vec![Vec3::ZERO], vec![vec![0, 0, 0]]).is_err());
        assert_eq!(
            scene.rename_object(99, "Missing"),
            Err(SceneError::UnknownObject(99))
        );
        assert!(scene.is_empty());
        assert!(!scene.can_undo());
    }

    #[test]
    fn duplicate_shares_mesh_and_copies_transform() {
        let mut scene = Scene::default();
        let original = add(&mut scene, "Cube");
        let mut transform = Transform::default();
        transform.move_along_axis(TransformAxis::X, 3.0).unwrap();
        scene.set_transform(original, transform).unwrap();
        let duplicate = scene.duplicate_object(original).unwrap();
        let source = scene.object(original).unwrap();
        let copy = scene.object(duplicate).unwrap();
        assert_eq!(copy.name(), "Cube Copy");
        assert_eq!(copy.mesh(), source.mesh());
        assert_eq!(copy.transform(), source.transform());
        assert_eq!(scene.active_id(), Some(duplicate));
        assert_eq!(scene.selected_ids().collect::<Vec<_>>(), vec![duplicate]);
    }

    #[test]
    fn multi_selection_and_active_object_remain_consistent() {
        let mut scene = Scene::default();
        let first = add(&mut scene, "A");
        let second = add(&mut scene, "B");
        scene.add_to_selection(first).unwrap();
        assert_eq!(
            scene.selected_ids().collect::<Vec<_>>(),
            vec![first, second]
        );
        assert_eq!(scene.active_id(), Some(first));
        assert!(!scene.toggle_selection(first).unwrap());
        assert_eq!(scene.active_id(), Some(second));
        assert_eq!(scene.selected_ids().collect::<Vec<_>>(), vec![second]);
        assert_eq!(
            scene.toggle_selection(404),
            Err(SceneError::UnknownObject(404))
        );
    }

    #[test]
    fn removing_active_object_repairs_selection_and_active_id() {
        let mut scene = Scene::default();
        let first = add(&mut scene, "A");
        let second = add(&mut scene, "B");
        scene.add_to_selection(first).unwrap();
        scene.remove_object(first).unwrap();
        assert_eq!(scene.active_id(), Some(second));
        assert_eq!(scene.selected_ids().collect::<Vec<_>>(), vec![second]);
        assert!(scene.object(first).is_none());
    }

    #[test]
    fn undo_redo_restores_objects_selection_and_id_allocator() {
        let mut scene = Scene::default();
        let first = add(&mut scene, "Cube");
        let second = scene.duplicate_object(first).unwrap();
        assert!(scene.undo());
        assert!(scene.object(second).is_none());
        assert_eq!(scene.active_id(), Some(first));
        assert!(scene.redo());
        assert!(scene.object(second).is_some());
        assert_eq!(scene.active_id(), Some(second));
    }

    #[test]
    fn new_edit_after_undo_discards_redo_branch() {
        let mut scene = Scene::default();
        let first = add(&mut scene, "Cube");
        let second = scene.duplicate_object(first).unwrap();
        assert!(scene.undo());
        scene.rename_object(first, "Renamed").unwrap();
        assert!(!scene.can_redo());
        assert!(scene.object(second).is_none());
        assert_eq!(scene.object(first).unwrap().name(), "Renamed");
    }

    #[test]
    fn remove_selected_is_atomic_and_noop_when_empty() {
        let mut scene = Scene::default();
        assert_eq!(scene.remove_selected(), 0);
        assert!(!scene.can_undo());
        let first = add(&mut scene, "A");
        let second = add(&mut scene, "B");
        scene.add_to_selection(first).unwrap();
        assert_eq!(scene.remove_selected(), 2);
        assert!(scene.is_empty());
        assert_eq!(scene.active_id(), None);
        assert!(scene.undo());
        assert!(scene.object(first).is_some());
        assert!(scene.object(second).is_some());
    }

    #[test]
    fn history_is_bounded_and_zero_limit_is_rejected() {
        assert_eq!(
            Scene::with_history_limit(0).unwrap_err(),
            SceneError::InvalidHistoryLimit
        );
        let mut scene = Scene::with_history_limit(2).unwrap();
        let first = add(&mut scene, "A");
        scene.rename_object(first, "B").unwrap();
        scene.rename_object(first, "C").unwrap();
        assert!(scene.undo());
        assert!(scene.undo());
        assert!(!scene.undo());
        assert_eq!(scene.object(first).unwrap().name(), "A");
    }

    #[test]
    fn failed_transform_update_does_not_change_scene_or_history() {
        let mut scene = Scene::default();
        let id = add(&mut scene, "Cube");
        let mut invalid_mesh = cube();
        invalid_mesh.vertices[0] = Vec3::NAN;
        assert!(scene.replace_mesh(id, invalid_mesh).is_err());
        assert_eq!(scene.object(id).unwrap().mesh(), &cube());
        assert_eq!(scene.undo.len(), 1);
    }

    #[test]
    fn identical_updates_do_not_create_history_entries() {
        let mut scene = Scene::default();
        let id = add(&mut scene, "Cube");
        let current = scene.object(id).unwrap().transform();
        let history_len = scene.undo.len();
        scene.set_transform(id, current).unwrap();
        scene.rename_object(id, "Cube").unwrap();
        assert_eq!(scene.undo.len(), history_len);
    }
}
