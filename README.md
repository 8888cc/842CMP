# Atefortussi Blender — mobile 3D editor

A Rust-first, mobile-focused 3D modeling project. The goal is a familiar desktop-style modeling workflow adapted for touch screens and low-memory Android devices, using original project code, UI, icons, and assets.

## Current status

The repository contains four renderer-independent crates:

- **mesh-core** — validated polygon meshes, cube primitives, bounds, transforms, snapping, triangulation, and geometry regression tests.
- **viewport-core** — normalized pointer rays, stable ray-to-axis projection, active-tool state, and transactional axis-constrained move, rotate, and scale gestures.
- **scene-core** — stable object IDs, validated object creation, duplication, rename/removal, multi-selection, shared mesh ownership, and bounded undo/redo snapshots.
- **asset-io** — bounded OBJ and FBX geometry import, embedded-buffer glTF import, and OBJ/GLB export. FBX node transforms are baked into geometry; materials, UVs, normals, skinning, blend shapes, and animation are not yet transferred. DFF, PLY, and STL are recognized but not yet implemented.

The scene and interaction crates deliberately have no graphics or UI dependency. They provide deterministic foundations for a future touch-first renderer. Rendering, editor UI, scene serialization, and Android integration are not implemented yet. This repository is not an installable APK.

## Architecture

- **mesh-core** — CPU-side geometry and modeling operations.
- **viewport-core** — renderer-independent pointer/ray math and transform gesture state.
- **scene-core** — object registry, selection, object editing, and undo/redo state.
- **viewport** — planned renderer and camera controls, with a low-end GLES-compatible path.
- **editor-ui** — planned touch-first workspace, tool shelf, hierarchy, and properties.
- **android** — planned 64-bit Android packaging and lifecycle integration.

## Low-end device priorities

- Keep geometry and interaction operations independent from rendering.
- Avoid unnecessary vertex-buffer copies and full-scene rebuilds.
- Use adaptive viewport resolution and conservative texture budgets.
- Prefer instancing and batched draw calls where practical.
- Keep a graphics fallback for devices without modern Vulkan support.
- Make advanced features optional instead of requiring desktop-class hardware.

## Build and verify the Rust workspace

Requires Rust 1.88 or newer.

```sh
cargo fmt --all -- --check
cargo test --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
```

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE).
