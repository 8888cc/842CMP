# Atefortussi Blender — mobile 3D editor

A Rust-first, mobile-focused 3D modeling project. The goal is a familiar desktop-style modeling workflow adapted for touch screens and low-memory Android devices, using original project code, UI, icons, and assets.

## Current status

The repository is at the foundation stage and contains two renderer-independent crates:

- **mesh-core** — validated polygon meshes, cube primitives, bounds, transforms, snapping, triangulation, and geometry regression tests.
- **viewport-core** — normalized pointer rays, stable ray-to-axis projection, active-object/tool selection state, and transactional axis-constrained move gestures.

The viewport interaction crate deliberately has no graphics or UI dependency. It provides deterministic input math that a future touch-first renderer can consume. Rotate/scale gesture handling, scene storage, rendering, and Android integration are not implemented yet. This repository is not an installable APK.

## Architecture

- **mesh-core** — CPU-side geometry and modeling operations.
- **viewport-core** — renderer-independent pointer/ray math and transform gesture state.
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

Requires Rust 1.85 or newer.

```sh
cargo fmt --all -- --check
cargo test --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
```

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE).
