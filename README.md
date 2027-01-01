# Atefortussi Blender — mobile 3D editor

A Rust-first, mobile-focused 3D modeling project. The goal is a familiar desktop-style modeling workflow adapted for touch screens and low-memory Android devices, using original project code, UI, icons, and assets.

## Current status

This repository is at the foundation stage. The first crate is a renderer-independent geometry core:

- Validated polygon mesh storage
- Cube primitive generation
- Mesh bounds
- World/local translation, axis-constrained transforms, degree-based rotation, and grid/angle snapping
- Translation, scaling, and matrix transforms
- Convex polygon fan triangulation
- Unit tests for topology, bounds, transforms, and invalid indices

There is not yet an Android application or interactive viewport. Those are planned next; this repository should not be treated as an installable APK yet.

## Architecture

- **mesh-core** — CPU-side geometry and modeling operations; no graphics or Android dependency.
- **viewport** — planned renderer and camera controls, with a low-end GLES-compatible path.
- **editor-ui** — planned touch-first workspace, tool shelf, hierarchy, and properties.
- **android** — planned 64-bit Android packaging and lifecycle integration.

## Low-end device priorities

- Keep geometry operations independent from rendering.
- Avoid unnecessary vertex-buffer copies and full-scene rebuilds.
- Use adaptive viewport resolution and conservative texture budgets.
- Prefer instancing and batched draw calls where practical.
- Keep a graphics fallback for devices without modern Vulkan support.
- Make advanced features optional instead of requiring desktop-class hardware.

## Build the current Rust core

Requires Rust 1.85 or newer.

```sh
cargo test --workspace
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
```

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE).
