# Emulora v0.3 render goldens

Captured from the engine at `510eb1d96362e99ad7a20945b7236d205daf5c73`
with the synthetic scene and recipe constructors in
[`v04_goldens.rs`](../../v04_goldens.rs). The shader used for whole-frame
wide grain was the original `grain_iir.spv`. Input and stock data are
fully determined by the pinned revision. No photos are included.

- `cpu-f64.json` covers the log10 film exposure, developed CMY density,
  log10 paper exposure and display output for Portra and Tri-X / Multigrade 2.
- `vulkan-rgb16.json` covers whole and forced tiled packed Display P3
  RGB16 for Portra narrow and wide 135, Portra wide 120, and Tri-X /
  Multigrade 2. Capture device was NVIDIA GeForce RTX 3060 Ti
  (vendor 0x10de, device 0x2489, driver 617.14), Windows x64, Rust 1.99.1.

Each entry retains per-channel min/max/mean and 11 spatial RGB samples,
with the route and output dimensions. The retained snapshot has a
tolerance for arithmetic variations. Separate same-device regressions
compare every output channel and the seam bands, and instrument the
tiled path's density readback. The carry kernel test checks f32 bit
patterns stage by stage.

To recapture for investigation, use the pinned engine with only this test
and the fixture files copied in. Set `EMULORA_V03_CAPTURE_DIR` to an existing
scratch directory. Compare its snapshots before considering an update.

```text
cargo test --locked -p emulora-core --test v04_goldens v03_vulkan -- --nocapture
cargo test --locked -p emulora-core --features precision-f64 --test v04_goldens v03_cpu -- --nocapture
```
