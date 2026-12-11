<div align="center">

<img src="assets/emulora-banner.png" alt="Emulora — Physical Film Simulation Engine" width="100%" />

# Emulora

**A Physically-Based Spectral Film Simulation Engine in Rust & Vulkan**

*81-Wavelength Spectral Light Transport · Native Linear ACEScg (AP1) & FP32 Pipeline · Hardware-Trilinear 49³ Interactive LUT · 67MP–100MP+ Zero-Readback Tiled GPU*

<p>
  <a href="https://github.com/ye602a/emulora/actions/workflows/standalone-engine-smoke.yml"><img src="https://github.com/ye602a/emulora/actions/workflows/standalone-engine-smoke.yml/badge.svg" alt="CI Status" /></a>
  <img src="https://img.shields.io/badge/Rust-1.99%2B%20(Edition%202024)-C86428?style=flat-square&logo=rust&logoColor=white" alt="Rust 1.99+" />
  <img src="https://img.shields.io/badge/GPU-Vulkan%20%7C%20wgpu%2030.0.2-2B4C7E?style=flat-square" alt="Vulkan wgpu 30" />
  <img src="https://img.shields.io/badge/Profiles-26%20Films%20%2B%2010%20Papers-1E6B52?style=flat-square" alt="36 Profiles" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0--only%20%7C%20CC%20BY--SA%204.0-B8860B?style=flat-square" alt="License" /></a>
</p>

<p>
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p>
  <a href="#pipeline">Physical Pipeline</a> ·
  <a href="#capabilities">Capabilities</a> ·
  <a href="#catalog">Film & Paper Library</a> ·
  <a href="#performance">GPU Performance</a> ·
  <a href="#quickstart">Quick Start</a> ·
  <a href="#workspace">Workspace</a> ·
  <a href="#credits">Credits & License</a>
</p>

</div>

---

**Emulora** (*emulsion + aurora*) is a standalone Rust engine for physically-based analog film simulation, built on [**spektrafilm**](https://github.com/andreavolpato/spektrafilm). Rather than applying static color filters, it exposes linear digital images onto measured spectral film emulsions, develops latent density with optical halation, DIR interlayer coupling, and physical grain, and optically prints onto photographic paper or scans the developed film directly.

Use Emulora as a **CLI tool**, a **standalone desktop GUI**, a minimal **OpenFX plugin**, or embed it directly as a GPU-resident Vulkan compute engine (powering [**FPW — Fursuit Photo Workflow**](https://github.com/ye602a/fursuit-photo-workflow)).

---

<a id="pipeline"></a>
## Physical Light-Transport Pipeline

```mermaid
flowchart LR
    IN["Scene Linear Input\nACEScg (AP1) / sRGB / Wide Gamut"] --> UP["Spectral Upsampling\nHanatos 2025 / Arctic beta04 / Mallett"]
    UP --> OPT["Camera Optics & Halation\nLens Diffusion · Multi-Bounce Scatter · 135/120 Gate"]
    OPT --> DEV["Emulsion Development\nH&D Density Curves · DIR Interlayer Coupling"]
    DEV --> GRN["Multilayer Physical Grain\nSource-Anchored Philox · Exact Vulkan IIR"]
    GRN --> CACHE[("Dual-Slot NegativeCache\nGesture + Settled Coexistence")]
    CACHE --> PRINT["Optical Print or Direct Scan\n81-λ Shared-Memory Spectral FP32\nor Opt-In 49³ Hardware-Trilinear LUT"]
    PRINT --> OUT["Zero-Readback GPU / FP32 / RGB16\nsRGB · Display P3 · Adobe RGB · ACEScg · AP0"]
```

---

<a id="capabilities"></a>
## Key Capabilities

- **Spectral Exposure & Development**: Full 81-wavelength (380–780 nm) spectral integration with **Hanatos 2025** (default, with per-stock fitted sensitivity windows & optional stock color correction), **Arctic beta04**, and **Mallett 2019** upsamplers; manual EV, balanced/highlight/shadow metering, camera UV/IR cuts, yellow/red B&W glass filters (Wratten No. 8/12/25/29), and an opt-in **film latitude probe**.
- **True Darkroom & Silver Process**: Optical enlarger printing with dichroic Y/M filtration, print exposure, preflash, paper curve morphing, developer exhaustion, negative/print bleach bypass, optional negative-derived print hue, direct film scanning, and **7 full Ilford Multigrade IV RC grades (`00, 0, 1, 2, 3, 4, 5`)**.
- **Physical Optics, Grain & Roll Borders**: Multi-bounce halation (plus shared coarse GPU halation for large tiled exports), DIR chemical edge effects, source-anchored multilayer dye-cloud grain with exact Vulkan `NoContraction` IIR filtering, and resident Vulkan film borders (**135 full frame, half frame, XPan, configurable 120** with edge codes, frame numbers, date imprints, and light leaks).
- **Host-Grade GPU Architecture**: Share a host `wgpu` device & queue with zero-copy GPU output (`with_film_output_in_color_space`), zero-readback tiled rendering for **67MP–100MP+** canvases, cooperative stage cancellation, isolated probe rendering, reusable scratch planes, static spectral buffer caching, and dual-slot `NegativeCache`.
- **Standalone Tooling**: Process RAW, linear TIFF, PNG, and JPEG with matrix ICC management; bake pointwise spectral **3D `.cube` LUTs**; run a bit-accurate **CPU `f64` reference exporter** (`emulora-f64`); or explore interactively via `emulora-gui` and `emulora-ofx`.

---

<a id="catalog"></a>
## Measured Film & Paper Library (36 Profiles)

| Category | Count | Included Stocks |
| :--- | :---: | :--- |
| **Color Negative** | 16 | Kodak Portra 160 / 400 / 800 (+1 / +2 push), Gold 200, Ektar 100, UltraMax 400, Vision3 50D / 200T / 250D / 500T, Verita 200D · Fujifilm Pro 400H, C200, Superia X-TRA 400 |
| **Color Reversal (Slide)** | 4 | Fujichrome Provia 100F, Velvia 100 · Kodak Ektachrome E100, Kodachrome 64 |
| **Black & White** | 6 | Kodak Tri-X 400, Tri-X Reversal 7266, T-Max 100, Eastman Double-X 5222 · Fujifilm Neopan Acros 100 II · Ilford HP5 Plus 400 |
| **Photographic Papers** | 10 | Kodak Portra Endura, Supra Endura, Ultra Endura, Endura Premier, Ektacolor Edge · Fujicolor Crystal Archive Type II · Kodak Vision 2383 / 2393 · Kodak 2302 · Ilford Multigrade IV RC (Grades `00`–`5`) |

---

<a id="performance"></a>
## Real-GPU Performance (RTX 3060 Ti · Vulkan)

Measured in `--release` on NVIDIA GeForce RTX 3060 Ti (Vulkan 617.14) with **halation, DIR couplers, and multilayer grain all enabled** on Kodak Portra 400 / Portra Endura (`ACEScg` linear output, command encoding + submission + GPU completion):

| Workload | Exact Analytic FP32 | Interactive 49³ LUT (`interactive_lut: true`) | Parity vs Exact FP32 (7 Stocks · Grain On/Off) |
| :--- | ---: | ---: | :--- |
| **1280×853 Warm Print Drag** (`NegativeCache` hit) | `2.23 ms` | **`1.58 ms`** | `RMS 0.07–0.33` / `max Δ ≤ 1–2` RGB8 |
| **1280×853 Cold Full Develop** (Halation + DIR + Grain) | `10.27 ms` | **`9.62 ms`** | Exports & probes stay 100% exact analytic FP32 |
| **1280↔2560 Gesture/Settled Round-Trip** (6 switches) | `56.02 ms` (1-slot, `0/6` hits) | **`17.93 ms`** (2-slot, `6/6` hits, **`3.12×`**) | Workgroup-shared `exp2` spectral kernels: `< 2.1e-6` FP32 |

- **Zero-Churn GPU Pool**: Static spectral tables & `tc_lut` stay cached in a bounded 16 MB pool; full-frame scratch buffers are sequentially shared across Halation → DIR → Grain → Unsharp instead of allocated per pass.
- **Opt-In by Default**: `FilmRenderOptions::interactive_lut` defaults to `false` — exports, `CUBE` baking, latitude probes, and reference renders always run exact 81-wavelength analytic FP32.

---

<a id="quickstart"></a>
## Quick Start

Requires **Rust 1.99+** (Edition 2024) and native platform build tools. **Vulkan** is the validated GPU compute backend (covered by CI on Windows and Linux Mesa Lavapipe software Vulkan).

```sh
git clone https://github.com/ye602a/emulora.git
cd emulora

# Build CLI & list all 36 bundled profiles
cargo build --locked --release -p emulora-cli --bin emulora
./target/release/emulora list-profiles --data-dir data

# Process a photograph onto Portra 400 + Portra Endura paper
./target/release/emulora process input.tif -o output.png \
    --film kodak_portra_400 --paper kodak_portra_endura --data-dir data

# Launch the standalone desktop GUI
cargo run --locked --release -p emulora-gui

# Optional: build the CPU f64 reference exporter
cargo build --locked --release -p emulora-cli --bin emulora-f64 --features precision-f64
```

> On Windows, invoke `target\release\emulora.exe` (keep the command on one line in PowerShell). See [docs/USAGE.md](docs/USAGE.md) for RAW input, multigrade B&W recipes, `.cube` LUT export, and native packaging scripts.

---

<a id="workspace"></a>
## Workspace Architecture

| Crate | Role |
| :--- | :--- |
| `emulora-math` | Spectral CMFs, illuminants, `TcLut` Hanatos/Arctic tables, color-space matrices, interpolation |
| `emulora-model` | Film & paper profile loader, H&D curves, DIR couplers, halation PSF, grain & diffusion models |
| `emulora-gpu` | `ComputeBackend` trait, Vulkan `wgpu` resident pipeline, `49³` interactive LUT, `NegativeCache`, tiled GPU export |
| `emulora-shaders` | WGSL compute kernels (workgroup-shared spectral print/scan, LUT bake/apply, multilayer grain, IIR, 135/120 borders) |
| `emulora-core` | High-level `Pipeline`, host facade (`emulora_core::host`), calibration refresh, latitude probe, `.cube` LUT baker |
| `emulora-photo-input` | Tagged JPEG, PNG, linear TIFF, and RAW decoding with matrix ICC handling |
| `emulora-cli` | `emulora` (f32/GPU) and `emulora-f64` (CPU f64 reference) command-line binaries |
| `emulora-gui` | Standalone `egui` / `eframe` preview and darkroom desktop workbench |
| `emulora-ofx` | Minimal OpenFX video plugin ABI bridge |

### Documentation

- [Build, Recipes & CLI/GUI Usage](docs/USAGE.md)
- [135, Half-Frame, XPan & 120 Film Borders](docs/135_FILM_BORDER.md)
- [Host GPU Integration Contract](docs/maintenance/HOST_GPU_INTEGRATION_CONTRACT.md) · [Example Code](crates/emulora-core/examples/host_gpu_contract.rs)
- [Validation Scope & Engine Evolution](docs/ENGINE_EVOLUTION.md) · [Validation Records](docs/maintenance/VALIDATION.md)

---

<a id="credits"></a>
## Credits & Licenses

- Original Rust port by [turbasvin](https://github.com/turbasvin/spektrafilm-rs); physical film model and spectral/profile data originate from [Andrea Volpato's spektrafilm](https://github.com/andreavolpato/spektrafilm).
- Spectral upsampling builds on work by [Johannes Hanatos](https://github.com/hanatos); multilayer grain, B&W negative profiles, and precise IIR references include contributions from SpektraLab (see [grain provenance](docs/maintenance/GRAIN_MULTILAYER_MIGRATION.md) and [B&W calibration notice](data/SPEKTRALAB_BW_NOTICE.md)).
- **Source code**: [GPL-3.0-only](LICENSE).
- **Spectral data & profiles**: [Upstream attribution & CC BY-SA 4.0 terms](SPEKTRAFILM_DATA_LICENSE.txt), [AP0 calibration provenance](data/negative_scan_ap0_v1/PROVENANCE.md), [third-party notices](THIRD_PARTY_NOTICES.md), and [bundled data manifest](data/MANIFEST.json).
