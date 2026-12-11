<div align="center">

<img src="assets/emulora-banner-zh-CN.png" alt="Emulora — 物理胶片模拟引擎" width="100%" />

# Emulora

**基于 Rust 与 Vulkan 的物理光谱胶片模拟引擎**

*81 波长全光谱光传输 · 原生线性 ACEScg (AP1) / FP32 管线 · 49³ 硬件三线性交互 3D-LUT · 67MP–100MP+ 零回读 GPU 分块渲染*

<p>
  <a href="https://github.com/ye602a/emulora/actions/workflows/standalone-engine-smoke.yml"><img src="https://github.com/ye602a/emulora/actions/workflows/standalone-engine-smoke.yml/badge.svg" alt="CI Status" /></a>
  <img src="https://img.shields.io/badge/Rust-1.99%2B%20(Edition%202024)-C86428?style=flat-square&logo=rust&logoColor=white" alt="Rust 1.99+" />
  <img src="https://img.shields.io/badge/GPU-Vulkan%20%7C%20wgpu%2030.0.2-2B4C7E?style=flat-square" alt="Vulkan wgpu 30" />
  <img src="https://img.shields.io/badge/胶片与相纸-26%20款胶片%20%2B%2010%20款相纸-1E6B52?style=flat-square" alt="36 Profiles" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0--only%20%7C%20CC%20BY--SA%204.0-B8860B?style=flat-square" alt="License" /></a>
</p>

<p>
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

<p>
  <a href="#pipeline">物理光传输链路</a> ·
  <a href="#capabilities">核心能力</a> ·
  <a href="#catalog">胶片与相纸库</a> ·
  <a href="#performance">GPU 实测性能</a> ·
  <a href="#quickstart">快速开始</a> ·
  <a href="#workspace">模块架构</a> ·
  <a href="#credits">致谢与许可</a>
</p>

</div>

---

**Emulora**（*Emulsion + Aurora*，感光乳剂与极光）是一款独立的 Rust 物理胶片模拟引擎，基于 [**spektrafilm**](https://github.com/andreavolpato/spektrafilm) 构建。它不是静态调色滤镜，而是把线性数码图像当作一次真实胶片曝光，完整模拟光谱吸收、镜头光学、防晕层光晕、H&D 密度曲线、DIR 层间化学耦合与多层银盐颗粒，再光学印相到相纸或直接扫描底片。

Emulora 既可以作为独立 **命令行工具（CLI）**、**桌面暗房界面（GUI）** 或 **OpenFX 插件**使用，也可以作为零拷贝 GPU 驻留计算引擎直接嵌入宿主应用（当前驱动 [**FPW — 兽装摄影暗房工作台**](https://github.com/ye602a/fursuit-photo-workflow)）。

---

<a id="pipeline"></a>
## 物理光传输链路

```mermaid
flowchart LR
    IN["场景线性输入\nACEScg (AP1) / sRGB / 宽色域"] --> UP["光谱升采样\nHanatos 2025 / Arctic beta04 / Mallett"]
    UP --> OPT["镜头光学与防晕层\n镜前柔光 · 多重反射光晕 · 135/120 片门"]
    OPT --> DEV["乳剂显影\nH&D 特性曲线 · DIR 层间化学抑制"]
    DEV --> GRN["多层物理颗粒\n原图坐标锚定 Philox · 精确 Vulkan IIR"]
    GRN --> CACHE[("双槽 NegativeCache\n手势图 + 定稿图共存复用")]
    CACHE --> PRINT["光学印相或底片直扫\n81 波长共享内存精确 FP32\n或可选 49³ 硬件三线性 3D-LUT"]
    PRINT --> OUT["零回读 GPU / FP32 / RGB16\nsRGB · Display P3 · Adobe RGB · ACEScg · AP0"]
```

---

<a id="capabilities"></a>
## 核心能力

- **全光谱曝光与显影**：完整 81 波长（380–780 nm）光谱积分，内置 **Hanatos 2025**（默认，含逐片种拟合光谱窗口与可选色彩校正）、**Arctic beta04** 与 **Mallett 2019** 升采样；支持手动 EV、平衡/高光/暗部保护测光、UV/IR 截止、黑白滤色镜（Wratten 8/12/25/29 号）与可选 **胶片宽容度探针**。
- **暗房光学印相与黑白多反差工艺**：放大机黄/品红校色、印相曝光、预闪、相纸曲线变形、显影液耗竭、负片与相纸独立漂白旁路、可选负片色相重建、底片直扫，以及 **Ilford Multigrade IV RC 七档完整纸号（`00, 0, 1, 2, 3, 4, 5`）**。
- **光学特效、多层颗粒与物理片边**：多重反射光晕（支持超大画幅共享粗网格 GPU 光晕）、DIR 边缘化学效应、原图坐标锚定多层染料云颗粒与 Vulkan `NoContraction` 精确 IIR 滤波，以及驻留 Vulkan 物理片边（**135 全格 / 半格 / XPan / 可配片门 120**，支持边码、帧号、日期印记与局部漏光）。
- **面向宿主应用的 GPU 架构**：支持直接复用宿主 `wgpu` 设备与队列实现零拷贝 GPU 纹理交接（`with_film_output_in_color_space`）、**67MP–100MP+** 零回读分块渲染、协作式分阶段取消、独立探针缓存隔离、顺序复用显存池、16 MB 静态光谱缓冲缓存与双槽 `NegativeCache`。
- **完整独立工具链**：支持 RAW、线性 TIFF、PNG 与带 ICC 的 JPEG 输入；支持烘焙逐像素光谱 **3D `.cube` LUT**；提供精确 **CPU `f64` 参考导出器**（`emulora-f64`），并附带 `emulora-gui` 与 `emulora-ofx`。

---

<a id="catalog"></a>
## 内置实测胶片与相纸库（36 款）

| 分类 | 数量 | 包含片种 / 相纸 |
| :--- | :---: | :--- |
| **彩色负片** | 16 | Kodak Portra 160 / 400 / 800（含迫冲 +1 / +2）、Gold 200、Ektar 100、UltraMax 400、Vision3 50D / 200T / 250D / 500T、Verita 200D · Fujifilm Pro 400H、C200、Superia X-TRA 400 |
| **彩色反转片** | 4 | Fujichrome Provia 100F、Velvia 100 · Kodak Ektachrome E100、Kodachrome 64 |
| **黑白胶片** | 6 | Kodak Tri-X 400、Tri-X Reversal 7266、T-Max 100、Eastman Double-X 5222 · Fujifilm Neopan Acros 100 II · Ilford HP5 Plus 400 |
| **印相相纸** | 10 | Kodak Portra Endura、Supra Endura、Ultra Endura、Endura Premier、Ektacolor Edge · Fujicolor Crystal Archive Type II · Kodak Vision 2383 / 2393 · Kodak 2302 · Ilford Multigrade IV RC（`00`–`5` 号） |

---

<a id="performance"></a>
## 真机 GPU 实测性能（RTX 3060 Ti · Vulkan）

以下为 NVIDIA GeForce RTX 3060 Ti（Vulkan 617.14，`--release`）在 **光晕、DIR 耦合与多层颗粒全部开启** 的 Kodak Portra 400 / Portra Endura 配方下（`ACEScg` 线性输出，含命令编码、提交与 GPU 完成）的实测均值：

| 场景 | 精确解析 FP32 | 交互 49³ LUT（`interactive_lut: true`） | 相对精确 FP32 误差（7 片种 · 颗粒开/关） |
| :--- | ---: | ---: | :--- |
| **1280×853 热负片印相拖拽**（命中 `NegativeCache`） | `2.23 ms` | **`1.58 ms`** | `RMS 0.07–0.33` / 最大码差 `≤ 1–2` RGB8 |
| **1280×853 冷负片全链重算**（光晕 + DIR + 颗粒） | `10.27 ms` | **`9.62 ms`** | 导出、宽容度探针与 `.cube` 始终走 100% 精确解析 |
| **1280↔2560 手势/定稿往返**（6 次切换） | `56.02 ms`（单槽，`0/6` 命中） | **`17.93 ms`**（双槽，`6/6` 命中，**`3.12×`**） | 共享内存 `exp2` 解析着色器误差 `< 2.1e-6` FP32 |

- **零分配抖动池化**：静态光谱表与 `tc_lut` 缓存在 16 MB 有界池内；全帧 scratch 平面由光晕 → DIR → 颗粒 → 锐化顺序接力复用，避免每帧反复申请释放大块显存。
- **默认严格精确**：`FilmRenderOptions::interactive_lut` 默认为 `false`，导出、探针与参考构建保持完整 81 波长解析精度。

---

<a id="quickstart"></a>
## 快速开始

需要 **Rust 1.99+**（Edition 2024）及平台原生构建工具。**Vulkan** 为经过 CI 验证的 GPU 计算后端（覆盖 Windows 与 Linux Mesa Lavapipe 软件 Vulkan）。

```sh
git clone https://github.com/ye602a/emulora.git
cd emulora

# 编译 CLI 并列出内置全部 36 款胶片与相纸
cargo build --locked --release -p emulora-cli --bin emulora
./target/release/emulora list-profiles --data-dir data

# 用 Portra 400 + Portra Endura 相纸冲印一张照片
./target/release/emulora process input.tif -o output.png \
    --film kodak_portra_400 --paper kodak_portra_endura --data-dir data

# 启动独立桌面预览界面
cargo run --locked --release -p emulora-gui

# 可选：编译 CPU f64 参考精度导出器
cargo build --locked --release -p emulora-cli --bin emulora-f64 --features precision-f64
```

> Windows PowerShell 下请使用 `target\release\emulora.exe` 并将命令写在一行。RAW 解码、黑白多反差配方、`.cube` LUT 烘焙与桌面打包脚本请参阅 [docs/USAGE.md](docs/USAGE.md)。

---

<a id="workspace"></a>
## Workspace 模块架构

| Crate | 职责 |
| :--- | :--- |
| `emulora-math` | 光谱 CMF、光源、Hanatos/Arctic `TcLut`、色彩空间矩阵与插值 |
| `emulora-model` | 胶片与相纸配置加载、H&D 曲线、DIR 耦合、光晕 PSF、颗粒与扩散模型 |
| `emulora-gpu` | `ComputeBackend` 接口、Vulkan `wgpu` 驻留管线、49³ 交互 LUT、`NegativeCache` 与分块输出 |
| `emulora-shaders` | WGSL 计算着色器（工作组共享内存光谱、LUT 烘焙/查表、多层颗粒、精确 IIR、135/120 片边） |
| `emulora-core` | 高层 `Pipeline`、宿主统一门面（`emulora_core::host`）、标定刷新、宽容度探针与 `.cube` 烘焙 |
| `emulora-photo-input` | 支持矩阵 ICC 的 JPEG、PNG、线性 TIFF 与 RAW 输入解码 |
| `emulora-cli` | `emulora`（f32/GPU）与 `emulora-f64`（CPU f64 参考）命令行程序 |
| `emulora-gui` | 基于 `egui` / `eframe` 的独立桌面暗房界面 |
| `emulora-ofx` | 轻量 OpenFX 视频插件 ABI 桥接 |

### 文档导航

- [构建、配方与 CLI / GUI 用法](docs/USAGE.md)
- [135、半格、XPan 与 120 物理片边说明](docs/135_FILM_BORDER.md)
- [宿主 GPU 集成契约](docs/maintenance/HOST_GPU_INTEGRATION_CONTRACT.md) · [公开接入示例](crates/emulora-core/examples/host_gpu_contract.rs)
- [引擎演进与验证范围](docs/ENGINE_EVOLUTION.md) · [验证记录](docs/maintenance/VALIDATION.md)

---

<a id="credits"></a>
## 致谢与许可

- 最初的 Rust 移植由 [turbasvin](https://github.com/turbasvin/spektrafilm-rs) 完成；物理胶片模型与光谱/配置数据源自 [Andrea Volpato 的 spektrafilm](https://github.com/andreavolpato/spektrafilm)。
- 光谱升采样基于 [Johannes Hanatos](https://github.com/hanatos) 的研究；多层颗粒、黑白负片配置与高精度 IIR 参考包含 SpektraLab 的贡献（详见 [颗粒溯源](docs/maintenance/GRAIN_MULTILAYER_MIGRATION.md) 与 [黑白校准署名](data/SPEKTRALAB_BW_NOTICE.md)）。
- **源码许可**：[GPL-3.0-only](LICENSE)。
- **光谱与配置数据**：遵循 [上游署名与 CC BY-SA 4.0 条款](SPEKTRAFILM_DATA_LICENSE.txt)，另见 [AP0 校准溯源](data/negative_scan_ap0_v1/PROVENANCE.md)、[第三方声明](THIRD_PARTY_NOTICES.md) 与 [随附数据清单](data/MANIFEST.json)。
