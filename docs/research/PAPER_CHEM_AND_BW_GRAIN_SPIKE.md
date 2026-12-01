# OFX 相纸化学与黑白银盐颗粒标定

2026-12-01 · Emulora `412e9ea` · Windows、RTX 3060 Ti

文中 RS 指 Emulora 的 Rust 原生引擎。研究测量在独立 Emulora 副本上运行。FPW 当前依赖锁定在 Emulora v0.2.0（`13ccc6be`）。

## 相纸化学 gamma 1.2

**历史超差主要来自相机和 Endura 光学基线。基线对齐后，gamma 1.2 已过原门槛。剩余的 gamma 效应差可用每通道中灰枢轴解释。** 对齐灰阶上，现有实现的绝对误差为 **0.993 / 1.043 码 P95 / P99**。将枢轴移到线性 0.184 灰在相纸各通道上的归一化曝光后，绝对误差降至 **0.119 / 0.130 码**，相对于各自关闭化学的 gamma 效应误差降至 **0.053 / 0.058 码**。这个枢轴由已有参考配方直接算出，灰阶对比未重新拟合滤色或曝光。

### 历史记录与复测

[原发布版实测](https://github.com/ye602a/emulora/blob/412e9ea475d7fce80c1321d387d49a20edebddc6/docs/ENGINE_STUDIES.md#minimum-release-checks-across-implemented-features)用整个肤色、织物、植被拼图统计。gamma 1.2 的绝对 P95 / P99 为 5.89 / 5.89 码，扣去两边各自的关闭化学结果后，效应 P95 为 1.30 码。耗竭 0.5 的两项分别为 16.71 / 19.40 和 13.69 码。[后续清透参考](https://github.com/ye602a/emulora/blob/412e9ea475d7fce80c1321d387d49a20edebddc6/docs/ENGINE_STUDIES.md#portra-400-clear-camera-and-optical-print)已将相机对齐到 archived Hanatos 2025 窗口和 CAT02，以及 Endura 的 Y −3.96614、M −0.75753 和曝光倍率 0.9982967863。独立拼图中，关闭化学时绝对 P95 / P99 为 0.387 / 0.387 码。 [引擎演进中的待修记录](https://github.com/ye602a/emulora/blob/412e9ea475d7fce80c1321d387d49a20edebddc6/docs/ENGINE_EVOLUTION.md#L16)

本次用 **32×256 的 RGB 等值灰阶 PNG**，每行一个 sRGB 输入码。同一 Windows OFX 0.3.12 发布包通过便携 Natron 2.5.0 输出 32-bit float TIFF。ZIP 和主 `.ofx` 的 SHA-256 分别为 `5f4232d2f951569b7c9b1ca60fd44d70ba36cbd94cde26b73ef71cd0a8a1965c` 和 `73740888bd96d751208e9c6d6b5502a8f198b6566590c65a867c8a2b73c8bd70`，均与历史记录一致。关闭自动曝光、颗粒、DIR、光晕和颜色适配等历史对照项。RS 用既有清透参考配方、独立资源目录、相同 Portra 400 / Portra Endura、EV 0。Natron 空传输最大浮点误差为 5.96e−8，各行横向一致。OFX 的 Cineon 用 `max((1023*v-95)/500,0)` 解码，和 RS 负片的峰值差为 0.000522 D。两边各自切换关闭、gamma、耗竭及组合四组时，所测负片输出逐值一致。 [OFX 发布历史](https://spektrafilm.114c.de/changelog/) · [匹配的发布包快照](https://web.archive.org/web/20260912234952id_/https://downloads.spektrafilm.114c.de/latest/spektrafilm-OFX-Windows.zip)

| OFX 0.3.12 对比项 | 绝对 P95 / P99，码 | 相对关闭化学的效应 P95，码 |
| --- | ---: | ---: |
| RS 原生相机和光学配方，关闭化学 | 3.047 / 3.150 | — |
| RS 原生相机和光学配方，gamma 1.2 | 2.694 / 2.835 | 0.553 |
| 清透参考，关闭化学 | 0.085 / 0.099 | — |
| 清透参考，开启化学且参数为默认 | 0.085 / 0.099 | 0.000 |
| 清透参考，gamma 1.2 | 0.993 / 1.043 | 0.945 |
| 清透参考，耗竭 0.5 | 16.141 / 16.560 | 16.184 |
| 清透参考，gamma 1.2 + 耗竭 0.5 | 15.141 / 15.680 | 15.151 |
| 清透参考，gamma 用 118 灰阶处的每通道枢轴 | — | 0.195 |
| 清透参考，gamma 用线性 0.184 的归一化每通道枢轴 | 0.119 / 0.130 | 0.053 |
| 清透参考，gamma 改在曝光归一化以前算 | — | 6.110 |

绝对误差在裁切到显示范围后逐像素取 RGB 最大误差，以 8-bit sRGB 码为单位。效应误差比较 `(OFX_on−OFX_off)−(RS_on−RS_off)`。清透参考的绝对列取 CPU、resident Vulkan 较差值，效应列、枢轴试验和原生对照用 CPU。两后端同配方的绝对差峰值为 0.00575 码。OFX 的关闭化学与开启后保持默认值逐值相同，RS 的两种状态也逐值相同。历史发布判据为绝对 P95 ≤ 2、P99 ≤ 4，本次只有灰阶覆盖。

### (a) 两个 gamma 参数与枢轴

设 `x` 为送入相纸显影的 `log10` 曝光，`D(x)` 为默认纸密度，`g` 为 gamma 倍率。对 Endura，所有层共用 `g=1.2` 且宽度下限未触发。RS 的 `gamma_factor` 用 `μ′=μ/g`、`σ′=σ/g` 重建曲线，等价于 `D(gx)`，固定点是 `x=0`。`density_curve_gamma` 则在后备表格路径把采样横轴除以 `g`。Endura 有有效的拟合模型，CPU 和 resident Vulkan 对该模型产出的曲线都用插值 gamma 1.0。**只设 `print_render.density_curve_gamma=1.2` 在这张纸上逐值无效**。实际 OFX 测的是 `printChemistryGammaFactor`。 [模型形变](https://github.com/ye602a/emulora/blob/412e9ea475d7fce80c1321d387d49a20edebddc6/crates/emulora-core/src/print_morph.rs#L251) · [CPU 显影](https://github.com/ye602a/emulora/blob/412e9ea475d7fce80c1321d387d49a20edebddc6/crates/emulora-core/src/stages/printing.rs#L285) · [GPU 曲线准备](https://github.com/ye602a/emulora/blob/412e9ea475d7fce80c1321d387d49a20edebddc6/crates/emulora-core/src/pipeline.rs#L1434) · [GPU 插值参数](https://github.com/ye602a/emulora/blob/412e9ea475d7fce80c1321d387d49a20edebddc6/crates/emulora-gpu/src/wgpu_backend.rs#L1425)

OFX 发布版的实际输出支持如下等效变换。先求中性线性 0.184 在相纸每个通道的归一化 `log10` 曝光 `p_c`，取手动放大曝光之前的值，再用 `D_c(p_c + g·(x_c − p_c))`。本次 `p_R, p_G, p_B` 约为 `[-0.013953, −0.000871, +0.012544]`。用 256 阶中夹住 sRGB 118.8572 的两行插值，并扣掉现有曝光倍率的 `log10` 得到。离线将各层中心改为 `μ′=p+(μ−p)/g` 后走原 RS 显影和扫描，效应 P95 从 0.945 降到 0.053 码。这个结果定位了当前灰阶上的等效枢轴，发布版化学私有实现的内部取值仍需跨配方验证。

公开 OFX Vulkan 源码的常规相纸 gamma 是用 `gx` 查存储表，源码中没有本次发布版的 `printChemistryGammaFactor` 控制。保持 RS 相机、光学响应和扫描，换成公开 OFX 相纸表及其普通 gamma 查表方法时，对发布版 gamma 效应的 P95 仍为 1.038 码。这也解释了为何直接移植公开查表公式不能消掉这里的残差。 [公开 OFX 相纸插值](https://github.com/chaert-s/spektrafilm-ofx/blob/86476af/shaders/vulkan/SpektraPrintScan.comp#L764)

### (b) 归一化位置

`normalize_print_exposure` 用中灰负片的光谱透射、放大灯和相纸灵敏度算曝光，取三通道几何平均的倒数 `N`。此后才得到送进相纸曲线的 `x`。本次关闭、默认、gamma、耗竭和组合五组 RS 的最终入纸 `x` 完全一致，`N=0.814354462895`。同时关闭两个曝光补偿标志后 `N=1`，实测 `x` 的整体移量吻合 `log10(N)`，误差小于 3e−7。公开 OFX 的普通打印路径也先计算中灰增益，再查纸密度。 [RS 中灰增益](https://github.com/ye602a/emulora/blob/412e9ea475d7fce80c1321d387d49a20edebddc6/crates/emulora-core/src/enlarger.rs#L500) · [CPU 相纸曝光](https://github.com/ye602a/emulora/blob/412e9ea475d7fce80c1321d387d49a20edebddc6/crates/emulora-core/src/stages/printing.rs#L139) · [OFX 公开归一化](https://github.com/chaert-s/spektrafilm-ofx/blob/86476af/shaders/vulkan/SpektraPrintScan.comp#L1218)

假设先对未归一化曝光做 `g` 倍拉伸，后加 `n=log10(N)`，查表输入会变成 `g(x−n)+n`，比现行 `gx` 多 **+0.01784 log10 曝光**。实际把这一移量代回相纸曲线，会把本次 gamma 效应误差从 0.945 放大到 6.110 码。归一化的先后顺序可以排除为这次差异的解释。

### (c) 耗竭与 gamma 的顺序

原 gamma 1.2 用例耗竭为 0，换序没有输入可作用。对组合用例，RS 先缩放中心和宽度，然后混合正态和 Gumbel CDF，求单通道公共中心位移 `δ` 来保持 `D(0)`。本次 Endura 的最小原始 `σ=0.19224`，除以 1.2 后仍高于 0.05 下限。全局 `g` 与同一零锚点下的耗竭变换可以交换，解的位置满足 `δ_g=δ_1/g`。实际交换顺序后连续曲线峰值差 **4.44e−16 D**。fast / slow 因子各异、触发宽度下限或改变耗竭对齐锚点时，需要重新验证这个结论。 [RS 耗竭中心解](https://github.com/ye602a/emulora/blob/412e9ea475d7fce80c1321d387d49a20edebddc6/crates/emulora-core/src/print_morph.rs#L104)

耗竭 0.5 单独开启时发布版已经差 **16.14 码 P95**，组合仍差 **15.14 码**。在各自耗竭状态上再加 gamma，增量差 **5.61 码 P95**。这说明发布版的耗竭及它与 gamma 的交互需要额外测量。只把 RS 的两步调换、或只换 gamma 枢轴，解决不了耗竭差距。

### 最小灰阶数据

`x_G` 和 `D_G` 是 RS 纸面绿色敏感通道的曝光和密度。输出列是显示 sRGB 的 G 码，左右顺序为 OFX / RS CPU。各通道最大误差用上面表格的 RGB 指标判断。

| sRGB 输入码 | `x_G` | `D_G` 关闭 / gamma 1.2 | 关闭 G 码 | gamma 1.2 G 码 | 0.184 枢轴 G 码（RS） | 耗竭 0.5 G 码 | 两者同时 G 码 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | +0.65292 | 1.78599 / 1.89048 | 17.69 / 17.69 | 14.53 / 14.54 | 14.53 | 17.11 / 18.11 | 13.57 / 14.91 |
| 64 | +0.30872 | 1.26351 / 1.39507 | 42.77 / 42.73 | 34.74 / 34.74 | 34.70 | 39.57 / 42.49 | 32.91 / 34.91 |
| 118 | +0.00239 | 0.54365 / 0.54476 | 117.07 / 117.07 | 116.85 / 116.98 | 116.86 | 117.17 / 117.04 | 116.99 / 116.94 |
| 160 | −0.16260 | 0.27804 / 0.23912 | 164.03 / 164.02 | 172.22 / 172.31 | 172.20 | 174.95 / 163.15 | 185.33 / 171.42 |
| 192 | −0.27211 | 0.16173 / 0.11906 | 189.89 / 189.86 | 200.31 / 200.36 | 200.27 | 202.89 / 189.86 | 210.29 / 201.57 |
| 224 | −0.36412 | 0.09434 / 0.05790 | 206.78 / 206.75 | 216.42 / 216.46 | 216.40 | 214.53 / 208.80 | 220.91 / 219.46 |

### 修复与配方兼容

- **目标仅为恢复 gamma 1.2 的历史精度门槛时**，先复用已验证的 clear camera / Endura 配方和独立资源包。灰阶已经过门槛，配方层即可表达这个参考路径，无需新增全局开关。重新跑历史两张照片的 gamma 用例即可验证整图门槛。
- **若要交付 OFX 化学兼容**，建议给相纸化学算法一个显式版本。旧配方缺字段时仍选零点枢轴。新模式在参考底片、滤色和归一化准备阶段计算每通道枢轴，再调用同一套 CPU 曲线生成，供 CPU 和 resident Vulkan 使用。原因是旧配方的非单位 `gamma_factor` 会随换枢轴改变输出，CPU 和 GPU 路径都要遵循同一版本语义。保留 `density_curve_gamma` 原有后备表格含义，避免自定义纸张的参数行为漂移。
- 进一步验收使用历史服装和独立拼图，两张图都测绝对和相对效应。夹测 gamma 0.8 / 1.0 / 1.2 / 1.5、正负曝光偏移、滤色和预闪，覆盖至少第二种拟合纸与无模型纸。检查既有配方、CPU/GPU 一致性、预设序列化和预计算复用。耗竭用 0 / 0.25 / 0.5 / 1.0 和交叉 gamma 独立采样，优先核对单独耗竭的密度形状及枢轴。

## 四款黑白胶片的 48 µm 颗粒度

三款有可查的厂商数值。默认的 `0.20 µm²` 使 T-Max 100 和 Acros II 的 RMS 分别高出 **8.23–9.47** 和 **9.49–10.59**，Tri-X 400 则低 **0.98–2.40**。离线候选面积 **Tri-X 0.244、T-Max 0.045、Acros II 0.034 µm²** 已在 CPU、resident Vulkan 的 3 µm 和 6 µm 像素采样距重渲。HP5 Plus 保留 0.20 µm² 作为起始值，原厂 48 µm 目标待补。

| 胶片 | 厂商 diffuse RMS 与条件 | Emulora 默认 RMS，CPU 3 / 6 µm | Emulora 默认 RMS，Vulkan 3 / 6 µm | 建议面积 µm² | 候选实测 RMS，CPU / Vulkan，各为 3 / 6 µm |
| --- | --- | ---: | ---: | ---: | --- |
| Kodak Tri-X 400 | **17**，HC-110 B，20 °C，净漫射 D=1.0，12× | 15.97 / 14.60 | 16.02 / 14.97 | **0.244** | 17.68 / 16.42 ／ 17.64 / 16.58 |
| Kodak T-Max 100 | **8**，D-76，20 °C，净漫射 D=1.0，12× | 17.47 / 16.23 | 17.44 / 16.33 | **0.045** | 8.27 / 7.82 ／ 8.27 / 7.75 |
| Fujifilm Acros II（135） | **7**，Microfine，Dmin+1.0 | 17.46 / 16.61 | 17.59 / 16.49 | **0.034** | 7.25 / 6.90 ／ 7.26 / 6.81 |
| Ilford HP5 Plus | HARMAN 公开规格书未列可比数字 | 17.40 / 16.13 | 17.23 / 16.18 | **0.200**，保留待测 | 用默认读数做后续物理测试的数字对照 |

厂商规格来源为 [Kodak F-4017，第 6 页](https://kodakprofessional.com/sites/default/files/wysiwyg/pro/resources/f4017_TriX.pdf#page=6)、[Kodak F-4016，第 8 页](https://www.kodakprofessional.com/sites/default/files/wysiwyg/pro/resources/f4016_TMax_100.pdf#page=8)、[Fujifilm AF3-0258E，第 3 页](https://asset.fujifilm.com/www/us/files/2020-08/73080443d0289b1a7b116add14a9bdfc/films_neopan100acros2_135_01_0.pdf#page=3) 和 [HARMAN HP5 Plus 技术资料](https://www.ilfordphoto.com/amfile/file/download/file/1903/product/695/)。

Tri-X 和 Acros II 的内置曲线采用 D-76，和各自颗粒度规格的 HC-110 B、Microfine 有工艺差别。T-Max 100 的内置曲线为 D-76 小罐、CI 0.56，显影剂与规格一致。HP5 Plus 的内置曲线为 ILFOTEC HC 1+31、6½ 分钟。面积提案以当前内置曲线对齐一个公开颗粒度读数，工艺差异保留为物理验证项。 [内置曲线来源](https://github.com/ye602a/emulora/blob/412e9ea475d7fce80c1321d387d49a20edebddc6/data/SPEKTRALAB_BW_NOTICE.md)

### 测量方法与候选面积

1. 沿用 [Batch 12](https://github.com/ye602a/emulora/blob/412e9ea475d7fce80c1321d387d49a20edebddc6/docs/ENGINE_STUDIES.md#48-µm-aperture-granularity-batch-12) 的 `aperture_readings()`。输入单色 sRGB 118，手动曝光找无颗粒的净负片 D=1。四款按表顺序需要 **+2.28906、+2.24219、+1.62500、+1.74219 EV**，两后端一致。关闭颗粒后所有 RMS 低于 0.1，实测最大约 1.1e−13。
2. 3 µm 用 1056² 像素和 3.168 mm 片幅，6 µm 用 544² 和 3.264 mm。去掉四边各 16 px 后都是 3.072 mm 见方，共 4096 个非重叠 48 µm 圆孔。每孔按圆边界像素覆盖率先在透射率 `T=10^(−D)` 上积分，再取 `−log10(mean(T))`。结果是孔位密度的样本标准差乘 1000。抓取点在显影和颗粒之后、相纸和扫描之前，验证三个 RGB 通道为同一份银盐密度。Vulkan 的探针日志确认实际走 resident 的 single-silver sampler。
3. 四款默认共用 `agx_particle_area_um2=0.20`。只调整这一项，保留黑白分支有效的 `agx_particle_scale=1.6`、`uniformity=0.97`、`density_min=0.03`、`blur=0.65`、`n_sub_layers=1`。固定密度和其他参数时，像素颗粒数近似反比于面积，故用 `A_1 = A_0 × (R_target / R̄_0)²` 估起点。用 CPU/Vulkan、两种采样距的均值作 `R̄_0`，然后真实渲染。三款候选在全部四个组合中距厂商值最大分别是 **0.68、0.27、0.26**。默认与候选组的含颗粒孔均值约 0.984–0.999 D，记录的是固定曝光结果。透射率平均后再转密度会压低均值，Tri-X 候选 3 µm 的约 0.0156 D 偏移值得在物理样片复验时单独记录。
4. 验收先要求三个候选在两种采样距和两后端均落在目标 **±0.7** 以内、无颗粒对照低于 0.1。再用独立噪声场和不同实物片段，检查 `D_net=0.3/0.7/1.0/1.4/1.8` 的 RMS 曲线、颗粒空间频谱、粗细结构和采样距稳定性。本次同一配置只跑了一个确定性噪声场。HP5 优先按当前内置显影条件制备均匀曝光的 135 片段，用校准过的漫射微密度计测 Dmin 和 Dmin+1.0，限定 48 µm，记下仪器背景噪声、片卷批次和重复间差异。拿到实测目标后再套同一公式和验证流程。 [ISO 10505 测量范围](https://www.iso.org/standard/50747.html)

## 复现与交接

本次在 FPW 工作树只新增此报告。渲染、数据副本、探针和参考下载都在 FPW 的忽略目录 `local-data/paper-chem-bw-grain`。RS 源码基线为 `412e9ea`，历史复用脚本取自 `6c23f72`。调用过的命令及结果如下。此处按实验目录内的脚本名列出，实际执行用 Windows 绝对路径。

| 命令或入口 | 结果 |
| --- | --- |
| `git archive HEAD`、`git show 6c23f72:scripts/parity/…`、`Get-FileHash -Algorithm SHA256` | 建立独立 Emulora 副本，取既有孔径与 OFX 驱动。验证 Natron 和 OFX 下载，OFX ZIP 与主插件匹配历史散列。 |
| `python prepare_ofx_portra.py <archive> ofx-data --data <Emulora data>` | 通过原窗口和灵敏度指纹校验，构建清透相机独立数据。 |
| `cargo build --offline --locked -p emulora-cli --bin emulora` | 仅给隔离副本增加 CPU 纸面曝光导出、曝光归一化日志和 resident 负片抓取。加载本机 MSVC 与现有 Windows SDK 后构建通过。 |
| `python -m unittest discover -s <实验目录> -p test_grain_aperture.py` | 既有 2 项孔径光积分检查通过。 |
| `cargo test --offline --locked -p emulora-core --lib print_morph::parity_tests`；`cargo test --offline --locked -p emulora-core --test calibration_refresh` | 既有相纸形变 3 项及校准刷新 3 项均通过。 |
| `python paper_spike.py <CLI>`；`python capture_natron.py`；`python compare_ofx_release.py` | Emulora CPU/Vulkan 灰阶、Natron 6 组光学与传输 TIFF、4 组 Cineon、原生和枢轴对照均完成。初次启动缺少 OCIO，显式指向便携版自带配置后通过。驱动核验完整帧和 TIFF，退出逾时仅终止本次启动的渲染子进程。 |
| `python grain_spike.py <CLI> <data> grain cpu|wgpu`；`python grain_candidates.py <CLI> <data> grain cpu|wgpu` | 32 个默认/关闭测量、12 个候选测量完成。参数与每个孔径的实测数组随实验目录保存。CPU 默认测量用本机现有 CLI，Vulkan 和候选使用隔离探针构建。 |
| `git diff --check`、`git status --short` | 核对报告格式和工作树范围。 |

关键原始输出为 `paper/gray-comparison.csv`、`paper/ofx-release-gray.csv`、`paper/ofx-release-metrics.json`、`ofx-output/*.tif`、`grain/cpu.json`、`grain/wgpu.json` 和两份 `*-candidate.json`。脚本分别保留试验配方与命令日志。研究环境未指定 Python 包版本，内网 PyPI 未能解析后回退到公网索引缓存，实际装入 `numpy 2.5.5`、`pillow 13.0.0` 和 `tifffile 2025.5.10`。仓库依赖、数据库、迁移、生产默认和回归基线文件均无改动。

后续仍缺历史整图对新枢轴的复测、超出这组 Endura 光学配置的参数外推、OFX 耗竭模型标定，以及 HP5 Plus 的物理目标。三款有规格的颗粒面积建议作明确选用的配方参数，在多密度和物理验证后再决定是否纳入胶片默认。
