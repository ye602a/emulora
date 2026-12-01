# Emulora 大半径颗粒在 Apple Silicon Metal 上的可行性

2026-12-01 · 技术调研与原型评估

**建议先上机验证分解后的纯 WGSL IIR。** 它复现 Vulkan 的滤波传递函数、行列顺序与边缘起始条件，能复用 wgpu 的 Metal 和 Vulkan 编译链。直接用 `f32` 重写原三阶递推会在大 σ 时失准。降采样高斯可以做低成本预览实验，但在 σ=130 px 时，48 µm 孔径内的颗粒 RMS 偏差约 −10.7%，孔径加权功率谱误差约 16%。当前证据来自 Windows 实体 Vulkan、着色器离线翻译和合成频谱，Apple Silicon 的速度与最终胶片统计仍待实机验收。

## 1. 现状与限制来自哪里

以 FPW 锁定的 Emulora v0.2.0（`13ccc6be`）为基线，对照本次读取的 Emulora `main`（`350ce950`）。`grain_iir.rs`、`layered_grain.rs`、`grain_iir.comp` 和 `grain_iir.spv` 四个 Git blob 一致。两边使用 wgpu 30.0.1，当前锁文件的 Naga 和 wgpu-hal 为 30.0.2。 [FPW 锁定的 Emulora](https://github.com/ye602a/emulora/tree/13ccc6beffb0e3c7ca233090ae378db2b2e413c2) · [对照的 Emulora main](https://github.com/ye602a/emulora/tree/350ce950ba9540b9bb301bcd34cadf2a54157900)

| 入口 | 当前行为 |
| --- | --- |
| `layered_grain.rs` | 将可选的三层染料云、微结构和末尾颗粒模糊整理为每层三个有效 σ。染料和微结构先按原阈值激活，再乘 `output_sampling[0]`。`0 < σ < 3 px` 走 WGSL FIR，半径 `floor(3σ+0.5)`、反射边缘。`σ >= 3 px` 走 IIR。混合通道先做 FIR，再做 IIR，各自原样拷贝本阶段未启用的通道。宽 IIR 每层先横后纵，最多有五次宽模糊。 |
| `grain_iir.rs` | CPU 只用 `f64` 算小量系数，每通道四个系数拆成高低两个 `f32`，共 24 个字。`supported_by` 要求 Vulkan 和设备已启用 `PASSTHROUGH_SHADERS`。管线使用已签入的 SPIR-V 和手写的四个绑定布局，按设备缓存。 |
| `grain_iir.comp` | 每个 invocation 独占一条扫描线的一个通道，组大小 256。轴内先正扫、后反扫，历史状态使用两个 `f32`。正扫用输入首样本作常量起始，反扫用已舍入的正扫尾样本重新初始化。中间平面及轴间交接为 `f32`。 |
| `wgpu_backend.rs` | 只在 Vulkan 设备请求可用的 passthrough 特性。checked 输出入口在修改缓存或编码消费者之前检查有效 σ，宽 IIR 不可用时返回 `UnsupportedGrainIir`。Emulora 独立 GUI 的 macOS 窗口走 Metal 合成，胶片计算目前走 CPU 回退。FPW 还有自己的物理胶片 Vulkan 门槛。 |

源码与测试入口见 [宽 IIR 包装与参考测试](https://github.com/ye602a/emulora/blob/350ce950ba9540b9bb301bcd34cadf2a54157900/crates/emulora-gpu/src/grain_iir.rs)、[颗粒调度](https://github.com/ye602a/emulora/blob/350ce950ba9540b9bb301bcd34cadf2a54157900/crates/emulora-gpu/src/layered_grain.rs)、[迁移记录](https://github.com/ye602a/emulora/blob/350ce950ba9540b9bb301bcd34cadf2a54157900/docs/maintenance/GRAIN_MULTILAYER_MIGRATION.md)和[宿主接线契约](https://github.com/ye602a/emulora/blob/350ce950ba9540b9bb301bcd34cadf2a54157900/docs/maintenance/HOST_GPU_INTEGRATION_CONTRACT.md)。

**历史上选择 passthrough 的直接原因是浮点舍入。** `two_sum` 和 Dekker `two_prod` 通过几次按顺序舍入的普通运算回收低位误差。GLSL 的 `precise` 在归档 SPIR-V 中写成 `NoContraction`，避免把其中的乘加合并成一次舍入。原型解码得到 35 条 `NoContraction` 装饰、零 barrier、零标准 subgroup 指令，GLSL 中也无 workgroup 共享变量。禁用 `SPK_FUSED_FMA` 是为避免在不保证融合的设备上丢掉低位项。普通 WGSL 允许融合和部分重结合，`let` 拆表达式无法给双字算法同样的保证。现在的 passthrough 调用跳过 wgpu 的常规着色器翻译和验证，避免把这份契约交给后端翻译保留。调度和线内串行会影响速度，但源码没有把它们作为使用 passthrough 的理由。 [GLSL 源码](https://github.com/ye602a/emulora/blob/350ce950ba9540b9bb301bcd34cadf2a54157900/crates/emulora-shaders/vulkan/grain_iir.comp) · [WGSL 浮点重结合与融合](https://www.w3.org/TR/WGSL/#floating-point-evaluation) · [wgpu passthrough 契约](https://docs.rs/wgpu/30.0.1/wgpu/struct.Device.html#method.create_shader_module_passthrough)

wgpu 的 Metal 后端支持 passthrough 的 MSL 或 `.metallib`，现有文件只有 Vulkan SPIR-V。普通 WGSL 在 Metal 上走 Naga → MSL → Metal 编译器。原型 WGSL 按常规 API 建立管线，测试程序仅为同设备运行归档 SPIR-V 对照额外申请 passthrough。 [wgpu 30.0.1 描述符](https://docs.rs/wgpu/30.0.1/wgpu/type.ShaderModuleDescriptorPassthrough.html) · [Metal HAL 源码](https://docs.rs/crate/wgpu-hal/30.0.2/source/src/metal/device.rs)

## 2. 方案一：用 `f32` 实现同一个 IIR

生产滤波每次单向扫描的递推为 `y = g*x + a*y1 + b*y2 + c*y3`，其中 `g = 1-a-b-c`。随 σ 增大，反馈项逼近 `[3,-3,1]`，有效信号由几个量级约为 1 的数相减得到。系数舍入本身就会放大直流误差。例如 σ=130 px 时 `g=1.9431e-6`、`f64` 最大极点模长约 0.99160。仅把四个系数舍入到 `f32`，按精确运算求得单向稳态增益已偏低 4.12%。σ=260 px 的同一误差为 −34.55%。额外压力点 σ=512 px 的直接 `f32` 系数甚至把一个极点推到单位圆外。生产参考用到 σ=130 px。512 px 用于解释风险。 [Emulora 系数与回读测试](https://github.com/ye602a/emulora/blob/350ce950ba9540b9bb301bcd34cadf2a54157900/crates/emulora-gpu/src/grain_iir.rs) · [Vliet–Young–Verbeek 单精度限制](https://dev.ipol.im/~getreuer/code/doc/gaussian_20131215_doc/group__vyv__gaussian.html)

原型在 CPU 以 `f64` 将分母 `1-a z⁻¹-b z⁻²-c z⁻³` 分成实极点一阶节和共轭极点二阶节。若实极点为 `r`，共轭极点模长平方为 `ρ²=c/r`，则上传 `k₁=1-r`、`ρ²`、`k₂=g/k₁`。GPU 用差值递推，避免从 1 附近的数相减求很小的输入增益。

```text
u' = u + k₁ * (x - u)
d' = ρ² * d + k₂ * (u' - y)
y' = y + d'
```

其中 `u` 是一阶节状态，`d` 是二阶节的相邻样本差值。实数下二阶节分母是 `1-(1+ρ²-k₂) z⁻¹+ρ² z⁻²`，两节合并得到与原三阶相同的传递函数。每次扫描用 `u=y=首样本`、`d=0` 起步。反扫的首样本取正扫已写入的最后一个 `f32`，这样保持现有短行、边缘和轴间契约。**居中版**在每次单向扫描中先减该方向的首样本，以零状态递推，写回时再加首样本。这个变体可让常量附近的更新在更小的数值范围内进行。两种都使用 WGSL 核心类型，浮点状态仍有累积误差。移植时应沿用上述边缘起始条件。 [Triggs 与 Sdika 对 IIR 边缘的研究](https://thoth.inrialpes.fr/people/triggs/pubs/Triggs-hdr-papers.pdf#page=149)

### 原型验证

在 Windows 11、RTX 3060 Ti、驱动 617.14 上，用相同输入、掩码及轴顺序比较归档 Vulkan SPIR-V、三个 WGSL 变体与 CPU `f64` 参考。参考保留每次写入 `f32` 平面的舍入。每个 σ 有 54 个用例、约 1,239 万个启用通道样本。用例覆盖 1 像素、奇数尺寸、6048×3 与 3×6048、1025×769、常量、灰底噪声、交替信号和边角脉冲。所有输出均为有限值，禁用通道逐位通过；下表是启用通道对 `f64` 参考的**最大绝对误差**。

| σ（px） | 归档 SPIR-V | 直接 `f32` | 分解 `f32` | 分解并居中 `f32` |
| ---: | ---: | ---: | ---: | ---: |
| 3 | <1e−7 | 4.05e−6 | 3.58e−7 | 2.42e−7 |
| 12 | 1.19e−7 | 3.79e−4 | 8.34e−7 | 1.91e−6 |
| 24 | 1.19e−7 | 3.97e−3 | 1.37e−6 | 1.44e−6 |
| 48 | 1.19e−7 | 2.29e−2 | 2.15e−6 | 2.87e−6 |
| 130 | 1.19e−7 | 1.70e−1 | 5.19e−6 | 7.77e−6 |
| 260（压力测试） | 2.38e−7 | 1.70 | 1.66e−5 | 3.52e−5 |

用 Vulkan 原有的 `4 × f32::EPSILON × max(1, |reference|)` 容差检查，归档内核通过上述 324 个用例的每个样本。两种分解版从 σ=12 起均有超差。σ=130 时，居中让密度误差 RMS 从 `1.00e−6` 降至 `2.22e−7`，超差样本从约 12.94% 降至 0.67%，最大误差由 `5.19e−6` 升到 `7.77e−6`。Metal 原型可同时保留两版，用实机灰底、边角和阶跃的结果决定默认版本。Naga 已验证 WGSL 并输出带明确资源绑定的居中版 MSL，Metal 编译器和实机运行还需验证。

### 吞吐与工作集

行列串行推进的计算量为 `O(W×H)`，与 σ 尺寸基本无关。一个全启用 CMY 宽模糊，两轴各正扫和反扫，每扫读写各一个 12 B 像素，名义访问量是 **96 B/像素**。缓存会改变实际 DRAM 流量。单张交错 CMY 平面为 `W×H×12` 字节，两个平面分别约 47.5 MiB（1080p）和 557 MiB（6048×4024）。完整 layered grain 还有染料累加、基准和临时平面。以 8 ms 完成单个阶段核算名义吞吐，1080p / 4K / 24.3 MP 需要约 25 / 100 / 292 GB/s。五次宽模糊叠加时，还要加颗粒生成、微结构、缓存和显示链路的开销。这是预算模型。

交错布局的纵轴在同一步处理相邻列，地址较连续。横轴在同一步处理不同行，跨 lane 步长可到一整行。整行只有一个线程推进，每轴只有 `3×lines` 个线程可调度。优先比较 32/64/128/256 的组大小及两轴分别耗时。若横轴拖慢，再试工作组内分块转置，或把转置合入相邻的逐像素阶段，避免额外的两次全分辨率拷贝。若是长行依赖在限制并行度，将扫描线切块，以三状态递推的仿射变换做前缀计算，算出每块正确的种子后再并行展开。反扫用正扫的 `f32` 平面，并独立沿反方向传递边界状态。该优化需要重新检查拼缝、舍入与附加内存。 [Apple 线程组尺寸与执行宽度](https://developer.apple.com/documentation/metal/calculating-threadgroup-and-grid-sizes) · [Apple GPU 性能时间线](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-a-visual-timeline)

**RTX 3060 Ti Vulkan 单个全 CMY 宽模糊，σ=130 px。** 每个组合预热 3 次、计时 30 次。用两轴 GPU pass 时间戳之和计算下表的 p50 / p95。输入复位、管线创建、图像回读和产品渲染均在计时范围外。

| 分辨率 | 归档 SPIR-V / 256 线程 | 分解 WGSL / 32 线程 | 分解 WGSL / 128 线程 | 分解 WGSL / 256 线程 | 分解居中 / 256 线程 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1920×1080 | 2.50 / 2.85 ms | 1.97 / 2.17 ms | 1.94 / 2.14 ms | 2.00 / 2.20 ms | 2.01 / 2.21 ms |
| 3840×2160 | 6.08 / 6.74 ms | 6.76 / 7.64 ms | 7.28 / 8.06 ms | 8.29 / 8.97 ms | 7.82 / 8.27 ms |
| 6048×4024 | 17.97 / 25.65 ms | 12.14 / 43.02 ms | 12.13 / 17.68 ms | 14.17 / 15.40 ms | 14.05 / 16.62 ms |

全尺寸 32 线程的尾延迟较高，工作组大小不能只看中位数。居中版 4K 横轴 / 纵轴中位数为 4.85 / 2.97 ms，显示出横向访问的优化空间。1080p 下单阶段 p95 约 2.2 ms，支持先在 Apple Silicon 实测整线 WGSL。4K 上 WGSL 较归档 Vulkan 慢，24 MP 里选组也会改变尾延迟。两者都提示应按实际工作尺寸选调度，无法从这张显卡外推 Metal 毫秒数。

## 3. 方案二：降采样多级高斯与 48 µm 孔径

48 µm 是测量用圆孔的**直径**。这里比较的是经过这只孔径后还能测到的颗粒波动。σ 是单次颗粒模糊的像素尺度，由胶片采样间距、该模糊阶段和输出采样共同决定。历史研究用 Portra 400 配方渲染均匀密度图，在 3 / 6 µm/px 采样下，Vulkan C/M/Y 的 `1000 × RMS` 为 8.57/7.09/12.56 和 8.25/6.55/11.82。原型使用同样两个物理采样间距，独立测量滤波算子，避免被生成器或其他颗粒层掩盖。 [Emulora 孔径与 Portra 基线](https://github.com/ye602a/emulora/blob/350ce950ba9540b9bb301bcd34cadf2a54157900/docs/ENGINE_STUDIES.md#48-µm-aperture-granularity-batch-12)

- **IIR 参考**使用生产系数的 `f64` 无限平面传递函数。若单向一维响应为 `H(f)`，二维正反扫在单位白噪声上的功率谱为 `|H(fx)|⁴ |H(fy)|⁴`。
- **金字塔**每级先用 `[1,4,6,4,1]/16` 低通，再做 2× 抽取。总倍率 `D` 取不超过 `σ/4` 的最大二次幂，范围限制在 1–32。粗层做可分离、半径 `ceil(4σ粗)` 的归一化高斯 FIR，再逐级线性插值还原。比较 `σ粗=σ/D` 和把**整条金字塔响应的二阶矩**匹配到 IIR 的两个版本。枚举所有抽取相位的脉冲响应，平均功率，避免只挑网格对齐的相位。
- **指标**用 4096×4096 频率网格，48 µm 圆孔按像素覆盖率加权。令 `A` 为孔径响应、`P` 为颗粒功率谱，孔径 RMS 与 `sqrt(sum(|A|² P))` 成正比，功率谱相对误差用 `|| |A|²(P候选−P参考) ||₂ / || |A|²P参考 ||₂`。这是均匀密度附近的小信号模型。端到端验收仍按 `D_ap = −log10(sum(w × 10^(−D)))` 求孔径密度，再取多个独立孔径的标准差。边缘和裁切相位另测。

下表每格为 **孔径 RMS 相对变化 / 孔径加权功率谱误差**。负号表示颗粒幅度变小。σ=3 的 D=1 是全分辨率高斯对照。

| σ（px） | D | 原 σ，3 µm/px | 原 σ，6 µm/px | 二阶矩匹配，3 µm/px | 二阶矩匹配，6 µm/px |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 1 | +2.33% / 3.75% | +3.53% / 6.12% | −0.88% / 1.16% | −3.00% / 3.96% |
| 12 | 2 | +2.23% / 4.44% | +2.21% / 4.54% | −5.44% / 7.47% | −6.02% / 8.25% |
| 24 | 4 | +0.61% / 2.62% | +0.58% / 2.62% | −6.19% / 8.70% | −6.34% / 8.91% |
| 48 | 8 | −1.24% / 2.68% | −1.26% / 2.70% | −6.28% / 9.02% | −6.31% / 9.07% |
| 130 | 32 | −10.67% / 16.01% | −10.68% / 16.02% | −4.97% / 8.09% | −4.97% / 8.10% |

σ=48、6 µm/px 的原 σ 版本总 RMS 只差 −1.26%，但在 `0.25 ≤ σ·|f| < 0.5` 这一频带内，孔径加权功率差 −12.95%。该频带占参考孔径总方差的 9.09%。σ=130 时，二阶矩匹配仍留下约 8.1% 的整体谱误差。两种金字塔在 σ=130 时，不经孔径测量的输出相位间 RMS 峰峰幅分别约 0.74% / 0.84%。平移裁切与切换倍率时也需要检查。粗层的滤波像素少到 `1/D²`，细层预滤与重建仍是全图工作。该方案的速度优势来自运算规模推算，GPU 金字塔的总耗时待测。

另用 GPU 回读的 1025×769 合成密度图验证分解 WGSL。三个通道的基准密度为 0.35 / 1.0 / 1.8，每像素叠加幅度 ±0.1 的伪随机噪声。相同种子下，逐孔按透射率求 RMS，并以相同去均值和 Hann 窗比较二维功率谱。σ=130 px、3 / 6 µm/px 两档中，未居中版的最大全通道孔径 RMS 偏差为 0.0014%，加权谱误差为 0.1303%。居中版分别低于 0.00006% 和 0.0007%。σ≤48 时取内区，σ=130 时保留有限图幅的边缘响应。这个对照隔离了滤波误差，只有一个种子，正式统计仍以完整胶片从密度到孔径读回的多种子矩阵验收。

## 4. Metal 落地顺序与验收

1. **先做可切换的 Metal WGSL 原型。** 复用 `GrainBlurPlan` 的激活与尺度、现有行列缓冲区及设备队列。对 Metal 单独声明已验证的宽 IIR 能力和 σ 范围，并测共享设备的 workgroup、storage binding 和 buffer 上限。只有全链路测通后才调整 GUI/宿主的 Vulkan 功能门槛，保留 Metal 合成与颜色管理。现有 Vulkan SPIR-V 继续作为数值对照。设备能力或精度未达标时，沿用清晰的错误与当前 CPU/自然外观入口。金字塔若进入下一轮，只做明确标记的快速预览实验。 [宿主契约](https://github.com/ye602a/emulora/blob/350ce950ba9540b9bb301bcd34cadf2a54157900/docs/maintenance/HOST_GPU_INTEGRATION_CONTRACT.md)
2. **保留严格像素一致性的备选。** 如果 Metal WGSL 达到统计门槛但项目仍要求跨后端通过 Vulkan 的逐点容差，可用原顺序的双字 MSL 作为第二条候选。用离线工具链固定 FP32 safe/precise 和 `-ffp-contract=off`，生成 `.metallib`，通过 wgpu Metal passthrough 加载并测试。仅换成 `msl:` 字符串或依赖默认 fast-math 设置无法保证原舍入契约。这个备选也要过同一套计时和边缘用例。 [Metal 浮点编译选项](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf#page=16) · [Metal 收缩控制](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf#page=17)
3. **先按交互工作尺寸验收，再决定是否改调度。** 建议在入门 M1/M2 和一台较新的 Pro 级机器固定 macOS、编译版本、电源和温度，使用 Metal 原生设备。暖机后每档至少 100 次，记 p50/p95、两轴 GPU 耗时、完整颗粒阶段、提交到预览呈现、统一内存峰值和管线冷启动。建议常用配方的门槛为 1080p 暖态完整颗粒阶段 p95 ≤12 ms，缓存命中且只调颗粒的完整交互预览 p95 ≤33 ms。另测全五个宽模糊同时启用、4K 静置预览、6048×4024 导出、连续拖动和取消重排。24 MP 用于验证导出吞吐与内存。wgpu 探测到 `TIMESTAMP_QUERY` 时用 pass 时间戳，否则用 Instruments/Metal System Trace 配合端到端时钟。 [Apple GPU 时间戳](https://developer.apple.com/documentation/metal/converting-gpu-timestamps-into-cpu-time) · [Apple GPU 性能计数器](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-counter-statistics)

### 建议补的 CI 与实机用例

| 层次 | 用例和通过条件 |
| --- | --- |
| 着色器与设备 | Linux 软件 Vulkan 沿用 1215 个归档 SPIR-V 数值用例，增加 WGSL 与 `f64` 对照。macOS arm64 CI 编译 Metal feature，创建普通 WGSL 的真实 Metal pipeline 并读回少量样本。GPU 专项要求实际 `Backend::Metal`，无设备直接失败。有加速能力的 CI 和自托管 Apple Silicon 可运行完整数值回归。普通 hosted 构建可以做编译与探测，机器是否让 Metal 真正执行以探测结果为准。 |
| 数值与边界 | 测 `σ=0`、紧贴 3 px 的上下两侧、3/12/24/48/130 px；260 作为压力点单列。覆盖单行、单列、奇数图幅、平坦密度、边角和中心脉冲、阶跃、交替纹理与有偏置噪声。验证混合 `[0,<3,≥3]`、掩码逐位旁路、正反起始条件与横后纵、输出缩放跨阈值。逐像素报最大/RMS 误差，保留 Vulkan 的原门槛。 |
| 统计等价 | 首先将同一 `f32` CMY 输入送入两端 IIR，再验证完整胶片。用 Portra 400 等宽 IIR 色片，逐项启用染料、微结构、末尾模糊，覆盖低/中/高密度、3/6 µm/px、多个相互独立的种子与孔径中心。Double-X 可作无宽 multilayer IIR 的对照。建议候选门槛为各 CMY 孔径 RMS 偏差 ≤2%（低于 1 granularity unit 用绝对差 ≤0.02），孔径加权谱误差 ≤5%，占参考总功率 ≥1% 的各频带功率差 ≤10%，密度均值差 ≤0.001 D。记录通道相关、各向异性，并按种子估计置信区间。宽模糊后的邻近孔径读数会互相关。 |
| 产品接入 | 同一源图与种子比较裁切、旋转、平移及输出缩放，颗粒跟随源图且无接缝。串行和取消时验证旧帧不会晚发布，缓存不混用两种后端或预览质量等级。Metal 无支持时，验证错误先于缓存/消费者及当前替代入口。上机观察高光、暗部和肤色等真实照片，计时区分冷启动与缓存命中。 |

现有 Linux 软件 Vulkan 工作流已覆盖 source coordinates、multilayer、capability 和 1215 条精度回归。macOS release job 是单独的打包路径。建议把 Metal 读回加入独立 smoke，再用实体机器做性能门禁。 [Emulora CI](https://github.com/ye602a/emulora/blob/350ce950ba9540b9bb301bcd34cadf2a54157900/.github/workflows/standalone-engine-smoke.yml) · [GitHub macOS runner 规格](https://docs.github.com/en/actions/reference/runners/github-hosted-runners) · [带 GPU 加速的 larger runner](https://docs.github.com/en/enterprise-cloud%40latest/actions/reference/runners/larger-runners)

## 5. 复现与交接

本次产品工作树的交付文件只有本文。原型着色器、独立测试程序、归档 Emulora 检出和实验记录放在 Git 忽略的 `local-data/metal-grain-iir-spike/`。生产着色器、产品依赖、数据库与迁移的变更数均为 0。Rust 原型使用现有缓存的 wgpu 30.0.1 和 Naga 30.0.2，频谱脚本使用缓存的 Python 3.12 / NumPy 2.2.6。Windows 构建使用 VS 2022 和在实验目录解包的 Microsoft Windows SDK C++ x64 10.0.26100.8249；SDK 库目录只加到本次构建进程的 `LIB`。

| 运行的检查 | 结果与记录 |
| --- | --- |
| `git ls-remote`、两份源码的 `git ls-tree` | 查到 Emulora main 和 FPW pin，核对四个 IIR 源码与二进制对象一致。 |
| `cargo build --offline --locked --release`（`gpu/`） | 构建通过。Rust 原型验证 WGSL，并生成 [居中版 MSL](../../local-data/metal-grain-iir-spike/gpu/iir-generated.metal)。 |
| `target/release/metal-grain-iir-spike.exe`（`gpu/`） | 四条路径各跑同样的 324 组输入，记录参考误差和逐点超差。[数值 CSV](../../local-data/metal-grain-iir-spike/vulkan-numeric.csv) |
| `target/release/metal-grain-iir-spike.exe --perf`（`gpu/`） | Vulkan 实体运行通过，三个尺寸分别记录两轴和提交等待耗时。[计时 CSV](../../local-data/metal-grain-iir-spike/vulkan-timing.csv) |
| `uv run --offline --no-project --python 3.12 --with numpy==2.2.6 python spectrum.py --grid 4096` | 解析归档 SPIR-V，完成两种孔径采样、五个 σ 和两个金字塔变体的频谱比较。[频谱 CSV](../../local-data/metal-grain-iir-spike/spectrum-4096.csv) |
| `uv run --offline --no-project --python 3.12 --with numpy==2.2.6 python spectrum.py --captures-only` | 对最终 Vulkan 回读结果跑了孔径透射 RMS 与 Hann 功率谱。[孔径 CSV](../../local-data/metal-grain-iir-spike/vulkan-aperture.csv) |
| `git -c core.autocrlf=false diff --no-index --check -- /dev/null docs/research/METAL_GRAIN_IIR_SPIKE.md` | 新文档空白检查无诊断。 |

上机时带上 [测试程序](../../local-data/metal-grain-iir-spike/gpu/src/main.rs)、[WGSL](../../local-data/metal-grain-iir-spike/gpu/src/iir.wgsl)、`gpu/` 的 Cargo 清单和锁文件，以及固定提交的 `emulora-upstream/` 着色器路径。在 `gpu/` 下用 `cargo run --locked --release -- --metal` 跑读回，加 `--perf` 跑计时。程序会强制选择 Metal 并打印 adapter。分别保存两端回读。将 Vulkan 的 `spv256-*.f32` 和 Metal 原型回读放到同一份 `gpu/captures/` 后，可用 `spectrum.py --captures-only` 比较同种子的孔径 RMS 和功率谱。后续产品验收用 §4 的样本矩阵和 100 次计时。Apple Silicon 真机、全胶片链路与 GPU 金字塔计时是本次尚未完成的三项验证。
