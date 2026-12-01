# Emulora 分块 GPU 渲染 RFC

状态：研究提案 · 2026-12-01

FPW 基线是 `c69b17556a3be0df10dc82aef56eef26cb90f179`。`native/Cargo.lock` 锁定 Emulora v0.2.0（`13ccc6beffb0e3c7ca233090ae378db2b2e413c2`）、`wgpu 30.0.1` 和 `wgpu-types 30.0.2`。本文中的 Emulora 路径指该提交下的 `crates/`。FPW 和 Emulora 的产品代码均未改动。

**建议从全尺寸纸基／反转片 CPU 导出做起。** 共享现有 Vulkan 设备和物理参数，先用小工作区处理有限半径的阶段，只回写 tile 核心区。自动切换同时看设备硬上限、单平面阈值和整条链的峰值。柔光在全局低分辨率网格上处理，多层颗粒进入 IIR 时沿整行／整列传递原有状态。这两处如果直接按 tile 重跑现有整帧入口，会改变输出。

## 1. 触发阈值与预算

### 三类限制

1. **设备硬上限。** `emulora-gpu/src/wgpu_backend.rs:246` 的 `device_descriptor` 将 buffer、storage binding 和 compute 网格相关限制从适配器抬到申请的 device；FPW 在 `film.rs:24` 调整内存提示并按支持情况申请 timestamp。决策读 `device.limits()`，共享设备可能用了不同的 descriptor。默认 wgpu 是单 buffer 256 MiB、单 storage binding 128 MiB，RGB32F 整平面仅约 22.37／11.18 MP 就分别触顶。当前 Emulora 对工作平面用 `as_entire_binding()`，须同时满足两个上限；只用 `MAP_READ | COPY_DST` 的 staging 则只检查 buffer 上限和对齐。比较用 checked `u64`，等于上限合法。后端还检查通道数溢出、线性 `ceil(N/1024)` 及二维 `ceil(W/16)`、`ceil(H/16)`；计划表需逐 pass 核对，例如果开启高光增强，`highlight_boost.wgsl` 用一维 `ceil(3N/1024)`，而首层最大值归约用 `ceil(3N/2048)`，这两个入口比通用检查更紧。在 65,535 组设备上，前者到 22,369,280 像素。纹理上限单独用于输出尺寸，超宽全幅 CPU 导出可以走 buffer，合法的小预览也可以照常组装。换 tile 不会补齐设备缺失的 shader 能力。[wgpu 30.0.2 的 Limits 定义](https://docs.rs/wgpu-types/30.0.2/wgpu_types/struct.Limits.html)
2. **FPW 进程显存预算。** `gpu_pool.rs:16–43` 取 Vulkan 最大 device-local heap，预留 768 MiB；自动预算为 `min(heap−768 MiB, 75%×heap, 6144 MiB)`，手动预算为 `min(heap−768 MiB, 用户设置)`，减法饱和。以 1／2／4／8 GiB heap 为例，自动预算为 256／1280／3072／6144 MiB。`GpuPool::device_allocated_bytes` 优先读设备 allocator report，至少按 pool 自己的账本计。共享设备的存活帧和 UI 资源会挤占预算；独立的 DirectML AI 进程走现有 worker 调度，不能从 FPW 的 allocator report 直接读到。Vulkan `heapBudget/heapUsage` 可以作为动态余量参考，二者均为估算。首版保留现有调度和 headroom，留出实测所需的分配余量，并处理真实 GPU OOM。[Vulkan VK_EXT_memory_budget](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_memory_budget.html)
3. **FPW 缓存预算与单平面策略。** `film.rs:160` 给 Emulora 的工作对保留上限是总预算的一半，NegativeCache 是 `min(budget/4, 384 MiB)`。它们管复用和驻留，当前 Emulora 的瞬时 scratch 用 `device.create_buffer` 自行创建。FPW 的 `max_image_pixels` 是任务层图像大小限制，分块仍遵守。建议初始软阈值为 **单 RGB32F 工作平面 256 MiB**。512 MiB 留给后续经对照验证的高余量档，同样须通过全链峰值检查。边长、画幅或设备名称只用来解释决策。

本机探针请求了与 Emulora 相同的相关 buffer／dispatch 上限。RTX 3060 Ti（Vulkan，617.14）的 device 返回 `max_buffer_size=4,294,967,295 B`、`max_storage_buffer_binding_size=2,147,483,644 B`、单轴 dispatch 65,535、2D 纹理边长 8192；探针设备走独立 staging。该机例如 100 MP 的单平面能绑定，现有一维 dispatch 仍过不了。128／256／512 MiB 分别容纳最多 11,184,810／22,369,621／44,739,242 个 RGB32F 像素，按实际工作画布计算。4000×3000、35 mm 经 FPW 默认片边 overscan 变成 4230×4486 后，单平面从 137.33 MiB 增到 217.16 MiB。

### 选路顺序

```text
B = pool.budget_bytes()
U = device_allocated_bytes() after eligible eviction
P = checked(12 * canvas_width * canvas_height)
room = saturating_sub(B, U)
resident_ok = supports_route && all_resident_pass_limits_ok
              && P <= soft_plane_limit
              && resident_incremental_peak <= room
```

- 先准备一次物理链参数和真实画布，再算各 pass 与目标 sink 的增量账单。可复用资源已在 `U` 时只算增量；计划新建的 LUT、输出、staging、对齐与余量按实际路径计。做可回收资源清理应放在取得引擎可变借用之前，避免 `WorkerResources::evict_for_allocation` 因借用同一个 `ENGINE` 跳过清理。
- `resident_ok` 时继续原路径；否则在相同物理参数下枚举可行的核心尺寸与阶段切分。初始以单 tile in flight、1024×1024 核心估算。对每个阶段检查扩展后尺寸、实际 binding、dispatch 和输出。候选过预算时，缩小工作集或切阶段，不能静默截短 halo、关效果或降输出分辨率。
- 分配走现有 pool 或同等的每设备准入机制。先预留整套 workspace 的额度，再创建 Emulora 的缓冲；不可把宿主检查和绕过账本的后端分配当成一个原子动作。提交服从共享 queue 的锁和 cooperative 取消边界。捕获可识别的资源 OOM，释放该尝试，按计算过的更小计划重试；设备丢失、非法参数和 shader 验证错误各自上报。仍无可行计划时保留原编辑及上一张完整帧，走该路线已有且等价的回退，或给出明确错误。自然预览可供继续编辑，不能当同配方的物理导出回执。

### 整帧与 tile 的工作集

设 `P=12WH`，成片尺寸用 `Wo×Ho`，柔光低分辨率 RGB32F 平面 `Ps=12·ceil(W/d)·ceil(H/d)`。下表是资源字节数，驱动驻留、分配对齐和队列生命周期需要另测。

| 现有资源 | 有效载荷 | 源码依据 |
| --- | ---: | --- |
| 上传兼 ping-pong A/B | `2P` | `wgpu_backend.rs:1141–1253`，RGB 三通道交错，片边用扩展画布 |
| scatter + halation | `+2P` | `build_halation_state` 的 C/D，A 中转，复用各跳输出 |
| DIR | `+3P` | `build_dir_state` 的 correction、gaussian、mix |
| 多层颗粒 | `+0…3P` | `layered_grain.rs:152–259`，dye/micro 临时面、dye accumulator、可选 output-sampling baseline |
| 相机／扫描镜头模糊 | 每段 `+P` | `build_simple_blur_state` 的 dst，另复用 A/B |
| 相机／放大机柔光 | 每段 `+4Ps` | `build_diffusion_state` 的 small in/mid/out/acc，各段的 `d` 可不同 |
| glare／USM | 各 `+P` | `build_glare_state` scratch、`build_unsharp_state` out |
| NegativeCache 或 hue 需要的纸基密度 | `+P` | `wgpu_backend.rs:1762–1777`，snapshot 和独立纸基面无需同时分配 |
| 精确高光归约 | `4·sum(ceil(3WH/2048), …, 1)` B | 12 MP 约 0.067 MiB，一维各级独立检查 |
| GPU 成片双纹理 | `12WoHo` B | `RGBA8Unorm` 与 `RGBA16Uint`，输出资源独立于工作面 |
| CPU packed RGB16 | GPU 输出 `4·ceil(3WoHo/2)` B，非 mappable 再加同量读回 staging；CPU `6WoHo` B | `emulora-gpu/src/film_output.rs:51,199`，另计实际上传 staging、纹理行距与可能的 region 临时面 |

单阶段的 DIR 就需要 `5P`。保守相加时，整帧 A/B 加上全部全尺寸 scratch 是 `14P`，若有 snapshot 或纸基密度备份则 `15P`，另加相机与放大机低分辨率缓冲、常量、上传、输出与驱动余量。此上界用于解释为什么仅卡一个平面不够。真正准入要按已启用的 pass 和同一提交中仍被命令引用的资源算，不能假定 Rust 变量离开作用域后 GPU 就腾出了内存。复用一组 tile scratch 时，应在依赖顺序上复用同一分配，或等会引用它的提交完成；一次排队许多独立 tile 会抬高峰值。

| 画布 | 单平面 MiB | DIR 加 A/B（5P）MiB | 全尺寸 scratch 包络（14P）MiB | CPU RGB16 MiB |
| --- | ---: | ---: | ---: | ---: |
| 4000×3000 / 12 MP | 137.33 | 686.65 | 1922.61 | 68.66 |
| 6000×4000 / 24 MP | 274.66 | 1373.29 | 3845.21 | 137.33 |
| 8256×5504 / 45.44 MP | 520.03 | 2600.16 | 7280.44 | 260.02 |
| 12500×8000 / 100 MP | 1144.41 | 5722.05 | 16021.73 | 572.20 |
| 20000×10000 / 200 MP | 2288.82 | 11444.09 | 32043.46 | 1144.41 |

例：1024² 核心，每侧 256 px，扩展区最大 1536²。一个扩展面 27 MiB，阶段复用五个面为 **135 MiB**，核心 RGB16 打包加一份 staging 为 **12 MiB**。另计一份 27 MiB 上传及暂定 32 MiB 其余开销，总计划值 **206 MiB**，不含已有共享设备资源、超出该余量的 LUT 或 GPU 预览目标。12 MP 的 `5P` 单阶段工作面从 686.65 MiB 降至 135 MiB，**有效载荷少 80.3%**。驱动峰值尚待整链实测。若 `d=1` 的柔光把四个小面也放在 tile 内，柔光阶段单独可能用 `6Ptile`；若有 hue 备份另算一个面。256 px 仅是估算样例，实际 halo 由下一节计算。

当前 FPW 仍准备完整 CPU 线性输入。以无片边的 100 MP 为例，RGB32F 输入约 1144.41 MiB，若同时保留完整 RGB16 成片，再加 572.20 MiB，合计约 1.68 GiB，尚未算 IIR 中间面和编解码开销。把 GPU 工作区缩小只是第一步。到了 CPU RAM 紧张的设备，后续要允许行带或临时盘输入/输出，让释放前一阶段成为计划的一部分；这不要求改动源照片或重写 RAW 解码入口。

源码入口：[FPW GPU pool](../../native/crates/fpw-runtime/src/gpu_pool.rs) · [FPW 调度](../../native/crates/fpw-runtime/src/scheduling/execution.rs) · [Emulora resident 后端](https://github.com/ye602a/emulora/blob/13ccc6beffb0e3c7ca233090ae378db2b2e413c2/crates/emulora-gpu/src/wgpu_backend.rs#L1089)

## 2. Halo 与全帧预扫

### 读取区域和边界

从最终核心区往前推每个 pass 实际要读的矩形。串联阶段对依赖矩形继续扩张，并行分支取并集。同一个各向同性高斯的 H/V 分别扩张 x/y 各一次，每侧宽度是 `r`。只在真实画布边缘使用原有 clamp、reflect 或 IIR 初始化。临时计算区内侧的假边界像素会在下一阶段的有效区收窄时舍弃，最终每个核心像素只写一次。片边和 overscan 属于画布内容，不能当滤波边界；最终输出 crop 在物理模拟之后。

下表的 `R(σ)=min(256,ceil(3·max(σ,0.01)))` 来自 resident `fir_blur_radius`。一般光学模糊 clamp 到真正边缘。所有物理单位转换使用整帧的 `pixel_um`，普通几何为 `1000·effective_format_mm/max(Wcontent,Hcontent)`，有显式 gate 时采用 gate pitch，见 `pipeline.rs:1476` 和 §3。示例为 4000×3000、35 mm、8.75 µm/px，采用所列默认值；胶片、纸、旋转、取景和参数变化后应以准备出的参数重算。

| 阶段／源码 | 每轴、每侧依赖宽度 | 12 MP 示例 |
| --- | --- | ---: |
| Front（Hanatos/Mallett）、曝光乘法、log10、密度曲线、光谱、负片色相、色域、CCTF | 逐像素，0；亮度统计另做一遍 | 0 |
| Scatter（`build_halation_state` / `scatter_mix.wgsl`） | `max(R(σcore), R(σtail))`，两支从同一 RAW 输入读取；各 σ 为三通道 µm 均值 × 空间倍率 / pitch | 1、4 px 取 **4 px** |
| Halation（`build_halation_state`，`HalationState::encode_passes`） | `max_k R(σfirst·sqrt(k+1))`（无跳时 0）；每跳读同一份 **散射后的** `buf_b`，以 decay 权重累积，再逐通道加回及可选重归一。与 scatter 串联所以总和相加 | σfirst 为 65/8.75，三跳取 **39 px**，加 scatter 为 **43 px** |
| 相机／放大机 diffusion（`diffusion_gpu_plan`、area downsample、bilinear upsample） | 每段取全局低分网格 `d=ceil(σmax_full/32).max(1)`，低分半径 `r=max_j R(σj_full/d)`，各分量并行；按下文反推准确矩形。整分网格内可用 `d·(r+2)−1` 的每侧保守估计，`d=1` 的插值仅中心有权重，若省去零权重读取可退化为 `r` | 启用默认 Black Pro Mist 后 σmax≈300.57 px，`d=10`、`r=91`，整分宽度最多按 **929 px** 预算；放大机启用同设定再用一次，默认关闭 |
| 相机镜头（`camera_lens_blur_um`） | `R(µm/pitch)`，位于相机柔光之后、scatter 之前 | 默认 0，若设 8.75 µm 则 3 px |
| DIR（`dir_matmul.wgsl`、`build_dir_state`） | 矩阵得到 correction，两支共同读取 correction 后混合，减回 log RAW 再插值；`max(R(diffusion_size_um/pitch),R(diffusion_tail_um/pitch))` | 20／200 µm → 7／69 px，取 **69 px** |
| 颗粒（`layered_grain.rs`、`grain_iir.comp`） | 无滤波采样 0；多层的染料云和微结构分别扩张，再经全局颗粒模糊，细则见 §3；旧版单层 `grain.wgsl` 的后模糊仅在 `grain_blur>0.4` 时走普通 `R` 与 clamp | FPW 默认 `grain_blur=0.65` 的多层末级为 **2 px**（sampling scale=1）；默认微结构门槛前的 σ≈0.00343、模糊 σ≈0.0229，均未启用。染料云按各胶片的 dmax/n 计算，例如比值 16、blur_dye_clouds_um=1 得 σ=4，走 IIR |
| Glare（`glare_gen.wgsl`、`build_glare_state`） | glare 生成独立的全局索引随机场，仅此分支需 `R(blur_px)`（模糊关闭时 0）。添加点对点，和此前成像依赖取并集；后续镜头和 USM 均继续扩张该合成结果 | 启用默认纸基 glare，σ=0.5 → **2 px** |
| 扫描镜头（`scanner_lens_blur_px`） | `R(σpx)`，在 glare、gamut 之后；`EnlargerParams::lens_blur` 虽有字段，锁定版 resident 链没有该独立 pass | 默认 0 |
| USM（`build_unsharp_state`、`unsharp_combine.wgsl`） | σ 与 amount 均 > 0 时 `R(σpx)`，合并原像素与模糊像素，RGB32F 在最终 post-scan 之前处理 | σ=0.7 → **3 px** |

用此例关闭相机／放大机柔光、染料云和镜头模糊，沿相片内容分支总 halo 为 `43+69+2+3=117 px`，glare 分支的 2 px 落在共享工作区内。打开相机柔光并用每块独立大 halo，保守会到 **1046 px**。单个 1024² tile 膨胀到 3116²，输入像素约为核心区的 **9.26 倍**。视场和配方随时可能让固定 256 px 失效。

### 柔光的全局采样相位

`downsample_area.wgsl` 把低分像素 `j` 映射到全局高分区间 `[j·d, min((j+1)·d, full))`，末端不足一格时分母是实际样本数。`diffusion_upsample_mix.wgsl` 在全局高分坐标 `x` 计算 `fx=clamp((f32(x)+0.5)·inv_d−0.5, 0, small_w−1)`，读取 `floor(fx)` 和右邻，再对这两个低分索引向外扩 `r`，映回所需高分矩形。y 同理。规划与 WGSL 用同一取整规则，对保守扩张的矩形只在全局画布边缘裁剪。即使 tile 核心碰巧整除 `d`，halo 的起点也可能错相。不要按 tile 的起点重建滤波器网格。

大 halo 时采用**分段、共享低分辨率结果**。把全局网格按完整的 `d×d` 小格分配给输入 tile，由各格唯一写回 area 平均。低分平面能放下时，复用原 H/V 和累加顺序模糊一次；仍超限时在低分网格上用有限半径分块，每块只写有效核心，再按全局坐标取样。相机段可以在建低分图之后从准备好的 RGB 重做 front／boost，保住低内存。放大机段位于 DIR/颗粒之后，保存或分段回读线性 print RAW 可避免重复显影。按默认 Black Pro Mist 配置，100 MP 上 `d=30`、低分网格 417×267，四个 RGB32F 平面仅约 **5.10 MiB**，而单块局部 halo 的保守估计是 **2879 px**。

### 哪些量在 tile 前固定

| 值 | 现有依赖 | 分块做法 |
| --- | --- | --- |
| `auto_exposure` EV | `filming.rs:46` 先取最长边 ≤256 的最近邻采样格，再算亮度与指定测光统计；`pipeline.rs:1294` 把 EV 和手调 EV 等折入 front 矩阵 | 若启用，只在整张有内容的输入图上测一次。保持每轴目标长度取整、像素中心最近邻、Y 矩阵及模式，最多 65,536 个样本（f64 亮度约 0.5 MiB）。FPW 当前 `film.rs:50` 强制关闭相机自动曝光，手调 EV 仍按原配方 |
| `highlight_boost` 的 RAW 峰值 | `max_reduce.wgsl` 对 front 后、boost/柔光/镜头/光晕前的整个 interleaved RAW 取一个最大值。`pipeline.rs:1742` 的门槛是 `boost_ev != 0`，与光晕是否开关独立 | **全分辨率精确预扫**。流式执行相同 front（含片边、片肩／漏光、曝光、补偿），每个不重叠核心归约 RGB 值，合并各块单值供第二遍全链使用。保持零值和输入非有限值的已有语义。孤立亮点会被低分图漏掉，不能用缩略图替代最大值。该功能关闭时跳过整次扫描 |
| 纸基归一化、预闪、DIR 曲线、glare 与光学参数 | `print_exposure_factor` 从胶片／纸／光源与校准中灰得出；预闪、Cmax LUT、粒子参数与尺寸/物理参数有关 | 使用现有一次准备。当前 resident 读到的 glare 参数和光晕重归一没有图像统计量；无须加一遍测光。柔光低分图是空间中间结果，和单个全局统计量用途不同 |

源码入口：[物理参数准备](https://github.com/ye602a/emulora/blob/13ccc6beffb0e3c7ca233090ae378db2b2e413c2/crates/emulora-core/src/pipeline.rs#L1283) · [柔光计划](https://github.com/ye602a/emulora/blob/13ccc6beffb0e3c7ca233090ae378db2b2e413c2/crates/emulora-model/src/diffusion.rs#L738) · [FPW 物理参数映射](../../native/crates/fpw-runtime/src/film.rs)

## 3. 颗粒、IIR 与片边

### 像素坐标与随机流

绘制或过滤中的计算区带有 `canvas_extent`、`input_origin`、`eval_origin`、`eval_extent`、`core_rect`。shader 用 local index 读写 tile buffer，先用整数 `global_xy=eval_origin+local_xy` 恢复整帧地址，供随机流、物理片边、柔光网格和输出坐标使用。

- 无源坐标映射时，保留 `global_index=gy·canvas_width+gx` 的 u32 序列及 shader 原有整数运算。内存长度和乘法用 checked u64 并预检，不能靠截断绕过索引限制。多层 `rng_init` 保持 Philox counter 和 `stream=ch+10·sublayer`（单色模式省通道偏移），微结构保持 `100+ch`，如有 sampling >1 则保留全帧四格插值、源宽度和相同密度输入。旧版颗粒同样用对应的 SplitMix/PCG 种子。Glare 也要把局部 `idx` 替换为全画布索引，仍用原 seed 42 和相同的 random 算式。
- FPW 会从 `FrameGeometry` 构建 `GrainReference`。先用全局坐标送入同一仿射，加 0.5 映射后减 0.5，普通模式保持全源范围 clamp。片边路径 `in_canvas` 仅一次扣掉内容偏移，改用 mode 2 延伸随机场；源图外的有符号坐标保留原 bitcast/hash。保持 CPU 参数准备和 GPU 浮点求值顺序，避免每块都重新折进局部平移，导致贴近整数格线时跨格。不同 tile 网格下，对相同物理位置应获得逐位一致的种子和相同随机流。Poisson 还依赖同一个输入密度，需独立比对滤波前的密度和随机流。

### 多层颗粒的空间依赖

- `grain_layers.rs:62–88` 给出各层各通道 `σdye=blur_dye_clouds_um·sqrt(dmax/n)`，`n=pixel_um²·fraction/area`，并准备 `micro_sigma=0.001·micro_structure[1]/pixel_um` 和 `micro_blur=micro_structure[0]/pixel_um`。`layered_grain.rs:16` 先按原值检查 dye `σ>0.4`、micro `micro_sigma>0.05 && micro_blur>0.4`，随后乘输出采样 scale。微结构生成在 `micro_sigma>0.05` 时启用，模糊可独立跳过。
- 多层的窄通道 `0<σ<3` 采用 `floor(3σ+0.5)` 与 reflect，执行先垂直后水平；宽通道 `σ≥3` 执行原 IIR，先水平后垂直。混合通道中没有对应滤波的通道直通。染料云几个层从同一原始密度分支出发，层间取最大范围；微结构是独立噪声场，再和染料云相乘。合并范围可用 `max(Hdye,Hmicro)+Hgrain`，其中 `Hgrain` 是最末级颗粒模糊；可选 baseline 混合逐像素。shader 的采样、舍入和通道顺序应照搬。
- FPW 当前允许最终颗粒模糊到 σ=30，宽染料云和输出采样倍率还可推高实际 σ。不要把所有配方按 `3σ` 划 halo。旧版单层不走 IIR，其有限核已在 §2 说明。

### IIR 的衰减和精确分段

`grain_iir.comp` 每个 invocation 拥有一整线的一通道。前向递推状态为前三个结果，各自保留高低两份 f32；初始三态取真实线首输入。每步把高字写进 f32 中间面。反向从真实线尾的 **前向高字** 初始化三态，倒序读前向高字，再写最终高字。局部线从自己的首尾重新初始化，既改变边界条件，也改变反向所见数据。

令 `a,b,c` 为状态，`y=B·x+b1·a+b2·b+b3·c`。边界状态误差经过 `L` 步变成 `A^L·δ`（`A` 首行为 `[b1,b2,b3]`，以下两行负责移位）。从 `grain_iir.rs:99` 的系数求特征根最大模 `ρ`，可先用 `ceil(log(ε)/log(ρ))` 估衰减距离，再用 `||A^L||∞` 和状态误差上界检查。单次递推的单位初态扰动、ε=1e-6 时，数值估算如下。两向、两轴及染料云/成像组合仍需另算传递误差，表中数值不能当最终 halo 保证。

| σ | ρ | 仅按 ρ 的长度 px | 扫描 `||A^L||∞` 到 1e-6 的长度 px |
| ---: | ---: | ---: | ---: |
| 3 | 0.631314 | 31 | 38 |
| 10 | 0.884144 | 113 | 160 |
| 30 | 0.961767 | 355 | 507 |
| 64 | 0.982411 | 779 | 1287 |

**精确执行路径**：若条带一整行／列能合法绑定且满足时延预算，水平 pass 按横条带做完整行，再用可按列分块读写的 CPU／临时存储转给垂直 pass。条带内保留原 SPIR-V 路径。如单条线也须分段，顺序执行 forward segments 并跨块传 3 个状态的 hi/lo，保存逐步写出的 f32 前向面；到真实线尾再开 backward segments，倒序读取中间面，反向同样传状态。每阶段只用真正的物理边缘起始，原精度、`NoContraction`、高字舍入和通道顺序全部保留。跨段状态为每行每通道 `3×2×4=24 B`；100 MP 示例所有 8000 横行三通道约 0.55 MiB，垂直阶段按 12500 列计算约 0.86 MiB。一整幅三通道 f32 前向中间面约 1.12 GiB，CPU RAM 或临时盘二选一，必须显式核算空间和 I/O。分段状态传递实现和整帧完整链尚待验证。有限 halo 近似只适用于另行标记试验，须过参数范围、幅值、接缝和最终 RGB16 像素门槛。

### 普通 135、半格、XPan 和 120

`emulora-core/src/border_135.rs:156–255` 首先用全局内容尺寸、overscan、滚片轴向与配准求一次 `Layout135`。显式 gate 的方像素 pitch 为 `max(along_mm/raster_along_px, across_mm/raster_across_px)`，用于居中覆盖开口。半格 17×24 mm、135 全格 36×24 mm、XPan 65×24 mm，均在 35 mm 有孔片基。120 由 gate 指定十分之一毫米尺寸，跨轴不超过 61.5 mm，片基宽 61.5 mm 且无齿孔。无显式 gate 沿用旧式内容 pitch 与片肩。FPW 当前 `border_for_input` 只准备 legacy overscan 和 edge exposure；列出的其他画幅是上游布局能力。

设 `O` 是全局胶片原点（内容中心加 overscan 偏移与配准偏移），`M` 是 `film_from_canvas`（包含 pitch、滚片水平／垂直和配准旋转）。

```text
global_xy = tile_eval_origin + local_xy
film_mm   = M · (float(global_xy) + 0.5 − O)
local_xy  = M⁻¹ · film_mm + O − 0.5 − tile_eval_origin
```

等价的局部原点为 `O−tile_eval_origin`，精确对照优先沿用上面的全局 f32 运算顺序。开口、片肩、片孔、漏光、打字等沿用上游阈值和毫米 on-the-fly 求值。仅在全局内容矩形和 gate 内从紧凑的 input tile 取 RGB，片基其余部分仍由相同 front、密度和光学阶段生成。片边几何本身的 halo 是 0，跨过开口与齿孔的光学 halo 仍需计算。验证半格、XPan、120 的水平／垂直轴，非对称 overscan，配准旋转以及 seam 穿齿孔和字样。

源码入口：[颗粒流水线](https://github.com/ye602a/emulora/blob/13ccc6beffb0e3c7ca233090ae378db2b2e413c2/crates/emulora-gpu/src/layered_grain.rs#L15) · [Vulkan IIR](https://github.com/ye602a/emulora/blob/13ccc6beffb0e3c7ca233090ae378db2b2e413c2/crates/emulora-shaders/vulkan/grain_iir.comp) · [片边布局](https://github.com/ye602a/emulora/blob/13ccc6beffb0e3c7ca233090ae378db2b2e413c2/crates/emulora-core/src/border_135.rs#L154)

## 4. 与 NegativeCache 和成片输出对接

**NegativeCache** 的现有边界是 DIR/颗粒已完成后的整张不可变负片密度快照，纸基更换和后段变动可复用它。现有 opt-in 的 `FilmRenderOptions::isolate_photo_caches` 同时绕过负片 lookup 和整帧 work-pair cache，证明有调用级隔离入口。Tiled executor 按调用旁路 lookup、ticket、snapshot copy 和 publication，沿用编译 pipeline／LUT／校准常量；tile workspace 自己复用且受预算约束。如 hue 需要原负片密度，在工作 tile 内保留它直到色相 pass，再回收。预算吃紧时仍允许宿主依正常机制逐出旧 resident 快照。在日志记录 `negative_cache=bypassed_tiled`，原模式仍按原 key 工作，避免用一个 tile 的形状或身份污染整帧快照。

**输出边界**沿用 `FilmOutput` 的计算结果语义（RGB32F、是否已编码），给后端新增范围描述和 sink。物理计划与布局一次性构造，按作用域借出原 `try_with_resident_params` 准备的校准和路由参数，分块输入视图另外携带全局/局部尺寸。不要针对裁出来的小图重建 `Pipeline` 或直接把 tile 喂给现有 `render`，否则测光、像素尺寸、随机索引、片边、柔光网格和输出位置都会重置。

| 消费者 | 写回方案 |
| --- | --- |
| 纸基／反转片全尺寸导出 | 先裁掉 halo，只对核心做现有 RGB16 量化与打包。非映射设备用单块 staging 读回，按全局 y/x 复制到 CPU RGB16 行；奇数通道数的尾部半个 u32 仅属于这个 tile，不能用 6 B/px 的任意全局偏移直接往 GPU packed buffer 追加。CPU sink 可做现有导出，RAM 更紧时改按行带写临时文件，最终沿用原发布契约 |
| NegativeScan 全尺寸导出 | 传输仍是线性 AP0。使用 `PhysicalOutputV1` 的同版校准反相和量化，也可在 CPU sink 对核心区使用现有受支持胶片校准。顺序保持反相、RGB16、finish。先用该 GPU 版做输出对照，现有浮点回退的缩放顺序需要单独验收 |
| FPW 同设备预览 | 加一个可写入宿主自有目标的 scoped encode，复用 `PhysicalOutputV1::encode` 里的反相/量化/finish 和显示映射，在已有预览尺寸的双纹理上写核心目标区域，或者先写小目标的 RGB16 再生成显示纹理。现有 `encode` 会为每次调用新建全套目标，碰到直接缩放时会从一整个源面选样，不能用每块局部缩放再拼 |
| 需要缩小或应用后期的输出 | 预览先冻结全局 `DisplayRegion`。每个输出像素按原 shader 的 f32 盒采样规则收齐跨 tile 的源样本，顺序为反相 → RGB16 → finish → 盒缩小 → RGBA8。精确模式先考虑由一块拥有完整采样窗口（可跨输入核心），或保留逐行整数和并按原行序累加为 f32 后舍入，使跨块累积和整帧一致。FPW 独立的 `postprocess` 在裁切／成片之后运行，其 diffusion 和细节效果另有工作集与阶段顺序；首版只接无后期的导出，后续验证够内存的同版 CPU 后期或专门分块实现后再放行 |

切换时沿用当前共享设备，只有通过所有 tile、sink、取消令牌与工作代数检查才发布完整纹理或成片文件。tile 缓冲借用只在编码提交范围内有效。中止、OOM 或配方改变时丢弃未提交的新结果，允许同一设备处理下一张。证据记录按实际输出链分出 resident／tiled、原因、预算、尺寸、阶段 halo、IIR 策略、readback 及峰值。能够证明同一成片语义的路径可以沿用现有配方契约；有近似的实验输出必须有不同的渲染标识和缓存身份。

源码入口：[NegativeCache](https://github.com/ye602a/emulora/blob/13ccc6beffb0e3c7ca233090ae378db2b2e413c2/crates/emulora-gpu/src/negative_cache.rs#L498) · [PhysicalOutputV1](https://github.com/ye602a/emulora/blob/13ccc6beffb0e3c7ca233090ae378db2b2e413c2/crates/emulora-core/src/calibrated_output_v1.rs#L394) · [FPW 输出适配](../../native/crates/fpw-runtime/src/physical_output.rs) · [FPW 导出与后期入口](../../native/crates/fpw-runtime/src/images/pipeline.rs#L1073)

## 5. 实施顺序与验收

| 阶段 | 交付和放行条件 |
| --- | --- |
| 0 / 本次 | 源码、设备上限、工作集与 halo 账单；实际 SPIR-V 递推边界探针。产品路由未接入 |
| 1 / 手动强制 Tiled | Emulora 增加全帧计划与复用 workspace、有限空间 pass 和全局随机场。FPW 接纸基/反转片 CPU RGB16，对支持的配方启用。覆盖精确高光归约、窄颗粒及宽天空与片边几何；大柔光和宽 IIR 在各自阶段接入前继续走能合法执行的现有路径或明确报错 |
| 2 / 宽空间范围与 OOM 自动切换 | 上线相机/放大机的全局小格、宽颗粒整线/跨块递推、CPU/临时盘分段；接预算和设备选路。验证 2 GiB iGPU／低显存设备与 256/512 MiB FPW 预算注入，复用实际 resident 作比较。确认瓦片变小、跨格式、取消及 OOM 后无半成品、无残留缓存票据且下一张可跑 |
| 3 / 物理预览、无纸负片和后期 | 共用 `PhysicalOutputV1` 区块输出与全局预览缩小，守住 NegativeScan 反相次序、成片精度、FPW 后期输出；分别测共享设备的显示资源峰值和预览交互。按对应路线逐个开放 Auto |

验收用同设备、同胶片、同随机种子、同输出位置，强制 resident 与 tiled 路线比较。先比中间场，再比输出，至少跑两个核心尺寸与两个网格原点。大图超出现有 resident 上限时，用较小全帧和独立阶段对照做精度基线，并另查该大图的边缘／接缝、尺寸和位深。12 MP 合成图含平坦区、渐变、贴边 checkerboard、跨 seam 的亮／暗脉冲、强斜边、带片肩／齿孔的扫描结果、旋转且有颗粒的内容，使用奇数尺寸与非整除的小图补足尾 tile；另测 24／45 MP、>8192 边长、100 MP，模拟 200 MP 时先校验 CPU 空间与任务像素预算。

- **精度门槛。** 精确路线的随机种子、网格索引、几何／门控及前向／反向 IIR 对照要求逐位相同。12 MP 最终 RGB16 每通道最大差 **≤1 code**，跨 seam 的 ±16 px 带用同一上限，带内 RMS **≤0.10 code**；平坦区 seam 两侧平均残差差的绝对值 **≤0.05 code**。在 100% 与 200% 查看成片及误差图，手动改变 tile 网格时没有可见跟线变化。每码误差和接缝均上报，数码稀疏误差也保留位置。用 off-grid 单像素高光验证峰值精确相等，并用片边对照验证复制和 gate 判定。
- **显存门槛。** 12 MP 的 DIR＋颗粒＋USM 典型导出配方，单提交复用目标为大中间 GPU 资源分配峰值比 resident **至少低 65%**，分块增量分配峰值 **≤256 MiB**；同机比较，稳态基线扣除相同的 UI 和已有纹理，另列成片、readback、CPU 峰值与磁盘。记录逐阶段存活资源账本和 wgpu allocator report，能取到 driver budget 时同时采样。宽柔光、宽 IIR、预览和后期各自报告峰值，避免用简单路线的数字代替。100 MP 用实际预算完成全尺寸导出，已发布结果和后一张都可读取。
- **吞吐和稳定性。** 12 MP 首版无盘、无 IIR 路线的预热后 GPU 导出 p50 目标 **≤2× resident**，至少三次报告 p50 与最慢一次；把全局预扫、重复 front、上传/回读和临时盘耗时分列，宽 IIR 带盘路线单独建立基线。取消延迟目标 **≤250 ms**，遇可恢复的分配拒绝或用户取消时检查同设备下一张成功，输出尺寸、位深、文件原子发布和错误回执走真实入口。

### 本次验证与剩余缺口

最小原型在忽略目录 `local-data/tiled-gpu-rfc/`。Rust 探针从锁定 Emulora 提交读原始 `grain_iir.spv`，用 Vulkan 实跑 2049×5、三通道、257 px 核心的水平 IIR。输入覆盖常量、跨 tile 脉冲、阶跃、斜坡与重复噪声。对照调用同一个着色器，整条线只在真实边缘初始化。测试设备和限制见 §1。下表是核心区绝对误差，直接以 f32 滤波结果计。

| σ | halo 0 | halo 128 | halo 256 | halo 512 | halo 1280 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 0.432 | 9.53e-38 | 8.99e-38 | 1.07e-37 | 0 |
| 10 | 0.480 | 5.96e-8 | 6.24e-15 | 1.56e-28 | 0 |
| 30 | 0.493 | 8.32e-4 | 1.56e-5 | 2.98e-8 | 2.98e-8 |
| 64 | 0.497 | 2.58e-2 | 3.45e-3 | 1.89e-5 | 2.98e-8 |

σ=64 时每侧 512 px 仍留下明显高于 f32 像素舍入的误差，1280 px 仍有 2342 个通道值的位模式不同。所有 tile 都读取整条线时，四组 σ 的结果逐位一致。σ=64 是宽核压力样例。这次实测采用现有着色器给局部线重新初始化，未实现跨块状态传递，也未测垂直/两轴链和整张照片。

另用 Node.js 对照柔光的全局网格、末端不满一格、扩张后源区间，共 **7,596 个**一维逐样本结果相等。把格点原点故意移到 tile 起点时，固定位置的脉冲样例结果发生变化；缩略格漏读峰值的负对照也通过。该探针验证坐标和依赖范围，用盒权重代替高斯。GPU 柔光数值以及整链还需验收。

本次执行的验证命令（Windows MSVC/SDK 环境已加载，`$emulora` 指向上述 Emulora checkout）

```powershell
cargo +1.99.1 fmt --manifest-path local-data/tiled-gpu-rfc/Cargo.toml
cargo +1.99.1 run --offline --manifest-path local-data/tiled-gpu-rfc/Cargo.toml -- $emulora
node local-data/tiled-gpu-rfc/verify_geometry.mjs
git diff --check
```

上述原型命令和差异检查通过。原型使用从当前锁文件求解出的离线锁文件，MSVC 与 SDK 使用本机已有版本。

工程范围内下一步从 §5 阶段 1 着手。需要做的第一项接口决策是确定 Emulora 的全帧准备结果与 tile 视图之间的借用边界，以及 FPW 如何对 Emulora 单次 workspace 做预约入账。整链 12 MP 误差、100 MP 全尺寸导出、低显存设备和端到端峰值均是实施验收，当前没有相应实测。原型独立于产品，使用工作区已有离线依赖；没有产品依赖或数据库迁移。
