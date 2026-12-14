#[cfg(feature = "wgpu-backend")]
#[path = "border_135_shaders.rs"]
mod border_135_shaders;
#[cfg(feature = "wgpu-backend")]
#[path = "exposure_input.rs"]
mod exposure_input;
#[cfg(feature = "wgpu-backend")]
#[path = "film_output.rs"]
mod film_output;
#[cfg(feature = "wgpu-backend")]
#[path = "grain_iir.rs"]
mod grain_iir;
#[cfg(feature = "wgpu-backend")]
#[path = "layered_grain.rs"]
mod layered_grain;

#[cfg(feature = "wgpu-backend")]
#[path = "post_negative_lut.rs"]
mod post_negative_lut;
#[cfg(feature = "wgpu-backend")]
pub use post_negative_lut::PostNegativeLutStats;

#[cfg(feature = "wgpu-backend")]
#[path = "static_buffers.rs"]
mod static_buffers;
#[cfg(all(test, feature = "wgpu-backend"))]
#[path = "work_image_tests.rs"]
mod work_image_tests;

#[cfg(feature = "wgpu-backend")]
#[path = "shared_halation.rs"]
mod shared_halation;
#[cfg(feature = "wgpu-backend")]
#[path = "tiled.rs"]
mod tiled;
#[cfg(feature = "wgpu-backend")]
#[path = "tiled_pages.rs"]
mod tiled_pages;
#[cfg(feature = "wgpu-backend")]
#[path = "tiled_shaders.rs"]
mod tiled_shaders;
pub use film_output::Rgb16Execution;
pub use layered_grain::DEFAULT_DENSITY_WORKSPACE_BUDGET;
#[cfg(feature = "wgpu-backend")]
use tiled::{Tile, TileStage};
#[cfg(feature = "wgpu-backend")]
pub use tiled::{TileCore, TiledExecution, TiledExportConfig};

#[cfg(feature = "wgpu-backend")]
use std::borrow::Cow;

#[cfg(feature = "wgpu-backend")]
use emulora_math::image::ImageBuf;
#[cfg(feature = "wgpu-backend")]
use exposure_input::{FilmInput, FrontUniform};

#[cfg(feature = "wgpu-backend")]
use crate::{ComputeBackend, Lut3D, cpu_backend};
#[cfg(feature = "wgpu-backend")]
use crate::{
    FilmRenderOptions, FilmSubmissionPolicy, NegativeCacheStats,
    negative_cache::{NegativeCache, NegativeLookup},
    output::{DisplayRegion, FilmOutput, OutputError, Rgb16Image, output_channel_count},
};

/// Borrow a `&[Scalar]` as `&[f32]` for GPU upload.
/// Zero-copy in f32 mode; allocates a converted Vec in f64 mode.
#[cfg(all(feature = "wgpu-backend", not(feature = "precision-f64")))]
#[inline]
fn scalars_to_f32(v: &[emulora_math::precision::Scalar]) -> std::borrow::Cow<'_, [f32]> {
    std::borrow::Cow::Borrowed(v)
}

/// FIR Gaussian-blur half-width `ceil(3σ)`, hard-capped so a pathological σ
/// can never build a multi-thousand-tap kernel that hangs the GPU (a
/// monster kernel froze the display once). Callers that need a blur wider
/// than this must downsample first (the diffusion filter does). 256 → at
/// most a 513-tap separable kernel; well above any legitimate σ here
/// (halation tops out at tens of pixels).
const MAX_BLUR_RADIUS: u32 = 256;

#[inline]
fn fir_blur_radius(sigma: f32) -> u32 {
    ((3.0_f32 * sigma).ceil() as u32).min(MAX_BLUR_RADIUS)
}

#[cfg(all(feature = "wgpu-backend", feature = "precision-f64"))]
#[inline]
fn scalars_to_f32(v: &[emulora_math::precision::Scalar]) -> std::borrow::Cow<'static, [f32]> {
    std::borrow::Cow::Owned(v.iter().map(|&s| s as f32).collect())
}

/// Convert a `Vec<f32>` from GPU readback into `Vec<Scalar>`.
/// Zero-copy (identity) in f32 mode; allocates in f64 mode.
#[cfg(all(feature = "wgpu-backend", not(feature = "precision-f64")))]
#[inline]
fn f32_to_scalars(v: Vec<f32>) -> Vec<emulora_math::precision::Scalar> {
    v
}

/// Sanitize NaN values in spectral inputs before GPU upload.
///
/// **Why this exists**: profile JSON has NaN values for `channel_density` /
/// `base_density` at UV/IR wavelengths where the dye/base density isn't
/// measured. Python's `density_to_light` zeros NaN values out (correctly
/// excluding those wavelengths from the einsum). WGSL on Metal compiles with
/// fast-math semantics and optimizes away `x != x` NaN checks, so we cannot
/// rely on in-shader NaN handling. We sanitize CPU-side instead:
///
/// - `channel_density` NaN → 0
/// - `base_density` NaN OR any of its row in channel_density is NaN → +1000
///   (so `pow(10, -1000) ≈ 0` zeros the whole wavelength's contribution)
///
/// This preserves Python's wavelength-skipping semantics exactly.
#[cfg(feature = "wgpu-backend")]
fn sanitize_spectral_inputs(
    channel_density: &[[f64; 3]],
    base_density: &[f64],
    n_wl: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut cd = Vec::with_capacity(n_wl * 3);
    let mut bd = Vec::with_capacity(n_wl);
    for wl in 0..n_wl {
        let r = channel_density[wl][0];
        let g = channel_density[wl][1];
        let b = channel_density[wl][2];
        let base = if wl < base_density.len() {
            base_density[wl]
        } else {
            f64::NAN
        };
        let row_has_nan = r.is_nan() || g.is_nan() || b.is_nan() || base.is_nan();
        cd.push(if r.is_nan() { 0.0 } else { r as f32 });
        cd.push(if g.is_nan() { 0.0 } else { g as f32 });
        cd.push(if b.is_nan() { 0.0 } else { b as f32 });
        bd.push(if row_has_nan { 1000.0 } else { base as f32 });
    }
    (cd, bd)
}

#[cfg(all(feature = "wgpu-backend", feature = "precision-f64"))]
#[inline]
fn f32_to_scalars(v: Vec<f32>) -> Vec<emulora_math::precision::Scalar> {
    v.into_iter().map(|x| x as f64).collect()
}

/// Source-referenced stochastic grain coordinates.
#[cfg(feature = "wgpu-backend")]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GrainReference {
    row_x: [f32; 4],
    row_y: [f32; 4],
    shape: [u32; 4],
}

#[cfg(feature = "wgpu-backend")]
impl GrainReference {
    /// Affine mapping from rendered pixel centers to the original image.
    ///
    /// matrix = [a, b, tx, c, d, ty]; width is the rendered image width.
    /// When absent, the GPU shader preserves legacy local-index RNG exactly.
    pub fn new(matrix: [f32; 6], source: [u32; 2], width: u32) -> Self {
        assert!(
            width > 0 && source[0] > 0 && source[1] > 0,
            "empty grain reference"
        );
        assert!(
            matrix.iter().all(|v| v.is_finite()),
            "nonfinite grain transform"
        );
        Self {
            row_x: [matrix[0], matrix[1], matrix[2], 0.0],
            row_y: [matrix[3], matrix[4], matrix[5], 0.0],
            shape: [width, source[0], source[1], 1],
        }
    }

    fn in_canvas(mut self, [left, top]: [u32; 2], width: u32) -> Self {
        for row in [&mut self.row_x, &mut self.row_y] {
            row[2] -= row[0] * left as f32 + row[1] * top as f32;
        }
        self.shape[0] = width;
        // Continue the stochastic field beyond the source under physical film.
        self.shape[3] = 2;
        self
    }
}

/// At most one idle set of full-resolution GPU work planes is kept.
/// Active jobs check out the pair exclusively; simultaneous jobs allocate
/// separate buffers rather than reusing an in-flight image.
#[cfg(feature = "wgpu-backend")]
struct WorkImages {
    a: wgpu::Buffer,
    b: wgpu::Buffer,
    scratch: Vec<wgpu::Buffer>,
}

#[cfg(feature = "wgpu-backend")]
impl WorkImages {
    fn bytes(&self) -> u64 {
        self.a.size() + self.b.size() + self.scratch.iter().map(wgpu::Buffer::size).sum::<u64>()
    }

    fn trim_scratch(&mut self, budget: u64) {
        let spare = budget - self.a.size() - self.b.size();
        self.scratch.truncate((spare / self.a.size()) as usize);
    }
}

/// Owns a render's scratch planes. All four stages use separate compute
/// passes, so commands retain the same allocations and execute in order.
#[cfg(feature = "wgpu-backend")]
struct ScratchPlanes<'a, 't> {
    device: &'a wgpu::Device,
    tile: Option<&'a Tile<'t>>,
    image_bytes: u64,
    buffers: Vec<wgpu::Buffer>,
}

#[cfg(feature = "wgpu-backend")]
impl ScratchPlanes<'_, '_> {
    fn plane(&mut self, slot: usize) -> wgpu::Buffer {
        if let Some(tile) = self.tile {
            return tile.scratch(self.device, slot);
        }
        debug_assert!(slot < 3);
        while self.buffers.len() <= slot {
            self.buffers
                .push(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("film_scratch"),
                    size: self.image_bytes,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }));
        }
        self.buffers[slot].clone()
    }
}

#[cfg(feature = "wgpu-backend")]
struct WorkImageCache {
    enabled: bool,
    generation: u64,
    max_bytes: u64,
    available: Option<WorkImages>,
}

#[cfg(feature = "wgpu-backend")]
impl Default for WorkImageCache {
    fn default() -> Self {
        Self {
            enabled: false,
            generation: 0,
            // Covers the two 3xf32 work planes up to roughly 60 MP,
            // while avoiding unbounded idle allocations on very large scans.
            max_bytes: 1536 * 1024 * 1024,
            available: None,
        }
    }
}

#[cfg(feature = "wgpu-backend")]
pub struct WgpuBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    submission_lock: Option<std::sync::Arc<std::sync::Mutex<()>>>,
    grain_reference: Option<GrainReference>,
    tiled_export: TiledExportConfig,
    density_workspace_budget: u64,
    portable_iir: bool,
    shared_halation: bool,
    work_images: std::sync::Mutex<WorkImageCache>,
    negative_cache: std::sync::Mutex<NegativeCache<wgpu::Buffer>>,
    post_negative_lut: std::sync::Mutex<Option<post_negative_lut::CachedPostNegativeLut>>,
    film_readback_bytes: std::sync::atomic::AtomicU64,
    lut_applies: std::sync::atomic::AtomicU64,
    lut_bakes: std::sync::atomic::AtomicU64,
    static_buffers: std::sync::Mutex<static_buffers::StaticBufferCache>,
    /// Cache compiled compute pipelines keyed by shader source pointer.
    /// `&'static str` is fine because all our shader sources come from `include_str!`.
    pipeline_cache: std::sync::Mutex<std::collections::HashMap<usize, CachedPipeline>>,
}

#[cfg(feature = "wgpu-backend")]
struct CachedPipeline {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

#[cfg(feature = "wgpu-backend")]
impl WgpuBackend {
    pub fn new() -> Option<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .ok()?;

        // Use the same requirements for internally and externally created devices.
        let adapter_info = adapter.get_info();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Self::device_descriptor(&adapter))).ok()?;

        tracing::info!(
            adapter = adapter_info.name,
            backend = ?adapter_info.backend,
            "wgpu backend initialized"
        );

        Some(Self::from_device(device, queue))
    }

    /// Opt-in lab device. Requests exactly the named native API, with no CPU,
    /// backend or legacy-SPIR-V fallback.
    #[cfg(feature = "parity-lab")]
    pub fn new_portable_parity(api: wgpu::Backend) -> Result<Self, String> {
        let backends = match api {
            wgpu::Backend::Vulkan => wgpu::Backends::VULKAN,
            wgpu::Backend::Dx12 => wgpu::Backends::DX12,
            _ => return Err(format!("unverified parity backend {api:?}")),
        };
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| e.to_string())?;
        let info = adapter.get_info();
        if info.backend != api || info.device_type == wgpu::DeviceType::Cpu {
            return Err(format!("expected native {api:?}, got {info:?}"));
        }
        let mut descriptor = Self::device_descriptor(&adapter);
        descriptor
            .required_features
            .remove(wgpu::Features::PASSTHROUGH_SHADERS);
        let (device, queue) =
            pollster::block_on(adapter.request_device(&descriptor)).map_err(|e| e.to_string())?;
        let mut backend = Self::from_device(device, queue);
        backend.portable_iir = true;
        Ok(backend)
    }

    fn grain_iir_available(&self, grain: &crate::GrainGpuParams) -> bool {
        if self.portable_iir {
            return layered_grain::portable_sigmas_supported(grain);
        }
        grain_iir::supported_by(self.device.adapter_info().backend, self.device.features())
    }

    /// Device requirements for host applications embedding this compute engine.
    ///
    /// Hosts can request the wgpu device using this descriptor and pass the
    /// matching device/queue to `from_device`. This keeps the engine's
    /// storage limits and optional integrated-GPU mapping capability in one
    /// place, instead of duplicating them in the host application.
    ///
    /// A device requested with weaker limits may fail later during film
    /// processing; callers should use this method at device creation time.
    /// Requesting this descriptor does not allocate any GPU resources.
    pub fn device_descriptor(adapter: &wgpu::Adapter) -> wgpu::DeviceDescriptor<'static> {
        // The default `Limits` cap storage buffer bindings at 128 MB,
        // which a 6-channel ≥ 14 MP image exceeds (image_bytes =
        // width × height × 3 × 4). Bump every relevant limit up to the
        // adapter's hardware ceiling so we can render arbitrary
        // megapixel counts (within RAM).
        let adapter_info = adapter.get_info();
        let adapter_limits = adapter.limits();
        let mut limits = wgpu::Limits::default();
        limits.max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size;
        limits.max_buffer_size = adapter_limits.max_buffer_size;
        limits.max_compute_workgroups_per_dimension =
            adapter_limits.max_compute_workgroups_per_dimension;
        limits.max_bind_groups = adapter_limits.max_bind_groups.max(limits.max_bind_groups);
        // Our per-pixel shaders use `@workgroup_size(1024)` so the
        // dispatch grid stays under the 65535-per-dimension limit even
        // for 30+ MP images. The default Limits cap workgroup
        // invocations at 256, so we have to lift that here too.
        limits.max_compute_invocations_per_workgroup =
            adapter_limits.max_compute_invocations_per_workgroup;
        limits.max_compute_workgroup_size_x = adapter_limits.max_compute_workgroup_size_x;
        limits.max_compute_workgroup_size_y = adapter_limits.max_compute_workgroup_size_y;
        limits.max_compute_workgroup_size_z = adapter_limits.max_compute_workgroup_size_z;
        // MAPPABLE_PRIMARY_BUFFERS lets the input/output STORAGE buffers also
        // be MAP_WRITE / MAP_READ, so they map directly for a zero-copy
        // upload/readback. On unified-memory GPUs this skips the slow
        // Private↔Shared staging blits (~0.5 GB/s) that otherwise dominate the
        // per-frame cost. No-op (falls back to the blit path) if unsupported.
        let opt_feats = if adapter_info.device_type == wgpu::DeviceType::IntegratedGpu {
            wgpu::Features::MAPPABLE_PRIMARY_BUFFERS & adapter.features()
        } else {
            wgpu::Features::empty()
        };
        // Wide grain requires the validated NoContraction Vulkan SPIR-V kernel.
        let opt_feats = opt_feats
            | if adapter_info.backend == wgpu::Backend::Vulkan {
                wgpu::Features::PASSTHROUGH_SHADERS & adapter.features()
            } else {
                wgpu::Features::empty()
            };
        wgpu::DeviceDescriptor {
            label: Some("emulora"),
            required_features: opt_feats,
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        }
    }

    /// Wrap a host-owned wgpu device and its matching queue for film computation.
    ///
    /// This does not request another adapter or create another device. Device and
    /// queue are cloneable wgpu handles, so the caller may retain and use both.
    ///
    /// The caller MUST pass a queue obtained alongside this device; mismatched
    /// device/queue pairs are invalid. The host is also responsible for
    /// synchronizing queue submissions with surface reconfiguration or other
    /// externally coordinated GPU operations. Hosts with a shared submission
    /// gate can use `from_device_with_submission_lock` instead. This constructor
    /// does not manage the host's frame lifecycle or cache identity.
    ///
    /// The backend's compiled-pipeline cache is owned by this instance.
    pub fn from_device(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        Self::from_device_with_submission_lock(device, queue, None)
    }

    /// Wrap host-owned handles and an optional short queue-submission gate.
    ///
    /// The host can use the same mutex around surface reconfiguration and its
    /// own submissions. The engine holds it only inside `queue.submit`: input
    /// preparation, output consumers, GPU completion waits, and readback run
    /// outside the gate. Do not hold the mutex while calling a render method.
    ///
    /// A resident render rechecks its cancellation flag after obtaining the
    /// mutex, so cancellation while blocked prevents that command submission.
    /// This constructor never creates another device or queue; all requirements
    /// of `from_device` still apply. Passing None preserves its behavior.
    pub fn from_device_with_submission_lock(
        device: wgpu::Device,
        queue: wgpu::Queue,
        submission_lock: Option<std::sync::Arc<std::sync::Mutex<()>>>,
    ) -> Self {
        Self {
            device,
            queue,
            submission_lock,
            grain_reference: None,
            tiled_export: TiledExportConfig::default(),
            density_workspace_budget: DEFAULT_DENSITY_WORKSPACE_BUDGET,
            portable_iir: false,
            shared_halation: false,
            work_images: std::sync::Mutex::new(WorkImageCache::default()),
            negative_cache: std::sync::Mutex::new(NegativeCache::default()),
            post_negative_lut: Default::default(),
            film_readback_bytes: Default::default(),
            lut_applies: Default::default(),
            lut_bakes: Default::default(),
            static_buffers: Default::default(),
            pipeline_cache: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    fn submit(
        &self,
        commands: impl IntoIterator<Item = wgpu::CommandBuffer>,
    ) -> wgpu::SubmissionIndex {
        self.submit_with_options(commands, FilmRenderOptions::default())
            .expect("legacy submission has no cancellation flag")
    }

    fn submit_with_options(
        &self,
        commands: impl IntoIterator<Item = wgpu::CommandBuffer>,
        options: FilmRenderOptions<'_>,
    ) -> Result<wgpu::SubmissionIndex, OutputError> {
        let _submission = self
            .submission_lock
            .as_ref()
            .map(|lock| lock.lock().unwrap());
        // This check belongs after acquisition: a host may have cancelled the
        // request while surface reconfiguration kept the submission waiting.
        options.check_cancelled()?;
        Ok(self.queue.submit(commands))
    }

    /// Optional map from rendering coordinates to original photo coordinates.
    ///
    /// The default (None) preserves the original per-render random grain field.
    /// Call this only when no render is in flight, or create a separate backend
    /// for concurrent independent requests.
    pub fn configure_grain_reference(&mut self, reference: Option<GrainReference>) {
        self.grain_reference = reference;
    }

    /// Enable or disable retaining idle image-sized work and scratch planes.
    ///
    /// Retention is opt-in and allocation-only: every invocation overwrites
    /// the input plane. Integrated GPU direct MAP_WRITE/MAP_READ stays intact,
    /// and concurrently executing renders never check out the same pair.
    pub fn configure_work_images(&self, enabled: bool) {
        let mut cache = self.work_images.lock().unwrap();
        if cache.enabled != enabled {
            cache.generation = cache.generation.wrapping_add(1);
        }
        cache.enabled = enabled;
        if !enabled {
            cache.available = None;
        }
    }

    /// Idle GPU work-buffer cap in bytes, including scratch, with a 1.5 GiB
    /// default. A zero cap prevents idle retention without disabling renders.
    pub fn configure_work_image_budget_bytes(&self, max_bytes: u64) {
        let mut cache = self.work_images.lock().unwrap();
        if cache.max_bytes != max_bytes {
            cache.generation = cache.generation.wrapping_add(1);
        }
        cache.max_bytes = max_bytes;
        if cache
            .available
            .as_ref()
            .is_some_and(|v| v.a.size().saturating_add(v.b.size()) > max_bytes)
        {
            cache.available = None;
        } else if let Some(images) = cache.available.as_mut() {
            images.trim_scratch(max_bytes);
        }
    }

    /// Bytes of the *idle* retained work and scratch planes. In-flight allocations
    /// are deliberately not counted; callers must not treat this as total VRAM.
    pub fn work_image_bytes(&self) -> u64 {
        self.work_images
            .lock()
            .unwrap()
            .available
            .as_ref()
            .map_or(0, WorkImages::bytes)
    }

    /// Opt in to a completed pre-print density snapshot. Input identity belongs
    /// in each FilmRenderOptions invocation, never in shared mutable settings.
    pub fn configure_negative_cache(&self, enabled: bool) {
        self.negative_cache.lock().unwrap().configure(enabled);
    }

    /// Bound retained density bytes (default 384 MiB); zero disables residency.
    /// In-flight read-only snapshots are not counted as retained cache bytes.
    pub fn configure_negative_cache_budget_bytes(&self, bytes: u64) {
        self.negative_cache.lock().unwrap().set_budget(bytes);
    }

    /// Retain up to this many completed negative snapshots within the total
    /// byte budget. The default is one slot.
    pub fn configure_negative_cache_slots(&self, max_entries: usize) {
        self.negative_cache.lock().unwrap().set_slots(max_entries);
    }

    /// Evict completed snapshots and reject every older in-flight publication.
    pub fn clear_negative_cache(&self) {
        self.negative_cache.lock().unwrap().clear();
    }

    pub fn negative_cache_stats(&self) -> NegativeCacheStats {
        self.negative_cache.lock().unwrap().stats()
    }

    /// Cumulative submitted work for the opt-in interactive LUT.
    pub fn post_negative_lut_stats(&self) -> PostNegativeLutStats {
        use std::sync::atomic::Ordering::Relaxed;
        PostNegativeLutStats {
            applies: self.lut_applies.load(Relaxed),
            bakes: self.lut_bakes.load(Relaxed),
        }
    }

    fn checkout_work_images(&self, image_bytes: u64, mappable: bool) -> (Option<WorkImages>, u64) {
        let mut cache = self.work_images.lock().unwrap();
        let generation = cache.generation;
        if !cache.enabled || mappable || image_bytes.saturating_mul(2) > cache.max_bytes {
            cache.available = None;
            return (None, generation);
        }
        let pair = cache
            .available
            .take()
            .filter(|v| v.a.size() == image_bytes && v.b.size() == image_bytes);
        (pair, generation)
    }

    fn release_work_images(&self, mut images: WorkImages, generation: u64, mappable: bool) {
        if mappable {
            return;
        }
        let mut cache = self.work_images.lock().unwrap();
        let bytes = images.a.size().saturating_add(images.b.size());
        if cache.enabled && cache.generation == generation && bytes <= cache.max_bytes {
            // The current render has completed its readback/unmap before this
            // point. Another render may check out the buffers only afterwards.
            images.trim_scratch(cache.max_bytes);
            cache.available = Some(images);
        }
    }

    fn constant_storage(
        &self,
        label: &'static str,
        source: &[&[u8]],
        tile: Option<&Tile<'_>>,
        isolated: bool,
        contents: impl FnOnce() -> Vec<f32>,
    ) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;
        let upload = || {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytemuck::cast_slice(&contents()),
                    usage: wgpu::BufferUsages::STORAGE,
                })
        };
        if let Some(tile) = tile {
            tile.workspace.constant(label, upload)
        } else if isolated {
            upload()
        } else {
            self.static_buffers
                .lock()
                .unwrap()
                .get(label, source, upload)
        }
    }

    fn profile_table(
        &self,
        label: &'static str,
        values: &[f64],
        sanitize: bool,
        tile: Option<&Tile<'_>>,
        isolated: bool,
    ) -> wgpu::Buffer {
        self.constant_storage(
            label,
            &[bytemuck::cast_slice(values)],
            tile,
            isolated,
            || {
                values
                    .iter()
                    .map(|&v| {
                        if sanitize && v.is_nan() {
                            0.0
                        } else {
                            v as f32
                        }
                    })
                    .collect()
            },
        )
    }

    fn spectral_tables(
        &self,
        cd_label: &'static str,
        bd_label: &'static str,
        cd: &[[f64; 3]],
        bd: &[f64],
        tile: Option<&Tile<'_>>,
        isolated: bool,
    ) -> (wgpu::Buffer, wgpu::Buffer) {
        let dye = self.profile_table(cd_label, cd.as_flattened(), true, tile, isolated);
        let base = self.constant_storage(
            bd_label,
            &[bytemuck::cast_slice(cd), bytemuck::cast_slice(bd)],
            tile,
            isolated,
            || {
                cd.iter()
                    .enumerate()
                    .map(|(i, row)| {
                        let base = bd.get(i).copied().unwrap_or(f64::NAN);
                        if base.is_nan() || row.iter().any(|v| v.is_nan()) {
                            1000.0
                        } else {
                            base as f32
                        }
                    })
                    .collect()
            },
        );
        (dye, base)
    }

    /// Borrow the GPU handles used by this backend.
    ///
    /// Useful when an application wants to share its rendering device with the
    /// film engine. The handles remain owned by their respective wgpu objects.
    pub fn compute_device(&self) -> (&wgpu::Device, &wgpu::Queue) {
        (&self.device, &self.queue)
    }

    /// Get or compile + cache a pipeline keyed by shader source pointer.
    /// All shader sources come from `include_str!` so the pointer is stable.
    fn get_or_compile_pipeline<F>(
        &self,
        shader_source: &'static str,
        layout_entries_fn: F,
    ) -> std::sync::MutexGuard<'_, std::collections::HashMap<usize, CachedPipeline>>
    where
        F: FnOnce() -> Vec<wgpu::BindGroupLayoutEntry>,
    {
        let key = shader_source.as_ptr() as usize;
        let mut cache = self.pipeline_cache.lock().unwrap();
        cache.entry(key).or_insert_with(|| {
            let shader = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("compute_shader"),
                    source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(shader_source)),
                });
            let entries = layout_entries_fn();
            let bind_group_layout =
                self.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("compute_layout"),
                        entries: &entries,
                    });
            let pipeline_layout =
                self.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("compute_pipeline_layout"),
                        bind_group_layouts: &[Some(&bind_group_layout)],
                        immediate_size: 0,
                    });
            let pipeline = self
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("compute_pipeline"),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                });
            CachedPipeline {
                bind_group_layout,
                pipeline,
            }
        });
        cache
    }

    /// Generic GPU compute dispatch helper.
    ///
    /// `shader_source` must be a `'static str` (typically from `include_str!`) so
    /// the cache can key by pointer identity.
    fn dispatch_compute(
        &self,
        shader_source: &'static str,
        bindings: &[GpuBuffer],
        n_pixels: u32,
        output_idx: usize,
    ) -> Vec<f32> {
        let t_start = std::time::Instant::now();
        let layout_entries: Vec<wgpu::BindGroupLayoutEntry> = bindings
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: b.binding_type,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let entries_for_compile = layout_entries.clone();
        let cache = self.get_or_compile_pipeline(shader_source, || entries_for_compile);
        let key = shader_source.as_ptr() as usize;
        let cached = cache.get(&key).expect("pipeline just inserted");
        let pipeline = &cached.pipeline;
        let bind_group_layout = &cached.bind_group_layout;
        let t_compile = t_start.elapsed();

        // Create GPU buffers
        let gpu_buffers: Vec<wgpu::Buffer> = bindings
            .iter()
            .map(|b| {
                use wgpu::util::DeviceExt;
                self.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("buffer"),
                        contents: &b.data,
                        usage: b.usage,
                    })
            })
            .collect();

        let bind_entries: Vec<wgpu::BindGroupEntry> = gpu_buffers
            .iter()
            .enumerate()
            .map(|(i, buf)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buf.as_entire_binding(),
            })
            .collect();

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("compute_bind_group"),
            layout: bind_group_layout,
            entries: &bind_entries,
        });

        // Readback buffer
        let output_size = bindings[output_idx].data.len() as u64;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: output_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Dispatch
        let workgroup_size = 1024u32;
        let num_workgroups = n_pixels.div_ceil(workgroup_size);

        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("compute_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(num_workgroups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&gpu_buffers[output_idx], 0, &readback, 0, output_size);
        self.submit(Some(encoder.finish()));

        // Read back
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).unwrap();
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("GPU work completion");
        rx.recv().unwrap().unwrap();

        let data = slice.get_mapped_range().expect("completed buffer mapping");
        let result: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        readback.unmap();
        let _t_total = t_start.elapsed();
        let _ = t_compile;
        result
    }

    /// GPU separable Gaussian blur via two FIR passes (horizontal then vertical).
    /// Kernel weights are computed on CPU and uploaded as a storage buffer.
    /// Two ping-pong image buffers minimize allocations.
    pub fn gaussian_blur_gpu(&self, img: &ImageBuf, sigma: f32) -> ImageBuf {
        use wgpu::util::DeviceExt;
        let radius = fir_blur_radius(sigma);
        let kernel_size = (2 * radius + 1) as usize;

        // Pre-compute normalized Gaussian kernel on CPU.
        let sigma_f64 = sigma as f64;
        let two_sigma_sq = 2.0 * sigma_f64 * sigma_f64;
        let mut kernel = Vec::with_capacity(kernel_size);
        let r_i32 = radius as i32;
        for i in 0..kernel_size {
            let x = (i as i32 - r_i32) as f64;
            kernel.push((-x * x / two_sigma_sq).exp());
        }
        let sum: f64 = kernel.iter().sum();
        let kernel_f32: Vec<f32> = kernel.into_iter().map(|v| (v / sum) as f32).collect();

        let w = img.width;
        let h = img.height;
        let n_pixels = (w as usize) * (h as usize);
        let img_bytes = n_pixels * 3 * 4;

        let make_buf = |label: &str| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: img_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let buf_in = make_buf("blur_in");
        let buf_mid = make_buf("blur_mid");
        let buf_out = make_buf("blur_out");

        let input_f32 = scalars_to_f32(&img.data);
        self.queue
            .write_buffer(&buf_in, 0, bytemuck::cast_slice(&input_f32));

        let kernel_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gaussian_kernel"),
                contents: bytemuck::cast_slice(&kernel_f32),
                usage: wgpu::BufferUsages::STORAGE,
            });

        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct Params {
            width: u32,
            height: u32,
            radius: u32,
            _pad: u32,
        }
        let params = Params {
            width: w,
            height: h,
            radius,
            _pad: 0,
        };
        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gaussian_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let layout = &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
        ];
        let h_pipe = self.cached_pipeline(
            include_str!("../../emulora-shaders/wgsl/gaussian_blur_h.wgsl"),
            layout,
        );
        let v_pipe = self.cached_pipeline(
            include_str!("../../emulora-shaders/wgsl/gaussian_blur_v.wgsl"),
            layout,
        );

        let bg_h = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_blur_h"),
            layout: &h_pipe.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buf_in.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: kernel_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: buf_mid.as_entire_binding(),
                },
            ],
        });
        let bg_v = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_blur_v"),
            layout: &v_pipe.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buf_mid.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: kernel_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: buf_out.as_entire_binding(),
                },
            ],
        });

        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("blur_readback"),
            size: img_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let wg_x = w.div_ceil(16);
        let wg_y = h.div_ceil(16);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("blur_h"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&h_pipe.pipeline);
            pass.set_bind_group(0, &bg_h, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("blur_v"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&v_pipe.pipeline);
            pass.set_bind_group(0, &bg_v, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        encoder.copy_buffer_to_buffer(&buf_out, 0, &readback, 0, img_bytes as u64);
        self.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).unwrap();
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("GPU work completion");
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range().expect("completed buffer mapping");
        let out_f32: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        readback.unmap();

        ImageBuf::from_data(w, h, f32_to_scalars(out_f32))
    }

    /// Blur `img` with every sigma in `sigmas`, all within a single command
    /// buffer. One upload, N pairs of H/V dispatches, one submit, one
    /// readback that fans out into N output `ImageBuf`s.
    ///
    /// Used by halation (multi-bounce blurs of the same source) and any
    /// caller that needs the same input at several radii.
    pub fn gaussian_blur_multi_gpu(&self, img: &ImageBuf, sigmas: &[f32]) -> Vec<ImageBuf> {
        use wgpu::util::DeviceExt;
        assert!(!sigmas.is_empty(), "gaussian_blur_multi_gpu: empty sigmas");

        let w = img.width;
        let h = img.height;
        let n_pixels = (w as usize) * (h as usize);
        let img_bytes = n_pixels * 3 * 4;

        let make_buf = |label: &str| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: img_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };

        // Input is uploaded once. Mid is shared between the H and V passes
        // of each sigma — wgpu inserts a barrier between compute passes so
        // pass N's H write of `mid` waits on pass N-1's V read.
        let buf_in = make_buf("blur_multi_in");
        let buf_mid = make_buf("blur_multi_mid");

        let input_f32 = scalars_to_f32(&img.data);
        self.queue
            .write_buffer(&buf_in, 0, bytemuck::cast_slice(&input_f32));

        // One output buffer per sigma.
        let bufs_out: Vec<_> = (0..sigmas.len())
            .map(|i| make_buf(&format!("blur_multi_out_{i}")))
            .collect();

        // Pipelines (cached across calls).
        let layout = &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
        ];
        let h_pipe = self.cached_pipeline(
            include_str!("../../emulora-shaders/wgsl/gaussian_blur_h.wgsl"),
            layout,
        );
        let v_pipe = self.cached_pipeline(
            include_str!("../../emulora-shaders/wgsl/gaussian_blur_v.wgsl"),
            layout,
        );

        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct Params {
            width: u32,
            height: u32,
            radius: u32,
            _pad: u32,
        }

        // Pre-build per-sigma kernel/params/bind groups. The struct owns
        // the kernel/params buffers so they outlive the encoder.
        #[allow(dead_code)]
        struct PerSigma {
            params_buf: wgpu::Buffer,
            kernel_buf: wgpu::Buffer,
            bg_h: wgpu::BindGroup,
            bg_v: wgpu::BindGroup,
        }

        let per_sigma: Vec<PerSigma> = sigmas
            .iter()
            .enumerate()
            .map(|(i, &sigma)| {
                let radius = fir_blur_radius(sigma);
                let kernel_size = (2 * radius + 1) as usize;
                let sigma_f64 = sigma as f64;
                let two_sigma_sq = 2.0 * sigma_f64 * sigma_f64;
                let r_i32 = radius as i32;
                let mut kernel = Vec::with_capacity(kernel_size);
                for k in 0..kernel_size {
                    let x = (k as i32 - r_i32) as f64;
                    kernel.push((-x * x / two_sigma_sq).exp());
                }
                let sum: f64 = kernel.iter().sum();
                let kernel_f32: Vec<f32> = kernel.into_iter().map(|v| (v / sum) as f32).collect();

                let kernel_buf =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some(&format!("blur_multi_kernel_{i}")),
                            contents: bytemuck::cast_slice(&kernel_f32),
                            usage: wgpu::BufferUsages::STORAGE,
                        });

                let params = Params {
                    width: w,
                    height: h,
                    radius,
                    _pad: 0,
                };
                let params_buf =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some(&format!("blur_multi_params_{i}")),
                            contents: bytemuck::bytes_of(&params),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });

                let bg_h = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("bg_blur_multi_h_{i}")),
                    layout: &h_pipe.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: buf_in.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: kernel_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: buf_mid.as_entire_binding(),
                        },
                    ],
                });
                let bg_v = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("bg_blur_multi_v_{i}")),
                    layout: &v_pipe.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: buf_mid.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: kernel_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: bufs_out[i].as_entire_binding(),
                        },
                    ],
                });

                PerSigma {
                    params_buf,
                    kernel_buf,
                    bg_h,
                    bg_v,
                }
            })
            .collect();

        // One readback buffer per sigma — wgpu caps a single buffer at
        // ~256 MB on Metal, so a 4×6 MP combined readback would overflow.
        // Per-sigma buffers stay well under the cap (72 MB at 6 MP).
        let readbacks: Vec<_> = (0..sigmas.len())
            .map(|i| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("blur_multi_readback_{i}")),
                    size: img_bytes as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();

        let wg_x = w.div_ceil(16);
        let wg_y = h.div_ceil(16);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        for (i, ps) in per_sigma.iter().enumerate() {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(&format!("blur_multi_h_{i}")),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&h_pipe.pipeline);
                pass.set_bind_group(0, &ps.bg_h, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(&format!("blur_multi_v_{i}")),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&v_pipe.pipeline);
                pass.set_bind_group(0, &ps.bg_v, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            encoder.copy_buffer_to_buffer(&bufs_out[i], 0, &readbacks[i], 0, img_bytes as u64);
        }
        // `per_sigma` and `bufs_out` are alive until the function returns,
        // which is after `queue.submit()` — so all referenced buffers stay
        // valid for the encoded work.
        self.submit(Some(encoder.finish()));

        // Map every readback, then poll once.
        for rb in &readbacks {
            let slice = rb.slice(..);
            slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
        }
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("GPU work completion");

        let mut out_imgs = Vec::with_capacity(sigmas.len());
        for rb in &readbacks {
            let slice = rb.slice(..);
            let data = slice.get_mapped_range().expect("completed buffer mapping");
            let chunk: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
            out_imgs.push(ImageBuf::from_data(w, h, f32_to_scalars(chunk)));
            drop(data);
            rb.unmap();
        }

        out_imgs
    }

    /// GPU-resident pipeline: runs the front pass (hanatos LUT lookup or
    /// mallett matmul), highlight boost, camera diffusion/lens blur,
    /// halation, density curves, DIR, grain, print spectral, enlarger
    /// diffusion, scan spectral, glare, gamut compression, scanner lens blur,
    /// and unsharp as a single command buffer with ping-pong image storage.
    /// Only one upload at the start and one readback at the end.
    pub fn run_film_chain(&self, p: &crate::FilmChainParams<'_>) -> ImageBuf {
        self.run_film_chain_with_options(p, FilmRenderOptions::default())
            .expect("GPU film chain completion")
    }

    /// Single physical-chain implementation for CPU readback, RGB16 and scoped
    /// same-device consumers. Publication/recycling follows consumer completion.
    fn with_film_output_impl<Encoded, R>(
        &self,
        input: FilmInput<'_, '_, impl crate::FilmSource>,
        space: emulora_math::colorspace::RgbColorSpace,
        options: FilmRenderOptions<'_>,
        region: Option<DisplayRegion>,
        consume: impl FnOnce(
            &wgpu::Device,
            &mut wgpu::CommandEncoder,
            FilmOutput<'_>,
        ) -> Result<Encoded, OutputError>,
        finish: impl FnOnce(Encoded) -> Result<R, OutputError>,
    ) -> Result<R, OutputError> {
        use border_135_shaders as shaders;
        use emulora_math::precision::TransferFunction;
        use wgpu::util::DeviceExt;
        options.check_cancelled()?;
        let (p, layers, tile, whole_halation) = match input {
            FilmInput::Single(params) => (params, None, None, None),
            FilmInput::SharedHalation(params, field) => (params, None, None, Some(field)),
            FilmInput::Multiple(params, layers) => (params, Some(layers), None, None),
            FilmInput::Tiled(params, tile) => (params, None, Some(tile), None),
        };
        let stage = tile.map_or(TileStage::Output, |t| t.stage);
        let shared_halation = whole_halation.or_else(|| tile.and_then(|t| t.halation_field));
        let density_input = tile.and_then(|t| t.pixels.density());
        let options = if layers.is_some() || whole_halation.is_some() {
            FilmRenderOptions {
                source: None,
                isolate_photo_caches: true,
                ..options
            }
        } else {
            options
        };
        let active_layers = layers
            .into_iter()
            .flatten()
            .filter(|layer| layer.exposure.weight > 0.0);
        let mut first_two = active_layers.clone();
        let first_layer = first_two.next();
        let single_layer =
            first_layer.filter(|layer| layer.exposure.weight == 1.0 && first_two.next().is_none());
        let combined = first_layer.is_some() && single_layer.is_none();
        let dark = layers.is_some() && first_layer.is_none();
        let unclamped_linear = p.output_unclamped_linear && !p.output_cctf_encoding;
        let transfer = if p.output_cctf_encoding {
            space.transfer()
        } else {
            TransferFunction::Linear
        };
        let canvas = tiled::canvas(p);
        let [width, height] = tile.map_or(canvas, |t| t.eval.size);
        let tile_coordinates = tile.map(|t| tiled::coordinates(&self.device, t.eval, canvas[0]));
        if let Some(region) = region {
            region.validate(width, height)?;
        }
        let t_start = std::time::Instant::now();
        // Pull all references into locals so the existing body below
        // doesn't need a rewrite — only the param sources change.
        let scene = p.image.scene();
        let film_log_exposure = p.film_log_exposure;
        let film_density_curves_normalized = p.film_density_curves_normalized;
        let film_gamma = p.film_gamma;
        let film_channel_density = p.film_channel_density;
        let film_base_density = p.film_base_density;
        let print_illuminant = p.print_illuminant;
        let print_sensitivity = p.print_sensitivity;
        let print_normalization_factor = p.print_normalization_factor;
        let print_log_exposure = p.print_log_exposure;
        let print_density_curves = p.print_density_curves;
        let print_gamma = p.print_gamma;
        let preflash = p.preflash;
        let print_channel_density = p.print_channel_density;
        let print_base_density = p.print_base_density;
        let viewing_illuminant = p.viewing_illuminant;
        let scan_normalization = p.scan_normalization;
        let scan_xyz_to_rgb = p.scan_xyz_to_rgb;

        let channels = if tile.is_some() {
            output_channel_count(width, height)?
        } else {
            let input_channels = scene.validate()?;
            if p.border_135.is_some() {
                output_channel_count(width, height)?
            } else {
                input_channels
            }
        };
        let limits = self.device.limits();
        if channels as u64 * 4 > limits.max_buffer_size
            || channels as u64 * 4 > limits.max_storage_buffer_binding_size
            || (channels / 3).div_ceil(1024) > limits.max_compute_workgroups_per_dimension
            || width.div_ceil(16) > limits.max_compute_workgroups_per_dimension
            || height.div_ceil(16) > limits.max_compute_workgroups_per_dimension
        {
            return Err(OutputError::DeviceLimitExceeded);
        }
        if p.grain.as_ref().is_some_and(|grain| {
            layered_grain::requires_iir(grain) && !self.grain_iir_available(grain)
        }) {
            // Reject unsupported rendering before changing cache state or
            // encoding work. The narrow FIR and legacy grain paths need no IIR.
            return Err(OutputError::UnsupportedGrainIir);
        }
        let n_pixels = channels / 3;
        let img_bytes = n_pixels as usize * 3 * 4;
        let grain_reference = self.grain_reference.map(|reference| {
            p.border_135.as_ref().map_or(reference, |border| {
                let [left, top, _, _] = border.content;
                reference.in_canvas([left, top], border.canvas[0])
            })
        });

        // Synthetic probes use this same device and compiled pipelines, but
        // never touch a photo's retained density or its publication ticket.
        // Keeping this decision on the invocation also permits nested probes
        // and overlapping photo renders without a shared enable/restore scope.
        let lookup = if options.isolate_photo_caches {
            NegativeLookup::Bypass
        } else {
            self.negative_cache.lock().unwrap().begin_prepared(
                p,
                options.source,
                grain_reference.as_ref(),
                img_bytes as u64,
            )
        };
        let (negative_hit, mut negative_publication) = match lookup {
            NegativeLookup::Bypass => (None, None),
            NegativeLookup::Hit(buffer) => (Some(buffer), None),
            NegativeLookup::Miss(publication) => (None, Some(publication)),
        };

        // Ping-pong image buffers (each holds H*W*3 f32 values).
        let make_img_buf = |label: &'static str| {
            if let Some(tile) = tile {
                return tile.workspace.plane(&self.device, label, tile.eval);
            }
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: img_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let mappable = self
            .device
            .features()
            .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
        // A probe owns private planes for its entire lifetime. In particular,
        // it must not check out an idle photo pair even at identical geometry,
        // or evict that pair when the synthetic ramp has a different size.
        let (mut work_pair, work_generation) = if options.isolate_photo_caches || tile.is_some() {
            (None, None)
        } else {
            let (pair, generation) = self.checkout_work_images(img_bytes as u64, mappable);
            (pair, Some(generation))
        };

        // buf_a is the input/ping-pong buffer. The dominant per-frame cost was
        // the input upload: `queue.write_buffer` stages CPU→GPU through a slow
        // (~0.5 GB/s) blit on this unified-memory GPU. With
        // MAPPABLE_PRIMARY_BUFFERS we create buf_a already mapped (MAP_WRITE)
        // and memcpy the input straight into its (shared) memory — no staging.
        let input_f32 = match scene {
            crate::SceneInput::Host(image)
                if negative_hit.is_none() && !combined && !dark && tile.is_none() =>
            {
                Some(scalars_to_f32(
                    &single_layer
                        .map_or(image, |layer| layer.exposure.image)
                        .data,
                ))
            }
            _ => None,
        };
        let buf_a = if let Some(pair) = work_pair.as_ref() {
            let buf = pair.a.clone();
            // A reused buffer must be fully overwritten for each new image.
            if let Some(input) = input_f32.as_ref() {
                self.queue
                    .write_buffer(&buf, 0, bytemuck::cast_slice(input));
            }
            buf
        } else if tile.is_none() && mappable {
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("img_a"),
                size: img_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::MAP_WRITE,
                mapped_at_creation: true,
            });
            if let Some(input) = input_f32.as_ref() {
                let bytes = bytemuck::cast_slice(input);
                buf.slice(..bytes.len() as u64)
                    .get_mapped_range_mut()
                    .expect("mapped input buffer")
                    .copy_from_slice(bytes);
            }
            buf.unmap();
            buf
        } else {
            let buf = make_img_buf("img_a");
            if let Some(input) = input_f32.as_ref() {
                self.queue
                    .write_buffer(&buf, 0, bytemuck::cast_slice(input));
            }
            buf
        };

        // buf_b holds the final RGB. With MAPPABLE_PRIMARY_BUFFERS we add
        // MAP_READ so it can be mapped directly for a zero-copy readback,
        // skipping the slow Private→Shared blit on unified memory.
        let buf_b = if tile.is_some() {
            make_img_buf("img_b")
        } else if let Some(pair) = work_pair.as_ref() {
            pair.b.clone()
        } else {
            let mut usage = wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC;
            if mappable {
                usage |= wgpu::BufferUsages::MAP_READ;
            }
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("img_b"),
                size: img_bytes as u64,
                usage,
                mapped_at_creation: false,
            })
        };

        let mut scratch = ScratchPlanes {
            device: &self.device,
            tile,
            image_bytes: img_bytes as u64,
            buffers: work_pair
                .as_mut()
                .map_or_else(Vec::new, |pair| std::mem::take(&mut pair.scratch)),
        };
        let profile_table = |label, values: &[f64], sanitize| {
            self.profile_table(label, values, sanitize, tile, options.isolate_photo_caches)
        };
        // The hue payload already consists of f32 words.
        let mk_storage = |label: &'static str, bytes: &[u8]| {
            let create = || {
                self.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some(label),
                        contents: bytes,
                        usage: wgpu::BufferUsages::STORAGE,
                    })
            };
            if let Some(tile) = tile {
                tile.workspace.constant(label, create)
            } else {
                create()
            }
        };
        let mk_uniform = |label: &str, bytes: &[u8]| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytes,
                    usage: wgpu::BufferUsages::UNIFORM,
                })
        };
        let border_uniform = p.border_135.as_ref().map(|layout| {
            let mut layout = *layout;
            if let Some(tile) = tile {
                layout._pad0 = tile.eval.origin;
                layout.canvas = tile.eval.size;
            }
            mk_uniform("film_border_135", bytemuck::bytes_of(&layout))
        });
        let border_shader = |shader| {
            if tile.is_some() {
                tiled_shaders::border(shader)
            } else {
                shader
            }
        };
        let has_border = border_uniform.is_some();
        let print_border = has_border && !p.scan_film;
        let scan_border = has_border && p.scan_film;

        // ── Param structs ────────────────────────────────────────────────
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct DensityParams {
            width: u32,
            height: u32,
            k: u32,
            uniform_grid: u32,
            gamma_inv: [f32; 3],
            _pad: f32,
        }
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct PrintParams {
            width: u32,
            height: u32,
            n_wavelengths: u32,
            normalization_factor: f32,
            preflash: [f32; 3],
            negative_amount: f32,
            cyan_max: f32,
            cyan_coupling: f32,
            _pad: [f32; 2],
        }
        let has_enlarger_diffusion = p.enlarger_diffusion.is_some();
        let print_exposure_scale = p.print_exposure_scale as f32;
        let print_norm_for_shader = if has_enlarger_diffusion && print_exposure_scale != 0.0 {
            (print_normalization_factor / p.print_exposure_scale) as f32
        } else {
            print_normalization_factor as f32
        };
        let print_params = PrintParams {
            width,
            height,
            n_wavelengths: film_channel_density.len() as u32,
            normalization_factor: print_norm_for_shader,
            preflash: [preflash[0] as f32, preflash[1] as f32, preflash[2] as f32],
            negative_amount: p.negative_bleach.map_or(0.0, |b| b.amount),
            cyan_max: p.negative_bleach.map_or(1.0, |b| b.cyan_max),
            cyan_coupling: p.negative_bleach.map_or(1.0, |b| b.cyan_coupling),
            _pad: [0.0; 2],
        };
        let print_density_params = DensityParams {
            width,
            height,
            k: print_log_exposure.len() as u32,
            uniform_grid: if is_uniform(print_log_exposure) { 1 } else { 0 },
            gamma_inv: [(1.0 / print_gamma) as f32; 3],
            _pad: 0.0,
        };
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct ScanParams {
            width: u32,
            height: u32,
            n_wavelengths: u32,
            normalization: f32,
            col0: [f32; 4],
            col1: [f32; 4],
            col2: [f32; 4],
            bw: [f32; 4],
        }
        let s = scan_xyz_to_rgb;
        // B&W/slide luminance remap (m, q); z=1 enables it in the shader.
        // w=1 skips the shader's [0,1] clamp — required when the gamut
        // compression pass follows (it needs the out-of-gamut values).
        let skip_clamp = if unclamped_linear || p.gamut.is_some() || p.negative_hue.is_some() {
            1.0
        } else {
            0.0
        };
        let bw = match p.bw_xyz_remap {
            Some((m, q)) => [m as f32, q as f32, 1.0, skip_clamp],
            None => [1.0, 0.0, 0.0, skip_clamp],
        };
        let scan_wavelengths = if p.scan_film {
            film_channel_density.len()
        } else {
            print_channel_density.len()
        };
        let scan_params = ScanParams {
            width,
            height,
            n_wavelengths: scan_wavelengths as u32,
            normalization: scan_normalization as f32,
            col0: [
                s[0][0] as f32,
                s[1][0] as f32,
                s[2][0] as f32,
                if p.scan_film {
                    p.negative_bleach.map_or(0.0, |b| b.cyan_coupling)
                } else {
                    p.print_bleach_bypass
                },
            ],
            col1: [
                s[0][1] as f32,
                s[1][1] as f32,
                s[2][1] as f32,
                if p.scan_film {
                    p.negative_bleach.map_or(0.0, |b| b.amount)
                } else {
                    0.0
                },
            ],
            col2: [
                s[0][2] as f32,
                s[1][2] as f32,
                s[2][2] as f32,
                p.negative_bleach.map_or(1.0, |b| b.cyan_max),
            ],
            bw,
        };
        // ── Pre-compile pipelines (cached after first call) ──────────────
        // Each shader's bindings layout is fixed and known here.
        let density_pipe = self.cached_pipeline(
            border_135_shaders::DENSITY_CURVE,
            &[
                wgpu::BufferBindingType::Uniform,
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: false },
            ],
        );
        // ── Build bind groups (per dispatch, but no buffer creation) ─────
        let workgroup_size = 1024u32;
        let front_lut_size = match &p.front {
            crate::FrontPass::Hanatos2025 { tc_lut, .. } => tc_lut.size as u32,
            crate::FrontPass::Mallett2019 { .. } => 0,
        };

        let sum = combined.then(|| make_img_buf("multiple_exposure_sum"));
        let film_exposure = sum.as_ref().unwrap_or(&buf_b);
        // A completed density hit bypasses the entire front pass, including
        // its CPU conversions, LUT uploads, uniforms and bind groups.
        let filming_state = (negative_hit.is_none() && density_input.is_none()).then(|| {
            // Filming density curves — already normalized by caller.
            let film_log_exp_buf = profile_table("film_log_exp", film_log_exposure, false);
            let film_curves_buf = profile_table(
                "film_curves",
                film_density_curves_normalized.as_flattened(),
                true,
            );

            // Front pass (hanatos LUT lookup or mallett matmul). Both shaders
            // share this uniform layout; `lut_size` is hanatos-only (0 for
            // mallett, where the field is a pad).
            let front_matrix = single_layer.map_or(p.front.matrix(), |layer| &layer.front_matrix);
            let front_params = FrontUniform::new([width, height], front_lut_size, front_matrix);
            let front_params_buf =
                self.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("front_params"),
                        contents: bytemuck::bytes_of(&front_params),
                        usage: wgpu::BufferUsages::UNIFORM
                            | if combined {
                                wgpu::BufferUsages::COPY_DST
                            } else {
                                wgpu::BufferUsages::empty()
                            },
                    });

            let film_density_params = DensityParams {
                width,
                height,
                k: film_log_exposure.len() as u32,
                uniform_grid: if is_uniform(film_log_exposure) { 1 } else { 0 },
                gamma_inv: [(1.0 / film_gamma) as f32; 3],
                _pad: 0.0,
            };
            let film_density_params_buf =
                mk_uniform("film_dens_params", bytemuck::bytes_of(&film_density_params));

            // Front pass: hanatos (params + rgb_in + tc_lut + raw_out) or mallett
            // (params + rgb_in + raw_out). The tc_lut buffer rides along in the
            // tuple to outlive the encoder on the hanatos arm.
            let (front_pipe, bg_front, _front_tc_lut) = match &p.front {
                crate::FrontPass::Hanatos2025 { tc_lut, .. } => {
                    let tc_lut_buf = profile_table("tc_lut", &tc_lut.data, false);
                    let pipe = self.cached_border_pipeline(
                        shaders::HANATOS,
                        border_shader(shaders::HANATOS_BORDER),
                        &[
                            wgpu::BufferBindingType::Uniform,
                            wgpu::BufferBindingType::Storage { read_only: true },
                            wgpu::BufferBindingType::Storage { read_only: true },
                            wgpu::BufferBindingType::Storage { read_only: false },
                            wgpu::BufferBindingType::Uniform,
                        ],
                        has_border,
                    );
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("bg_hanatos"),
                        layout: &pipe.layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: front_params_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: buf_a.as_entire_binding(),
                            }, // rgb_in
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: tc_lut_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: buf_b.as_entire_binding(),
                            }, // raw_out
                            shaders::uniform_entry(border_uniform.as_ref(), &front_params_buf, 4),
                        ][..4 + usize::from(has_border)],
                    });
                    (pipe, bg, Some(tc_lut_buf))
                }
                crate::FrontPass::Mallett2019 { .. } => {
                    let pipe = self.cached_border_pipeline(
                        shaders::MALLETT,
                        border_shader(shaders::MALLETT_BORDER),
                        &[
                            wgpu::BufferBindingType::Uniform,
                            wgpu::BufferBindingType::Storage { read_only: true },
                            wgpu::BufferBindingType::Storage { read_only: false },
                            wgpu::BufferBindingType::Uniform,
                        ],
                        has_border,
                    );
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("bg_mallett"),
                        layout: &pipe.layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: front_params_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: buf_a.as_entire_binding(),
                            }, // rgb_in
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: buf_b.as_entire_binding(),
                            }, // raw_out
                            shaders::uniform_entry(border_uniform.as_ref(), &front_params_buf, 3),
                        ][..3 + usize::from(has_border)],
                    });
                    (pipe, bg, None)
                }
            };
            // After the front pass: log10 + density curve interp into normalized
            // film curves. The front pass outputs raw (not log_raw), so a small
            // log10 shader transforms buf_b in-place, then density_curve_interp
            // reads buf_b → buf_a.

            let bg_log10 = {
                let has_latent = p
                    .border_135
                    .as_ref()
                    .is_some_and(|b| b.leak_shape[2] > 0. || b.imprint_shape[2] > 0.);
                let pipe = self.cached_border_pipeline(
                    shaders::LOG_RAW,
                    border_shader(shaders::LATENT_LOG_RAW),
                    &[
                        wgpu::BufferBindingType::Uniform,
                        wgpu::BufferBindingType::Storage { read_only: false },
                        wgpu::BufferBindingType::Uniform,
                    ],
                    has_latent,
                );
                #[repr(C)]
                #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
                struct Log10Params {
                    // WGSL struct: `n: u32 + _pad: vec3<u32>`. vec3 has 16-byte alignment,
                    // so the struct is 32 bytes total. We pad on the Rust side accordingly.
                    n_pixels: u32,
                    _pad: [u32; 7],
                }
                let log10_params_buf = mk_uniform(
                    "log10_params",
                    bytemuck::bytes_of(&Log10Params {
                        n_pixels,
                        _pad: [0; 7],
                    }),
                );
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_log10"),
                    layout: &pipe.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: log10_params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: film_exposure.as_entire_binding(),
                        },
                        shaders::uniform_entry(border_uniform.as_ref(), &log10_params_buf, 2),
                    ][..2 + usize::from(has_latent)],
                });
                // Return both the buffer (to keep it alive) and the bind group.
                (pipe, bg, log10_params_buf)
            };

            let bg_density_film = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_density_film"),
                layout: &density_pipe.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: film_density_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: film_exposure.as_entire_binding(),
                    }, // log_raw
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: film_log_exp_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: film_curves_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: buf_a.as_entire_binding(),
                    }, // density_cmy
                ],
            });
            (
                DispatchJob {
                    _params_buf: front_params_buf,
                    pipeline: front_pipe,
                    bg: bg_front,
                },
                _front_tc_lut,
                bg_log10,
                bg_density_film,
            )
        });
        let mut negative_snapshot = negative_publication.as_ref().map(|_| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("completed_negative_snapshot"),
                size: img_bytes as u64,
                usage: wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        });
        // A cached (or about-to-be-published) negative doubles as the read-only
        // hue input. Without a snapshot, preserve buf_a by developing the
        // paper into a temporary plane. Both paths need just one film render.
        let saved_negative = negative_hit.as_ref().or(negative_snapshot.as_ref());
        let paper_plane = (p.negative_hue.is_some() && saved_negative.is_none())
            .then(|| make_img_buf("hue_paper_density"));
        let scan_density = paper_plane.as_ref().unwrap_or(&buf_a);
        let hue_state = p.negative_hue.map(|k| {
            let read = wgpu::BufferBindingType::Storage { read_only: true };
            let pipe = self.cached_pipeline(
                include_str!("../../emulora-shaders/wgsl/negative_hue.wgsl"),
                &[
                    wgpu::BufferBindingType::Uniform,
                    read,
                    wgpu::BufferBindingType::Storage { read_only: false },
                    read,
                    read,
                    read,
                ],
            );
            let mut gate = p
                .border_135
                .as_ref()
                .map_or([0, 0, canvas[0], canvas[1]], |b| b.content);
            if let Some(t) = tile {
                for axis in 0..2 {
                    let start = gate[axis].saturating_sub(t.eval.origin[axis]);
                    let end = (gate[axis] + gate[axis + 2]).saturating_sub(t.eval.origin[axis]);
                    gate[axis] = start;
                    gate[axis + 2] = end - start;
                }
            }
            let f4 = |v: [f32; 3]| [v[0].to_bits(), v[1].to_bits(), v[2].to_bits(), 0];
            let constants = [
                [width, height, u32::from(p.gamut.is_none()), 0],
                gate,
                f4(k.lo),
                f4(k.scale),
                f4(k.neutral),
                f4([k.light[0], k.light[1], 0.0]),
            ];
            let uniform = mk_uniform("negative_hue_params", bytemuck::cast_slice(&constants));
            let layers = mk_storage("negative_hue_layers", bytemuck::cast_slice(&k.layers));
            let map = mk_storage("negative_hue_map", bytemuck::cast_slice(&k.map));
            let gamut = mk_storage("negative_hue_gamut", bytemuck::cast_slice(&k.gamut));
            let buffers = [
                &uniform,
                saved_negative.unwrap_or(&buf_a),
                &buf_b,
                &layers,
                &map,
                &gamut,
            ];
            let entries: Vec<_> = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("negative_hue"),
                layout: &pipe.layout,
                entries: &entries,
            });
            (pipe, bg)
        });
        // ── Halation auxiliary buffers + bind groups (only if active) ────
        // Prepare only the current stage. The two ping-pong
        // buffers `buf_a` / `buf_b` are reused as blur input/mid; the new
        // `buf_c` and `buf_d` hold the scatter outputs and the halation
        // accumulator. None of this is touched when `p.halation` is `None`.
        let develop =
            filming_state.is_some() && !matches!(stage, TileStage::Peak | TileStage::CameraGrid);
        let mut halation = p.halation.filter(|_| develop);
        if (shared_halation.is_some() || matches!(stage, TileStage::HalationGrid(_)))
            && let Some(hp) = &mut halation
        {
            // Retain the full-resolution near scatter and stage ordering.
            hp.halation_n_bounces = 0;
            hp.halation_renormalize = false;
            if hp.scatter_amount == 0.0 {
                halation = None;
            }
        }
        let halation_state = halation.as_ref().map(|hp| {
            build_halation_state(
                &self.device,
                hp,
                width,
                height,
                &buf_a,
                &buf_b,
                self,
                &mut scratch,
            )
        });

        // ── Highlight boost state ────────────────────────────────────────
        // Runs on raw film exposure immediately after the front pass.
        let highlight_state = p
            .highlight_boost
            .as_ref()
            .filter(|_| filming_state.is_some())
            .map(|hp| {
                build_highlight_boost_state(
                    &self.device,
                    hp,
                    n_pixels,
                    &buf_b,
                    self,
                    tile.and_then(|t| t.peak),
                )
            });

        // ── Camera diffusion filter state ────────────────────────────────
        // Applied on the raw film exposure (buf_b) right after hanatos and
        // before halation, matching the CPU filming order. Owns its own
        // downsampled scratch buffers.
        let camera_field = tile.and_then(|t| t.camera_field.zip(Some(t)));
        let diffusion_state = p
            .diffusion
            .as_ref()
            .filter(|_| develop && camera_field.is_none())
            .map(|plan| {
                build_diffusion_state(&self.device, plan, width, height, &buf_b, self, tile)
            });

        let camera_lens_blur_state = p.camera_lens_blur_px.filter(|_| develop).and_then(|sigma| {
            (sigma > 0.0).then(|| {
                build_simple_blur_state(
                    &self.device,
                    sigma,
                    width,
                    height,
                    &buf_b,
                    &buf_a,
                    "camera_lens",
                    self,
                    tile,
                )
            })
        });

        // A host can opt into the retained cooperative boundaries. Ordinary
        // renders keep one command buffer, with no intermediate queue waits.
        options.check_cancelled()?;
        let cooperative = options.submission_policy == FilmSubmissionPolicy::CooperativeStages
            && options.cancellation.is_some();
        let detailed = cooperative && tile.is_none() && n_pixels > 2048 * 2048;
        let mut stage_wait_ms = 0.0;
        let checkpoint = |encoder: &mut wgpu::CommandEncoder| -> Result<f32, OutputError> {
            options.check_cancelled()?;
            let start = std::time::Instant::now();
            let completed = std::mem::replace(
                encoder,
                self.device.create_command_encoder(&Default::default()),
            );
            let submitted = self.submit_with_options([completed.finish()], options)?;
            self.device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submitted),
                    timeout: None,
                })
                .map_err(|_| OutputError::GpuFailure)?;
            Ok(start.elapsed().as_secs_f32() * 1000.0)
        };
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let dispatch = |encoder: &mut wgpu::CommandEncoder,
                        pipe: &wgpu::ComputePipeline,
                        bg: &wgpu::BindGroup,
                        n: u32| {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(n.div_ceil(workgroup_size), 1, 1);
        };

        // 1. Front pass (hanatos or mallett): buf_a (rgb in) → buf_b (raw)
        if let Some(density) = density_input {
            density.read(self, &mut encoder, (&buf_a, tile.unwrap().eval));
        } else if let Some(snapshot) = negative_hit.as_ref() {
            // Published snapshots are immutable and separate from every work
            // pair. Downstream printing is free to overwrite this private copy.
            encoder.copy_buffer_to_buffer(snapshot, 0, &buf_a, 0, img_bytes as u64);
        } else {
            // Whole-frame border shaders address compact input; tile shaders
            // instead index the padded evaluation plane in canvas coordinates.
            if let Some(tile) = tile {
                tiled::upload_source(self, &mut encoder, &buf_a, p, tile.eval)?;
            } else if let crate::SceneInput::Resident(source) = scene {
                let [w, h] = source.dimensions();
                source.copy_ranges(
                    &mut encoder,
                    &buf_a,
                    [(0, 0, u64::from(w) * u64::from(h) * 12)],
                );
            }
            let (front, _tc_lut, bg_log10, bg_density_film) =
                filming_state.as_ref().expect("uncached filming state");
            if stage == TileStage::Peak {
                dispatch(&mut encoder, &front.pipeline.pipeline, &front.bg, n_pixels);
                let state = highlight_state.as_ref().expect("tiled highlight reduction");
                state.encode_reductions(&mut encoder);
                return self.finish_tiled_stage(
                    encoder,
                    options,
                    FilmOutput {
                        buffer: state.final_max(),
                        width: 1,
                        height: 1,
                        cctf_encoding: false,
                    },
                    (consume, finish),
                );
            }
            if stage == TileStage::CameraGrid {
                dispatch(&mut encoder, &front.pipeline.pipeline, &front.bg, n_pixels);
                if let Some(hs) = highlight_state.as_ref() {
                    hs.encode_passes(&mut encoder);
                }
                let factor = p.diffusion.as_ref().unwrap().d;
                let (grid, [width, height]) = self.encode_diffusion_grid(
                    &mut encoder,
                    &buf_b,
                    tile.unwrap(),
                    region.unwrap(),
                    factor,
                );
                return self.finish_tiled_stage(
                    encoder,
                    options,
                    FilmOutput {
                        buffer: &grid,
                        width,
                        height,
                        cctf_encoding: false,
                    },
                    (consume, finish),
                );
            }
            let encode_linear_exposure = |encoder: &mut wgpu::CommandEncoder, wait_ms: &mut f32| {
                dispatch(encoder, &front.pipeline.pipeline, &front.bg, n_pixels);
                // Camera/film optics stay on linear raw, in the original order.
                if let Some(hs) = highlight_state.as_ref() {
                    hs.encode_passes(encoder);
                }
                if let Some((field, tile)) = camera_field {
                    field.encode(self, encoder, tile, &buf_b, "camera_diffusion_field");
                } else if let Some(ds) = diffusion_state.as_ref() {
                    ds.encode_passes(encoder);
                }
                let wg_xy = (width.div_ceil(16), height.div_ceil(16));
                if let Some(bs) = camera_lens_blur_state.as_ref() {
                    bs.encode_passes(encoder, wg_xy, &buf_b);
                }
                if let Some(hs) = halation_state.as_ref() {
                    hs.encode_passes(encoder, n_pixels, workgroup_size, wg_xy, &mut |encoder| {
                        if detailed {
                            *wait_ms += checkpoint(encoder)?;
                            options.check_cancelled()?;
                        }
                        Ok(())
                    })?;
                }
                if let Some(field) = shared_halation {
                    let origin = tile.map_or([0, 0], |t| t.eval.origin);
                    field.encode(self, encoder, [width, height], origin, &buf_b);
                }
                if detailed {
                    *wait_ms += checkpoint(encoder)?;
                    options.check_cancelled()?;
                }
                Ok::<(), OutputError>(())
            };

            if dark {
                encoder.clear_buffer(&buf_b, 0, None);
            } else if let Some(sum) = sum.as_ref() {
                let accumulation = self.exposure_accumulation_pipeline();
                for (index, layer) in active_layers.enumerate() {
                    // Submit the common two-layer case together, and cap
                    // staging at two input planes for longer stacks.
                    if index != 0 && index.is_multiple_of(2) {
                        stage_wait_ms += checkpoint(&mut encoder)?;
                    }
                    options.check_cancelled()?;
                    let uniform =
                        FrontUniform::new([width, height], front_lut_size, &layer.front_matrix);
                    self.stage_exposure_layer(
                        &mut encoder,
                        layer.exposure.image,
                        &uniform,
                        &buf_a,
                        &front._params_buf,
                    );
                    encode_linear_exposure(&mut encoder, &mut stage_wait_ms)?;
                    let accumulate = self.exposure_accumulation(
                        &accumulation,
                        &buf_b,
                        sum,
                        n_pixels,
                        layer.exposure.weight,
                        index == 0,
                    );
                    dispatch(
                        &mut encoder,
                        &accumulate.pipeline.pipeline,
                        &accumulate.bg,
                        n_pixels,
                    );
                }
            } else {
                encode_linear_exposure(&mut encoder, &mut stage_wait_ms)?;
            }
            drop(halation_state);
            if let TileStage::HalationGrid(stride) = stage {
                let (grid, [width, height]) = self.encode_diffusion_grid(
                    &mut encoder,
                    &buf_b,
                    tile.unwrap(),
                    region.unwrap(),
                    stride,
                );
                return self.finish_tiled_stage(
                    encoder,
                    options,
                    FilmOutput {
                        buffer: &grid,
                        width,
                        height,
                        cctf_encoding: false,
                    },
                    (consume, finish),
                );
            }
            // ── DIR couplers state ────────────────────────────────────────────
            // Allocated lazily when the DIR stage is active. Reads buf_a
            // (density_cmy from film density curve) and the log exposure,
            // produces a corrected buf_a via re-interpolation of
            // `density_curves_0` against `log_raw - correction`. Uses three
            // owned scratch buffers (correction, mid, accumulator). buf_a is
            // reused as blur mid since density_cmy is no longer needed once
            // the matmul has consumed it (the final density_curve_interp
            // overwrites buf_a anyway).
            let dir_state = p
                .dir_couplers
                .as_ref()
                .filter(|_| negative_hit.is_none())
                .map(|dp| {
                    build_dir_state(
                        &self.device,
                        dp,
                        width,
                        height,
                        &buf_a,
                        film_exposure,
                        self,
                        &mut scratch,
                        options.isolate_photo_caches,
                    )
                });
            // 2. Convert the combined film exposure in place to log10.
            let (log10_pipe, log10_bg, _keepalive) = bg_log10;
            dispatch(&mut encoder, &log10_pipe.pipeline, log10_bg, n_pixels);
            // 3. Evaluate the film curve into buf_a (density_cmy).
            dispatch(
                &mut encoder,
                &density_pipe.pipeline,
                bg_density_film,
                n_pixels,
            );
            // 3b. DIR corrects log exposure and re-interpolates density into buf_a.
            if let Some(ds) = dir_state {
                let wg_xy = (width.div_ceil(16), height.div_ceil(16));
                ds.encode_passes(
                    &mut encoder,
                    n_pixels,
                    workgroup_size,
                    wg_xy,
                    &mut |encoder| {
                        if detailed {
                            stage_wait_ms += checkpoint(encoder)?;
                            options.check_cancelled()?;
                        }
                        Ok(())
                    },
                )?;
            }
            if detailed {
                stage_wait_ms += checkpoint(&mut encoder)?;
                options.check_cancelled()?;
            }
            if stage == TileStage::Density {
                let cropped = region
                    .map(|r| {
                        self.encode_display_region_in_workspace(
                            &mut encoder,
                            &buf_a,
                            [width, height],
                            r,
                            tile.map(|t| t.workspace),
                            false,
                        )
                    })
                    .transpose()?;
                let (width, height) = region.map_or((width, height), |r| (r.width, r.height));
                return self.finish_tiled_stage(
                    encoder,
                    options,
                    FilmOutput {
                        buffer: cropped.as_ref().unwrap_or(&buf_a),
                        width,
                        height,
                        cctf_encoding: false,
                    },
                    (consume, finish),
                );
            }
            // ── Grain state ──────────────────────────────────────────────────
            // Applied in place on buf_a (density_cmy) after DIR couplers,
            // before print_spectral. Optionally followed by a Gaussian
            // post-blur (uses buf_b as mid, since log_raw_corrected in buf_b
            // is no longer needed after DIR's final density_curve_0).
            let grain_state = p
                .grain
                .as_ref()
                .filter(|_| negative_hit.is_none())
                .map(|gp| {
                    build_grain_state(
                        &self.device,
                        gp,
                        width,
                        height,
                        &buf_a,
                        &buf_b,
                        self,
                        grain_reference.unwrap_or_default(),
                        tile_coordinates.as_ref(),
                        &mut scratch,
                    )
                });
            // 3c. Grain (in-place on buf_a, optional post-blur via buf_b mid).
            if let Some(gs) = grain_state {
                let wg_xy = (width.div_ceil(16), height.div_ceil(16));
                gs.encode_passes(&mut encoder, n_pixels, workgroup_size, wg_xy);
            }
        }
        options.check_cancelled()?;
        if let Some(snapshot) = negative_snapshot.as_ref() {
            // Capture the physical negative after DIR/grain, before any paper
            // or scan stage can overwrite buf_a. Publish only after the GPU
            // has completed the snapshot's copy.
            encoder.copy_buffer_to_buffer(&buf_a, 0, snapshot, 0, img_bytes as u64);
        }
        if cooperative && tile.is_none() && negative_hit.is_none() {
            // Detailed rendering already completed density above. Without
            // grain or a snapshot copy, the encoder contains no new work.
            if !detailed || p.grain.is_some() || negative_snapshot.is_some() {
                stage_wait_ms += checkpoint(&mut encoder)?;
            }
            // A completed negative is valid independently of later output or
            // cancellation. The cache still checks its generation, latest
            // ticket and budget. Consume both handles even if it rejects the
            // publication, so final output cannot resurrect an invalidation.
            if let (Some(publication), Some(snapshot)) =
                (negative_publication.take(), negative_snapshot.take())
            {
                self.negative_cache.lock().unwrap().publish(
                    publication,
                    snapshot,
                    img_bytes as u64,
                );
            }
            options.check_cancelled()?;
        }
        // Whole-chain rendering keeps its snapshot private until final output
        // succeeds. Neither policy publishes an incomplete negative or frame.
        // ── Unsharp mask state ───────────────────────────────────────────
        // Last pass before readback. Blurs buf_b → buf_c (via buf_a mid),
        // then combines: buf_b_out = (1+amount)*buf_b - amount*buf_c.
        // Since the combine writes back to buf_b in-place we need to
        // route via a temporary buffer to satisfy wgpu aliasing rules.
        let unsharp_state = p
            .unsharp
            .as_ref()
            .filter(|_| stage == TileStage::Output)
            .map(|up| {
                build_unsharp_state(
                    &self.device,
                    up,
                    width,
                    height,
                    &buf_a,
                    &buf_b,
                    self,
                    &mut scratch,
                )
            });

        // ── Output gamut compression state ───────────────────────────────
        // Single per-pixel dispatch in place on buf_b, after glare and
        // before unsharp (the CPU scanning order). The C_max table is
        // baked once at pipeline construction; only the upload happens here.
        let gamut_state = p
            .gamut
            .as_ref()
            .map(|gp| build_gamut_state(&self.device, gp, space, &buf_b, n_pixels, self));

        // ── Glare state ──────────────────────────────────────────────────
        // Applied in place on buf_b (the scan_spectral output) just before
        // readback. Generates per-pixel lognormal noise into a scratch
        // buffer, optionally blurs it, then adds `g * rgb_offset[c]` to
        // the image. Uses buf_a (free after scan_spectral consumed
        // density_cmy) and one fresh scratch buffer.
        let glare_state = p
            .glare
            .as_ref()
            .filter(|_| stage == TileStage::Output)
            .map(|gp| {
                build_glare_state(
                    &self.device,
                    gp,
                    width,
                    height,
                    &buf_a,
                    &buf_b,
                    self,
                    tile,
                    tile_coordinates.as_ref(),
                )
            });

        let scanner_lens_blur_state = p
            .scanner_lens_blur_px
            .filter(|_| stage == TileStage::Output)
            .and_then(|sigma| {
                (sigma > 0.0).then(|| {
                    build_simple_blur_state(
                        &self.device,
                        sigma,
                        width,
                        height,
                        &buf_b,
                        &buf_a,
                        "scanner_lens",
                        self,
                        tile,
                    )
                })
            });

        let enlarger_log_to_linear_state = p.enlarger_diffusion.as_ref().map(|_| {
            build_log_to_linear_state(&self.device, n_pixels, print_exposure_scale, &buf_b, self)
        });
        let enlarger_field = tile.and_then(|t| t.enlarger_field.zip(Some(t)));
        let enlarger_diffusion_state = p
            .enlarger_diffusion
            .as_ref()
            .filter(|_| stage == TileStage::Output && enlarger_field.is_none())
            .map(|plan| {
                build_diffusion_state(&self.device, plan, width, height, &buf_b, self, tile)
            });
        let enlarger_linear_to_log_state = p
            .enlarger_diffusion
            .as_ref()
            .map(|_| build_linear_to_log_state(&self.device, n_pixels, &buf_b, self));
        // Hold the texture lease through submission, not through GPU completion.
        // A concurrent or re-entrant consumer can use the analytic path while
        // the lease is held. Queue order protects submitted samples from rebakes.
        let mut lut = (options.interactive_lut
            && !options.isolate_photo_caches
            && tile.is_none()
            && stage == TileStage::Output
            && p.enlarger_diffusion.is_none()
            && p.border_135.is_none()
            && p.negative_hue.is_none()
            && film_channel_density.len() <= 128
            && (1..=emulora_math::spectral::CMF_X.len().min(128)).contains(&scan_wavelengths))
        .then(|| self.post_negative_lut.try_lock().ok())
        .flatten();
        let mut lut_publication = None;
        if let Some(lease) = lut.as_mut() {
            let cache = lease
                .get_or_insert_with(|| post_negative_lut::CachedPostNegativeLut::new(&self.device));
            let (lo, hi) = post_negative_lut::domain(p);
            let params = post_negative_lut::BakeParams {
                counts: [
                    if p.scan_film {
                        0
                    } else {
                        print_params.n_wavelengths
                    },
                    scan_params.n_wavelengths,
                    print_density_params.k,
                    print_density_params.uniform_grid,
                ],
                lo,
                span: std::array::from_fn(|i| hi[i] - lo[i]),
                print_flash_norm: [
                    preflash[0] as f32,
                    preflash[1] as f32,
                    preflash[2] as f32,
                    print_params.normalization_factor,
                ],
                print_bleach_gamma: [
                    print_params.negative_amount,
                    print_params.cyan_max,
                    print_params.cyan_coupling,
                    print_density_params.gamma_inv[0],
                ],
                scan_col0: scan_params.col0,
                scan_col1: scan_params.col1,
                scan_col2: scan_params.col2,
                scan_bw: scan_params.bw,
                scan_norm: [scan_params.normalization, 0.0, 0.0, 0.0],
            };
            lut_publication = cache.encode(
                self,
                &mut encoder,
                p,
                params,
                hi,
                &buf_a,
                &buf_b,
                n_pixels,
                space == emulora_math::colorspace::RgbColorSpace::Aces2065,
            );
        } else {
            // ── Pre-compute every static GPU-side buffer ─────────────────────
            let spectra = |cd_label, bd_label, cd, bd| {
                self.spectral_tables(
                    cd_label,
                    bd_label,
                    cd,
                    bd,
                    tile,
                    options.isolate_photo_caches,
                )
            };
            let (film_cd_buf, film_bd_buf) = spectra(
                "film_cd",
                "film_bd",
                film_channel_density,
                film_base_density,
            );
            let print_illu_buf = profile_table("print_illu", print_illuminant, false);
            let print_sens_buf =
                profile_table("print_sens", print_sensitivity.as_flattened(), true);
            let print_log_exp_buf = profile_table("print_log_exp", print_log_exposure, false);
            let print_curves_buf =
                profile_table("print_curves", print_density_curves.as_flattened(), true);

            let (scan_cd_buf, scan_bd_buf) = if p.scan_film {
                (film_cd_buf.clone(), film_bd_buf.clone())
            } else {
                spectra(
                    "scan_cd",
                    "scan_bd",
                    print_channel_density,
                    print_base_density,
                )
            };
            let view_illu_buf = profile_table("view_illu", viewing_illuminant, false);
            let cmf = |label, values: &[f32]| {
                self.constant_storage(
                    label,
                    &[bytemuck::cast_slice(values)],
                    tile,
                    options.isolate_photo_caches,
                    || values.to_vec(),
                )
            };
            let cmf_x_buf = cmf("cmf_x", &emulora_math::spectral::CMF_X);
            let cmf_y_buf = cmf("cmf_y", &emulora_math::spectral::CMF_Y);
            let cmf_z_buf = cmf("cmf_z", &emulora_math::spectral::CMF_Z);

            let print_params_buf = mk_uniform("print_params", bytemuck::bytes_of(&print_params));

            let print_density_params_buf = mk_uniform(
                "print_dens_params",
                bytemuck::bytes_of(&print_density_params),
            );

            let scan_params_buf = mk_uniform("scan_params", bytemuck::bytes_of(&scan_params));

            let print_pipe = self.cached_border_pipeline(
                shaders::PRINT,
                border_shader(shaders::PRINT_BORDER),
                &[
                    wgpu::BufferBindingType::Uniform,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    wgpu::BufferBindingType::Storage { read_only: true },
                    wgpu::BufferBindingType::Storage { read_only: true },
                    wgpu::BufferBindingType::Storage { read_only: true },
                    wgpu::BufferBindingType::Storage { read_only: true },
                    wgpu::BufferBindingType::Storage { read_only: false },
                    wgpu::BufferBindingType::Uniform,
                ],
                print_border,
            );
            let scan_pipe = self.cached_border_pipeline(
                shaders::SCAN,
                border_shader(shaders::SCAN_BORDER),
                &[
                    wgpu::BufferBindingType::Uniform,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    wgpu::BufferBindingType::Storage { read_only: true },
                    wgpu::BufferBindingType::Storage { read_only: true },
                    wgpu::BufferBindingType::Storage { read_only: true },
                    wgpu::BufferBindingType::Storage { read_only: true },
                    wgpu::BufferBindingType::Storage { read_only: true },
                    wgpu::BufferBindingType::Storage { read_only: true },
                    wgpu::BufferBindingType::Storage { read_only: false },
                    wgpu::BufferBindingType::Uniform,
                ],
                scan_border,
            );

            let bg_print = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_print"),
                layout: &print_pipe.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: print_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buf_a.as_entire_binding(),
                    }, // density_cmy
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: film_cd_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: film_bd_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: print_illu_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: print_sens_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: buf_b.as_entire_binding(),
                    }, // log_raw_print
                    shaders::uniform_entry(border_uniform.as_ref(), &print_params_buf, 7),
                ][..7 + usize::from(print_border)],
            });
            let bg_density_print = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_density_print"),
                layout: &density_pipe.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: print_density_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buf_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: print_log_exp_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: print_curves_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: scan_density.as_entire_binding(),
                    },
                ],
            });
            let bg_scan = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_scan"),
                layout: &scan_pipe.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: scan_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: scan_density.as_entire_binding(),
                    }, // density_print
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: scan_cd_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: scan_bd_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: view_illu_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: cmf_x_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: cmf_y_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: cmf_z_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: buf_b.as_entire_binding(),
                    }, // final rgb
                    shaders::uniform_entry(border_uniform.as_ref(), &scan_params_buf, 9),
                ][..9 + usize::from(scan_border)],
            });

            // 4 + 5. Printing: print_spectral (buf_a → buf_b) then the print
            //     density curve (buf_b → buf_a). Skipped for scan_film — the
            //     scan pass consumes the film density already in buf_a.
            if !p.scan_film {
                // 4. Print spectral: buf_a → buf_b (log_raw_print)
                dispatch(&mut encoder, &print_pipe.pipeline, &bg_print, n_pixels);
                if let (Some(l2l), Some(l2g)) = (
                    enlarger_log_to_linear_state.as_ref(),
                    enlarger_linear_to_log_state.as_ref(),
                ) {
                    l2l.encode_passes(&mut encoder, n_pixels);
                    if stage == TileStage::EnlargerGrid {
                        let factor = p.enlarger_diffusion.as_ref().unwrap().d;
                        let (grid, [width, height]) = self.encode_diffusion_grid(
                            &mut encoder,
                            &buf_b,
                            tile.unwrap(),
                            region.unwrap(),
                            factor,
                        );
                        return self.finish_tiled_stage(
                            encoder,
                            options,
                            FilmOutput {
                                buffer: &grid,
                                width,
                                height,
                                cctf_encoding: false,
                            },
                            (consume, finish),
                        );
                    }
                    if let Some((field, tile)) = enlarger_field {
                        field.encode(self, &mut encoder, tile, &buf_b, "enlarger_diffusion_field");
                    } else if let Some(ds) = enlarger_diffusion_state.as_ref() {
                        ds.encode_passes(&mut encoder);
                    }
                    l2g.encode_passes(&mut encoder, n_pixels);
                }
                // 5. Density curve (print, raw curves): buf_b → buf_a (density_print)
                dispatch(
                    &mut encoder,
                    &density_pipe.pipeline,
                    &bg_density_print,
                    n_pixels,
                );
            }
            // 6. Scan spectral: buf_a → buf_b (final rgb, clamped, NOT sRGB-encoded)
            dispatch(&mut encoder, &scan_pipe.pipeline, &bg_scan, n_pixels);
        }
        if let Some((pipe, bg)) = &hue_state {
            dispatch(&mut encoder, &pipe.pipeline, bg, n_pixels);
        }
        // 6b. Glare (in place on buf_b).
        if let Some(gs) = glare_state.as_ref() {
            let wg_xy = (width.div_ceil(16), height.div_ceil(16));
            gs.encode_passes(&mut encoder, n_pixels, workgroup_size, wg_xy);
        }
        // 6c. Output gamut compression (in place on buf_b) — after glare,
        //     before unsharp, mirroring the CPU scanning order.
        if let Some(gs) = gamut_state.as_ref() {
            gs.encode_passes(&mut encoder, n_pixels, workgroup_size);
        }
        // 6d. Scanner lens blur — after glare/gamut, before unsharp.
        if let Some(bs) = scanner_lens_blur_state.as_ref() {
            let wg_xy = (width.div_ceil(16), height.div_ceil(16));
            bs.encode_passes(&mut encoder, wg_xy, &buf_b);
        }
        // 6d. Unsharp mask — last in-flight pass. Writes the final image
        //     back to buf_b so the readback path below is unchanged.
        if let Some(us) = unsharp_state.as_ref() {
            let wg_xy = (width.div_ceil(16), height.div_ceil(16));
            us.encode_passes(
                &mut encoder,
                n_pixels,
                workgroup_size,
                wg_xy,
                &buf_b,
                img_bytes as u64,
            );
        }
        // 6e. Final clamp + optional transfer. This mirrors
        // Pipeline::apply_post_scan so the resident WGSL path can return
        // display-ready pixels without a CPU full-frame post pass.
        if !unclamped_linear {
            build_post_scan_state(&self.device, n_pixels, transfer, &buf_b, self)
                .encode_passes(&mut encoder, n_pixels);
        }

        // Region extraction is strictly downstream of the complete physical
        // result. Consumers record copies/compute on this same encoder.
        let region_output = region
            .map(|region| {
                self.encode_display_region_in_workspace(
                    &mut encoder,
                    &buf_b,
                    [width, height],
                    region,
                    tile.map(|t| t.workspace),
                    unclamped_linear,
                )
            })
            .transpose()?;
        let (width, height) = region.map_or((width, height), |r| (r.width, r.height));
        options.check_cancelled()?;
        let encoded = consume(
            &self.device,
            &mut encoder,
            FilmOutput {
                buffer: region_output.as_ref().unwrap_or(&buf_b),
                width,
                height,
                cctf_encoding: p.output_cctf_encoding,
            },
        )?;
        options.check_cancelled()?;
        let cpu_setup_ms = t_start.elapsed().as_secs_f32() * 1000.0 - stage_wait_ms;
        let submitted = self.submit_with_options(Some(encoder.finish()), options)?;
        if let Some(mut lease) = lut {
            use std::sync::atomic::Ordering::Relaxed;
            if let Some(key) = lut_publication {
                lease.as_mut().unwrap().publish(key);
                self.lut_bakes.fetch_add(1, Relaxed);
            }
            self.lut_applies.fetch_add(1, Relaxed);
        }
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submitted),
                timeout: None,
            })
            .map_err(|_| OutputError::GpuFailure)?;
        let gpu_wait_ms = t_start.elapsed().as_secs_f32() * 1000.0 - cpu_setup_ms;
        options.check_cancelled()?;
        let out = finish(encoded)?;
        // This is the request's final cancellation/commit boundary. Later
        // cancellation does not retroactively invalidate a successful result.
        options.check_cancelled()?;
        if let (Some(publication), Some(snapshot)) = (negative_publication, negative_snapshot) {
            self.negative_cache
                .lock()
                .unwrap()
                .publish(publication, snapshot, img_bytes as u64);
        }
        // GPU consumers and any requested readback have finished before reuse.
        if let Some(generation) = work_generation {
            self.release_work_images(
                WorkImages {
                    a: buf_a,
                    b: buf_b,
                    scratch: scratch.buffers,
                },
                generation,
                mappable,
            );
        }
        tracing::debug!(
            cpu_setup_ms = format!("{cpu_setup_ms:.1}"),
            gpu_wait_ms = format!("{gpu_wait_ms:.1}"),
            readback_ms = format!(
                "{:.1}",
                t_start.elapsed().as_secs_f32() * 1000.0 - cpu_setup_ms - gpu_wait_ms
            ),
            "film chain timings"
        );
        Ok(out)
    }

    /// Get-or-compile a pipeline by shader source + binding layout. Cached by
    /// shader source pointer.
    fn cached_pipeline(
        &self,
        shader_source: &'static str,
        binding_types: &[wgpu::BufferBindingType],
    ) -> CachedPipelineRef {
        let mut cache = self.pipeline_cache.lock().unwrap();
        let key = shader_source.as_ptr() as usize;
        let cached = cache.entry(key).or_insert_with(|| {
            let entries: Vec<wgpu::BindGroupLayoutEntry> = binding_types
                .iter()
                .enumerate()
                .map(|(i, &ty)| wgpu::BindGroupLayoutEntry {
                    binding: i as u32,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect();
            let shader = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("compute_shader"),
                    source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(shader_source)),
                });
            let bind_group_layout =
                self.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("compute_layout"),
                        entries: &entries,
                    });
            let pipeline_layout =
                self.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("compute_pipeline_layout"),
                        bind_group_layouts: &[Some(&bind_group_layout)],
                        immediate_size: 0,
                    });
            let pipeline = self
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("compute_pipeline"),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                });
            CachedPipeline {
                bind_group_layout,
                pipeline,
            }
        });
        CachedPipelineRef {
            pipeline: cached.pipeline.clone(),
            layout: cached.bind_group_layout.clone(),
        }
    }

    fn cached_border_pipeline(
        &self,
        standard: &'static str,
        bordered: &'static str,
        layout: &[wgpu::BufferBindingType],
        enabled: bool,
    ) -> CachedPipelineRef {
        if enabled {
            self.cached_pipeline(bordered, layout)
        } else {
            self.cached_pipeline(standard, &layout[..layout.len() - 1])
        }
    }
}

#[cfg(feature = "wgpu-backend")]
#[derive(Clone)]
struct CachedPipelineRef {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

#[cfg(feature = "wgpu-backend")]
struct GpuBuffer {
    data: Vec<u8>,
    binding_type: wgpu::BufferBindingType,
    usage: wgpu::BufferUsages,
}

#[cfg(feature = "wgpu-backend")]
impl GpuBuffer {
    fn uniform(data: &[u8]) -> Self {
        Self {
            data: data.to_vec(),
            binding_type: wgpu::BufferBindingType::Uniform,
            usage: wgpu::BufferUsages::UNIFORM,
        }
    }
    fn storage_ro(data: &[u8]) -> Self {
        Self {
            data: data.to_vec(),
            binding_type: wgpu::BufferBindingType::Storage { read_only: true },
            usage: wgpu::BufferUsages::STORAGE,
        }
    }
    fn storage_rw(data: &[u8]) -> Self {
        Self {
            data: data.to_vec(),
            binding_type: wgpu::BufferBindingType::Storage { read_only: false },
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        }
    }
}

#[cfg(feature = "wgpu-backend")]
impl ComputeBackend for WgpuBackend {
    fn colorspace_convert(&self, img: &ImageBuf, matrix: &[[f32; 3]; 3]) -> ImageBuf {
        cpu_backend::CpuBackend.colorspace_convert(img, matrix)
    }
    fn cctf_encode_srgb(&self, img: &ImageBuf) -> ImageBuf {
        cpu_backend::CpuBackend.cctf_encode_srgb(img)
    }
    fn cctf_decode_srgb(&self, img: &ImageBuf) -> ImageBuf {
        cpu_backend::CpuBackend.cctf_decode_srgb(img)
    }
    fn gaussian_blur(&self, img: &ImageBuf, sigma: f32) -> ImageBuf {
        if sigma <= 0.0 {
            return img.clone();
        }
        // For very small sigmas the FIR overhead dominates; CPU path is fine.
        // For practical halation/glare sigmas (1-40 pixels) the GPU is much faster.
        self.gaussian_blur_gpu(img, sigma)
    }
    fn gaussian_blur_multi(&self, img: &ImageBuf, sigmas: &[f32]) -> Vec<ImageBuf> {
        if sigmas.is_empty() {
            return Vec::new();
        }
        self.gaussian_blur_multi_gpu(img, sigmas)
    }
    fn table_lookup(&self, img: &ImageBuf, table_x: &[f32], table_y: &[[f32; 3]]) -> ImageBuf {
        cpu_backend::CpuBackend.table_lookup(img, table_x, table_y)
    }
    fn lut3d_interp(&self, img: &ImageBuf, lut: &Lut3D) -> ImageBuf {
        cpu_backend::CpuBackend.lut3d_interp(img, lut)
    }

    fn scan_spectral(
        &self,
        density_cmy: &ImageBuf,
        channel_density: &[[f64; 3]],
        base_density: &[f64],
        illuminant: &[f64],
        normalization: f64,
        cat: &[[f64; 3]; 3],
        xyz_to_rgb: &[[f64; 3]; 3],
    ) -> ImageBuf {
        // GPU live-preview path collapses CAT and XYZ→RGB into a single
        // matrix — small precision drop acceptable for preview, matches
        // the same trade-off as `hanatos2025_rgb_to_raw`.
        let combined: [[f64; 3]; 3] = {
            let mut out = [[0.0f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    out[i][j] = xyz_to_rgb[i][0] * cat[0][j]
                        + xyz_to_rgb[i][1] * cat[1][j]
                        + xyz_to_rgb[i][2] * cat[2][j];
                }
            }
            out
        };
        let xyz_to_rgb = &combined;
        let n_wl = channel_density.len();
        let n_pixels = density_cmy.pixel_count() as u32;

        // Pack uniform params — mat3x3 in WGSL std140 is 3 columns of vec4.
        // GPU shaders are f32-only: cast precision-preserved inputs at the shader boundary.
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct Params {
            width: u32,
            height: u32,
            n_wavelengths: u32,
            normalization: f32,
            col0: [f32; 4],
            col1: [f32; 4],
            col2: [f32; 4],
            bw: [f32; 4],
        }

        let params = Params {
            width: density_cmy.width,
            height: density_cmy.height,
            n_wavelengths: n_wl as u32,
            normalization: normalization as f32,
            col0: [
                xyz_to_rgb[0][0] as f32,
                xyz_to_rgb[1][0] as f32,
                xyz_to_rgb[2][0] as f32,
                0.0,
            ],
            col1: [
                xyz_to_rgb[0][1] as f32,
                xyz_to_rgb[1][1] as f32,
                xyz_to_rgb[2][1] as f32,
                0.0,
            ],
            col2: [
                xyz_to_rgb[0][2] as f32,
                xyz_to_rgb[1][2] as f32,
                xyz_to_rgb[2][2] as f32,
                0.0,
            ],
            // Standalone scan path carries no B&W remap (the resident chain
            // is the only caller that sets it). Identity / disabled.
            // w=1: skip the shader clamp — the per-stage CPU callers
            // (glare, gamut compression, blur/unsharp) expect the
            // unclamped scan RGB, exactly like `scan_spectral_cpu` returns;
            // the final encode+clip happens at the end of the scanning stage.
            bw: [1.0, 0.0, 0.0, 1.0],
        };

        // GPU shaders are f32-only — narrow f64 inputs at the shader boundary.
        // Metal's compiler runs fast-math (no-NaN assumption), so we sanitize CPU-side:
        // any wavelength with a NaN input has its `base_density` bumped to +1000 so
        // `pow(10, -d) ≈ 0`, zeroing that wavelength's contribution exactly the same
        // way Python's `density_to_light` zeros NaN-bearing wavelengths.
        let (cd_flat, mut bd) = sanitize_spectral_inputs(channel_density, base_density, n_wl);
        let illu_f32: Vec<f32> = illuminant.iter().map(|&v| v as f32).collect();
        bd.resize(n_wl, 0.0);
        let input_f32 = scalars_to_f32(&density_cmy.data);
        let output_bytes = vec![0u8; n_pixels as usize * 3 * 4];

        let result = self.dispatch_compute(
            border_135_shaders::SCAN,
            &[
                GpuBuffer::uniform(bytemuck::bytes_of(&params)),
                GpuBuffer::storage_ro(bytemuck::cast_slice(&input_f32)),
                GpuBuffer::storage_ro(bytemuck::cast_slice(&cd_flat)),
                GpuBuffer::storage_ro(bytemuck::cast_slice(&bd)),
                GpuBuffer::storage_ro(bytemuck::cast_slice(&illu_f32)),
                GpuBuffer::storage_ro(bytemuck::cast_slice(&emulora_math::spectral::CMF_X)),
                GpuBuffer::storage_ro(bytemuck::cast_slice(&emulora_math::spectral::CMF_Y)),
                GpuBuffer::storage_ro(bytemuck::cast_slice(&emulora_math::spectral::CMF_Z)),
                GpuBuffer::storage_rw(&output_bytes),
            ],
            n_pixels,
            8, // output buffer index
        );

        ImageBuf::from_data(
            density_cmy.width,
            density_cmy.height,
            f32_to_scalars(result),
        )
    }

    fn print_spectral(
        &self,
        density_cmy: &ImageBuf,
        channel_density: &[[f64; 3]],
        base_density: &[f64],
        illuminant: &[f64],
        sensitivity: &[[f64; 3]],
        normalization_factor: f64,
        preflash: [f64; 3],
    ) -> ImageBuf {
        let n_wl = channel_density.len();
        let n_pixels = density_cmy.pixel_count() as u32;

        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct Params {
            width: u32,
            height: u32,
            n_wavelengths: u32,
            normalization_factor: f32,
            preflash: [f32; 3],
            negative_amount: f32,
            cyan_max: f32,
            cyan_coupling: f32,
            _pad: [f32; 2],
        }

        let params = Params {
            width: density_cmy.width,
            height: density_cmy.height,
            n_wavelengths: n_wl as u32,
            normalization_factor: normalization_factor as f32,
            preflash: [preflash[0] as f32, preflash[1] as f32, preflash[2] as f32],
            negative_amount: 0.0,
            cyan_max: 1.0,
            cyan_coupling: 1.0,
            _pad: [0.0; 2],
        };

        // GPU shaders are f32-only — narrow f64 inputs at the shader boundary.
        // See `sanitize_spectral_inputs` for the NaN-handling story (Metal fast-math).
        let (cd_flat, mut bd) = sanitize_spectral_inputs(channel_density, base_density, n_wl);
        let sens_flat: Vec<f32> = sensitivity
            .iter()
            .flat_map(|r| r.iter().map(|&v| if v.is_nan() { 0.0 } else { v as f32 }))
            .collect();
        bd.resize(n_wl, 0.0);
        let illu_f32: Vec<f32> = illuminant.iter().map(|&v| v as f32).collect();
        let input_f32 = scalars_to_f32(&density_cmy.data);
        let output_bytes = vec![0u8; n_pixels as usize * 3 * 4];

        let result = self.dispatch_compute(
            border_135_shaders::PRINT,
            &[
                GpuBuffer::uniform(bytemuck::bytes_of(&params)),
                GpuBuffer::storage_ro(bytemuck::cast_slice(&input_f32)),
                GpuBuffer::storage_ro(bytemuck::cast_slice(&cd_flat)),
                GpuBuffer::storage_ro(bytemuck::cast_slice(&bd)),
                GpuBuffer::storage_ro(bytemuck::cast_slice(&illu_f32)),
                GpuBuffer::storage_ro(bytemuck::cast_slice(&sens_flat)),
                GpuBuffer::storage_rw(&output_bytes),
            ],
            n_pixels,
            6, // output buffer index
        );

        ImageBuf::from_data(
            density_cmy.width,
            density_cmy.height,
            f32_to_scalars(result),
        )
    }

    fn hanatos2025_rgb_to_raw(
        &self,
        image: &ImageBuf,
        tc_lut: &emulora_math::spectral::TcLut,
        color_space: &str,
        ref_illuminant: &[f32],
        cat16: bool,
    ) -> ImageBuf {
        // GPU live-preview path collapses the two-step CAT02 adaptation
        // into a single matmul — small visible-spectrum precision drop
        // that's acceptable for preview. The CPU path keeps the two-step
        // for export bit-parity with Python.
        let rgb_to_adapted_xyz =
            emulora_math::spectral::build_rgb_to_adapted_xyz(color_space, ref_illuminant, cat16);
        let rgb_to_adapted_xyz = &rgb_to_adapted_xyz;
        let n_pixels = image.pixel_count() as u32;
        let lut_size = tc_lut.size as u32;

        // Pack uniform: mat3x3 in std140 = 3 vec4 columns. f32 only on GPU.
        // WGSL columns are read as columns of the matrix; storing row-major as
        // [col[0], col[1], col[2]] where col[j][i] = mat[i][j].
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct Params {
            width: u32,
            height: u32,
            lut_size: u32,
            _pad: u32,
            col0: [f32; 4],
            col1: [f32; 4],
            col2: [f32; 4],
        }

        let m = rgb_to_adapted_xyz;
        let params = Params {
            width: image.width,
            height: image.height,
            lut_size,
            _pad: 0,
            col0: [m[0][0] as f32, m[1][0] as f32, m[2][0] as f32, 0.0],
            col1: [m[0][1] as f32, m[1][1] as f32, m[2][1] as f32, 0.0],
            col2: [m[0][2] as f32, m[1][2] as f32, m[2][2] as f32, 0.0],
        };

        // TC LUT data is f64 on disk; narrow to f32 at the GPU boundary.
        let tc_lut_f32: Vec<f32> = tc_lut.data.iter().map(|&v| v as f32).collect();
        let input_f32 = scalars_to_f32(&image.data);
        let output_bytes = vec![0u8; n_pixels as usize * 3 * 4];

        let result = self.dispatch_compute(
            border_135_shaders::HANATOS,
            &[
                GpuBuffer::uniform(bytemuck::bytes_of(&params)),
                GpuBuffer::storage_ro(bytemuck::cast_slice(&input_f32)),
                GpuBuffer::storage_ro(bytemuck::cast_slice(&tc_lut_f32)),
                GpuBuffer::storage_rw(&output_bytes),
            ],
            n_pixels,
            3, // output buffer index
        );

        ImageBuf::from_data(image.width, image.height, f32_to_scalars(result))
    }

    fn density_curve_interp(
        &self,
        log_raw: &ImageBuf,
        log_exposure: &[f64],
        density_curves: &[[f64; 3]],
        gamma_factor: f64,
    ) -> ImageBuf {
        let n_pixels = log_raw.pixel_count() as u32;
        let k = log_exposure.len() as u32;

        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct Params {
            width: u32,
            height: u32,
            k: u32,
            uniform_grid: u32,
            gamma_inv: [f32; 3],
            _pad: f32,
        }
        // Detect uniformly-spaced log_exposure (typical case) to use the fast path.
        let uniform = is_uniform(log_exposure);
        let gamma_inv = if gamma_factor.abs() > 1e-12 {
            (1.0 / gamma_factor) as f32
        } else {
            1.0
        };
        let params = Params {
            width: log_raw.width,
            height: log_raw.height,
            k,
            uniform_grid: if uniform { 1 } else { 0 },
            gamma_inv: [gamma_inv; 3],
            _pad: 0.0,
        };

        let log_exp_f32: Vec<f32> = log_exposure.iter().map(|&v| v as f32).collect();
        let curves_f32: Vec<f32> = density_curves
            .iter()
            .flat_map(|r| r.iter().map(|&v| if v.is_nan() { 0.0 } else { v as f32 }))
            .collect();
        let input_f32 = scalars_to_f32(&log_raw.data);
        let output_bytes = vec![0u8; n_pixels as usize * 3 * 4];

        let result = self.dispatch_compute(
            border_135_shaders::DENSITY_CURVE,
            &[
                GpuBuffer::uniform(bytemuck::bytes_of(&params)),
                GpuBuffer::storage_ro(bytemuck::cast_slice(&input_f32)),
                GpuBuffer::storage_ro(bytemuck::cast_slice(&log_exp_f32)),
                GpuBuffer::storage_ro(bytemuck::cast_slice(&curves_f32)),
                GpuBuffer::storage_rw(&output_bytes),
            ],
            n_pixels,
            4, // output buffer index
        );

        ImageBuf::from_data(log_raw.width, log_raw.height, f32_to_scalars(result))
    }

    fn try_run_film_chain(&self, params: &crate::FilmChainParams<'_>) -> Option<ImageBuf> {
        Some(self.run_film_chain(params))
    }

    fn try_run_film_chain_with_options(
        &self,
        params: &crate::FilmChainParams<'_>,
        options: FilmRenderOptions<'_>,
    ) -> Result<Option<ImageBuf>, OutputError> {
        self.run_film_chain_with_options(params, options).map(Some)
    }

    fn try_run_film_chain_in_color_space(
        &self,
        params: &crate::FilmChainParams<'_>,
        space: emulora_math::colorspace::RgbColorSpace,
        options: FilmRenderOptions<'_>,
    ) -> Result<Option<ImageBuf>, OutputError> {
        self.read_film_input(FilmInput::Single(params), space, options, None)
            .map(Some)
    }

    fn try_run_multiple_exposures(
        &self,
        params: &crate::FilmChainParams<'_>,
        layers: &[crate::PreparedExposureLayer<'_>],
        space: emulora_math::colorspace::RgbColorSpace,
        options: FilmRenderOptions<'_>,
    ) -> Result<Option<ImageBuf>, crate::OutputRequestError> {
        self.run_multiple_exposures(params, layers, space, options)
            .map(Some)
    }

    fn resident_chain_applies_post_scan(&self) -> bool {
        true
    }

    fn is_gpu(&self) -> bool {
        true
    }

    fn wgpu_backend(&self) -> Option<&WgpuBackend> {
        Some(self)
    }

    fn name(&self) -> &str {
        "wgpu (GPU)"
    }
}

/// Pre-built halation passes — owns the per-sigma kernel buffers, params
/// buffers, and bind groups so they live long enough for the encoder.
///
/// The CPU equivalent is `emulora_model::diffusion::apply_halation_um`.
/// All passes operate on the resident image buffer (passed in as `buf_b`),
/// using `buf_a` as blur intermediate and two newly-allocated buffers
/// `buf_c` / `buf_d` for scatter outputs and the halation accumulator.
#[cfg(feature = "wgpu-backend")]
struct HalationState {
    // Owns all the auxiliary buffers + bind groups; only `encode_passes` is
    // called from the hot path.
    buf_c: wgpu::Buffer,
    buf_d: wgpu::Buffer,
    scatter_blurs: Vec<BlurJob>, // [core, tail]
    scatter_mix: DispatchJob,
    halation_blurs: Vec<BlurJob>,          // one per bounce
    halation_accumulate: Vec<DispatchJob>, // one add_scaled per bounce
    halation_final_add: DispatchJob,
    halation_renormalize: Option<DispatchJob>,
    blur_pipe_h: CachedPipelineRef,
    blur_pipe_v: CachedPipelineRef,
}

#[cfg(feature = "wgpu-backend")]
struct BlurJob {
    _kernel_buf: wgpu::Buffer,
    _params_buf: wgpu::Buffer,
    bg_h: wgpu::BindGroup,
    bg_v: wgpu::BindGroup,
}

#[cfg(feature = "wgpu-backend")]
struct DispatchJob {
    _params_buf: wgpu::Buffer,
    pipeline: CachedPipelineRef,
    bg: wgpu::BindGroup,
}

#[cfg(feature = "wgpu-backend")]
#[allow(
    clippy::too_many_arguments,
    reason = "Explicit buffers and per-call tile workspace."
)]
fn build_halation_state(
    device: &wgpu::Device,
    hp: &crate::HalationGpuParams,
    width: u32,
    height: u32,
    buf_a: &wgpu::Buffer,
    buf_b: &wgpu::Buffer,
    backend: &WgpuBackend,
    scratch: &mut ScratchPlanes<'_, '_>,
) -> HalationState {
    use wgpu::util::DeviceExt;
    let n_pixels = (width as usize) * (height as usize);

    let buf_c = scratch.plane(0); // scatter core / blur output
    let buf_d = scratch.plane(1); // scatter tail / accumulator

    let blur_layout = &[
        wgpu::BufferBindingType::Uniform,
        wgpu::BufferBindingType::Storage { read_only: true },
        wgpu::BufferBindingType::Storage { read_only: true },
        wgpu::BufferBindingType::Storage { read_only: false },
    ];
    let blur_pipe_h = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/gaussian_blur_h.wgsl"),
        blur_layout,
    );
    let blur_pipe_v = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/gaussian_blur_v.wgsl"),
        blur_layout,
    );

    // Helper: build a single H/V blur job from source → output, using buf_a
    // (the freed RGB upload) as blur scratch (mid).
    let make_blur_job =
        |sigma: f32, src: &wgpu::Buffer, out: &wgpu::Buffer, label: &str| -> BlurJob {
            let sigma = sigma.max(0.01);
            let radius = fir_blur_radius(sigma);
            let kernel_size = (2 * radius + 1) as usize;
            let sigma_f64 = sigma as f64;
            let two_sigma_sq = 2.0 * sigma_f64 * sigma_f64;
            let r_i32 = radius as i32;
            let mut kernel = Vec::with_capacity(kernel_size);
            for k in 0..kernel_size {
                let x = (k as i32 - r_i32) as f64;
                kernel.push((-x * x / two_sigma_sq).exp());
            }
            let sum: f64 = kernel.iter().sum();
            let kernel_f32: Vec<f32> = kernel.into_iter().map(|v| (v / sum) as f32).collect();

            let kernel_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("halation_blur_kernel_{label}")),
                contents: bytemuck::cast_slice(&kernel_f32),
                usage: wgpu::BufferUsages::STORAGE,
            });
            #[repr(C)]
            #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
            struct BlurParams {
                width: u32,
                height: u32,
                radius: u32,
                _pad: u32,
            }
            let params = BlurParams {
                width,
                height,
                radius,
                _pad: 0,
            };
            let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("halation_blur_params_{label}")),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg_h = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("halation_blur_h_{label}")),
                layout: &blur_pipe_h.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: kernel_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: buf_a.as_entire_binding(),
                    }, // mid
                ],
            });
            let bg_v = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("halation_blur_v_{label}")),
                layout: &blur_pipe_v.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buf_a.as_entire_binding(),
                    }, // mid
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: kernel_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out.as_entire_binding(),
                    },
                ],
            });
            BlurJob {
                _kernel_buf: kernel_buf,
                _params_buf: params_buf,
                bg_h,
                bg_v,
            }
        };

    // ── Scatter blurs (core → buf_c, tail → buf_d) ─────────────────────
    let scatter_blurs = vec![
        make_blur_job(hp.scatter_core_px, buf_b, &buf_c, "scatter_core"),
        make_blur_job(hp.scatter_tail_px, buf_b, &buf_d, "scatter_tail"),
    ];

    // ── Scatter mix: result = (1-sa)*result + sa*((1-atw)*core + atw*tail)
    let scatter_mix_pipe = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/scatter_mix.wgsl"),
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
        ],
    );
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct ScatterMixParams {
        n_pixels: u32,
        scatter_amount: f32,
        _pad0: u32,
        _pad1: u32,
        // vec4<f32>: per-channel tail weights, .w padding for 16-byte alignment
        tail_weight: [f32; 4],
    }
    let scatter_mix_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("halation_scatter_mix_params"),
        contents: bytemuck::bytes_of(&ScatterMixParams {
            n_pixels: n_pixels as u32,
            scatter_amount: hp.scatter_amount,
            _pad0: 0,
            _pad1: 0,
            tail_weight: [
                hp.scatter_tail_weight[0],
                hp.scatter_tail_weight[1],
                hp.scatter_tail_weight[2],
                0.0,
            ],
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let scatter_mix_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("halation_scatter_mix_bg"),
        layout: &scatter_mix_pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: scatter_mix_params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_c.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buf_d.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: buf_b.as_entire_binding(),
            },
        ],
    });
    let scatter_mix_job = DispatchJob {
        _params_buf: scatter_mix_params,
        pipeline: scatter_mix_pipe,
        bg: scatter_mix_bg,
    };

    // ── Halation bounces ──────────────────────────────────────────────
    let n = hp.halation_n_bounces as usize;
    // Pre-compute normalized decay weights.
    let mut decay = vec![0.0f32; n];
    for (k, weight) in decay.iter_mut().enumerate() {
        *weight = hp.halation_bounce_decay.powi(k as i32);
    }
    let decay_sum: f32 = decay.iter().sum();
    if decay_sum > 0.0 {
        for d in &mut decay {
            *d /= decay_sum;
        }
    }

    // Each bounce blurs buf_b → buf_c at sigma_k, then accumulates into
    // buf_d. First bounce sets `clear_first` so we don't need a separate
    // zero pass.
    let add_scaled_pipe = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/add_scaled.wgsl"),
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
        ],
    );
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct AddScaledParams {
        n_pixels: u32,
        scale: f32,
        clear_first: u32,
        _pad: u32,
    }

    let mut halation_blurs = Vec::with_capacity(n);
    let mut halation_accumulate = Vec::with_capacity(n);
    for (k, &wk) in decay.iter().enumerate() {
        let sigma_k = hp.halation_first_sigma_px * ((k as f32) + 1.0).sqrt();
        halation_blurs.push(make_blur_job(
            sigma_k,
            buf_b,
            &buf_c,
            &format!("bounce_{k}"),
        ));

        let acc_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("halation_acc_params_{k}")),
            contents: bytemuck::bytes_of(&AddScaledParams {
                n_pixels: n_pixels as u32,
                scale: wk,
                clear_first: if k == 0 { 1 } else { 0 },
                _pad: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let acc_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("halation_acc_bg_{k}")),
            layout: &add_scaled_pipe.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: acc_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buf_c.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buf_d.as_entire_binding(),
                },
            ],
        });
        halation_accumulate.push(DispatchJob {
            _params_buf: acc_params,
            pipeline: add_scaled_pipe.clone(),
            bg: acc_bg,
        });
    }

    // Final add: result[c] += a_tot[c] * accumulator[c]. Per-channel
    // because halation_strength varies dramatically across channels
    // (Portra zeros out blue entirely). Uses the per-channel variant
    // of add_scaled.
    let final_add_pipe = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/add_scaled_per_channel.wgsl"),
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
        ],
    );
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct AddScaledPerChannelParams {
        n_pixels: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
        scale: [f32; 4],
    }
    let final_add_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("halation_final_add_params"),
        contents: bytemuck::bytes_of(&AddScaledPerChannelParams {
            n_pixels: n_pixels as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            scale: [
                hp.halation_a_tot[0],
                hp.halation_a_tot[1],
                hp.halation_a_tot[2],
                0.0,
            ],
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let final_add_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("halation_final_add_bg"),
        layout: &final_add_pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: final_add_params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_d.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buf_b.as_entire_binding(),
            },
        ],
    });
    let halation_final_add = DispatchJob {
        _params_buf: final_add_params,
        pipeline: final_add_pipe,
        bg: final_add_bg,
    };

    // Per-channel renormalize: `result[c] /= 1 + a_tot[c]`. Uses the
    // pre-computed inverse factor passed in `inv_factor.xyz`.
    let halation_renormalize = if hp.halation_renormalize {
        let renorm_pipe = backend.cached_pipeline(
            include_str!("../../emulora-shaders/wgsl/halation_renormalize.wgsl"),
            &[
                wgpu::BufferBindingType::Uniform,
                wgpu::BufferBindingType::Storage { read_only: false },
            ],
        );
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct RenormParams {
            n_pixels: u32,
            _pad: u32,
            // f32x4: .xyz used, .w padding to align next vec4. Two u32
            // header fields above push this to offset 16, matching the
            // WGSL std140 layout.
            _gap: [u32; 2],
            inv_factor: [f32; 4],
        }
        let inv = [
            1.0 / (1.0 + hp.halation_a_tot[0]),
            1.0 / (1.0 + hp.halation_a_tot[1]),
            1.0 / (1.0 + hp.halation_a_tot[2]),
            0.0,
        ];
        let renorm_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("halation_renorm_params"),
            contents: bytemuck::bytes_of(&RenormParams {
                n_pixels: n_pixels as u32,
                _pad: 0,
                _gap: [0, 0],
                inv_factor: inv,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let renorm_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("halation_renorm_bg"),
            layout: &renorm_pipe.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: renorm_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buf_b.as_entire_binding(),
                },
            ],
        });
        Some(DispatchJob {
            _params_buf: renorm_params,
            pipeline: renorm_pipe,
            bg: renorm_bg,
        })
    } else {
        None
    };

    HalationState {
        buf_c,
        buf_d,
        scatter_blurs,
        scatter_mix: scatter_mix_job,
        halation_blurs,
        halation_accumulate,
        halation_final_add,
        halation_renormalize,
        blur_pipe_h,
        blur_pipe_v,
    }
}

#[cfg(feature = "wgpu-backend")]
impl HalationState {
    fn encode_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        n_pixels: u32,
        workgroup_size: u32,
        wg_xy: (u32, u32),
        checkpoint: &mut impl FnMut(&mut wgpu::CommandEncoder) -> Result<(), OutputError>,
    ) -> Result<(), OutputError> {
        let _ = (&self.buf_c, &self.buf_d); // owned, just keepalive
        let dispatch_blur = |enc: &mut wgpu::CommandEncoder, job: &BlurJob| {
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("halation_blur_h"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.blur_pipe_h.pipeline);
                pass.set_bind_group(0, &job.bg_h, &[]);
                pass.dispatch_workgroups(wg_xy.0, wg_xy.1, 1);
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("halation_blur_v"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.blur_pipe_v.pipeline);
                pass.set_bind_group(0, &job.bg_v, &[]);
                pass.dispatch_workgroups(wg_xy.0, wg_xy.1, 1);
            }
        };
        let dispatch_linear = |enc: &mut wgpu::CommandEncoder, job: &DispatchJob| {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("halation_linear"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&job.pipeline.pipeline);
            pass.set_bind_group(0, &job.bg, &[]);
            pass.dispatch_workgroups(n_pixels.div_ceil(workgroup_size), 1, 1);
        };

        // Scatter
        if !self.scatter_blurs.is_empty() {
            for j in &self.scatter_blurs {
                dispatch_blur(encoder, j);
                checkpoint(encoder)?;
            }
            dispatch_linear(encoder, &self.scatter_mix);
        }

        // Halation bounces
        for (blur_job, acc_job) in self
            .halation_blurs
            .iter()
            .zip(self.halation_accumulate.iter())
        {
            dispatch_blur(encoder, blur_job);
            dispatch_linear(encoder, acc_job);
            checkpoint(encoder)?;
        }
        if !self.halation_blurs.is_empty() {
            dispatch_linear(encoder, &self.halation_final_add);
            if let Some(rn) = &self.halation_renormalize {
                dispatch_linear(encoder, rn);
            }
        }
        Ok(())
    }
}

/// A 16×16-workgroup compute pass that writes an `out_w × out_h` image
/// (downsample / upsample).
#[cfg(feature = "wgpu-backend")]
struct GridJob {
    pipeline: CachedPipelineRef,
    bg: wgpu::BindGroup,
    out_w: u32,
    out_h: u32,
}

/// Camera and enlarger diffusion on linear exposure in the resident chain.
/// Both stages use the same sequence:
/// downsample buf_b → small, blur the small image at each Gaussian component
/// accumulating per-channel, upsample the scattered field, then mix
/// `buf_b = (1-p_s)·buf_b + p_s·scattered`. Owns all scratch buffers so they
/// outlive the encoder. CPU equivalent: `apply_diffusion_filter_blur`.
#[cfg(feature = "wgpu-backend")]
struct DiffusionState {
    blur: DiffusionBlurState,
    downsample: GridJob,
    upsample: GridJob,
}

#[cfg(feature = "wgpu-backend")]
const DIFFUSION_GRID_LAYOUT: &[wgpu::BufferBindingType] = &[
    wgpu::BufferBindingType::Uniform,
    wgpu::BufferBindingType::Storage { read_only: true },
    wgpu::BufferBindingType::Storage { read_only: false },
];

#[cfg(feature = "wgpu-backend")]
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct DownParams {
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    factor: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[cfg(feature = "wgpu-backend")]
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct UpParams {
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    inv_factor: f32,
    direct: f32,
    scatter: f32,
    _p2: u32,
}

#[cfg(feature = "wgpu-backend")]
fn build_diffusion_state(
    device: &wgpu::Device,
    plan: &crate::DiffusionGpuPlan,
    width: u32,
    height: u32,
    buf_b: &wgpu::Buffer,
    backend: &WgpuBackend,
    tile: Option<&Tile<'_>>,
) -> DiffusionState {
    let small = tile.map_or([plan.small_w, plan.small_h], |_| {
        [width.div_ceil(plan.d), height.div_ceil(plan.d)]
    });
    let blur = build_diffusion_blur(
        device,
        plan,
        small,
        backend,
        tile.map(|t| t.workspace),
        None,
    );
    let downsample = build_diffusion_downsample(
        backend,
        [width, height],
        small,
        plan.d,
        buf_b,
        &blur.small_in,
        [0, 0],
    );
    let upsample = build_diffusion_upsample(
        backend,
        [width, height],
        small,
        plan,
        &blur.small_acc,
        buf_b,
        None,
    );
    DiffusionState {
        blur,
        downsample,
        upsample,
    }
}

#[cfg(feature = "wgpu-backend")]
fn build_diffusion_downsample(
    backend: &WgpuBackend,
    [width, height]: [u32; 2],
    [small_w, small_h]: [u32; 2],
    factor: u32,
    buf_b: &wgpu::Buffer,
    small_in: &wgpu::Buffer,
    origin: [u32; 2],
) -> GridJob {
    use wgpu::util::DeviceExt;
    let device = &backend.device;
    let down_pipe = backend.cached_pipeline(
        if origin == [0, 0] {
            include_str!("../../emulora-shaders/wgsl/downsample_area.wgsl")
        } else {
            tiled_shaders::diffusion_downsample()
        },
        DIFFUSION_GRID_LAYOUT,
    );
    let down_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("diff_down_params"),
        contents: bytemuck::bytes_of(&DownParams {
            in_w: width,
            in_h: height,
            out_w: small_w,
            out_h: small_h,
            factor,
            _p0: origin[0],
            _p1: origin[1],
            _p2: 0,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let down_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("diff_down_bg"),
        layout: &down_pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: down_params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_b.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: small_in.as_entire_binding(),
            },
        ],
    });
    GridJob {
        pipeline: down_pipe,
        bg: down_bg,
        out_w: small_w,
        out_h: small_h,
    }
}

#[cfg(feature = "wgpu-backend")]
#[allow(
    clippy::too_many_arguments,
    reason = "Explicit input and output grid sizes, origins and GPU buffers."
)]
fn build_diffusion_upsample(
    backend: &WgpuBackend,
    [width, height]: [u32; 2],
    [small_w, small_h]: [u32; 2],
    plan: &crate::DiffusionGpuPlan,
    small_acc: &wgpu::Buffer,
    buf_b: &wgpu::Buffer,
    origins: Option<([u32; 2], [u32; 2])>,
) -> GridJob {
    use wgpu::util::DeviceExt;
    let device = &backend.device;
    let up_pipe = backend.cached_pipeline(
        if origins.is_some() {
            tiled_shaders::diffusion_upsample()
        } else {
            include_str!("../../emulora-shaders/wgsl/diffusion_upsample_mix.wgsl")
        },
        DIFFUSION_GRID_LAYOUT,
    );
    let up_values = UpParams {
        in_w: small_w,
        in_h: small_h,
        out_w: width,
        out_h: height,
        inv_factor: 1.0 / plan.d as f32,
        direct: 1.0 - plan.p_s,
        scatter: plan.p_s,
        _p2: 0,
    };
    let tile_values;
    let contents = if let Some(([x, y], [low_x, low_y])) = origins {
        tile_values = [
            bytemuck::bytes_of(&up_values),
            bytemuck::cast_slice(&[x, y, low_x, low_y, plan.small_w, plan.small_h, 0, 0]),
        ]
        .concat();
        &tile_values
    } else {
        bytemuck::bytes_of(&up_values)
    };
    let up_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("diff_up_params"),
        contents,
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let up_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("diff_up_bg"),
        layout: &up_pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: up_params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: small_acc.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buf_b.as_entire_binding(),
            },
        ],
    });
    GridJob {
        pipeline: up_pipe,
        bg: up_bg,
        out_w: width,
        out_h: height,
    }
}

#[cfg(feature = "wgpu-backend")]
struct DiffusionBlurState {
    small_w: u32,
    small_h: u32,
    n_small: u32,
    small_in: wgpu::Buffer,
    _small_mid: wgpu::Buffer,
    _small_out: wgpu::Buffer,
    small_acc: wgpu::Buffer,
    blur_pipe_h: CachedPipelineRef,
    blur_pipe_v: CachedPipelineRef,
    blur_jobs: Vec<BlurJob>,
    accumulate: Vec<DispatchJob>,
}

#[cfg(feature = "wgpu-backend")]
fn build_diffusion_blur(
    device: &wgpu::Device,
    plan: &crate::DiffusionGpuPlan,
    [small_w, small_h]: [u32; 2],
    backend: &WgpuBackend,
    workspace: Option<&tiled::TileWorkspace>,
    area: Option<wgpu::Buffer>,
) -> DiffusionBlurState {
    use wgpu::util::DeviceExt;
    let n_small = (small_w as usize) * (small_h as usize);
    let small_bytes = (n_small * 3 * 4) as u64;
    let mk = |label: &'static str, bytes: u64| {
        if let Some(ws) = workspace {
            return ws.plane(
                device,
                label,
                tiled::Rect {
                    origin: [0, 0],
                    size: [small_w, small_h],
                },
            );
        }
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    };
    let small_in = area.unwrap_or_else(|| mk("diff_small_in", small_bytes));
    let small_mid = mk("diff_small_mid", small_bytes);
    let small_out = mk("diff_small_out", small_bytes);
    let small_acc = mk("diff_small_acc", small_bytes);

    // ── Per-component blurs (small_in → small_out via small_mid) ──────
    let blur_layout = &[
        wgpu::BufferBindingType::Uniform,
        wgpu::BufferBindingType::Storage { read_only: true },
        wgpu::BufferBindingType::Storage { read_only: true },
        wgpu::BufferBindingType::Storage { read_only: false },
    ];
    let blur_pipe_h = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/gaussian_blur_h.wgsl"),
        blur_layout,
    );
    let blur_pipe_v = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/gaussian_blur_v.wgsl"),
        blur_layout,
    );
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct BlurParams {
        width: u32,
        height: u32,
        radius: u32,
        _pad: u32,
    }
    let add_pc_pipe = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/add_scaled_per_channel.wgsl"),
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
        ],
    );
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct AddPcParams {
        n_pixels: u32,
        _p0: u32,
        _p1: u32,
        _p2: u32,
        scale: [f32; 4],
    }

    let mut blur_jobs = Vec::with_capacity(plan.sigmas.len());
    let mut accumulate = Vec::with_capacity(plan.sigmas.len());
    for (i, (&sigma, coeff)) in plan.sigmas.iter().zip(plan.coeffs.iter()).enumerate() {
        let sigma = sigma.max(0.01);
        let radius = fir_blur_radius(sigma);
        let kernel_size = (2 * radius + 1) as usize;
        let two_sigma_sq = 2.0 * (sigma as f64) * (sigma as f64);
        let r_i32 = radius as i32;
        let mut kernel = Vec::with_capacity(kernel_size);
        for k in 0..kernel_size {
            let x = (k as i32 - r_i32) as f64;
            kernel.push((-x * x / two_sigma_sq).exp());
        }
        let ksum: f64 = kernel.iter().sum();
        let kernel_f32: Vec<f32> = kernel.into_iter().map(|v| (v / ksum) as f32).collect();
        let kernel_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("diff_kernel_{i}")),
            contents: bytemuck::cast_slice(&kernel_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bp = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("diff_blur_params_{i}")),
            contents: bytemuck::bytes_of(&BlurParams {
                width: small_w,
                height: small_h,
                radius,
                _pad: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg_h = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("diff_blur_h_{i}")),
            layout: &blur_pipe_h.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bp.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: small_in.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: kernel_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: small_mid.as_entire_binding(),
                },
            ],
        });
        let bg_v = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("diff_blur_v_{i}")),
            layout: &blur_pipe_v.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bp.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: small_mid.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: kernel_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: small_out.as_entire_binding(),
                },
            ],
        });
        blur_jobs.push(BlurJob {
            _kernel_buf: kernel_buf,
            _params_buf: bp,
            bg_h,
            bg_v,
        });

        // Accumulate small_out (per-channel coeff) → small_acc.
        let ap = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("diff_acc_params_{i}")),
            contents: bytemuck::bytes_of(&AddPcParams {
                n_pixels: n_small as u32,
                _p0: 0,
                _p1: 0,
                _p2: 0,
                scale: [coeff[0], coeff[1], coeff[2], 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let abg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("diff_acc_bg_{i}")),
            layout: &add_pc_pipe.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ap.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: small_out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: small_acc.as_entire_binding(),
                },
            ],
        });
        accumulate.push(DispatchJob {
            _params_buf: ap,
            pipeline: add_pc_pipe.clone(),
            bg: abg,
        });
    }

    DiffusionBlurState {
        small_w,
        small_h,
        n_small: n_small as u32,
        small_in,
        _small_mid: small_mid,
        _small_out: small_out,
        small_acc,
        blur_pipe_h,
        blur_pipe_v,
        blur_jobs,
        accumulate,
    }
}

#[cfg(feature = "wgpu-backend")]
impl GridJob {
    fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("diff_grid"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline.pipeline);
        pass.set_bind_group(0, &self.bg, &[]);
        pass.dispatch_workgroups(self.out_w.div_ceil(16), self.out_h.div_ceil(16), 1);
    }
}

#[cfg(feature = "wgpu-backend")]
impl DiffusionState {
    fn encode_passes(&self, encoder: &mut wgpu::CommandEncoder) {
        self.downsample.encode(encoder);
        self.blur.encode(encoder);
        self.upsample.encode(encoder);
    }
}

#[cfg(feature = "wgpu-backend")]
impl DiffusionBlurState {
    fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let blur_small = |job: &BlurJob, enc: &mut wgpu::CommandEncoder| {
            let wg = (self.small_w.div_ceil(16), self.small_h.div_ceil(16));
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("diff_blur_h"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.blur_pipe_h.pipeline);
                pass.set_bind_group(0, &job.bg_h, &[]);
                pass.dispatch_workgroups(wg.0, wg.1, 1);
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("diff_blur_v"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.blur_pipe_v.pipeline);
                pass.set_bind_group(0, &job.bg_v, &[]);
                pass.dispatch_workgroups(wg.0, wg.1, 1);
            }
        };
        let linear = |job: &DispatchJob, n: u32, enc: &mut wgpu::CommandEncoder| {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("diff_linear"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&job.pipeline.pipeline);
            pass.set_bind_group(0, &job.bg, &[]);
            pass.dispatch_workgroups(n.div_ceil(1024), 1, 1);
        };

        encoder.clear_buffer(&self.small_acc, 0, None);
        for (b, a) in self.blur_jobs.iter().zip(self.accumulate.iter()) {
            blur_small(b, encoder);
            linear(a, self.n_small, encoder);
        }
    }
}

#[cfg(feature = "wgpu-backend")]
struct SimpleBlurState {
    _dst: wgpu::Buffer,
    blur: BlurJob,
    blur_pipe_h: CachedPipelineRef,
    blur_pipe_v: CachedPipelineRef,
    n_bytes: u64,
}

#[cfg(feature = "wgpu-backend")]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the dispatch buffers and geometry explicit at the call site."
)]
fn build_simple_blur_state(
    device: &wgpu::Device,
    sigma: f32,
    width: u32,
    height: u32,
    src: &wgpu::Buffer,
    mid: &wgpu::Buffer,
    label: &str,
    backend: &WgpuBackend,
    tile: Option<&Tile<'_>>,
) -> SimpleBlurState {
    use wgpu::util::DeviceExt;
    let n_bytes = (width as u64) * (height as u64) * 3 * 4;
    let dst = tile.map_or_else(
        || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{label}_blur_dst")),
                size: n_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        },
        |t| t.scratch(device, 0),
    );

    let blur_layout = &[
        wgpu::BufferBindingType::Uniform,
        wgpu::BufferBindingType::Storage { read_only: true },
        wgpu::BufferBindingType::Storage { read_only: true },
        wgpu::BufferBindingType::Storage { read_only: false },
    ];
    let blur_pipe_h = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/gaussian_blur_h.wgsl"),
        blur_layout,
    );
    let blur_pipe_v = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/gaussian_blur_v.wgsl"),
        blur_layout,
    );

    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct BlurParams {
        width: u32,
        height: u32,
        radius: u32,
        _pad: u32,
    }
    let sigma = sigma.max(0.01);
    let radius = fir_blur_radius(sigma);
    let kernel_size = (2 * radius + 1) as usize;
    let two_sigma_sq = 2.0 * (sigma as f64) * (sigma as f64);
    let r_i32 = radius as i32;
    let mut kernel = Vec::with_capacity(kernel_size);
    for k in 0..kernel_size {
        let x = (k as i32 - r_i32) as f64;
        kernel.push((-x * x / two_sigma_sq).exp());
    }
    let ksum: f64 = kernel.iter().sum();
    let kernel_f32: Vec<f32> = kernel.into_iter().map(|v| (v / ksum) as f32).collect();
    let kernel_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("{label}_blur_kernel")),
        contents: bytemuck::cast_slice(&kernel_f32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("{label}_blur_params")),
        contents: bytemuck::bytes_of(&BlurParams {
            width,
            height,
            radius,
            _pad: 0,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bg_h = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(&format!("{label}_blur_h_bg")),
        layout: &blur_pipe_h.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: src.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: kernel_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: mid.as_entire_binding(),
            },
        ],
    });
    let bg_v = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(&format!("{label}_blur_v_bg")),
        layout: &blur_pipe_v.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: mid.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: kernel_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: dst.as_entire_binding(),
            },
        ],
    });

    SimpleBlurState {
        _dst: dst,
        blur: BlurJob {
            _kernel_buf: kernel_buf,
            _params_buf: params_buf,
            bg_h,
            bg_v,
        },
        blur_pipe_h,
        blur_pipe_v,
        n_bytes,
    }
}

#[cfg(feature = "wgpu-backend")]
impl SimpleBlurState {
    fn encode_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        wg_xy: (u32, u32),
        dst_main: &wgpu::Buffer,
    ) {
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("simple_blur_h"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.blur_pipe_h.pipeline);
            pass.set_bind_group(0, &self.blur.bg_h, &[]);
            pass.dispatch_workgroups(wg_xy.0, wg_xy.1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("simple_blur_v"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.blur_pipe_v.pipeline);
            pass.set_bind_group(0, &self.blur.bg_v, &[]);
            pass.dispatch_workgroups(wg_xy.0, wg_xy.1, 1);
        }
        encoder.copy_buffer_to_buffer(&self._dst, 0, dst_main, 0, self.n_bytes);
    }
}

#[cfg(feature = "wgpu-backend")]
struct HighlightBoostState {
    buffers: Vec<wgpu::Buffer>,
    reductions: Vec<(DispatchJob, u32)>,
    boost: DispatchJob,
    n_values: u32,
}

#[cfg(feature = "wgpu-backend")]
fn build_highlight_boost_state(
    device: &wgpu::Device,
    hp: &crate::HighlightBoostGpuParams,
    n_pixels: u32,
    img: &wgpu::Buffer,
    backend: &WgpuBackend,
    peak: Option<&wgpu::Buffer>,
) -> HighlightBoostState {
    use wgpu::util::DeviceExt;
    let n_values = n_pixels * 3;
    let mut counts = Vec::new();
    let mut values = n_values;
    loop {
        let blocks = values.div_ceil(2048).max(1);
        counts.push(blocks);
        if blocks == 1 {
            break;
        }
        values = blocks;
    }

    if peak.is_some() {
        counts.clear();
    }

    let reduce_pipe = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/max_reduce.wgsl"),
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
        ],
    );
    let boost_pipe = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/highlight_boost.wgsl"),
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
        ],
    );

    let mut buffers: Vec<wgpu::Buffer> = counts
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("highlight_reduce_{i}")),
                size: (c as u64) * 4,
                usage: wgpu::BufferUsages::STORAGE
                    | if i + 1 == counts.len() {
                        wgpu::BufferUsages::COPY_SRC
                    } else {
                        wgpu::BufferUsages::empty()
                    },
                mapped_at_creation: false,
            })
        })
        .collect();

    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct ReduceParams {
        n_values: u32,
        _pad: [u32; 7],
    }

    let mut reductions = Vec::with_capacity(counts.len());
    for (i, &blocks) in counts.iter().enumerate() {
        let pass_values = if i == 0 { n_values } else { counts[i - 1] };
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("highlight_reduce_params_{i}")),
            contents: bytemuck::bytes_of(&ReduceParams {
                n_values: pass_values,
                _pad: [0; 7],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let input = if i == 0 { img } else { &buffers[i - 1] };
        let output = &buffers[i];
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("highlight_reduce_bg_{i}")),
            layout: &reduce_pipe.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        reductions.push((
            DispatchJob {
                _params_buf: params_buf,
                pipeline: reduce_pipe.clone(),
                bg,
            },
            blocks,
        ));
    }

    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct BoostParams {
        n_values: u32,
        boost_ev: f32,
        boost_range: f32,
        protect_ev: f32,
    }
    let boost_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("highlight_boost_params"),
        contents: bytemuck::bytes_of(&BoostParams {
            n_values,
            boost_ev: hp.boost_ev,
            boost_range: hp.boost_range,
            protect_ev: hp.protect_ev,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    if let Some(peak) = peak {
        buffers.push(peak.clone());
    }
    let final_max = buffers.last().expect("highlight reduction has output");
    let boost_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("highlight_boost_bg"),
        layout: &boost_pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: boost_params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: final_max.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: img.as_entire_binding(),
            },
        ],
    });

    HighlightBoostState {
        buffers,
        reductions,
        boost: DispatchJob {
            _params_buf: boost_params,
            pipeline: boost_pipe,
            bg: boost_bg,
        },
        n_values,
    }
}

#[cfg(feature = "wgpu-backend")]
impl HighlightBoostState {
    fn final_max(&self) -> &wgpu::Buffer {
        self.buffers.last().unwrap()
    }

    fn encode_reductions(&self, encoder: &mut wgpu::CommandEncoder) {
        for (job, blocks) in &self.reductions {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("highlight_reduce"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&job.pipeline.pipeline);
            pass.set_bind_group(0, &job.bg, &[]);
            pass.dispatch_workgroups(*blocks, 1, 1);
        }
    }

    fn encode_passes(&self, encoder: &mut wgpu::CommandEncoder) {
        self.encode_reductions(encoder);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("highlight_boost"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.boost.pipeline.pipeline);
        pass.set_bind_group(0, &self.boost.bg, &[]);
        pass.dispatch_workgroups(self.n_values.div_ceil(1024), 1, 1);
    }
}

#[cfg(feature = "wgpu-backend")]
struct InplaceUnaryState {
    job: DispatchJob,
}

#[cfg(feature = "wgpu-backend")]
impl InplaceUnaryState {
    fn encode_passes(&self, encoder: &mut wgpu::CommandEncoder, n_pixels: u32) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("inplace_unary"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.job.pipeline.pipeline);
        pass.set_bind_group(0, &self.job.bg, &[]);
        pass.dispatch_workgroups(n_pixels.div_ceil(1024), 1, 1);
    }
}

#[cfg(feature = "wgpu-backend")]
fn build_log_to_linear_state(
    device: &wgpu::Device,
    n_pixels: u32,
    scale: f32,
    img: &wgpu::Buffer,
    backend: &WgpuBackend,
) -> InplaceUnaryState {
    use wgpu::util::DeviceExt;
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct Params {
        n_pixels: u32,
        scale: f32,
        _pad: [u32; 2],
    }
    let pipe = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/log_to_linear_scaled.wgsl"),
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: false },
        ],
    );
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("print_log_to_linear_params"),
        contents: bytemuck::bytes_of(&Params {
            n_pixels,
            scale,
            _pad: [0; 2],
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("print_log_to_linear_bg"),
        layout: &pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: img.as_entire_binding(),
            },
        ],
    });
    InplaceUnaryState {
        job: DispatchJob {
            _params_buf: params_buf,
            pipeline: pipe,
            bg,
        },
    }
}

#[cfg(feature = "wgpu-backend")]
fn build_linear_to_log_state(
    device: &wgpu::Device,
    n_pixels: u32,
    img: &wgpu::Buffer,
    backend: &WgpuBackend,
) -> InplaceUnaryState {
    use wgpu::util::DeviceExt;
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct Params {
        n_pixels: u32,
        _pad: [u32; 7],
    }
    let pipe = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/linear_to_log10_outer.wgsl"),
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: false },
        ],
    );
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("print_linear_to_log_params"),
        contents: bytemuck::bytes_of(&Params {
            n_pixels,
            _pad: [0; 7],
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("print_linear_to_log_bg"),
        layout: &pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: img.as_entire_binding(),
            },
        ],
    });
    InplaceUnaryState {
        job: DispatchJob {
            _params_buf: params_buf,
            pipeline: pipe,
            bg,
        },
    }
}

#[cfg(feature = "wgpu-backend")]
fn build_post_scan_state(
    device: &wgpu::Device,
    n_pixels: u32,
    transfer: emulora_math::precision::TransferFunction,
    img: &wgpu::Buffer,
    backend: &WgpuBackend,
) -> InplaceUnaryState {
    use wgpu::util::DeviceExt;
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct Params {
        n_pixels: u32,
        transfer: u32,
        _pad: [u32; 2],
    }
    let pipe = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/post_scan.wgsl"),
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: false },
        ],
    );
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("post_scan_params"),
        contents: bytemuck::bytes_of(&Params {
            n_pixels,
            transfer: transfer as u32,
            _pad: [0; 2],
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("post_scan_bg"),
        layout: &pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: img.as_entire_binding(),
            },
        ],
    });
    InplaceUnaryState {
        job: DispatchJob {
            _params_buf: params_buf,
            pipeline: pipe,
            bg,
        },
    }
}

/// Pre-built DIR coupler passes — owns scratch buffers, kernel buffers,
/// and bind groups so they live for the encoder.
///
/// CPU equivalent: `emulora_model::couplers::apply_density_correction`.
/// Encodes per-pixel matmul → two Gaussian blurs of the correction →
/// weighted lerp via `add_scaled` → in-place subtract from log_raw via
/// `add_scaled(scale=-1)` → re-interpolation of `density_curves_0`.
#[cfg(feature = "wgpu-backend")]
struct DirState {
    _buf_correction: wgpu::Buffer, // matmul output → tail_part (after blur2)
    _buf_gaussian: wgpu::Buffer,   // gaussian_part output (after blur1)
    _buf_mix: wgpu::Buffer,        // weighted lerp output → final correction
    matmul: DispatchJob,
    blur_gaussian: BlurJob,
    blur_tail: BlurJob,
    lerp_clear: DispatchJob,      // buf_mix = (1-w) * buf_gaussian
    lerp_accumulate: DispatchJob, // buf_mix += w * buf_correction (tail_part)
    subtract: DispatchJob,        // buf_b -= buf_mix
    density_curve_0: DispatchJob, // re-interp density curves
    blur_pipe_h: CachedPipelineRef,
    blur_pipe_v: CachedPipelineRef,
    /// Buffers we own that the bind groups reference (log_exp, curves) —
    /// kept alive for the encoder's lifetime.
    _owned: Vec<wgpu::Buffer>,
}

#[cfg(feature = "wgpu-backend")]
#[allow(
    clippy::too_many_arguments,
    reason = "Explicit buffers and per-call tile workspace."
)]
fn build_dir_state(
    device: &wgpu::Device,
    dp: &crate::DirCouplersGpuParams<'_>,
    width: u32,
    height: u32,
    buf_a: &wgpu::Buffer,
    buf_b: &wgpu::Buffer,
    backend: &WgpuBackend,
    scratch: &mut ScratchPlanes<'_, '_>,
    isolated: bool,
) -> DirState {
    use wgpu::util::DeviceExt;
    let n_pixels = (width as usize) * (height as usize);

    // buf_correction holds the matmul output, then is overwritten by the
    // tail blur (in-place via the V pass of a separable blur — H and V
    // are separate compute passes so wgpu does NOT see the input/output
    // as aliasing). buf_gaussian holds the first blur's output.
    // buf_mix holds the weighted lerp result that ultimately gets
    // subtracted from log_raw.
    let buf_correction = scratch.plane(0);
    let buf_gaussian = scratch.plane(1);
    let buf_mix = scratch.plane(2);

    // ── 1. dir_matmul ─────────────────────────────────────────────────
    let matmul_pipe = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/dir_matmul.wgsl"),
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
        ],
    );
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct DirMatmulParams {
        n_pixels: u32,
        positive: u32,
        _pad0: u32,
        _pad1: u32,
        density_max: [f32; 4],
        m_row0: [f32; 4],
        m_row1: [f32; 4],
        m_row2: [f32; 4],
    }
    let m = &dp.couplers_matrix_scaled;
    let matmul_params = DirMatmulParams {
        n_pixels: n_pixels as u32,
        positive: if dp.is_positive { 1 } else { 0 },
        _pad0: 0,
        _pad1: 0,
        density_max: [dp.density_max[0], dp.density_max[1], dp.density_max[2], 0.0],
        m_row0: [m[0][0], m[0][1], m[0][2], 0.0],
        m_row1: [m[1][0], m[1][1], m[1][2], 0.0],
        m_row2: [m[2][0], m[2][1], m[2][2], 0.0],
    };
    let matmul_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dir_matmul_params"),
        contents: bytemuck::bytes_of(&matmul_params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let matmul_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dir_matmul_bg"),
        layout: &matmul_pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: matmul_params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buf_correction.as_entire_binding(),
            },
        ],
    });
    let matmul = DispatchJob {
        _params_buf: matmul_params_buf,
        pipeline: matmul_pipe,
        bg: matmul_bg,
    };

    // ── 2. Two Gaussian blurs of the correction ───────────────────────
    let blur_layout = &[
        wgpu::BufferBindingType::Uniform,
        wgpu::BufferBindingType::Storage { read_only: true },
        wgpu::BufferBindingType::Storage { read_only: true },
        wgpu::BufferBindingType::Storage { read_only: false },
    ];
    let blur_pipe_h = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/gaussian_blur_h.wgsl"),
        blur_layout,
    );
    let blur_pipe_v = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/gaussian_blur_v.wgsl"),
        blur_layout,
    );

    // Blur reads `buf_correction`, uses `buf_a` as mid (free after matmul),
    // writes to `output`. Two blurs: gaussian → buf_correction (overwrite),
    // tail → buf_acc. Wait — we can't blur buf_correction in-place because
    // the V pass reads mid, and our first blur uses buf_a as mid, output to
    // … hmm we'd need a 3rd buffer or sequential reuse.
    //
    // Sequential reuse: blur1 reads buf_correction → writes mid into buf_a
    // → writes output into buf_acc. Then buf_correction is still untouched
    // and ready for blur2. Blur2 reads buf_correction → mid into buf_a →
    // output into… we already wrote buf_acc. Solution: swap roles. The
    // gaussian part can go into buf_acc, tail into buf_correction
    // (overwriting the matmul output — fine, we don't need it after both
    // blurs are done).
    //
    // After blur2 buf_acc = gaussian_part, buf_correction = tail_part.
    // The weighted lerp writes the result into buf_acc (`buf_acc *=
    // (1-w)` then `buf_acc += w * buf_correction`).
    let make_blur_job =
        |sigma: f32, src: &wgpu::Buffer, out: &wgpu::Buffer, label: &str| -> BlurJob {
            let sigma = sigma.max(0.01);
            let radius = fir_blur_radius(sigma);
            let kernel_size = (2 * radius + 1) as usize;
            let sigma_f64 = sigma as f64;
            let two_sigma_sq = 2.0 * sigma_f64 * sigma_f64;
            let r_i32 = radius as i32;
            let mut kernel = Vec::with_capacity(kernel_size);
            for k in 0..kernel_size {
                let x = (k as i32 - r_i32) as f64;
                kernel.push((-x * x / two_sigma_sq).exp());
            }
            let sum: f64 = kernel.iter().sum();
            let kernel_f32: Vec<f32> = kernel.into_iter().map(|v| (v / sum) as f32).collect();

            let kernel_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("dir_blur_kernel_{label}")),
                contents: bytemuck::cast_slice(&kernel_f32),
                usage: wgpu::BufferUsages::STORAGE,
            });
            #[repr(C)]
            #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
            struct BlurParams {
                width: u32,
                height: u32,
                radius: u32,
                _pad: u32,
            }
            let params = BlurParams {
                width,
                height,
                radius,
                _pad: 0,
            };
            let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("dir_blur_params_{label}")),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg_h = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("dir_blur_h_{label}")),
                layout: &blur_pipe_h.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: kernel_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: buf_a.as_entire_binding(),
                    }, // mid
                ],
            });
            let bg_v = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("dir_blur_v_{label}")),
                layout: &blur_pipe_v.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buf_a.as_entire_binding(),
                    }, // mid
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: kernel_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out.as_entire_binding(),
                    },
                ],
            });
            BlurJob {
                _kernel_buf: kernel_buf,
                _params_buf: params_buf,
                bg_h,
                bg_v,
            }
        };
    // Blur1: correction → buf_gaussian (gaussian_part)
    let blur_gaussian = make_blur_job(
        dp.diffusion_size_px,
        &buf_correction,
        &buf_gaussian,
        "gaussian",
    );
    // Blur2: correction → correction (in place; H writes mid via buf_a,
    // V reads mid and writes buf_correction in a separate compute pass
    // so wgpu does not see input/output aliasing).
    let blur_tail = make_blur_job(
        dp.diffusion_tail_px,
        &buf_correction,
        &buf_correction,
        "tail",
    );

    // ── 3. Weighted lerp via two add_scaled passes ────────────────────
    // buf_mix = (1-w) * buf_gaussian   (clear_first writes scale*src into dst)
    // buf_mix += w * buf_correction  (tail_part)
    let add_scaled_pipe = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/add_scaled.wgsl"),
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
        ],
    );
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct AddScaledParams {
        n_pixels: u32,
        scale: f32,
        clear_first: u32,
        _pad: u32,
    }
    let w = dp.diffusion_tail_weight;
    let lerp_clear_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dir_lerp_clear_params"),
        contents: bytemuck::bytes_of(&AddScaledParams {
            n_pixels: n_pixels as u32,
            scale: 1.0 - w,
            clear_first: 1,
            _pad: 0,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    // src = buf_gaussian (read), dst = buf_mix (write). With clear_first=1
    // this is `buf_mix = (1-w) * buf_gaussian`. Different buffers, no
    // aliasing.
    let lerp_clear_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dir_lerp_clear_bg"),
        layout: &add_scaled_pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: lerp_clear_params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_gaussian.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buf_mix.as_entire_binding(),
            },
        ],
    });
    let lerp_clear = DispatchJob {
        _params_buf: lerp_clear_params,
        pipeline: add_scaled_pipe.clone(),
        bg: lerp_clear_bg,
    };

    let lerp_acc_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dir_lerp_acc_params"),
        contents: bytemuck::bytes_of(&AddScaledParams {
            n_pixels: n_pixels as u32,
            scale: w,
            clear_first: 0,
            _pad: 0,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let lerp_acc_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dir_lerp_acc_bg"),
        layout: &add_scaled_pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: lerp_acc_params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_correction.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buf_mix.as_entire_binding(),
            },
        ],
    });
    let lerp_accumulate = DispatchJob {
        _params_buf: lerp_acc_params,
        pipeline: add_scaled_pipe.clone(),
        bg: lerp_acc_bg,
    };

    // ── 4. Subtract: buf_b -= buf_mix ────────────────────────────────
    let subtract_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dir_subtract_params"),
        contents: bytemuck::bytes_of(&AddScaledParams {
            n_pixels: n_pixels as u32,
            scale: -1.0,
            clear_first: 0,
            _pad: 0,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let subtract_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dir_subtract_bg"),
        layout: &add_scaled_pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: subtract_params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_mix.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buf_b.as_entire_binding(),
            },
        ],
    });
    let subtract = DispatchJob {
        _params_buf: subtract_params,
        pipeline: add_scaled_pipe,
        bg: subtract_bg,
    };

    // ── 5. Final density curve re-interp using density_curves_0 ───────
    let density_pipe = backend.cached_pipeline(
        border_135_shaders::DENSITY_CURVE,
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
        ],
    );
    let log_exp_buf = backend.profile_table(
        "dir_density_log_exp",
        dp.log_exposure,
        false,
        scratch.tile,
        isolated,
    );
    let curves_buf = backend.profile_table(
        "dir_density_curves_0",
        dp.density_curves_0.as_flattened(),
        true,
        scratch.tile,
        isolated,
    );
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct DensityParams {
        width: u32,
        height: u32,
        k: u32,
        uniform_grid: u32,
        gamma_inv: [f32; 3],
        _pad: f32,
    }
    let density_params = DensityParams {
        width,
        height,
        k: dp.log_exposure.len() as u32,
        uniform_grid: if is_uniform(dp.log_exposure) { 1 } else { 0 },
        gamma_inv: [(1.0 / dp.gamma_factor) as f32; 3],
        _pad: 0.0,
    };
    let density_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dir_density_params"),
        contents: bytemuck::bytes_of(&density_params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let density_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dir_density_bg"),
        layout: &density_pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: density_params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_b.as_entire_binding(),
            }, // input: corrected log_raw
            wgpu::BindGroupEntry {
                binding: 2,
                resource: log_exp_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: curves_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: buf_a.as_entire_binding(),
            }, // output: corrected density_cmy
        ],
    });
    // Keep log_exp_buf / curves_buf alive via the DispatchJob's
    // _params_buf isn't ideal — pack them into the state instead.
    let density_curve_0 = DispatchJob {
        _params_buf: density_params_buf,
        pipeline: density_pipe,
        bg: density_bg,
    };

    // The two storage buffers (log_exp, curves) need to outlive the
    // encoder. Stuff them somewhere — extend DirState with a small
    // owner Vec.
    DirState {
        _buf_correction: buf_correction,
        _buf_gaussian: buf_gaussian,
        _buf_mix: buf_mix,
        matmul,
        blur_gaussian,
        blur_tail,
        lerp_clear,
        lerp_accumulate,
        subtract,
        density_curve_0,
        blur_pipe_h,
        blur_pipe_v,
        _owned: vec![log_exp_buf, curves_buf],
    }
}

#[cfg(feature = "wgpu-backend")]
impl DirState {
    fn encode_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        n_pixels: u32,
        workgroup_size: u32,
        wg_xy: (u32, u32),
        checkpoint: &mut impl FnMut(&mut wgpu::CommandEncoder) -> Result<(), OutputError>,
    ) -> Result<(), OutputError> {
        let dispatch_linear = |enc: &mut wgpu::CommandEncoder, job: &DispatchJob| {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dir_linear"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&job.pipeline.pipeline);
            pass.set_bind_group(0, &job.bg, &[]);
            pass.dispatch_workgroups(n_pixels.div_ceil(workgroup_size), 1, 1);
        };
        let dispatch_blur = |enc: &mut wgpu::CommandEncoder, job: &BlurJob| {
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("dir_blur_h"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.blur_pipe_h.pipeline);
                pass.set_bind_group(0, &job.bg_h, &[]);
                pass.dispatch_workgroups(wg_xy.0, wg_xy.1, 1);
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("dir_blur_v"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.blur_pipe_v.pipeline);
                pass.set_bind_group(0, &job.bg_v, &[]);
                pass.dispatch_workgroups(wg_xy.0, wg_xy.1, 1);
            }
        };

        dispatch_linear(encoder, &self.matmul);
        dispatch_blur(encoder, &self.blur_gaussian); // buf_correction → buf_acc
        checkpoint(encoder)?;
        dispatch_blur(encoder, &self.blur_tail); // buf_correction → buf_correction (overwrite)
        checkpoint(encoder)?;
        dispatch_linear(encoder, &self.lerp_clear); // buf_acc *= (1-w)
        dispatch_linear(encoder, &self.lerp_accumulate); // buf_acc += w * buf_correction
        dispatch_linear(encoder, &self.subtract); // buf_b -= buf_acc
        dispatch_linear(encoder, &self.density_curve_0); // buf_b → buf_a (corrected)
        Ok(())
    }
}

/// Pre-built unsharp mask pass — owns the blur and the combine dispatch.
///
/// CPU equivalent: `emulora_model::diffusion::apply_unsharp_mask`.
/// The combine shader writes to a temp buffer (avoids same-pass
/// aliasing); `encode_passes` then `copy_buffer_to_buffer`s the result
/// back into buf_b so the rest of the pipeline doesn't need to know
/// about the temporary.
#[cfg(feature = "wgpu-backend")]
struct UnsharpState {
    blur: BlurJob,
    combine: DispatchJob,
    blur_pipe_h: CachedPipelineRef,
    blur_pipe_v: CachedPipelineRef,
    out_buf: wgpu::Buffer, // combine target; copied back to buf_b at the end
}

#[cfg(feature = "wgpu-backend")]
#[allow(
    clippy::too_many_arguments,
    reason = "Explicit buffers and per-call tile workspace."
)]
fn build_unsharp_state(
    device: &wgpu::Device,
    up: &crate::UnsharpGpuParams,
    width: u32,
    height: u32,
    buf_a: &wgpu::Buffer,
    buf_b: &wgpu::Buffer,
    backend: &WgpuBackend,
    scratch: &mut ScratchPlanes<'_, '_>,
) -> UnsharpState {
    use wgpu::util::DeviceExt;
    let n_pixels = (width as usize) * (height as usize);

    // Output buffer for the combine pass. Cleared each render — fine,
    // it's only used between the combine dispatch and the copy_buffer.
    let out_buf = scratch.plane(0);

    // ── Blur (buf_b → buf_a (mid) → out_buf as the blurred destination
    // tmp). We re-use out_buf for two purposes: it first holds the
    // blurred image, then the combine overwrites it with the final
    // sharpened image.
    let blur_layout = &[
        wgpu::BufferBindingType::Uniform,
        wgpu::BufferBindingType::Storage { read_only: true },
        wgpu::BufferBindingType::Storage { read_only: true },
        wgpu::BufferBindingType::Storage { read_only: false },
    ];
    let blur_pipe_h = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/gaussian_blur_h.wgsl"),
        blur_layout,
    );
    let blur_pipe_v = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/gaussian_blur_v.wgsl"),
        blur_layout,
    );

    let sigma = up.sigma_px.max(0.01);
    let radius = fir_blur_radius(sigma);
    let kernel_size = (2 * radius + 1) as usize;
    let sigma_f64 = sigma as f64;
    let two_sigma_sq = 2.0 * sigma_f64 * sigma_f64;
    let r_i32 = radius as i32;
    let mut kernel = Vec::with_capacity(kernel_size);
    for k in 0..kernel_size {
        let x = (k as i32 - r_i32) as f64;
        kernel.push((-x * x / two_sigma_sq).exp());
    }
    let sum: f64 = kernel.iter().sum();
    let kernel_f32: Vec<f32> = kernel.into_iter().map(|v| (v / sum) as f32).collect();

    let kernel_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("unsharp_blur_kernel"),
        contents: bytemuck::cast_slice(&kernel_f32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct BlurParams {
        width: u32,
        height: u32,
        radius: u32,
        _pad: u32,
    }
    let params = BlurParams {
        width,
        height,
        radius,
        _pad: 0,
    };
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("unsharp_blur_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    // The combine pass reads the blurred plane and writes the other plane.
    let blur_dst = scratch.plane(1);
    let bg_h = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("unsharp_blur_h_bg"),
        layout: &blur_pipe_h.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_b.as_entire_binding(),
            }, // src
            wgpu::BindGroupEntry {
                binding: 2,
                resource: kernel_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: buf_a.as_entire_binding(),
            }, // mid
        ],
    });
    let bg_v = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("unsharp_blur_v_bg"),
        layout: &blur_pipe_v.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_a.as_entire_binding(),
            }, // mid
            wgpu::BindGroupEntry {
                binding: 2,
                resource: kernel_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: blur_dst.as_entire_binding(),
            }, // blurred output
        ],
    });
    let blur = BlurJob {
        _kernel_buf: kernel_buf,
        _params_buf: params_buf,
        bg_h,
        bg_v,
    };

    // ── Combine: out = (1+amount)*orig - amount*blurred
    let combine_pipe = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/unsharp_combine.wgsl"),
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
        ],
    );
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct CombineParams {
        n_pixels: u32,
        amount: f32,
        _pad0: u32,
        _pad1: u32,
    }
    let combine_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("unsharp_combine_params"),
        contents: bytemuck::bytes_of(&CombineParams {
            n_pixels: n_pixels as u32,
            amount: up.amount,
            _pad0: 0,
            _pad1: 0,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let combine_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("unsharp_combine_bg"),
        layout: &combine_pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: combine_params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_b.as_entire_binding(),
            }, // a = original
            wgpu::BindGroupEntry {
                binding: 2,
                resource: blur_dst.as_entire_binding(),
            }, // b = blurred
            wgpu::BindGroupEntry {
                binding: 3,
                resource: out_buf.as_entire_binding(),
            }, // out = sharpened
        ],
    });
    let combine = DispatchJob {
        _params_buf: combine_params,
        pipeline: combine_pipe,
        bg: combine_bg,
    };

    // Drop blur_dst's strong ref into UnsharpState via an owned vec.
    // We need to keep it alive for the encoder lifetime; tucking it
    // into the BlurJob is awkward, so use a separate field.
    let mut state = UnsharpState {
        blur,
        combine,
        blur_pipe_h,
        blur_pipe_v,
        out_buf,
    };
    // Leak the blur output into the combine's owned buffers list by
    // creating it inside the state; here we tuck it into a global
    // owner. Simpler: keep it alive via a sidecar field.
    // (Reusing _params_buf would be confusing; just attach as another
    // implicit slot.)
    let _ = blur_dst; // moved into bind groups, lives via wgpu's Arc
    // wgpu::Buffer is Arc-backed under the hood — the bind groups keep
    // it alive. Nothing to leak here.
    let _ = &mut state;
    state
}

#[cfg(feature = "wgpu-backend")]
impl UnsharpState {
    fn encode_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        n_pixels: u32,
        workgroup_size: u32,
        wg_xy: (u32, u32),
        buf_b: &wgpu::Buffer,
        img_bytes: u64,
    ) {
        // Blur H + V.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("unsharp_blur_h"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.blur_pipe_h.pipeline);
            pass.set_bind_group(0, &self.blur.bg_h, &[]);
            pass.dispatch_workgroups(wg_xy.0, wg_xy.1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("unsharp_blur_v"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.blur_pipe_v.pipeline);
            pass.set_bind_group(0, &self.blur.bg_v, &[]);
            pass.dispatch_workgroups(wg_xy.0, wg_xy.1, 1);
        }
        // Combine.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("unsharp_combine"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.combine.pipeline.pipeline);
            pass.set_bind_group(0, &self.combine.bg, &[]);
            pass.dispatch_workgroups(n_pixels.div_ceil(workgroup_size), 1, 1);
        }
        // Copy sharpened result back into buf_b so the downstream
        // readback sees it without needing to know we used a temp.
        encoder.copy_buffer_to_buffer(&self.out_buf, 0, buf_b, 0, img_bytes);
    }
}

/// Pre-built glare pass — owns the noise-gen dispatch, optional blur,
/// and the additive RGB apply.
///
/// CPU equivalent:
/// `emulora_model::glare::{compute_random_glare_amount,
/// add_glare_with_amount}`. Operates on buf_b (the RGB output of
/// scan_spectral) in place; the lognormal noise is held in a fresh
/// scratch buffer, blurred via the existing 3-channel separable
/// Gaussian.
#[cfg(feature = "wgpu-backend")]
struct GlareState {
    _scratch: wgpu::Buffer,
    gen_dispatch: DispatchJob,
    blur: Option<BlurJob>,
    apply_dispatch: DispatchJob,
    blur_pipe_h: CachedPipelineRef,
    blur_pipe_v: CachedPipelineRef,
}

#[cfg(feature = "wgpu-backend")]
#[allow(
    clippy::too_many_arguments,
    reason = "Explicit buffers and per-call tile workspace."
)]
fn build_glare_state(
    device: &wgpu::Device,
    gp: &crate::GlareGpuParams,
    width: u32,
    height: u32,
    buf_a: &wgpu::Buffer,
    buf_b: &wgpu::Buffer,
    backend: &WgpuBackend,
    tile: Option<&Tile<'_>>,
    coordinates: Option<&wgpu::Buffer>,
) -> GlareState {
    use wgpu::util::DeviceExt;
    let n_pixels = (width as usize) * (height as usize);
    let img_bytes = (n_pixels * 3 * 4) as u64;

    let scratch = tile.map_or_else(
        || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("glare_scratch"),
                size: img_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        },
        |t| t.scratch(device, 0),
    );

    // ── Noise generation ──────────────────────────────────────────────
    let gen_pipe = backend.cached_pipeline(
        if coordinates.is_some() {
            tiled_shaders::random(tiled_shaders::GLARE)
        } else {
            tiled_shaders::GLARE
        },
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: false },
            wgpu::BufferBindingType::Uniform,
        ][..2 + usize::from(coordinates.is_some())],
    );
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct GenParams {
        n_pixels: u32,
        base_seed: u32,
        mu: f32,
        sigma: f32,
    }
    let gen_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("glare_gen_params"),
        contents: bytemuck::bytes_of(&GenParams {
            n_pixels: n_pixels as u32,
            base_seed: gp.base_seed,
            mu: gp.mu,
            sigma: gp.sigma,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let gen_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("glare_gen_bg"),
        layout: &gen_pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: gen_params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: scratch.as_entire_binding(),
            },
            border_135_shaders::uniform_entry(coordinates, &gen_params, 2),
        ][..2 + usize::from(coordinates.is_some())],
    });
    let gen_dispatch = DispatchJob {
        _params_buf: gen_params,
        pipeline: gen_pipe,
        bg: gen_bg,
    };

    // ── Optional blur (separable, in place on scratch via buf_a mid) ──
    let blur_layout = &[
        wgpu::BufferBindingType::Uniform,
        wgpu::BufferBindingType::Storage { read_only: true },
        wgpu::BufferBindingType::Storage { read_only: true },
        wgpu::BufferBindingType::Storage { read_only: false },
    ];
    let blur_pipe_h = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/gaussian_blur_h.wgsl"),
        blur_layout,
    );
    let blur_pipe_v = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/gaussian_blur_v.wgsl"),
        blur_layout,
    );
    let blur = if gp.blur_px > 0.0 {
        let sigma = gp.blur_px.max(0.01);
        let radius = fir_blur_radius(sigma);
        let kernel_size = (2 * radius + 1) as usize;
        let sigma_f64 = sigma as f64;
        let two_sigma_sq = 2.0 * sigma_f64 * sigma_f64;
        let r_i32 = radius as i32;
        let mut kernel = Vec::with_capacity(kernel_size);
        for k in 0..kernel_size {
            let x = (k as i32 - r_i32) as f64;
            kernel.push((-x * x / two_sigma_sq).exp());
        }
        let sum: f64 = kernel.iter().sum();
        let kernel_f32: Vec<f32> = kernel.into_iter().map(|v| (v / sum) as f32).collect();

        let kernel_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glare_blur_kernel"),
            contents: bytemuck::cast_slice(&kernel_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct BlurParams {
            width: u32,
            height: u32,
            radius: u32,
            _pad: u32,
        }
        let params = BlurParams {
            width,
            height,
            radius,
            _pad: 0,
        };
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glare_blur_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg_h = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glare_blur_h_bg"),
            layout: &blur_pipe_h.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scratch.as_entire_binding(),
                }, // src (read)
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: kernel_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: buf_a.as_entire_binding(),
                }, // mid
            ],
        });
        let bg_v = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glare_blur_v_bg"),
            layout: &blur_pipe_v.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buf_a.as_entire_binding(),
                }, // mid (read)
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: kernel_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: scratch.as_entire_binding(),
                }, // back into scratch (separate pass — no aliasing)
            ],
        });
        Some(BlurJob {
            _kernel_buf: kernel_buf,
            _params_buf: params_buf,
            bg_h,
            bg_v,
        })
    } else {
        None
    };

    // ── Apply: image[c] += glare_amount * rgb_offset[c] ───────────────
    let apply_pipe = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/glare_apply.wgsl"),
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
        ],
    );
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct ApplyParams {
        n_pixels: u32,
        _pad0: u32,
        _pad1: u32,
        _pad2: u32,
        offset: [f32; 4],
    }
    let apply_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("glare_apply_params"),
        contents: bytemuck::bytes_of(&ApplyParams {
            n_pixels: n_pixels as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            offset: [gp.rgb_offset[0], gp.rgb_offset[1], gp.rgb_offset[2], 0.0],
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let apply_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("glare_apply_bg"),
        layout: &apply_pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: apply_params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: scratch.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buf_b.as_entire_binding(),
            },
        ],
    });
    let apply_dispatch = DispatchJob {
        _params_buf: apply_params,
        pipeline: apply_pipe,
        bg: apply_bg,
    };

    GlareState {
        _scratch: scratch,
        gen_dispatch,
        blur,
        apply_dispatch,
        blur_pipe_h,
        blur_pipe_v,
    }
}

#[cfg(feature = "wgpu-backend")]
impl GlareState {
    fn encode_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        n_pixels: u32,
        workgroup_size: u32,
        wg_xy: (u32, u32),
    ) {
        // 1. Noise generation.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("glare_gen"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.gen_dispatch.pipeline.pipeline);
            pass.set_bind_group(0, &self.gen_dispatch.bg, &[]);
            pass.dispatch_workgroups(n_pixels.div_ceil(workgroup_size), 1, 1);
        }
        // 2. Optional blur.
        if let Some(b) = &self.blur {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("glare_blur_h"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.blur_pipe_h.pipeline);
                pass.set_bind_group(0, &b.bg_h, &[]);
                pass.dispatch_workgroups(wg_xy.0, wg_xy.1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("glare_blur_v"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.blur_pipe_v.pipeline);
                pass.set_bind_group(0, &b.bg_v, &[]);
                pass.dispatch_workgroups(wg_xy.0, wg_xy.1, 1);
            }
        }
        // 3. Apply onto buf_b.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("glare_apply"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.apply_dispatch.pipeline.pipeline);
            pass.set_bind_group(0, &self.apply_dispatch.bg, &[]);
            pass.dispatch_workgroups(n_pixels.div_ceil(workgroup_size), 1, 1);
        }
    }
}

/// Pre-built output gamut compression pass — a single per-pixel dispatch
/// in place on `buf_b` (the scan output), between glare and unsharp,
/// matching the CPU scanning order. Owns the uniform + `C_max` table
/// buffers so they outlive the encoder.
///
/// CPU equivalent: `OutputGamutCompress::compress`.
#[cfg(feature = "wgpu-backend")]
struct GamutState {
    _cmax_buf: wgpu::Buffer,
    dispatch: DispatchJob,
}

#[cfg(feature = "wgpu-backend")]
fn build_gamut_state(
    device: &wgpu::Device,
    gp: &crate::GamutGpuParams<'_>,
    space: emulora_math::colorspace::RgbColorSpace,
    buf_b: &wgpu::Buffer,
    n_pixels: u32,
    backend: &WgpuBackend,
) -> GamutState {
    use wgpu::util::DeviceExt;
    let pipe = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/gamut_compress.wgsl"),
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
        ],
    );
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct GamutParams {
        n_pixels: u32,
        mode: u32,
        n_l: u32,
        n_h: u32,
        knee: [f32; 4],
        lightness: [f32; 4],
        lspace: [f32; 4],
        rgb_to_xyz: [[f32; 4]; 3],
        xyz_to_rgb: [[f32; 4]; 3],
    }
    let (rgb_to_xyz, xyz_to_rgb) = space.d65_matrices();
    let vec4_rows =
        |matrix: [[f64; 3]; 3]| matrix.map(|[x, y, z]| [x as f32, y as f32, z as f32, 0.0]);
    let lightness = match gp.lightness {
        Some([t, l, p]) => [t, l, p, 1.0],
        None => [0.0, 1.0, 1.0, 0.0],
    };
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("gamut_params"),
        contents: bytemuck::bytes_of(&GamutParams {
            n_pixels,
            mode: gp.mode,
            n_l: gp.n_l,
            n_h: gp.n_h,
            knee: [gp.knee[0], gp.knee[1], gp.knee[2], 0.0],
            lightness,
            lspace: [
                gp.l_white,
                gp.l_min,
                gp.l_max,
                if space == emulora_math::colorspace::RgbColorSpace::Srgb {
                    0.0
                } else {
                    1.0
                },
            ],
            rgb_to_xyz: vec4_rows(rgb_to_xyz),
            xyz_to_rgb: vec4_rows(xyz_to_rgb),
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    // aces_rgc carries no table — bind a 1-element placeholder (the shader
    // never reads it on that mode; wgpu requires a non-empty binding).
    let cmax_f32: Vec<f32> = if gp.cmax.is_empty() {
        vec![0.0]
    } else {
        gp.cmax.iter().map(|&v| v as f32).collect()
    };
    let cmax_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("gamut_cmax"),
        contents: bytemuck::cast_slice(&cmax_f32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gamut_bg"),
        layout: &pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: cmax_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buf_b.as_entire_binding(),
            },
        ],
    });
    GamutState {
        _cmax_buf: cmax_buf,
        dispatch: DispatchJob {
            _params_buf: params_buf,
            pipeline: pipe,
            bg,
        },
    }
}

#[cfg(feature = "wgpu-backend")]
impl GamutState {
    fn encode_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        n_pixels: u32,
        workgroup_size: u32,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gamut_compress"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.dispatch.pipeline.pipeline);
        pass.set_bind_group(0, &self.dispatch.bg, &[]);
        pass.dispatch_workgroups(n_pixels.div_ceil(workgroup_size), 1, 1);
    }
}

/// Pre-built grain pass — owns the grain compute bind group plus the
/// optional post-blur pipeline state.
///
/// CPU equivalent: `emulora_model::grain::apply_grain_to_density`.
/// Operates in place on `buf_a` (density_cmy). When `grain_blur > 0.4`,
/// follows up with a separable Gaussian blur that uses `buf_b` as mid
/// (free at this point — DIR's `density_curve_0` already overwrote
/// buf_b's role).
#[cfg(feature = "wgpu-backend")]
struct SimpleGrainState {
    grain_dispatch: DispatchJob,
    blur: Option<BlurJob>,
    blur_pipe_h: CachedPipelineRef,
    blur_pipe_v: CachedPipelineRef,
}

#[cfg(feature = "wgpu-backend")]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the dispatch buffers and geometry explicit at the call site."
)]
fn build_grain_state(
    device: &wgpu::Device,
    gp: &crate::GrainGpuParams,
    width: u32,
    height: u32,
    buf_a: &wgpu::Buffer,
    buf_b: &wgpu::Buffer,
    backend: &WgpuBackend,
    reference: GrainReference,
    coordinates: Option<&wgpu::Buffer>,
    scratch: &mut ScratchPlanes<'_, '_>,
) -> GrainState {
    use wgpu::util::DeviceExt;
    if gp.layers.is_some() {
        return GrainState::Layered(layered_grain::LayeredGrainState::new(
            gp,
            width,
            height,
            buf_a,
            buf_b,
            backend,
            reference,
            coordinates,
            scratch,
        ));
    }
    let n_pixels = (width as usize) * (height as usize);

    let grain_pipe = backend.cached_pipeline(
        if coordinates.is_some() {
            tiled_shaders::random(tiled_shaders::SIMPLE_GRAIN)
        } else {
            tiled_shaders::SIMPLE_GRAIN
        },
        &[
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: false },
            wgpu::BufferBindingType::Uniform,
        ][..2 + usize::from(coordinates.is_some())],
    );
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct GrainParams {
        n_pixels: u32,
        base_seed: u32,
        n_sub_layers: u32,
        monochrome: u32,
        density_min: [f32; 4],
        density_max: [f32; 4],
        n_particles_per_pixel: [f32; 4],
        grain_uniformity: [f32; 4],
        reference: GrainReference,
    }
    let params = GrainParams {
        n_pixels: n_pixels as u32,
        base_seed: gp.base_seed,
        n_sub_layers: gp.n_sub_layers.max(1),
        monochrome: gp.monochrome as u32,
        density_min: [gp.density_min[0], gp.density_min[1], gp.density_min[2], 0.0],
        density_max: [gp.density_max[0], gp.density_max[1], gp.density_max[2], 0.0],
        n_particles_per_pixel: [
            gp.n_particles_per_pixel[0],
            gp.n_particles_per_pixel[1],
            gp.n_particles_per_pixel[2],
            0.0,
        ],
        grain_uniformity: [
            gp.grain_uniformity[0],
            gp.grain_uniformity[1],
            gp.grain_uniformity[2],
            0.0,
        ],
        reference,
    };
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("grain_params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("grain_bg"),
        layout: &grain_pipe.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_a.as_entire_binding(),
            },
            border_135_shaders::uniform_entry(coordinates, &params_buf, 2),
        ][..2 + usize::from(coordinates.is_some())],
    });
    let grain_dispatch = DispatchJob {
        _params_buf: params_buf,
        pipeline: grain_pipe,
        bg,
    };

    // Optional post-blur: blur buf_a → buf_a in place (H writes mid=buf_b,
    // V reads buf_b writes buf_a, separate compute passes so no aliasing).
    let blur_layout = &[
        wgpu::BufferBindingType::Uniform,
        wgpu::BufferBindingType::Storage { read_only: true },
        wgpu::BufferBindingType::Storage { read_only: true },
        wgpu::BufferBindingType::Storage { read_only: false },
    ];
    let blur_pipe_h = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/gaussian_blur_h.wgsl"),
        blur_layout,
    );
    let blur_pipe_v = backend.cached_pipeline(
        include_str!("../../emulora-shaders/wgsl/gaussian_blur_v.wgsl"),
        blur_layout,
    );
    let blur = if gp.grain_blur > 0.4 {
        let sigma = gp.grain_blur.max(0.01);
        let radius = fir_blur_radius(sigma);
        let kernel_size = (2 * radius + 1) as usize;
        let sigma_f64 = sigma as f64;
        let two_sigma_sq = 2.0 * sigma_f64 * sigma_f64;
        let r_i32 = radius as i32;
        let mut kernel = Vec::with_capacity(kernel_size);
        for k in 0..kernel_size {
            let x = (k as i32 - r_i32) as f64;
            kernel.push((-x * x / two_sigma_sq).exp());
        }
        let sum: f64 = kernel.iter().sum();
        let kernel_f32: Vec<f32> = kernel.into_iter().map(|v| (v / sum) as f32).collect();

        let kernel_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("grain_blur_kernel"),
            contents: bytemuck::cast_slice(&kernel_f32),
            usage: wgpu::BufferUsages::STORAGE,
        });
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct BlurParams {
            width: u32,
            height: u32,
            radius: u32,
            _pad: u32,
        }
        let params = BlurParams {
            width,
            height,
            radius,
            _pad: 0,
        };
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("grain_blur_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg_h = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grain_blur_h_bg"),
            layout: &blur_pipe_h.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buf_a.as_entire_binding(),
                }, // src
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: kernel_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: buf_b.as_entire_binding(),
                }, // mid
            ],
        });
        let bg_v = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grain_blur_v_bg"),
            layout: &blur_pipe_v.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buf_b.as_entire_binding(),
                }, // mid
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: kernel_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: buf_a.as_entire_binding(),
                }, // dst (in place)
            ],
        });
        Some(BlurJob {
            _kernel_buf: kernel_buf,
            _params_buf: params_buf,
            bg_h,
            bg_v,
        })
    } else {
        None
    };

    GrainState::Simple(SimpleGrainState {
        grain_dispatch,
        blur,
        blur_pipe_h,
        blur_pipe_v,
    })
}

#[cfg(feature = "wgpu-backend")]
impl SimpleGrainState {
    fn encode_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        n_pixels: u32,
        workgroup_size: u32,
        wg_xy: (u32, u32),
    ) {
        // Grain compute.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("grain_compute"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.grain_dispatch.pipeline.pipeline);
            pass.set_bind_group(0, &self.grain_dispatch.bg, &[]);
            pass.dispatch_workgroups(n_pixels.div_ceil(workgroup_size), 1, 1);
        }
        // Optional post-blur.
        if let Some(b) = &self.blur {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("grain_blur_h"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.blur_pipe_h.pipeline);
                pass.set_bind_group(0, &b.bg_h, &[]);
                pass.dispatch_workgroups(wg_xy.0, wg_xy.1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("grain_blur_v"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.blur_pipe_v.pipeline);
                pass.set_bind_group(0, &b.bg_v, &[]);
                pass.dispatch_workgroups(wg_xy.0, wg_xy.1, 1);
            }
        }
    }
}

/// Detects whether a 1D sequence is uniformly spaced (within tight tolerance).
#[cfg(feature = "wgpu-backend")]
fn is_uniform(xs: &[f64]) -> bool {
    if xs.len() < 3 {
        return true;
    }
    let step = (xs[xs.len() - 1] - xs[0]) / (xs.len() as f64 - 1.0);
    let tol = step.abs() * 1e-9 + 1e-12;
    for i in 1..xs.len() {
        let expected = xs[0] + (i as f64) * step;
        if (xs[i] - expected).abs() > tol {
            return false;
        }
    }
    true
}

#[cfg(feature = "wgpu-backend")]
enum GrainState {
    Simple(SimpleGrainState),
    Layered(layered_grain::LayeredGrainState),
}

#[cfg(feature = "wgpu-backend")]
impl GrainState {
    fn encode_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        n_pixels: u32,
        workgroup_size: u32,
        wg_xy: (u32, u32),
    ) {
        match self {
            Self::Simple(simple) => simple.encode_passes(encoder, n_pixels, workgroup_size, wg_xy),
            Self::Layered(layered) => layered.encode(encoder),
        }
    }
}
