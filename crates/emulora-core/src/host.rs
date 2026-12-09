//! Host entry point for prepared films, shared devices and checked output.
use std::borrow::Cow;
use std::sync::{Arc, Mutex};

use emulora_gpu::{
    ComputeBackend, OutputError, OutputRequestError,
    cpu_backend::CpuBackend,
    output::validate_rgb_image,
    validate_exposure_layers, wgpu,
    wgpu_backend::{DEFAULT_DENSITY_WORKSPACE_BUDGET, TiledExportConfig, WgpuBackend},
};
use emulora_math::{image::ImageBuf, precision::from_f64};
use rayon::prelude::*;

pub use emulora_gpu::{
    DisplayRegion, ExposureLayer, FilmOutput, FilmRenderOptions, Rgb16Image, SourceIdentity,
};

use crate::pipeline::{Pipeline, resize_working_image, working_dimensions};

/// Independent caps, in bytes. In-flight resident work, optical scratch and
/// final output allocations are outside these retention/workspace caps.
#[derive(Clone, Copy, Debug)]
pub struct GpuBudgets {
    pub idle_work_images: u64,
    pub retained_negative: u64,
    pub tiled_density_workspace: u64,
}

impl Default for GpuBudgets {
    fn default() -> Self {
        Self {
            idle_work_images: 1536 * 1024 * 1024,
            retained_negative: 384 * 1024 * 1024,
            tiled_density_workspace: DEFAULT_DENSITY_WORKSPACE_BUDGET,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct GpuConfig {
    pub budgets: GpuBudgets,
    /// Controls RGB16 tile selection and the core size of both tiled formats.
    pub tiled_rgb16: TiledExportConfig,
    pub retain_work_images: bool,
    pub retain_negative: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BackendId {
    Cpu {
        precision_bits: u8,
    },
    Gpu {
        api: wgpu::Backend,
        adapter: String,
        device_type: wgpu::DeviceType,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Route {
    WholeFrame,
    TiledRgb16,
    TiledF32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanSummary {
    pub backend: BackendId,
    pub route: Route,
    /// Complete developed canvas, before any display crop or reduction.
    pub canvas: [u32; 2],
    pub output_size: [u32; 2],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderReceipt {
    pub executed: PlanSummary,
    pub gpu_resident: bool,
    pub wide_iir_carry: bool,
    /// Internal mapped payloads, excluding the completed output transfer.
    /// None means the legacy per-stage GPU path did not count transfers.
    pub internal_cpu_readback_bytes: Option<u64>,
    pub internal_cpu_density_readback_bytes: Option<u64>,
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RenderError {
    #[error(transparent)]
    Output(#[from] OutputError),
    #[error(transparent)]
    Request(#[from] OutputRequestError),
    #[error("the shared device lacks the required Vulkan film compute capabilities")]
    UnsupportedDevice,
    #[error("the requested sink or effect is unavailable for this source, recipe, and device")]
    UnsupportedRoute,
    #[error(
        "temporal grain requires a finite frame and strength, positive spacing, and native-size CPU rendering"
    )]
    InvalidTemporalGrain,
    #[error(transparent)]
    Sink(#[from] std::io::Error),
}

pub enum FrameSource<'a> {
    Single(&'a ImageBuf),
    Exposures(&'a [ExposureLayer<'a>]),
    /// Video transport supplies one already assembled, source-anchored frame.
    Video {
        image: &'a ImageBuf,
        grain: TemporalGrain,
    },
}

/// RGB16 is GPU-packed and tiles full canvases when needed. A region on a
/// GPU sink is a post-development display crop. Float follows the historical
/// CPU/GPU path including the recipe's working scale and multiple exposures.
#[derive(Clone, Copy, Debug)]
pub enum Sink {
    Float,
    /// Full-canvas GPU tiles read back as a contiguous float image.
    TiledExportF32,
    Rgb16 {
        region: Option<DisplayRegion>,
    },
    /// GPU lease with no image readback. Use FramePlan::render_gpu.
    Gpu {
        region: Option<DisplayRegion>,
    },
}

pub enum FrameOutput {
    Float(ImageBuf),
    Rgb16(Rgb16Image),
}

/// One device and resource policy, reusable across prepared films and frames.
pub struct RenderSession {
    backend: Box<dyn ComputeBackend>,
    id: BackendId,
}

impl RenderSession {
    pub fn cpu() -> Self {
        Self::new(Box::new(CpuBackend))
    }

    /// Apply Emulora's existing standalone backend selection policy.
    pub fn standalone() -> Self {
        Self::new(emulora_gpu::select_backend())
    }

    /// Use a caller-owned matching device and queue. When provided, the
    /// caller also uses the submission gate around its own queue submissions.
    pub fn from_shared_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        submission_gate: Option<Arc<Mutex<()>>>,
        config: GpuConfig,
    ) -> Result<Self, RenderError> {
        let limits = device.limits();
        if device.adapter_info().backend != wgpu::Backend::Vulkan
            || !device
                .features()
                .contains(wgpu::Features::PASSTHROUGH_SHADERS)
            || limits.max_compute_invocations_per_workgroup < 1024
            || limits.max_compute_workgroup_size_x < 1024
        {
            return Err(RenderError::UnsupportedDevice);
        }
        let mut gpu = WgpuBackend::from_device_with_submission_lock(device, queue, submission_gate);
        gpu.configure_tiled_export(config.tiled_rgb16);
        gpu.configure_density_workspace_budget_bytes(config.budgets.tiled_density_workspace);
        gpu.configure_work_image_budget_bytes(config.budgets.idle_work_images);
        gpu.configure_negative_cache_budget_bytes(config.budgets.retained_negative);
        gpu.configure_work_images(config.retain_work_images);
        gpu.configure_negative_cache(config.retain_negative);
        Ok(Self::new(Box::new(gpu)))
    }

    /// The requirements to request on an adapter selected by a window host.
    pub fn shared_device_descriptor(
        adapter: &wgpu::Adapter,
    ) -> Option<wgpu::DeviceDescriptor<'static>> {
        let descriptor = WgpuBackend::device_descriptor(adapter);
        let limits = &descriptor.required_limits;
        (adapter.get_info().backend == wgpu::Backend::Vulkan
            && descriptor
                .required_features
                .contains(wgpu::Features::PASSTHROUGH_SHADERS)
            && limits.max_compute_invocations_per_workgroup >= 1024
            && limits.max_compute_workgroup_size_x >= 1024
            && limits.check_limits(&adapter.limits()))
        .then_some(descriptor)
    }

    fn new(backend: Box<dyn ComputeBackend>) -> Self {
        let id = backend.wgpu_backend().map_or(
            BackendId::Cpu {
                precision_bits: if cfg!(feature = "precision-f64") {
                    64
                } else {
                    32
                },
            },
            |gpu| {
                let info = gpu.compute_device().0.adapter_info();
                BackendId::Gpu {
                    api: info.backend,
                    adapter: info.name,
                    device_type: info.device_type,
                }
            },
        );
        Self { backend, id }
    }

    /// Borrow the device's compute interface for existing diagnostic probes.
    pub fn backend(&self) -> &dyn ComputeBackend {
        self.backend.as_ref()
    }

    pub fn backend_id(&self) -> &BackendId {
        &self.id
    }

    pub fn plan<'a>(
        &'a self,
        film: &'a Pipeline,
        source: FrameSource<'a>,
        sink: Sink,
        options: FilmRenderOptions<'a>,
    ) -> Result<FramePlan<'a>, RenderError> {
        options.check_cancelled()?;
        let image = match source {
            FrameSource::Single(image) | FrameSource::Video { image, .. } => image,
            FrameSource::Exposures(layers) => validate_exposure_layers(layers.iter().copied())?,
        };
        validate_rgb_image(image)?;
        let working = working_dimensions(image, film.params.io.upscale_factor);
        let border = film.prepare_border_135(working)?;
        let canvas = border.map_or(working, |border| border.canvas);
        if let FrameSource::Video { grain, .. } = source
            && (self.backend.is_gpu()
                || working != [image.width, image.height]
                || !grain.valid_for(working))
        {
            return Err(RenderError::InvalidTemporalGrain);
        }
        let (route, output_size) = match sink {
            Sink::Float => (Route::WholeFrame, canvas),
            Sink::TiledExportF32 | Sink::Rgb16 { .. } | Sink::Gpu { .. } => {
                let FrameSource::Single(_) = source else {
                    return Err(RenderError::UnsupportedRoute);
                };
                let gpu = self
                    .backend
                    .wgpu_backend()
                    .ok_or(RenderError::UnsupportedRoute)?;
                let region = match sink {
                    Sink::Rgb16 { region } | Sink::Gpu { region } => region,
                    _ => None,
                };
                if let Some(region) = region {
                    region.validate(canvas[0], canvas[1])?;
                }
                if !film.resident_color_route()?.1 {
                    return Err(RenderError::UnsupportedRoute);
                }
                let route = match sink {
                    Sink::TiledExportF32 => Route::TiledF32,
                    Sink::Rgb16 { .. }
                        if gpu.plans_tiled_rgb16(canvas, film.has_highlight_boost(), region) =>
                    {
                        Route::TiledRgb16
                    }
                    _ => Route::WholeFrame,
                };
                (route, region.map_or(canvas, |r| [r.width, r.height]))
            }
        };
        Ok(FramePlan {
            session: self,
            film,
            source,
            sink,
            options,
            summary: PlanSummary {
                backend: self.id.clone(),
                route,
                canvas,
                output_size,
            },
        })
    }
}

pub struct FramePlan<'a> {
    session: &'a RenderSession,
    film: &'a Pipeline,
    source: FrameSource<'a>,
    sink: Sink,
    options: FilmRenderOptions<'a>,
    summary: PlanSummary,
}

impl FramePlan<'_> {
    pub fn summary(&self) -> &PlanSummary {
        &self.summary
    }

    pub fn render(self) -> Result<(FrameOutput, RenderReceipt), RenderError> {
        self.options.check_cancelled()?;
        let backend = self.session.backend();
        match self.sink {
            Sink::Float => {
                let (image, resident) = match self.source {
                    FrameSource::Single(image) => self.film.try_process_input(
                        Cow::Borrowed(image),
                        backend,
                        self.options,
                        None,
                    )?,
                    FrameSource::Video { image, grain } => self.film.try_process_input(
                        Cow::Borrowed(image),
                        backend,
                        self.options,
                        Some(grain),
                    )?,
                    FrameSource::Exposures(layers) => self
                        .film
                        .process_multiple_exposures_reported(layers, backend, self.options)?,
                };
                let counted = (resident || !backend.is_gpu()).then_some(0);
                let report = receipt(self.summary, resident, false, counted, counted);
                Ok((FrameOutput::Float(image), report))
            }
            Sink::TiledExportF32 => {
                let gpu = backend.wgpu_backend().expect("GPU checked by plan");
                let input = self.resident_input();
                let (image, stats) = self
                    .film
                    .try_with_resident_color_params(&input, |params, space| {
                        gpu.render_tiled_f32(params, space, self.options)
                    })?
                    .ok_or(RenderError::UnsupportedRoute)??;
                let report = receipt(
                    self.summary,
                    true,
                    stats.wide_iir_carry,
                    Some(stats.internal_cpu_readback_bytes),
                    Some(stats.internal_cpu_density_readback_bytes),
                );
                Ok((FrameOutput::Float(image), report))
            }
            Sink::Rgb16 { region } => {
                let gpu = backend.wgpu_backend().expect("GPU checked by plan");
                let input = self.resident_input();
                let (image, stats) = self
                    .film
                    .try_with_resident_color_params(&input, |params, space| {
                        gpu.run_film_chain_rgb16_reported(params, space, self.options, region)
                    })?
                    .ok_or(RenderError::UnsupportedRoute)??;
                let route = if stats.tiled {
                    Route::TiledRgb16
                } else {
                    Route::WholeFrame
                };
                debug_assert_eq!(route, self.summary.route);
                let report = receipt(
                    PlanSummary {
                        route,
                        ..self.summary
                    },
                    true,
                    stats.wide_iir_carry,
                    Some(stats.internal_cpu_readback_bytes),
                    Some(stats.internal_cpu_density_readback_bytes),
                );
                Ok((FrameOutput::Rgb16(image), report))
            }
            Sink::Gpu { .. } => Err(RenderError::UnsupportedRoute),
        }
    }

    /// Record a scoped same-device consumer. Copy into host-owned storage
    /// inside the callback. The consumer returns only after GPU completion.
    pub fn render_gpu<R>(
        self,
        consume: impl FnOnce(
            &wgpu::Device,
            &mut wgpu::CommandEncoder,
            FilmOutput<'_>,
        ) -> Result<R, OutputError>,
    ) -> Result<(R, RenderReceipt), RenderError> {
        let Sink::Gpu { region } = self.sink else {
            return Err(RenderError::UnsupportedRoute);
        };
        self.options.check_cancelled()?;
        let gpu = self
            .session
            .backend()
            .wgpu_backend()
            .expect("GPU checked by plan");
        let image = self.resident_input();
        let output = self
            .film
            .try_with_resident_color_params(&image, |params, space| {
                gpu.with_film_output_in_color_space(params, space, self.options, region, consume)
            })?
            .ok_or(RenderError::UnsupportedRoute)??;
        Ok((output, receipt(self.summary, true, false, Some(0), Some(0))))
    }

    fn resident_input(&self) -> Cow<'_, ImageBuf> {
        let FrameSource::Single(image) = self.source else {
            unreachable!("resident sinks require a single input")
        };
        resize_working_image(image, self.film.params.io.upscale_factor)
            .map_or(Cow::Borrowed(image), Cow::Owned)
    }

    /// Deliver the completed frame and return a receipt only if the sink
    /// accepts it. The sink owns external publication and its atomicity.
    pub fn render_into(
        self,
        sink: impl FnOnce(FrameOutput) -> std::io::Result<()>,
    ) -> Result<RenderReceipt, RenderError> {
        let options = self.options;
        let (output, report) = self.render()?;
        options.check_cancelled()?;
        sink(output)?;
        Ok(report)
    }
}

fn receipt(
    executed: PlanSummary,
    gpu_resident: bool,
    wide_iir_carry: bool,
    internal_cpu_readback_bytes: Option<u64>,
    internal_cpu_density_readback_bytes: Option<u64>,
) -> RenderReceipt {
    let report = RenderReceipt {
        executed,
        gpu_resident,
        wide_iir_carry,
        internal_cpu_readback_bytes,
        internal_cpu_density_readback_bytes,
    };
    tracing::debug!(?report, "film frame completed");
    report
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemporalMode {
    Frozen,
    Independent,
    /// Separation between independently keyed temporal nodes, in frames.
    Correlated {
        spacing: u32,
    },
}

/// Opt-in uncalibrated video density residual. Grain coordinates are integer
/// film-plane samples with an absolute source origin. Frame time is in host
/// frame units and is independent of tile order and the rendering thread.
#[derive(Clone, Copy, Debug)]
pub struct TemporalGrain {
    pub origin: [i64; 2],
    pub frame: f64,
    pub seed: u64,
    pub strength: f32,
    pub mode: TemporalMode,
}

impl TemporalGrain {
    fn valid_for(self, extent: [u32; 2]) -> bool {
        self.frame.is_finite()
            && self.frame.abs() < (1u64 << 52) as f64
            && self.strength.is_finite()
            && self.strength >= 0.0
            && self.mode != (TemporalMode::Correlated { spacing: 0 })
            && self
                .origin
                .into_iter()
                .zip(extent)
                .all(|(o, n)| o.checked_add(i64::from(n)).is_some())
    }

    pub(crate) fn apply(self, density: &mut ImageBuf) {
        if self.strength == 0.0 {
            return;
        }
        let (time, next_weight) = match self.mode {
            TemporalMode::Frozen => (0, 0.0),
            TemporalMode::Independent => (self.frame.floor() as i64, 0.0),
            TemporalMode::Correlated { spacing } => {
                let phase = self.frame / f64::from(spacing);
                let node = phase.floor();
                let w = phase - node;
                (node as i64, w * w * (3.0 - 2.0 * w))
            }
        };
        let current_weight = 1.0 - next_weight;
        let norm = (current_weight * current_weight + next_weight * next_weight).sqrt();
        let width = density.width as usize;
        density
            .data
            .par_chunks_exact_mut(3)
            .enumerate()
            .for_each(|(i, pixel)| {
                let x = self.origin[0] + (i % width) as i64;
                let y = self.origin[1] + (i / width) as i64;
                let key = mix(mix(self.seed ^ x as u64) ^ y as u64);
                for (channel, value) in pixel.iter_mut().enumerate() {
                    let field = |node: i64| {
                        let word = mix(mix(key ^ channel as u64) ^ node as u64);
                        // Difference of two uniforms, with zero mean and unit variance.
                        let a = (word >> 32) as u32;
                        let b = word as u32;
                        (f64::from(a) - f64::from(b)) * (6.0_f64.sqrt() / 4294967296.0)
                    };
                    let noise =
                        (current_weight * field(time) + next_weight * field(time + 1)) / norm;
                    *value =
                        (*value + from_f64(noise * f64::from(self.strength))).max(from_f64(0.0));
                }
            });
    }
}

fn mix(value: u64) -> u64 {
    // SplitMix64 finalizer for random-access spatial and temporal keys.
    let value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    let value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    value ^ (value >> 31)
}
