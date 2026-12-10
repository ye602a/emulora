//! Resident multilayer grain. Optional dye clouds and microstructure stay on
//! GPU. Only small curves/parameters cross the CPU boundary, never image data.
use super::grain_iir::{self, GrainJob};
use super::*;
use tiled_pages::GpuPages;
use wgpu::util::DeviceExt;

/// The effective blur radii used both for capability checks and dispatch.
/// Sampling scales radii only after the original cloud/micro activation gates.
struct GrainBlurPlan {
    dye: Option<[[f32; 3]; 3]>,
    micro: Option<[f32; 3]>,
    grain: [f32; 3],
}

impl GrainBlurPlan {
    fn new(gp: &crate::GrainGpuParams) -> Option<Self> {
        let g = gp.layers.as_ref()?;
        let scale = g.output_sampling.map_or(1.0, |v| v[0]);
        Some(Self {
            dye: g.dye_sigma.iter().flatten().any(|s| *s > 0.4).then(|| {
                g.dye_sigma
                    .map(|row| row.map(|s| if s > 0.4 { s * scale } else { 0.0 }))
            }),
            micro: (g.micro_sigma > 0.05 && g.micro_blur > 0.4)
                .then_some([g.micro_blur * scale; 3]),
            grain: [gp.grain_blur * scale; 3],
        })
    }

    fn requires_iir(&self) -> bool {
        self.dye
            .as_ref()
            .is_some_and(|rows| rows.iter().any(uses_iir))
            || self.micro.as_ref().is_some_and(uses_iir)
            || uses_iir(&self.grain)
    }
}

fn uses_iir(sigmas: &[f32; 3]) -> bool {
    sigmas.iter().any(|s| *s >= 3.0)
}

pub(super) fn portable_sigmas_supported(gp: &crate::GrainGpuParams) -> bool {
    steps(gp).into_iter().all(|step| match step {
        Step::Blur { sigmas, .. } => sigmas.into_iter().all(|sigma| sigma <= 260.0),
        _ => true,
    })
}

pub(super) fn requires_iir(gp: &crate::GrainGpuParams) -> bool {
    GrainBlurPlan::new(gp).is_some_and(|plan| plan.requires_iir())
}

fn fir_data(sigmas: [f32; 3]) -> Option<Vec<f32>> {
    sigmas.iter().any(|&s| s > 0.0 && s < 3.0).then(|| {
        let mut data = vec![0.0; 3];
        for c in 0..3 {
            let s = if sigmas[c] < 3.0 {
                f64::from(sigmas[c])
            } else {
                0.0
            };
            let radius = narrow_radius(sigmas[c]) as i32;
            data[c] = radius as f32;
            let kernel: Vec<f64> = (-radius..=radius)
                .map(|x| {
                    if radius == 0 {
                        1.0
                    } else {
                        (-(x * x) as f64 / (2.0 * s * s)).exp()
                    }
                })
                .collect();
            let sum: f64 = kernel.iter().sum();
            data.extend(kernel.iter().map(|x| (x / sum) as f32));
        }
        data
    })
}

fn narrow_radius(s: f32) -> u32 {
    if s > 0.0 && s < 3.0 {
        (3.0 * f64::from(s) + 0.5).floor() as u32
    } else {
        0
    }
}

pub(super) fn finite_halo(gp: &crate::GrainGpuParams) -> u32 {
    let Some(plan) = GrainBlurPlan::new(gp) else {
        return if gp.grain_blur > 0.4 {
            fir_blur_radius(gp.grain_blur)
        } else {
            0
        };
    };
    let radius = |s: [f32; 3]| s.into_iter().map(narrow_radius).max().unwrap_or(0);
    let cloud = plan
        .dye
        .into_iter()
        .flatten()
        .map(radius)
        .max()
        .unwrap_or(0);
    cloud.max(plan.micro.map_or(0, radius)) + radius(plan.grain)
}

#[derive(Clone, Copy)]
enum Plane {
    Density,
    Noise,
    Scratch,
    Accumulator,
    Baseline,
}

enum Step<'a> {
    Pixel {
        op: u32,
        layer: u32,
        values: [f32; 4],
        constants: &'a [f32],
        a: Plane,
        b: Plane,
    },
    Blur {
        sigmas: [f32; 3],
        image: Plane,
        mid: Plane,
    },
}

fn steps(gp: &crate::GrainGpuParams) -> Vec<Step<'_>> {
    use Plane::*;
    let g = gp.layers.as_ref().expect("layered grain parameters");
    let plan = GrainBlurPlan::new(gp).unwrap();
    let mut steps = Vec::new();
    let pixel = |op, layer, values, constants, a, b| Step::Pixel {
        op,
        layer,
        values,
        constants,
        a,
        b,
    };
    if g.output_sampling.is_some() {
        steps.push(pixel(7, 0, [0.; 4], &[0.], Density, Baseline));
    }
    let values = [0.0, 0.0, 0.0, gp.monochrome as u32 as f32];
    if let Some(dye) = plan.dye {
        for (layer, sigmas) in dye.into_iter().enumerate() {
            steps.push(pixel(1, layer as u32, values, &g.packed, Density, Noise));
            steps.push(Step::Blur {
                sigmas,
                image: Noise,
                mid: Scratch,
            });
            steps.push(pixel(5, 0, [0.; 4], &[0.], Accumulator, Noise));
        }
        steps.push(pixel(7, 0, [0.; 4], &[0.], Accumulator, Density));
    } else {
        steps.push(pixel(0, 0, values, &g.packed, Density, Noise));
    }
    let micro = g.micro_sigma > 0.05;
    if micro {
        let sigma = ((1.0 + (g.micro_sigma as f64).powi(2)).ln()).sqrt();
        steps.push(pixel(
            4,
            0,
            [-0.5 * (sigma * sigma) as f32, sigma as f32, 0.0, 0.0],
            &[0.],
            Density,
            Noise,
        ));
        if let Some(sigmas) = plan.micro {
            steps.push(Step::Blur {
                sigmas,
                image: Noise,
                mid: Scratch,
            });
        }
    }
    steps.push(pixel(
        6,
        0,
        [
            gp.density_min[0],
            gp.density_min[1],
            gp.density_min[2],
            micro as u32 as f32,
        ],
        &[0.],
        Density,
        Noise,
    ));
    steps.push(Step::Blur {
        sigmas: plan.grain,
        image: Density,
        mid: Noise,
    });
    if g.output_sampling.is_some() {
        steps.push(pixel(8, 0, [0.; 4], &[0.], Baseline, Density));
    }
    steps
}

struct GrainDispatch<'a> {
    backend: &'a WgpuBackend,
    gp: &'a crate::GrainGpuParams,
    size: [u32; 2],
    reference: GrainReference,
    coordinates: Option<&'a wgpu::Buffer>,
}

impl GrainDispatch<'_> {
    fn job(
        &self,
        op: u32,
        layer: u32,
        values: [f32; 4],
        data: &[f32],
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
    ) -> GrainJob {
        let backend = self.backend;
        let device = &backend.device;
        let gp = self.gp;
        let g = gp.layers.as_ref().unwrap();
        let [width, height] = self.size;
        let n = width * height;
        let groups = n.div_ceil(256);
        let x = groups.min(backend.device.limits().max_compute_workgroups_per_dimension);
        let coordinates = self.coordinates;
        let shader = backend.cached_pipeline(
            if coordinates.is_some() {
                tiled_shaders::random(tiled_shaders::LAYERED_GRAIN)
            } else {
                tiled_shaders::LAYERED_GRAIN
            },
            &[
                wgpu::BufferBindingType::Uniform,
                wgpu::BufferBindingType::Storage { read_only: false },
                wgpu::BufferBindingType::Storage { read_only: false },
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Uniform,
            ][..4 + usize::from(coordinates.is_some())],
        );
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct Params {
            shape: [u32; 4],
            control: [u32; 4],
            values: [f32; 4],
            sampling: [f32; 4],
            reference: GrainReference,
        }
        let params = Params {
            reference: self.reference,
            shape: [n, width, height, gp.base_seed],
            control: [g.curve_len, g.positive as u32, op, layer],
            values,
            sampling: g.output_sampling.map_or([0.; 4], |v| [v[0], v[1], 1., 0.]),
        };
        let pb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("layered_grain_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let db = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("layered_grain_constants"),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("layered_grain"),
            layout: &shader.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pb.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dst.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: db.as_entire_binding(),
                },
                border_135_shaders::uniform_entry(coordinates, &pb, 4),
            ][..4 + usize::from(coordinates.is_some())],
        });
        (
            DispatchJob {
                _params_buf: pb,
                pipeline: shader,
                bg,
            },
            (x, groups.div_ceil(x)),
        )
    }
}

fn encode_job(encoder: &mut wgpu::CommandEncoder, (job, groups): &GrainJob) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("multilayer_grain"),
        timestamp_writes: None,
    });
    pass.set_pipeline(&job.pipeline.pipeline);
    pass.set_bind_group(0, &job.bg, &[]);
    pass.dispatch_workgroups(groups.0, groups.1, 1);
}

pub(super) struct LayeredGrainState {
    jobs: Vec<GrainJob>,
    accumulator: Option<wgpu::Buffer>,
    _scratch: Option<wgpu::Buffer>,
    _baseline: Option<wgpu::Buffer>,
}

impl LayeredGrainState {
    #[allow(
        clippy::too_many_arguments,
        reason = "Explicit GPU work buffers and geometry."
    )]
    pub(super) fn new(
        device: &wgpu::Device,
        gp: &crate::GrainGpuParams,
        width: u32,
        height: u32,
        a: &wgpu::Buffer,
        b: &wgpu::Buffer,
        backend: &WgpuBackend,
        reference: GrainReference,
        coordinates: Option<&wgpu::Buffer>,
        tile: Option<&Tile<'_>>,
    ) -> Self {
        let g = gp.layers.as_ref().expect("layered grain parameters");
        let plan = GrainBlurPlan::new(gp).unwrap();
        let alloc = |slot| {
            if let Some(tile) = tile {
                return tile.scratch(device, slot);
            }
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("layered_grain_scratch"),
                size: u64::from(width) * u64::from(height) * 12,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let accumulator = plan.dye.as_ref().map(|_| alloc(0));
        let scratch = (plan.dye.is_some() || plan.micro.is_some()).then(|| alloc(1));
        let baseline = g.output_sampling.map(|_| alloc(2));
        let plane = |id| match id {
            Plane::Density => a,
            Plane::Noise => b,
            Plane::Scratch => scratch.as_ref().unwrap(),
            Plane::Accumulator => accumulator.as_ref().unwrap(),
            Plane::Baseline => baseline.as_ref().unwrap(),
        };
        let dispatch = GrainDispatch {
            backend,
            gp,
            size: [width, height],
            reference,
            coordinates,
        };
        let mut jobs = Vec::new();
        for step in steps(gp) {
            match step {
                Step::Pixel {
                    op,
                    layer,
                    values,
                    constants,
                    a,
                    b,
                    ..
                } => {
                    jobs.push(dispatch.job(op, layer, values, constants, plane(a), plane(b)));
                }
                Step::Blur { sigmas, image, mid } => {
                    let (src, mid) = (plane(image), plane(mid));
                    if let Some(data) = fir_data(sigmas) {
                        // SciPy-compatible reflect FIR: vertical then horizontal.
                        jobs.push(dispatch.job(3, 0, [0.; 4], &data, src, mid));
                        jobs.push(dispatch.job(2, 0, [0.; 4], &data, mid, src));
                    }
                    if uses_iir(&sigmas) {
                        grain_iir::append_pass(
                            &mut jobs, backend, width, height, sigmas, 1, src, mid,
                        );
                        grain_iir::append_pass(
                            &mut jobs, backend, width, height, sigmas, 0, mid, src,
                        );
                    }
                }
            }
        }
        Self {
            jobs,
            accumulator,
            _scratch: scratch,
            _baseline: baseline,
        }
    }

    pub(super) fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(accumulator) = &self.accumulator {
            encoder.clear_buffer(accumulator, 0, None);
        }
        for job in &self.jobs {
            encode_job(encoder, job);
        }
    }
}

// A limit for this request's density pages, FIR scratch and carry. The
// existing render tiles and coarse diffusion grids have their own workspace.
pub const DEFAULT_DENSITY_WORKSPACE_BUDGET: u64 = 1024 * 1024 * 1024;

// Cascaded cloud/micro and final grain filters each need their own decay
// apron. The approximation is made at the ROI boundary, never at a tile seam.
pub(super) fn iir_apron(gp: &crate::GrainGpuParams) -> u32 {
    let plan = GrainBlurPlan::new(gp).expect("layered grain");
    let radius = |s: [f32; 3]| (8.0 * s.into_iter().fold(0.0, f32::max)).ceil() as u32;
    let cloud = plan
        .dye
        .into_iter()
        .flatten()
        .map(radius)
        .max()
        .unwrap_or(0);
    cloud.max(plan.micro.map_or(0, radius)) + radius(plan.grain) + finite_halo(gp)
}

fn density_workspace_bytes(canvas: [u32; 2], planes: u64, side: u32, fir_halo: Option<u32>) -> u64 {
    let pixels = |[w, h]: [u32; 2]| u64::from(w) * u64::from(h);
    let fir_bytes = fir_halo.map_or(0, |halo| {
        pixels(canvas.map(|v| v.min(side + 2 * halo))) * 2 * 12
    });
    let stripe =
        pixels([canvas[0], canvas[1].min(side)]).max(pixels([canvas[0].min(side), canvas[1]]));
    (pixels(canvas) * planes + stripe) * 12 + fir_bytes + grain_iir::carry_bytes(side)
}

pub(super) struct TiledGrain<'a> {
    backend: &'a WgpuBackend,
    gp: &'a crate::GrainGpuParams,
    reference: GrainReference,
    canvas_width: u32,
    workspace_bytes: u64,
    options: FilmRenderOptions<'a>,
    steps: Vec<Step<'a>>,
    pages: [Option<GpuPages>; 5],
    carry: wgpu::Buffer,
    workspace: tiled::TileWorkspace,
}

impl<'a> TiledGrain<'a> {
    pub(super) fn new(
        backend: &'a WgpuBackend,
        gp: &'a crate::GrainGpuParams,
        region: tiled::Rect,
        canvas_width: u32,
        reference: GrainReference,
        options: FilmRenderOptions<'a>,
    ) -> Result<Self, OutputError> {
        let canvas = region.size;
        let steps = steps(gp);
        let mut used = [false; 5];
        let mut fir_halo = None;
        for step in &steps {
            let (a, b) = match step {
                Step::Pixel { a, b, .. } => (*a, *b),
                Step::Blur { sigmas, image, .. } => {
                    if sigmas.iter().any(|&s| s > 0.0 && s < 3.0) {
                        let radius = sigmas.iter().copied().map(narrow_radius).max().unwrap();
                        fir_halo = Some(fir_halo.unwrap_or(0).max(radius));
                    }
                    (*image, *image)
                }
            };
            used[a as usize] = true;
            used[b as usize] = true;
        }
        let halo = fir_halo.unwrap_or(0);
        let limit = backend.device.limits();
        let mut side = backend
            .tile_side(canvas, &tiled::Dependencies { halo }, false)?
            .min(256);
        // Core size controls the output schedule. Avoid millions of tiny
        // storage allocations when a caller deliberately selects a tiny core.
        if side < 32 && tiled::plane_fits(canvas.map(|v| v.min(32 + 2 * halo)), &limit, false) {
            side = 32;
        }
        let carry_bytes = grain_iir::carry_bytes(side);
        let bytes = density_workspace_bytes(
            canvas,
            used.iter().filter(|&&v| v).count() as u64,
            side,
            fir_halo,
        );
        if bytes > backend.density_workspace_budget || carry_bytes > tiled::plane_limit(&limit) {
            tracing::warn!(
                bytes,
                budget = backend.density_workspace_budget,
                "tiled grain workspace exceeds its GPU budget"
            );
            return Err(OutputError::DeviceLimitExceeded);
        }
        options.check_cancelled()?;
        let scope = backend
            .device
            .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let pages =
            used.map(|used| used.then(|| GpuPages::in_region(&backend.device, region, side)));
        let carry = backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tiled_grain_iir_carry"),
            size: carry_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        if pollster::block_on(scope.pop()).is_some() {
            return Err(OutputError::DeviceLimitExceeded);
        }
        tracing::debug!(
            bytes,
            page_side = side,
            "allocated GPU density pages and IIR carry"
        );
        Ok(Self {
            backend,
            gp,
            reference,
            canvas_width,
            workspace_bytes: bytes,
            options,
            steps,
            pages,
            carry,
            workspace: tiled::TileWorkspace::default(),
        })
    }

    pub(super) fn workspace_bytes(&self) -> u64 {
        self.workspace_bytes
    }

    pub(super) fn density(&self) -> &GpuPages {
        self.pages[Plane::Density as usize].as_ref().unwrap()
    }

    pub(super) fn run(mut self) -> Result<GpuPages, OutputError> {
        let steps = std::mem::take(&mut self.steps);
        for step in steps {
            self.options.check_cancelled()?;
            match step {
                Step::Pixel {
                    op,
                    layer,
                    values,
                    constants,
                    a,
                    b,
                } => {
                    let src = self.pages[a as usize].as_ref().unwrap();
                    let dst = self.pages[b as usize].as_ref().unwrap();
                    for ((rect, input), (_, output)) in src.iter().zip(dst.iter()) {
                        self.options.check_cancelled()?;
                        let coordinates =
                            tiled::coordinates(&self.backend.device, *rect, self.canvas_width);
                        let dispatch = GrainDispatch {
                            backend: self.backend,
                            gp: self.gp,
                            size: rect.size,
                            reference: self.reference,
                            coordinates: Some(&coordinates),
                        };
                        let mut encoder = self
                            .backend
                            .device
                            .create_command_encoder(&Default::default());
                        encode_job(
                            &mut encoder,
                            &dispatch.job(op, layer, values, constants, input, output),
                        );
                        self.backend.submit_tile(encoder, self.options)?;
                    }
                }
                Step::Blur { sigmas, image, .. } => self.blur(sigmas, image as usize)?,
            }
        }
        self.options.check_cancelled()?;
        Ok(self.pages[Plane::Density as usize].take().unwrap())
    }

    fn blur(&self, sigmas: [f32; 3], image: usize) -> Result<(), OutputError> {
        let pages = self.pages[image].as_ref().unwrap();
        let fir = fir_data(sigmas);
        let iir = uses_iir(&sigmas).then(|| grain_iir::SegmentPipeline::new(self.backend, sigmas));
        // Finish both FIR axes before any IIR, as in the resident path. The
        // filters operate on disjoint channels for mixed-radius blurs.
        if let Some(data) = &fir {
            for axis in [0, 1] {
                let scratch = stripe_buffers(self.backend, pages, axis);
                for stripe in 0..pages.grid()[axis] {
                    self.fir_stripe(pages, &scratch, axis, stripe, sigmas, data)?;
                }
            }
        }
        if let Some(iir) = iir {
            for axis in [1, 0] {
                let scratch = stripe_buffers(self.backend, pages, axis);
                for stripe in 0..pages.grid()[axis] {
                    for reverse in [false, true] {
                        sweep_stripe(
                            self.backend,
                            &iir,
                            pages,
                            &scratch,
                            &self.carry,
                            axis,
                            stripe,
                            reverse,
                            self.options,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    fn fir_stripe(
        &self,
        pages: &GpuPages,
        scratch: &[wgpu::Buffer],
        axis: usize,
        stripe: u32,
        sigmas: [f32; 3],
        data: &[f32],
    ) -> Result<(), OutputError> {
        let halo = sigmas.into_iter().map(narrow_radius).max().unwrap();
        let backend = self.backend;
        let mut encoder = backend.device.create_command_encoder(&Default::default());
        for (i, target) in scratch.iter().enumerate() {
            self.options.check_cancelled()?;
            let &(core, _) = pages.page(stripe_location(axis, stripe, i as u32));
            let mut eval = core;
            let filter_axis = 1 - axis;
            eval.origin[filter_axis] = core.origin[filter_axis]
                .saturating_sub(halo)
                .max(pages.region.origin[filter_axis]);
            eval.size[filter_axis] = core.end()[filter_axis]
                .saturating_add(halo)
                .min(pages.region.end()[filter_axis])
                - eval.origin[filter_axis];
            let a = self.workspace.plane(&backend.device, "grain_fir_a", eval);
            let b = self.workspace.plane(&backend.device, "grain_fir_b", eval);
            pages.read(backend, &mut encoder, (&a, eval));
            let dispatch = GrainDispatch {
                backend,
                gp: self.gp,
                size: eval.size,
                reference: self.reference,
                coordinates: None,
            };
            let op = if axis == 0 { 3 } else { 2 };
            encode_job(&mut encoder, &dispatch.job(op, 0, [0.; 4], data, &a, &b));
            tiled_pages::copy_rgb(backend, &mut encoder, (&b, eval), (target, core), core);
        }
        // Every input on this stripe has been consumed before any copy-back.
        for (i, source) in scratch.iter().enumerate() {
            let (core, target) = pages.page(stripe_location(axis, stripe, i as u32));
            encoder.copy_buffer_to_buffer(source, 0, target, 0, core.samples() as u64 * 4);
        }
        backend.submit_tile(encoder, self.options)
    }
}

fn stripe_location(axis: usize, stripe: u32, segment: u32) -> [u32; 2] {
    if axis == 1 {
        [segment, stripe]
    } else {
        [stripe, segment]
    }
}

fn stripe_buffers(backend: &WgpuBackend, pages: &GpuPages, axis: usize) -> Vec<wgpu::Buffer> {
    (0..pages.grid()[1 - axis])
        .map(|segment| {
            let (rect, _) = pages.page(stripe_location(axis, 0, segment));
            backend.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tiled grain stripe"),
                size: rect.samples() as u64 * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn sweep_stripe(
    backend: &WgpuBackend,
    iir: &grain_iir::SegmentPipeline<'_>,
    pages: &GpuPages,
    scratch: &[wgpu::Buffer],
    carry: &wgpu::Buffer,
    axis: usize,
    stripe: u32,
    reverse: bool,
    options: FilmRenderOptions<'_>,
) -> Result<(), OutputError> {
    const SEGMENTS_PER_SUBMISSION: usize = 8;
    let count = scratch.len();
    for base in (0..count).step_by(SEGMENTS_PER_SUBMISSION) {
        options.check_cancelled()?;
        let mut encoder = backend.device.create_command_encoder(&Default::default());
        for ordinal in base..(base + SEGMENTS_PER_SUBMISSION).min(count) {
            let pos = if reverse {
                count - 1 - ordinal
            } else {
                ordinal
            };
            let (rect, page) = pages.page(stripe_location(axis, stripe, pos as u32));
            let (input, output) = if reverse {
                (&scratch[pos], page)
            } else {
                (page, &scratch[pos])
            };
            let job = iir.job(
                rect.size,
                axis,
                reverse,
                ordinal == 0,
                [input, output, carry],
            );
            encode_job(&mut encoder, &job);
        }
        backend.submit_tile(encoder, options)?;
        tracing::debug!(target: "emulora_gpu::tiled_export::iir_batch", axis, reverse, stripe, base);
    }
    options.check_cancelled()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_carry_matches_forward_high_words_and_legacy_two_axis_output() {
        let Some(backend) = WgpuBackend::new() else {
            assert!(std::env::var_os("EMULORA_REQUIRE_GPU").is_none());
            return;
        };
        println!(
            "carry Vulkan adapter: {}",
            backend.device.adapter_info().name
        );
        for (canvas, sigmas) in [
            ([513, 127], [64.0, 3.0, 0.0]),
            ([1, 131], [0.0, 130.0, 2.5]),
            ([137, 1], [260.0, 0.0, 130.0]),
        ] {
            check_segmented_iir(&backend, canvas, sigmas);
        }
    }

    fn check_segmented_iir(backend: &WgpuBackend, canvas: [u32; 2], sigmas: [f32; 3]) {
        let full = tiled::Rect {
            origin: [0, 0],
            size: canvas,
        };
        let workspace = tiled::TileWorkspace::default();
        let a = workspace.plane(&backend.device, "iir_reference_input", full);
        let b = workspace.plane(&backend.device, "iir_reference_intermediate", full);
        let read = workspace.plane(&backend.device, "carry_result", full);
        let input: Vec<f32> = (0..full.samples())
            .map(|i| {
                ((i * 307) % 997) as f32 / 648.0
                    + if i / 3 % canvas[0] as usize >= canvas[0] as usize / 2 {
                        0.7
                    } else {
                        0.0
                    }
            })
            .collect();
        backend
            .queue
            .write_buffer(&a, 0, bytemuck::cast_slice(&input));
        let options = FilmRenderOptions::default();
        let iir = grain_iir::SegmentPipeline::new(backend, sigmas);
        let carry = backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("carry_test"),
            size: grain_iir::carry_bytes(canvas[0].max(canvas[1])),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let pages = GpuPages::new(&backend.device, canvas, 53);
        let forward_pages = GpuPages::new(&backend.device, canvas, 53);
        let new_encoder = || backend.device.create_command_encoder(&Default::default());
        let read_buffer = |encoder, buffer| {
            backend
                .read_tile_buffer(encoder, buffer, &workspace, options)
                .unwrap()
        };
        let read_pages = |pages: &GpuPages| {
            let mut encoder = new_encoder();
            pages.read(backend, &mut encoder, (&read, full));
            read_buffer(encoder, &read)
        };
        let assert_bits = |actual: Vec<f32>, expected: Vec<f32>, stage: &str| {
            assert_eq!(actual.len(), expected.len());
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "carry mismatch on {canvas:?} {sigmas:?} {stage}"
            );
        };
        let mut encoder = new_encoder();
        pages.write(backend, &mut encoder, (&a, full), full);
        backend.submit_tile(encoder, options).unwrap();
        for (axis, legacy_source, legacy_target) in [(1, &a, &b), (0, &b, &a)] {
            let mut encoder = new_encoder();
            encode_job(
                &mut encoder,
                &iir.job(
                    canvas,
                    axis,
                    false,
                    true,
                    [legacy_source, legacy_target, &carry],
                ),
            );
            let expected_forward = read_buffer(encoder, legacy_target);
            let scratch = stripe_buffers(backend, &pages, axis);
            for stripe in 0..pages.grid()[axis] {
                sweep_stripe(
                    backend, &iir, &pages, &scratch, &carry, axis, stripe, false, options,
                )
                .unwrap();
                let mut encoder = new_encoder();
                for (pos, buffer) in scratch.iter().enumerate() {
                    let (rect, destination) =
                        forward_pages.page(stripe_location(axis, stripe, pos as u32));
                    encoder.copy_buffer_to_buffer(
                        buffer,
                        0,
                        destination,
                        0,
                        rect.samples() as u64 * 4,
                    );
                }
                backend.submit_tile(encoder, options).unwrap();
                sweep_stripe(
                    backend, &iir, &pages, &scratch, &carry, axis, stripe, true, options,
                )
                .unwrap();
            }
            assert_bits(
                read_pages(&forward_pages),
                expected_forward,
                "forward high words",
            );

            let mut jobs = Vec::new();
            grain_iir::append_pass(
                &mut jobs,
                backend,
                canvas[0],
                canvas[1],
                sigmas,
                axis as u32,
                legacy_source,
                legacy_target,
            );
            let mut encoder = new_encoder();
            encode_job(&mut encoder, &jobs[0]);
            assert_bits(
                read_pages(&pages),
                read_buffer(encoder, legacy_target),
                "legacy complete axis",
            );
        }
    }

    #[test]
    fn wide_grain_rejects_over_budget_pages_before_allocation() {
        let Some(backend) = WgpuBackend::new() else {
            assert!(std::env::var_os("EMULORA_REQUIRE_GPU").is_none());
            return;
        };
        let mut gp = parameters();
        gp.grain_blur = 64.0;
        let attempt = TiledGrain::new(
            &backend,
            &gp,
            tiled::Rect {
                origin: [0, 0],
                size: [16000, 12000],
            },
            16000,
            GrainReference::default(),
            FilmRenderOptions::default(),
        );
        assert!(matches!(attempt, Err(OutputError::DeviceLimitExceeded)));
    }

    fn render(backend: &WgpuBackend, gp: &crate::GrainGpuParams) -> Vec<f32> {
        render_size(backend, gp, [256, 256])
    }
    fn render_size(
        backend: &WgpuBackend,
        gp: &crate::GrainGpuParams,
        [width, height]: [u32; 2],
    ) -> Vec<f32> {
        let n = (width * height) as usize;
        let input = vec![1.5f32; n * 3];
        let bytes = (n * 12) as u64;
        let a = backend
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("grain_test_input"),
                contents: bytemuck::cast_slice(&input),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
        let b = backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let output = backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let state = super::super::build_grain_state(
            &backend.device,
            gp,
            width,
            height,
            &a,
            &b,
            backend,
            backend.grain_reference.unwrap_or_default(),
            None,
            None,
        );
        let mut first: Option<Vec<f32>> = None;
        for _ in 0..2 {
            backend
                .queue
                .write_buffer(&a, 0, bytemuck::cast_slice(&input));
            let mut encoder = backend.device.create_command_encoder(&Default::default());
            state.encode_passes(
                &mut encoder,
                n as u32,
                width,
                (width.div_ceil(16), height.div_ceil(16)),
            );
            encoder.copy_buffer_to_buffer(&a, 0, &output, 0, bytes);
            backend.queue.submit(Some(encoder.finish()));
            let slice = output.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
            backend
                .device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .expect("GPU work completion");
            rx.recv().unwrap().unwrap();
            let mapped = slice.get_mapped_range().expect("completed buffer mapping");
            let result: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
            drop(mapped);
            output.unmap();
            if let Some(previous) = &first {
                assert!(
                    previous == &result,
                    "cached GPU grain state must not accumulate previous image data"
                );
            } else {
                first = Some(result);
            }
        }
        first.unwrap()
    }
    fn stats(v: &[f32]) -> (f64, f64) {
        let vals: Vec<f64> = v.iter().step_by(3).map(|x| *x as f64).collect();
        assert!(vals.iter().all(|x| x.is_finite()));
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        (
            mean,
            vals.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / vals.len() as f64,
        )
    }
    fn parameters() -> crate::GrainGpuParams {
        let mut packed = vec![
            0.,
            0.,
            0.,
            3.,
            3.,
            3.,
            1. / 3.,
            1. / 3.,
            1. / 3.,
            0.,
            0.,
            0.,
        ];
        packed.extend([0.; 9]);
        for _ in 0..3 {
            packed.extend([0.5, 1., 1.5]);
        }
        for _ in 0..3 {
            for sl in 0..3 {
                packed.extend([0., 0.5 * (sl + 1) as f32, 30. + 10. * sl as f32, 0.98]);
            }
        }
        crate::GrainGpuParams {
            layers: Some(crate::LayeredGrainGpuParams {
                output_sampling: None,
                curve_len: 2,
                positive: false,
                packed,
                dye_sigma: [[0.; 3]; 3],
                micro_sigma: 0.,
                micro_blur: 0.,
            }),
            density_min: [0.; 3],
            density_max: [3.; 3],
            n_particles_per_pixel: [1.; 3],
            grain_uniformity: [0.98; 3],
            n_sub_layers: 1,
            base_seed: 0,
            grain_blur: 0.,
            monochrome: false,
        }
    }

    #[test]
    fn border_continues_source_grain_without_repeating_the_edge() {
        let Some(mut backend) = WgpuBackend::new() else {
            assert!(std::env::var_os("EMULORA_REQUIRE_GPU").is_none());
            return;
        };
        let reference = GrainReference::new([1., 0., 0., 0., 1., 0.], [32, 32], 32);
        for sampling in [None, Some([2., 1.])] {
            let mut gp = parameters();
            gp.layers.as_mut().unwrap().output_sampling = sampling;
            backend.configure_grain_reference(Some(reference));
            let original = render_size(&backend, &gp, [32, 32]);
            backend.configure_grain_reference(Some(reference.in_canvas([8, 0], 48)));
            let expanded = render_size(&backend, &gp, [48, 32]);
            for (old_row, new_row) in original
                .as_chunks::<{ 32 * 3 }>()
                .0
                .iter()
                .zip(expanded.as_chunks::<{ 48 * 3 }>().0)
            {
                assert_eq!(old_row.as_slice(), &new_row[8 * 3..40 * 3]);
            }
            for x in [0, 46] {
                assert!((0..32).any(|y| {
                    let i = (y * 48 + x) * 3;
                    expanded[i..i + 3] != expanded[i + 3..i + 6]
                }));
            }
        }
    }

    #[test]
    fn actual_gpu_multilayer_requires_iir_capability_before_cache_or_consumer() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = match pollster::block_on(
            instance.request_adapter(&wgpu::RequestAdapterOptions::default()),
        ) {
            Ok(adapter) => adapter,
            Err(error) => {
                assert!(std::env::var_os("EMULORA_REQUIRE_GPU").is_none(), "{error}");
                eprintln!("SKIP: no Vulkan adapter for grain capability test: {error}");
                return;
            }
        };
        // A narrow-grain device deliberately has no passthrough shader feature.
        // The same valid device must stay usable after a wide-grain rejection.
        let mut descriptor = WgpuBackend::device_descriptor(&adapter);
        descriptor.required_features = wgpu::Features::empty();
        let (device, queue) = pollster::block_on(adapter.request_device(&descriptor))
            .expect("narrow-grain test device");
        let backend = WgpuBackend::from_device(device, queue);
        backend.configure_work_images(true);
        backend.configure_negative_cache(true);
        let input = ImageBuf::from_data(2, 2, f32_to_scalars(vec![0.18; 12]));
        let options = crate::FilmRenderOptions {
            source: Some(crate::SourceIdentity(11)),
            ..Default::default()
        };
        // Small, valid spectral inputs keep this a public full-chain check,
        // without relying on a particular film profile or malformed dummy data.
        let chain = |grain| crate::FilmChainParams {
            negative_bleach: None,
            print_bleach_bypass: 0.0,
            negative_hue: None,
            border_135: None,
            image: &input,
            front: crate::FrontPass::Mallett2019 {
                matrix: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            },
            film_log_exposure: &[-3., 1.],
            film_density_curves_normalized: &[[0.; 3], [3.; 3]],
            film_gamma: 1.,
            film_channel_density: &[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            film_base_density: &[0.; 3],
            print_illuminant: &[1.; 3],
            print_sensitivity: &[[1.; 3]; 3],
            print_normalization_factor: 1.,
            print_log_exposure: &[-3., 1.],
            print_density_curves: &[[0.; 3], [3.; 3]],
            print_gamma: 1.,
            print_channel_density: &[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            print_base_density: &[0.; 3],
            preflash: [0.; 3],
            viewing_illuminant: &[1.; 3],
            scan_normalization: 1.,
            scan_xyz_to_rgb: &[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            bw_xyz_remap: None,
            scan_film: true,
            halation: None,
            dir_couplers: None,
            grain: Some(grain),
            glare: None,
            gamut: None,
            unsharp: None,
            camera_lens_blur_px: None,
            scanner_lens_blur_px: None,
            highlight_boost: None,
            diffusion: None,
            enlarger_diffusion: None,
            print_exposure_scale: 1.,
            output_cctf_encoding: false,
            output_unclamped_linear: false,
        };
        let baseline = backend
            .run_film_chain_with_options(&chain(parameters()), options)
            .expect("unblurred multilayer grain needs no IIR capability");
        assert!(baseline.data.iter().all(|v| v.is_finite()));
        let before_cache = backend.negative_cache_stats();
        let before_work = backend.work_image_bytes();
        assert!(before_cache.resident_bytes > 0 && before_work > 0);

        // Each possible source of an IIR pass, including output-space scaling,
        // must reject before taking a retained pair or replacing a density key.
        for case in 0..5 {
            let mut gp = parameters();
            match case {
                0 => gp.grain_blur = 3.,
                1 => {
                    gp.grain_blur = 1.5;
                    gp.layers.as_mut().unwrap().output_sampling = Some([2., 1.]);
                }
                2 => gp.layers.as_mut().unwrap().dye_sigma[1][2] = 3.,
                3 => {
                    let g = gp.layers.as_mut().unwrap();
                    g.dye_sigma[0][0] = 1.5;
                    g.output_sampling = Some([2., 1.]);
                }
                4 => {
                    let g = gp.layers.as_mut().unwrap();
                    g.micro_sigma = 0.3;
                    g.micro_blur = 1.5;
                    g.output_sampling = Some([2., 1.]);
                }
                _ => unreachable!(),
            }
            let called = std::cell::Cell::new(false);
            let result = backend.with_film_output(&chain(gp), options, None, |_, _, _| {
                called.set(true);
                Ok(())
            });
            assert_eq!(result, Err(OutputError::UnsupportedGrainIir), "case {case}");
            assert!(
                !called.get(),
                "unsupported grain must not invoke the consumer"
            );
            assert_eq!(backend.negative_cache_stats(), before_cache);
            assert_eq!(backend.work_image_bytes(), before_work);
        }

        // Original activation thresholds and scaled narrow radii still work.
        // The legacy sampler uses its own FIR implementation even for sigma 3+.
        for case in 0..4 {
            let mut gp = parameters();
            match case {
                0 => gp.grain_blur = 2.999,
                1 => {
                    let g = gp.layers.as_mut().unwrap();
                    g.dye_sigma = [[0.4; 3]; 3];
                    g.micro_sigma = 0.05;
                    g.micro_blur = 100.;
                    g.output_sampling = Some([20., 1.]);
                }
                2 => {
                    gp.grain_blur = 4.;
                    let g = gp.layers.as_mut().unwrap();
                    g.dye_sigma[0][1] = 4.;
                    g.micro_sigma = 0.3;
                    g.micro_blur = 4.;
                    g.output_sampling = Some([0.5, 1.]);
                }
                3 => {
                    gp.layers = None;
                    gp.grain_blur = 12.;
                }
                _ => unreachable!(),
            }
            let out = backend
                .run_film_chain_with_options(&chain(gp), options)
                .expect("narrow and legacy grain remain available");
            assert_eq!((out.width, out.height), (2, 2));
            assert!(out.data.iter().all(|v| v.is_finite()), "case {case}");
        }
    }

    #[test]
    fn actual_gpu_grain_follows_source_coordinates() {
        let mut backend = WgpuBackend::new().expect("real GPU required");
        for mode in 0..4 {
            let mut gp = parameters();
            if mode == 0 {
                gp.layers = None;
            }
            if mode == 2 {
                gp.layers.as_mut().unwrap().output_sampling = Some([2., 1.]);
            }
            if mode == 3 {
                gp.layers.as_mut().unwrap().micro_sigma = 0.3;
            }
            backend.configure_grain_reference(None);
            let full = render(&backend, &gp);
            let original = full.clone();
            // Integer translations, 90-degree rotation and reduced input all
            // select independently known original pixel coordinates.
            for (matrix, size, kind) in [
                ([1., 0., 37., 0., 1., 23.], [64, 48], 0),
                ([0., 1., 37., -1., 0., 87.], [64, 48], 1),
                ([2., 0., 0., 0., 2., 0.], [128, 128], 2),
                ([0.6, 0.8, 40., -0.8, 0.6, 120.], [64, 48], 3),
            ] {
                backend.configure_grain_reference(Some(GrainReference::new(
                    matrix,
                    [256, 256],
                    size[0],
                )));
                let actual = render_size(&backend, &gp, size);
                for y in 0..size[1] {
                    for x in 0..size[0] {
                        let (sx, sy) = match kind {
                            0 => (x + 37, y + 23),
                            1 => (y + 37, 86 - x),
                            2 => (2 * x + 1, 2 * y + 1),
                            _ => (
                                (0.6 * (x as f32 + 0.5) + 0.8 * (y as f32 + 0.5) + 40.).floor()
                                    as u32,
                                (-0.8 * (x as f32 + 0.5) + 0.6 * (y as f32 + 0.5) + 120.).floor()
                                    as u32,
                            ),
                        };
                        let i = ((y * size[0] + x) * 3) as usize;
                        let j = ((sy * 256 + sx) * 3) as usize;
                        // Continuous enlarged-grain sampling uses subpixel positions,
                        // so the reduced case is not a nearest-pixel reference.
                        if !(mode == 2 && kind >= 2) {
                            assert_eq!(
                                &actual[i..i + 3],
                                &full[j..j + 3],
                                "mode {mode}, kind {kind}, {x},{y}"
                            );
                        }
                    }
                }
            }
            backend.configure_grain_reference(None);
            assert_eq!(
                render(&backend, &gp),
                original,
                "later legacy dispatch must reset reference coordinates"
            );
        }
    }
    #[test]
    fn actual_gpu_multilayer_moments_and_controls() {
        let backend = WgpuBackend::new().expect("real GPU required; no skipped success");
        let mut gp = parameters();
        let original = render(&backend, &gp);
        let (m, v) = stats(&original);
        // Independent analytic mean and variance of a sum of thinned Poisson
        // layers. Six standard errors, plus 5% variance tolerance at N=65536.
        let expected_var: f64 = (0..3)
            .map(|sl| {
                let max = 0.5 * (sl + 1) as f64;
                let density = 0.5 * max;
                density * max * (1. - 0.5 * 0.98 * (1. - 1e-6)) / (30. + 10. * sl as f64)
            })
            .sum();
        assert!(
            (m - 1.5).abs() < 6. * (expected_var / 65536.).sqrt(),
            "mean {m}"
        );
        assert!(
            (v / expected_var - 1.).abs() < 0.05,
            "variance {v}, analytic {expected_var}"
        );
        assert_eq!(original, render(&backend, &gp), "same seed must reproduce");
        // Independent density-residual oracle, not a second noise layer.
        gp.layers.as_mut().unwrap().output_sampling = Some([2., 0.]);
        assert!(render(&backend, &gp).iter().all(|v| *v == 1.5));
        gp.layers.as_mut().unwrap().output_sampling = Some([1., 0.5]);
        let half = render(&backend, &gp);
        for (a, b) in half.iter().zip(&original) {
            assert!((*a - (1.5 + 0.5 * (*b - 1.5))).abs() < 1e-6);
        }
        gp.layers.as_mut().unwrap().output_sampling = Some([2., 1.]);
        let scaled = render(&backend, &gp);
        assert_ne!(scaled, original);
        let diff = |a: &[f32]| {
            a.as_chunks::<3>()
                .0
                .iter()
                .take(65535)
                .zip(a.as_chunks::<3>().0.iter().skip(1))
                .map(|(a, b)| (a[0] - b[0]).powi(2) as f64)
                .sum::<f64>()
        };
        assert!(
            diff(&scaled) < diff(&original) * 0.75,
            "scale changes spatial correlation"
        );
        gp.layers.as_mut().unwrap().output_sampling = None;
        assert_eq!(original, render(&backend, &gp), "off restores pinned route");
        gp.base_seed = 1;
        assert_ne!(
            original,
            render(&backend, &gp),
            "seed must change the realisation"
        );
        gp.base_seed = 0;
        gp.layers.as_mut().unwrap().dye_sigma = [[0.8; 3]; 3];
        let (_, cloud) = stats(&render(&backend, &gp));
        assert!(cloud < v * 0.5);
        gp.layers.as_mut().unwrap().dye_sigma = [[0.; 3]; 3];
        gp.layers.as_mut().unwrap().micro_sigma = 0.3;
        let (_, micro) = stats(&render(&backend, &gp));
        assert!(micro > v * 2.);
        gp.grain_blur = 3.0;
        let (_, wide) = stats(&render(&backend, &gp));
        assert!(wide < micro, "wide grain blur must run and reduce variance");
        gp.grain_blur = 0.0;
        gp.layers.as_mut().unwrap().micro_sigma = 0.0;
        gp.layers.as_mut().unwrap().dye_sigma = [[3.0, 0.8, 0.0]; 3];
        let (_, mixed_cloud) = stats(&render(&backend, &gp));
        assert!(
            mixed_cloud < cloud,
            "mixed IIR/FIR/inactive dye channels must run"
        );
        gp.layers.as_mut().unwrap().dye_sigma = [[0.0; 3]; 3];
        gp.layers.as_mut().unwrap().micro_sigma = 0.3;
        gp.layers.as_mut().unwrap().micro_blur = 12.0;
        let (_, wide_micro) = stats(&render(&backend, &gp));
        assert!(
            wide_micro < micro,
            "microstructure must use the wide GPU blur too"
        );
        println!(
            "actual GPU moments: mean={m}, variance={v}, analytic={expected_var}, dye_cloud_variance={cloud}, micro_variance={micro}"
        );
    }
}
