//! Full-resolution tiled export on the host's existing GPU.
use super::shared_halation::SharedHalationField;
use super::*;
use crate::{DiffusionGpuPlan, FilmChainParams};
use emulora_math::colorspace::RgbColorSpace;
use std::cell::{Cell, RefCell};
use tiled_pages::GpuPages;

#[derive(Clone, Copy, Debug)]
pub struct TiledExportConfig {
    /// The automatic RGB16 route tiles above this full-frame RGB32F size.
    /// Explicit FP32 tiled export always tiles.
    pub soft_plane_limit_bytes: u64,
    /// Upper bound on each side of the tile's output core, before adding halo.
    pub max_core_side: u32,
}

/// Observations from one successful full-canvas tiled export.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TiledExecution {
    pub core_side: u32,
    pub output_tiles: u64,
    /// Largest final FP32 readback buffer, excluding internal transfers.
    pub peak_output_readback_bytes: u64,
    pub wide_iir_carry: bool,
    pub internal_cpu_readback_bytes: u64,
    pub internal_cpu_density_readback_bytes: u64,
}

impl Default for TiledExportConfig {
    fn default() -> Self {
        Self {
            soft_plane_limit_bytes: 256 * 1024 * 1024,
            max_core_side: 1024,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Rect {
    pub origin: [u32; 2],
    pub size: [u32; 2],
}

impl Rect {
    pub fn end(self) -> [u32; 2] {
        std::array::from_fn(|axis| self.origin[axis] + self.size[axis])
    }

    pub fn relative_to(self, parent: Self) -> DisplayRegion {
        DisplayRegion {
            crop: [
                self.origin[0] - parent.origin[0],
                self.origin[1] - parent.origin[1],
                self.size[0],
                self.size[1],
            ],
            width: self.size[0],
            height: self.size[1],
        }
    }

    pub(super) fn expand(self, canvas: [u32; 2], halo: u32) -> Self {
        let end = self.end();
        let origin = self.origin.map(|v| v.saturating_sub(halo));
        let size = std::array::from_fn(|axis| {
            end[axis].saturating_add(halo).min(canvas[axis]) - origin[axis]
        });
        Self { origin, size }
    }

    pub fn samples(self) -> usize {
        self.size[0] as usize * self.size[1] as usize * 3
    }

    pub fn rows(self, width: u32) -> impl Iterator<Item = std::ops::Range<usize>> {
        let [x, y] = self.origin;
        let end = self.end()[1];
        (y..end).map(move |row| {
            let start = (row as usize * width as usize + x as usize) * 3;
            start..start + self.size[0] as usize * 3
        })
    }

    pub fn read<T: Copy>(self, data: &[T], width: u32) -> Vec<T> {
        let mut result = Vec::with_capacity(self.samples());
        for row in self.rows(width) {
            result.extend_from_slice(&data[row]);
        }
        result
    }

    pub fn write<T: Copy>(self, data: &mut [T], width: u32, tile: &[T]) {
        for (row, input) in self
            .rows(width)
            .zip(tile.chunks_exact(self.size[0] as usize * 3))
        {
            data[row].copy_from_slice(input);
        }
    }
}

pub(super) fn canvas(p: &FilmChainParams<'_>) -> [u32; 2] {
    p.border_135
        .as_ref()
        .map_or([p.image.width, p.image.height], |border| border.canvas)
}

pub(super) fn plane_limit(limits: &wgpu::Limits) -> u64 {
    limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size)
}

pub(super) fn plane_fits([w, h]: [u32; 2], limits: &wgpu::Limits, boost: bool) -> bool {
    let pixels = u64::from(w) * u64::from(h);
    let groups = u64::from(limits.max_compute_workgroups_per_dimension);
    let values_per_pixel = if boost { 3 } else { 1 };
    pixels <= (u32::MAX / 3) as u64
        && pixels <= plane_limit(limits) / 12
        && pixels <= groups * 1024 / values_per_pixel
        && u64::from(w.div_ceil(16)) <= groups
        && u64::from(h.div_ceil(16)) <= groups
}

pub(super) fn should_tile(
    size: [u32; 2],
    highlight_boost: bool,
    limits: &wgpu::Limits,
    config: TiledExportConfig,
) -> bool {
    let pixels = u64::from(size[0]) * u64::from(size[1]);
    pixels > config.soft_plane_limit_bytes / 12 || !plane_fits(size, limits, highlight_boost)
}

pub(super) fn read_source(p: &FilmChainParams<'_>, eval: Rect) -> Vec<f32> {
    let [left, top] = p
        .border_135
        .as_ref()
        .map_or([0, 0], |border| [border.content[0], border.content[1]]);
    let [x, y] = eval.origin;
    let [right, bottom] = eval.end();
    let width = p.image.width;
    let height = p.image.height;
    let start_x = x.max(left);
    let end_x = right.min(left + width);
    let mut result = vec![0.0; eval.samples()];
    if start_x < end_x {
        let count = (end_x - start_x) as usize * 3;
        for row in y.max(top)..bottom.min(top + height) {
            let from = ((row - top) as usize * width as usize + (start_x - left) as usize) * 3;
            let to = ((row - y) as usize * eval.size[0] as usize + (start_x - x) as usize) * 3;
            result[to..to + count]
                .copy_from_slice(&scalars_to_f32(&p.image.data[from..from + count]));
        }
    }
    result
}

#[derive(Default)]
pub(super) struct TileWorkspace {
    pub(super) density_readback_bytes: Cell<u64>,
    pub(super) internal_readback_bytes: Cell<u64>,
    buffers: RefCell<std::collections::HashMap<&'static str, wgpu::Buffer>>,
    constants: RefCell<std::collections::HashMap<&'static str, wgpu::Buffer>>,
}

impl TileWorkspace {
    pub fn constant(
        &self,
        label: &'static str,
        create: impl FnOnce() -> wgpu::Buffer,
    ) -> wgpu::Buffer {
        self.constants
            .borrow_mut()
            .entry(label)
            .or_insert_with(create)
            .clone()
    }

    pub fn buffer(
        &self,
        device: &wgpu::Device,
        label: &'static str,
        size: u64,
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        let mut buffers = self.buffers.borrow_mut();
        if let Some(existing) = buffers.get(label)
            && existing.size() == size
            && existing.usage() == usage
        {
            return existing.clone();
        }
        buffers.remove(label);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        });
        buffers.insert(label, buffer.clone());
        buffer
    }

    pub fn plane(&self, device: &wgpu::Device, label: &'static str, rect: Rect) -> wgpu::Buffer {
        self.buffer(
            device,
            label,
            (rect.samples() as u64) * 4,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TileStage {
    Peak,
    CameraGrid,
    HalationGrid(u32),
    Density,
    EnlargerGrid,
    Output,
}

pub(super) enum TilePixels<'a> {
    Source(&'a [f32]),
    Density(&'a GpuPages),
}

impl<'a> TilePixels<'a> {
    pub(super) fn density(&self) -> Option<&'a GpuPages> {
        match self {
            Self::Density(pages) => Some(pages),
            Self::Source(_) => None,
        }
    }

    pub(super) fn source(&self) -> &'a [f32] {
        match self {
            Self::Source(samples) => samples,
            Self::Density(_) => unreachable!("GPU density is only read by the encoder"),
        }
    }
}

pub(super) struct Tile<'a> {
    pub eval: Rect,
    pub stage: TileStage,
    pub pixels: TilePixels<'a>,
    pub peak: Option<f32>,
    pub camera_field: Option<&'a DiffusionField<'a>>,
    pub halation_field: Option<&'a SharedHalationField>,
    pub enlarger_field: Option<&'a DiffusionField<'a>>,
    pub workspace: &'a TileWorkspace,
}

impl Tile<'_> {
    // These planes are reused by successive physical stages of the same tile.
    // Every consumer completes before the next writer in the command buffer.
    pub fn scratch(&self, device: &wgpu::Device, slot: usize) -> wgpu::Buffer {
        let label = ["tile_scratch_0", "tile_scratch_1", "tile_scratch_2"][slot];
        self.workspace.plane(device, label, self.eval)
    }
}

pub(super) fn coordinates(device: &wgpu::Device, eval: Rect, canvas_width: u32) -> wgpu::Buffer {
    use wgpu::util::DeviceExt;
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tile_coordinates"),
        contents: bytemuck::cast_slice(&[
            eval.origin[0],
            eval.origin[1],
            eval.size[0],
            canvas_width,
        ]),
        usage: wgpu::BufferUsages::UNIFORM,
    })
}

fn low_radius(plan: &DiffusionGpuPlan) -> u32 {
    plan.sigmas
        .iter()
        .copied()
        .map(fir_blur_radius)
        .max()
        .unwrap_or(0)
}

fn shared_grid(plan: &DiffusionGpuPlan, canvas: [u32; 2]) -> bool {
    plan.d > 1 || canvas.into_iter().any(|v| v >= 1 << 23)
}

fn gaussian(sigma: Option<f32>) -> u32 {
    sigma.filter(|&s| s > 0.0).map_or(0, fir_blur_radius)
}

#[derive(Default)]
pub(super) struct Dependencies {
    pub halo: u32,
}

impl Dependencies {
    pub(super) fn new(
        p: &FilmChainParams<'_>,
        stage: TileStage,
        density_input: bool,
        shared_halation: bool,
    ) -> Self {
        let mut out = Self { halo: 0 };
        if matches!(stage, TileStage::Peak | TileStage::CameraGrid) {
            return out;
        }
        let canvas = canvas(p);
        if !density_input {
            if let Some(plan) = p
                .diffusion
                .as_ref()
                .filter(|plan| !shared_grid(plan, canvas))
            {
                out.halo += low_radius(plan) + 1;
            }
            out.halo += gaussian(p.camera_lens_blur_px);
            if let Some(h) = p.halation {
                let scatter =
                    fir_blur_radius(h.scatter_core_px).max(fir_blur_radius(h.scatter_tail_px));
                let halation = if !shared_halation
                    && !matches!(stage, TileStage::HalationGrid(_))
                    && h.halation_n_bounces > 0
                {
                    fir_blur_radius(
                        h.halation_first_sigma_px * (h.halation_n_bounces as f32).sqrt(),
                    )
                } else {
                    0
                };
                out.halo += scatter + halation;
            }
            if matches!(stage, TileStage::HalationGrid(_)) {
                return out;
            }
            if let Some(dir) = &p.dir_couplers {
                out.halo += fir_blur_radius(dir.diffusion_size_px)
                    .max(fir_blur_radius(dir.diffusion_tail_px));
            }
        }
        if stage == TileStage::Density {
            return out;
        }
        if !density_input {
            out.halo += p.grain.as_ref().map_or(0, layered_grain::finite_halo);
        }
        if stage == TileStage::EnlargerGrid {
            return out;
        }
        if let Some(plan) = p
            .enlarger_diffusion
            .as_ref()
            .filter(|plan| !p.scan_film && !shared_grid(plan, canvas))
        {
            out.halo += low_radius(plan) + 1;
        }
        out.halo = out.halo.max(gaussian(p.glare.map(|g| g.blur_px)));
        out.halo +=
            gaussian(p.scanner_lens_blur_px) + p.unsharp.map_or(0, |u| fir_blur_radius(u.sigma_px));
        out
    }
}

pub(super) struct DiffusionField<'a, Samples = Vec<f32>> {
    pub(super) plan: Cow<'a, DiffusionGpuPlan>,
    pub(super) values: Samples,
}

impl DiffusionField<'_> {
    pub(super) fn encode(
        &self,
        backend: &WgpuBackend,
        encoder: &mut wgpu::CommandEncoder,
        tile: &Tile<'_>,
        target: &wgpu::Buffer,
        label: &'static str,
    ) {
        let small = [self.plan.small_w, self.plan.small_h];
        let factor = (self.plan.d as f32).recip();
        let grid_index = |pixel: u32, axis: usize| {
            ((pixel as f32 + 0.5) * factor - 0.5).clamp(0.0, (small[axis] - 1) as f32) as u32
        };
        let origin = std::array::from_fn(|a| grid_index(tile.eval.origin[a], a).saturating_sub(1));
        let end = tile.eval.end();
        let size =
            std::array::from_fn(|a| (grid_index(end[a] - 1, a) + 3).min(small[a]) - origin[a]);
        let low = Rect { origin, size };
        let input = tile.workspace.plane(&backend.device, label, low);
        backend.queue.write_buffer(
            &input,
            0,
            bytemuck::cast_slice(&low.read(&self.values, small[0])),
        );
        build_diffusion_upsample(
            backend,
            tile.eval.size,
            low.size,
            &self.plan,
            &input,
            target,
            Some((tile.eval.origin, low.origin)),
        )
        .encode(encoder);
    }
}

struct DiffusionScan<'a> {
    counters: &'a TileWorkspace,
    stage: TileStage,
    peak: Option<f32>,
    camera: Option<&'a DiffusionField<'a>>,
    halation: Option<&'a SharedHalationField>,
    density: Option<&'a GpuPages>,
}

pub(super) fn tiles(canvas: [u32; 2], side: u32) -> impl Iterator<Item = Rect> {
    (0..canvas[1]).step_by(side as usize).flat_map(move |y| {
        (0..canvas[0]).step_by(side as usize).map(move |x| Rect {
            origin: [x, y],
            size: [side.min(canvas[0] - x), side.min(canvas[1] - y)],
        })
    })
}

impl WgpuBackend {
    /// Configure full-resolution export tiling for future calls on this backend.
    pub fn configure_tiled_export(&mut self, config: TiledExportConfig) {
        self.tiled_export = config;
    }

    pub(super) fn tile_side(
        &self,
        size: [u32; 2],
        deps: &Dependencies,
        boost: bool,
    ) -> Result<u32, OutputError> {
        let limits = self.device.limits();
        let mut side = self.tiled_export.max_core_side.clamp(1, 1024);
        loop {
            let expanded = size.map(|v| v.min(side.saturating_add(deps.halo * 2)));
            let pixels = u64::from(expanded[0]) * u64::from(expanded[1]);
            // Bound the fused working set, including staging and optional scratch.
            if plane_fits(expanded, &limits, boost) && pixels <= 1_600_000 {
                return Ok(side);
            }
            if side == 1 {
                return Err(OutputError::DeviceLimitExceeded);
            }
            side /= 2;
        }
    }

    pub(super) fn tile_side_for_stage(
        &self,
        p: &FilmChainParams<'_>,
        stage: TileStage,
        density: bool,
        grid_pixels: u64,
    ) -> Result<u32, OutputError> {
        let size = canvas(p);
        let boost = !density && p.highlight_boost.is_some();
        let shared = grid_pixels != 0;
        let deps = Dependencies::new(p, stage, density, shared);
        let side = self.tile_side(size, &deps, boost)?;
        if !shared || density {
            return Ok(side);
        }

        // Budget the persistent coarse field against the old expanded apron.
        // Six RGB planes account for input, film scratch and output staging.
        // This chooses a larger core only when the saved apron makes room.
        let legacy_stage = if matches!(stage, TileStage::HalationGrid(_)) {
            TileStage::Output
        } else {
            stage
        };
        let old = Dependencies::new(p, legacy_stage, density, false);
        let Ok(baseline) = self.tile_side(size, &old, boost) else {
            return Ok(side);
        };
        let pixels = |core: u32, halo: u32| {
            let [w, h] = size.map(|n| n.min(core.saturating_add(halo.saturating_mul(2))));
            u64::from(w) * u64::from(h)
        };
        let area_budget = pixels(baseline, old.halo).saturating_sub(grid_pixels.div_ceil(6));
        let (mut lo, mut hi) = (baseline.min(side), side);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if pixels(mid, deps.halo) <= area_budget {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        Ok(lo)
    }

    pub(super) fn encode_diffusion_grid(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Buffer,
        tile: &Tile<'_>,
        region: DisplayRegion,
        factor: u32,
    ) -> (wgpu::Buffer, [u32; 2]) {
        let size = [
            region.width.div_ceil(factor),
            region.height.div_ceil(factor),
        ];
        let grid = tile.workspace.plane(
            &self.device,
            "diffusion_downsampled_tile",
            Rect {
                origin: [0, 0],
                size,
            },
        );
        build_diffusion_downsample(
            self,
            tile.eval.size,
            size,
            factor,
            input,
            &grid,
            [region.crop[0], region.crop[1]],
        )
        .encode(encoder);
        (grid, size)
    }

    fn build_diffusion_field<'a>(
        &self,
        p: &FilmChainParams<'_>,
        plan: &'a DiffusionGpuPlan,
        space: RgbColorSpace,
        options: FilmRenderOptions<'_>,
        scan: DiffusionScan<'_>,
    ) -> Result<DiffusionField<'a>, OutputError> {
        let size = canvas(p);
        let small = [plan.small_w, plan.small_h];
        let workspace = TileWorkspace::default();
        let deps = Dependencies::new(
            p,
            scan.stage,
            scan.density.is_some(),
            scan.halation.is_some(),
        );
        let boost = scan.density.is_none() && p.highlight_boost.is_some();
        let side = self.tile_side(size, &deps, boost)?;
        let mut area = vec![0.0; output_channel_count(small[0], small[1])? as usize];
        for low in tiles(small, (side / plan.d).max(1)) {
            options.check_cancelled()?;
            let origin = low.origin.map(|v| v * plan.d);
            let end = low.end();
            let core = Rect {
                origin,
                size: std::array::from_fn(|a| {
                    end[a].saturating_mul(plan.d).min(size[a]) - origin[a]
                }),
            };
            let eval = core.expand(size, deps.halo);
            let data = scan.density.is_none().then(|| read_source(p, eval));
            let tile = Tile {
                eval,
                stage: scan.stage,
                pixels: match scan.density {
                    Some(density) => TilePixels::Density(density),
                    None => TilePixels::Source(data.as_deref().unwrap()),
                },
                peak: scan.peak,
                camera_field: scan.camera,
                halation_field: scan.halation,
                enlarger_field: None,
                workspace: &workspace,
            };
            let block =
                self.read_tile_f32(p, space, options, &tile, Some(core.relative_to(eval)))?;
            low.write(&mut area, small[0], &block);
        }

        let radius = low_radius(plan);
        let side = self.tile_side(small, &Dependencies { halo: radius }, false)?;
        let mut values = vec![0.0; area.len()];
        for core in tiles(small, side) {
            options.check_cancelled()?;
            let eval = core.expand(small, radius);
            let blur =
                build_diffusion_blur(&self.device, plan, eval.size, self, Some(&workspace), None);
            self.queue.write_buffer(
                &blur.small_in,
                0,
                bytemuck::cast_slice(&eval.read(&area, small[0])),
            );
            let mut encoder = self.device.create_command_encoder(&Default::default());
            blur.encode(&mut encoder);
            let crop = self.encode_display_region_in_workspace(
                &mut encoder,
                &blur.small_acc,
                eval.size,
                core.relative_to(eval),
                Some(&workspace),
                false,
            )?;
            let block = self.read_tile_buffer(encoder, &crop, &workspace, options)?;
            core.write(&mut values, small[0], &block);
        }
        scan.counters.internal_readback_bytes.set(
            scan.counters.internal_readback_bytes.get() + workspace.internal_readback_bytes.get(),
        );
        Ok(DiffusionField {
            plan: Cow::Borrowed(plan),
            values,
        })
    }

    pub(super) fn prepare_tiled_front<'a>(
        &self,
        p: &'a FilmChainParams<'_>,
        space: RgbColorSpace,
        options: FilmRenderOptions<'_>,
        workspace: &TileWorkspace,
    ) -> Result<(Option<f32>, Option<DiffusionField<'a>>), OutputError> {
        let size = canvas(p);
        let mut peak = None;
        if p.highlight_boost.is_some() {
            let deps = Dependencies::new(p, TileStage::Peak, false, false);
            let side = self.tile_side(size, &deps, true)?;
            let mut maximum = f32::MIN;
            for eval in tiles(size, side) {
                options.check_cancelled()?;
                let data = read_source(p, eval);
                let tile = Tile {
                    eval,
                    pixels: TilePixels::Source(&data),
                    stage: TileStage::Peak,
                    peak: None,
                    camera_field: None,
                    halation_field: None,
                    enlarger_field: None,
                    workspace,
                };
                let values = self.read_tile_f32(p, space, options, &tile, None)?;
                maximum = maximum.max(values[0]);
            }
            peak = Some(maximum);
        }

        let camera_field = p
            .diffusion
            .as_ref()
            .filter(|plan| shared_grid(plan, size))
            .map(|plan| {
                self.build_diffusion_field(
                    p,
                    plan,
                    space,
                    options,
                    DiffusionScan {
                        stage: TileStage::CameraGrid,
                        counters: workspace,
                        peak,
                        camera: None,
                        halation: None,
                        density: None,
                    },
                )
            })
            .transpose()?;
        Ok((peak, camera_field))
    }

    pub(super) fn render_tiles<T: Copy + Default>(
        &self,
        p: &FilmChainParams<'_>,
        space: RgbColorSpace,
        options: FilmRenderOptions<'_>,
        mut read_core: impl FnMut(
            &Tile<'_>,
            FilmRenderOptions<'_>,
            Rect,
            &mut [T],
        ) -> Result<(), OutputError>,
    ) -> Result<(Vec<T>, TiledExecution), OutputError> {
        options.check_cancelled()?;
        crate::output::validate_rgb_image(p.image)?;
        let size = canvas(p);
        let channels = output_channel_count(size[0], size[1])? as usize;
        let options = FilmRenderOptions {
            source: None,
            isolate_photo_caches: true,
            ..options
        };
        let wide_grain = p.grain.as_ref().filter(|g| layered_grain::requires_iir(g));
        if wide_grain.is_some_and(|grain| !self.grain_iir_available(grain)) {
            return Err(OutputError::UnsupportedGrainIir);
        }
        tracing::debug!(canvas = ?size, negative_cache = "bypassed_tiled", "tiled export");
        let workspace = TileWorkspace::default();
        let (peak, camera_field) = self.prepare_tiled_front(p, space, options, &workspace)?;
        let halation_field =
            self.build_shared_halation(p, space, options, peak, camera_field.as_ref())?;
        let density = if let Some(grain) = wide_grain {
            let reference = self
                .grain_reference
                .map(|r| {
                    p.border_135.as_ref().map_or(r, |border| {
                        r.in_canvas([border.content[0], border.content[1]], size[0])
                    })
                })
                .unwrap_or_default();
            let grain = layered_grain::TiledGrain::new(self, grain, size, reference, options)?;
            let deps = Dependencies::new(p, TileStage::Density, false, halation_field.is_some());
            let side = self.tile_side_for_stage(
                p,
                TileStage::Density,
                false,
                halation_field
                    .as_ref()
                    .map_or(0, SharedHalationField::grid_pixels),
            )?;
            for core in tiles(size, side) {
                options.check_cancelled()?;
                let eval = core.expand(size, deps.halo);
                let input = read_source(p, eval);
                let tile = Tile {
                    eval,
                    pixels: TilePixels::Source(&input),
                    stage: TileStage::Density,
                    peak,
                    camera_field: camera_field.as_ref(),
                    halation_field: halation_field.as_ref(),
                    enlarger_field: None,
                    workspace: &workspace,
                };
                self.with_film_output_impl(
                    FilmInput::Tiled(p, &tile),
                    space,
                    options,
                    None,
                    |_, encoder, output| {
                        grain
                            .density()
                            .write(self, encoder, (output.buffer, eval), core);
                        Ok(())
                    },
                    Ok,
                )?;
            }
            Some(grain.run()?)
        } else {
            None
        };

        let enlarger_field = p
            .enlarger_diffusion
            .as_ref()
            .filter(|plan| !p.scan_film && shared_grid(plan, size))
            .map(|plan| {
                self.build_diffusion_field(
                    p,
                    plan,
                    space,
                    options,
                    DiffusionScan {
                        stage: TileStage::EnlargerGrid,
                        counters: &workspace,
                        peak,
                        camera: camera_field.as_ref(),
                        halation: halation_field.as_ref(),
                        density: density.as_ref(),
                    },
                )
            })
            .transpose()?;
        let deps = Dependencies::new(
            p,
            TileStage::Output,
            density.is_some(),
            halation_field.is_some(),
        );
        let side = self.tile_side_for_stage(
            p,
            TileStage::Output,
            density.is_some(),
            halation_field
                .as_ref()
                .map_or(0, SharedHalationField::grid_pixels),
        )?;
        let mut data = vec![T::default(); channels];
        let mut output_tiles = 0;
        let mut peak_output_readback_bytes = 0;
        for core in tiles(size, side) {
            options.check_cancelled()?;
            let eval = core.expand(size, deps.halo);
            let input = density.is_none().then(|| read_source(p, eval));
            let tile = Tile {
                eval,
                pixels: match &density {
                    Some(density) => TilePixels::Density(density),
                    None => TilePixels::Source(input.as_deref().unwrap()),
                },
                stage: TileStage::Output,
                peak,
                camera_field: camera_field.as_ref(),
                halation_field: halation_field.as_ref(),
                enlarger_field: enlarger_field.as_ref(),
                workspace: &workspace,
            };
            read_core(&tile, options, core, &mut data)?;
            output_tiles += 1;
            peak_output_readback_bytes = peak_output_readback_bytes.max(core.samples() as u64 * 4);
            tracing::debug!(target: "emulora_gpu::tiled_export::output_core", origin = ?core.origin, size = ?core.size, "output core completed");
        }
        options.check_cancelled()?;
        Ok((
            data,
            TiledExecution {
                core_side: side,
                output_tiles,
                peak_output_readback_bytes,
                wide_iir_carry: density.is_some(),
                internal_cpu_readback_bytes: workspace.internal_readback_bytes.get(),
                internal_cpu_density_readback_bytes: workspace.density_readback_bytes.get(),
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plane_limits_use_the_requested_device_and_allow_exact_equality() {
        let mut limits = wgpu::Limits {
            max_buffer_size: 120_000,
            max_storage_buffer_binding_size: 120_000,
            ..wgpu::Limits::default()
        };
        assert!(plane_fits([100, 100], &limits, false));
        assert!(!plane_fits([101, 100], &limits, false));
        limits.max_storage_buffer_binding_size -= 4;
        assert!(!plane_fits([100, 100], &limits, false));
        limits.max_storage_buffer_binding_size += 4;
        limits.max_buffer_size -= 4;
        assert!(!plane_fits([100, 100], &limits, false));
        limits.max_buffer_size = 120_000;
        limits.max_compute_workgroups_per_dimension = 16;
        assert!(plane_fits([100, 100], &limits, false));
        assert!(!plane_fits([100, 100], &limits, true));
        assert!(!plane_fits([257, 1], &limits, false));
    }
}
