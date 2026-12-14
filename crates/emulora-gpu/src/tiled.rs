//! Full-resolution tiled export on the host's existing GPU.
use super::shared_halation::SharedHalationField;
use super::*;
use crate::{DiffusionGpuPlan, FilmParams};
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

/// Coordinates of the valid output inside a tile's evaluated film buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileCore {
    pub canvas_origin: [u32; 2],
    pub local_origin: [u32; 2],
    pub size: [u32; 2],
}

/// Observations from one successful tiled render.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TiledExecution {
    pub core_side: u32,
    pub output_tiles: u64,
    /// Largest final FP32 readback buffer, excluding internal transfers.
    pub peak_output_readback_bytes: u64,
    pub wide_iir_carry: bool,
    pub density_workspace_bytes: u64,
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

    pub(super) fn intersection(self, other: Self) -> Option<Self> {
        let origin = std::array::from_fn(|a| self.origin[a].max(other.origin[a]));
        let size =
            std::array::from_fn(|a| self.end()[a].min(other.end()[a]).saturating_sub(origin[a]));
        size.into_iter()
            .all(|n| n != 0)
            .then_some(Self { origin, size })
    }

    fn from_crop([x, y, w, h]: [u32; 4]) -> Self {
        Self {
            origin: [x, y],
            size: [w, h],
        }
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

    pub fn write<T: Copy>(self, data: &mut [T], width: u32, tile: &[T]) {
        for (row, input) in self
            .rows(width)
            .zip(tile.chunks_exact(self.size[0] as usize * 3))
        {
            data[row].copy_from_slice(input);
        }
    }
}

pub(super) fn canvas(p: &FilmParams<'_, impl crate::FilmSource>) -> [u32; 2] {
    p.border_135
        .as_ref()
        .map_or(p.image.scene().dimensions(), |border| border.canvas)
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

pub(super) fn upload_source(
    backend: &WgpuBackend,
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::Buffer,
    p: &FilmParams<'_, impl crate::FilmSource>,
    eval: Rect,
) -> Result<(), OutputError> {
    let content = p
        .border_135
        .as_ref()
        .map_or([0, 0], |border| [border.content[0], border.content[1]]);
    let source = Rect {
        origin: content,
        size: p.image.scene().dimensions(),
    };
    let overlap = source.intersection(eval);
    let rows = overlap.into_iter().flat_map(|rect| {
        let from = Rect::from_crop(rect.relative_to(source).crop);
        let to = Rect::from_crop(rect.relative_to(eval).crop);
        to.rows(eval.size[0]).zip(from.rows(source.size[0]))
    });
    match p.image.scene() {
        crate::SceneInput::Resident(input) => {
            if overlap != Some(eval) {
                encoder.clear_buffer(target, 0, None);
            }
            let ranges = rows.map(|(dst, src)| {
                (
                    dst.start as u64 * 4,
                    src.start as u64 * 4,
                    src.len() as u64 * 4,
                )
            });
            input.copy_ranges(encoder, target, ranges);
        }
        crate::SceneInput::Host(image) if eval == source => {
            backend.queue.write_buffer(
                target,
                0,
                bytemuck::cast_slice(&scalars_to_f32(&image.data)),
            );
        }
        crate::SceneInput::Host(image) => {
            let bytes = wgpu::BufferSize::new(eval.samples() as u64 * 4).unwrap();
            let mut staging = backend
                .queue
                .write_buffer_with(target, 0, bytes)
                .ok_or(OutputError::GpuFailure)?;
            if overlap != Some(eval) {
                staging.slice(..).fill(0);
            }
            for (dst, src) in rows {
                staging
                    .slice(dst.start * 4..dst.end * 4)
                    .copy_from_slice(bytemuck::cast_slice(&scalars_to_f32(&image.data[src])));
            }
        }
    }
    Ok(())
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
    Source,
    Density(&'a GpuPages),
}

impl<'a> TilePixels<'a> {
    pub(super) fn density(&self) -> Option<&'a GpuPages> {
        match *self {
            Self::Source => None,
            Self::Density(pages) => Some(pages),
        }
    }
}

pub(super) struct Tile<'a> {
    pub eval: Rect,
    pub stage: TileStage,
    pub pixels: TilePixels<'a>,
    pub peak: Option<&'a wgpu::Buffer>,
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
        p: &FilmParams<'_, impl crate::FilmSource>,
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

pub(super) struct DiffusionField<'a, Samples = GpuPages> {
    pub(super) plan: Cow<'a, DiffusionGpuPlan>,
    pub(super) values: Samples,
}

fn diffusion_crop(plan: &DiffusionGpuPlan, area: Rect) -> Rect {
    let small = [plan.small_w, plan.small_h];
    let factor = (plan.d as f32).recip();
    let grid_index = |pixel: u32, axis: usize| {
        ((pixel as f32 + 0.5) * factor - 0.5).clamp(0.0, (small[axis] - 1) as f32) as u32
    };
    let origin = std::array::from_fn(|a| grid_index(area.origin[a], a).saturating_sub(1));
    let end = area.end();
    let size = std::array::from_fn(|a| (grid_index(end[a] - 1, a) + 3).min(small[a]) - origin[a]);
    Rect { origin, size }
}

fn diffusion_samples(plan: &DiffusionGpuPlan, low: Rect, size: [u32; 2]) -> Rect {
    let origin = low.origin.map(|v| v * plan.d);
    let end = low.end();
    let size = std::array::from_fn(|a| end[a].saturating_mul(plan.d).min(size[a]) - origin[a]);
    Rect { origin, size }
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
        let low = diffusion_crop(&self.plan, tile.eval);
        let input = tile.workspace.plane(&backend.device, label, low);
        self.values.read(backend, encoder, (&input, low));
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
    output: Option<Rect>,
    stage: TileStage,
    peak: Option<&'a wgpu::Buffer>,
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
        p: &FilmParams<'_, impl crate::FilmSource>,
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
        p: &FilmParams<'_, impl crate::FilmSource>,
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
        let radius = low_radius(plan);
        let output = scan.output.map_or(
            Rect {
                origin: [0, 0],
                size: small,
            },
            |area| diffusion_crop(plan, area),
        );
        let input = output.expand(small, radius);
        let area = GpuPages::in_region(&self.device, input, (side / plan.d).max(1));
        for &(low, _) in area.iter() {
            options.check_cancelled()?;
            let core = diffusion_samples(plan, low, size);
            let eval = core.expand(size, deps.halo);
            let tile = Tile {
                eval,
                stage: scan.stage,
                pixels: scan.density.map_or(TilePixels::Source, TilePixels::Density),
                peak: scan.peak,
                camera_field: scan.camera,
                halation_field: scan.halation,
                enlarger_field: None,
                workspace: &workspace,
            };
            self.with_film_output_impl(
                FilmInput::Tiled(p, &tile),
                space,
                options,
                Some(core.relative_to(eval)),
                |_, encoder, reduced| {
                    debug_assert_eq!([reduced.width, reduced.height], low.size);
                    area.write(self, encoder, (reduced.buffer, low), low);
                    Ok(())
                },
                Ok,
            )?;
        }

        let side = self.tile_side(small, &Dependencies { halo: radius }, false)?;
        let values = GpuPages::in_region(&self.device, output, side);
        for &(core, _) in values.iter() {
            options.check_cancelled()?;
            let eval = core.expand(small, radius);
            let blur =
                build_diffusion_blur(&self.device, plan, eval.size, self, Some(&workspace), None);
            let mut encoder = self.device.create_command_encoder(&Default::default());
            area.read(self, &mut encoder, (&blur.small_in, eval));
            blur.encode(&mut encoder);
            values.write(self, &mut encoder, (&blur.small_acc, eval), core);
            self.submit_tile(encoder, options)?;
        }
        Ok(DiffusionField {
            plan: Cow::Borrowed(plan),
            values,
        })
    }

    pub(super) fn prepare_tiled_front<'a>(
        &self,
        p: &'a FilmParams<'_, impl crate::FilmSource>,
        space: RgbColorSpace,
        options: FilmRenderOptions<'_>,
        workspace: &TileWorkspace,
    ) -> Result<(Option<wgpu::Buffer>, Option<DiffusionField<'a>>), OutputError> {
        let size = canvas(p);
        let mut peak = None;
        if p.highlight_boost.is_some() {
            let deps = Dependencies::new(p, TileStage::Peak, false, false);
            let side = self.tile_side(size, &deps, true)?;
            use wgpu::util::DeviceExt;
            let maximum = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("tiled highlight peak"),
                    contents: bytemuck::bytes_of(&f32::MIN),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let shader = self.cached_pipeline(
                include_str!("tiled_peak.wgsl"),
                &[
                    wgpu::BufferBindingType::Storage { read_only: true },
                    wgpu::BufferBindingType::Storage { read_only: false },
                ],
            );
            for eval in tiles(size, side) {
                options.check_cancelled()?;
                let tile = Tile {
                    eval,
                    pixels: TilePixels::Source,
                    stage: TileStage::Peak,
                    peak: None,
                    camera_field: None,
                    halation_field: None,
                    enlarger_field: None,
                    workspace,
                };
                self.with_film_output_impl(
                    FilmInput::Tiled(p, &tile),
                    space,
                    options,
                    None,
                    |device, encoder, output| {
                        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("tiled highlight maximum"),
                            layout: &shader.layout,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: output.buffer.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: maximum.as_entire_binding(),
                                },
                            ],
                        });
                        let mut pass = encoder.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&shader.pipeline);
                        pass.set_bind_group(0, &group, &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                        Ok(())
                    },
                    Ok,
                )?;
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
                        output: None,
                        peak: peak.as_ref(),
                        camera: None,
                        halation: None,
                        density: None,
                    },
                )
            })
            .transpose()?;
        Ok((peak, camera_field))
    }

    pub(super) fn visit_output_tiles(
        &self,
        p: &FilmParams<'_, impl crate::FilmSource>,
        space: RgbColorSpace,
        options: FilmRenderOptions<'_>,
        region: Option<DisplayRegion>,
        mut consume: impl FnMut(&Tile<'_>, FilmRenderOptions<'_>, Rect) -> Result<(), OutputError>,
    ) -> Result<TiledExecution, OutputError> {
        options.check_cancelled()?;
        p.image.scene().validate()?;
        let size = canvas(p);
        let output = if let Some(region) = region {
            region.validate(size[0], size[1])?;
            Rect::from_crop(region.crop)
        } else {
            output_channel_count(size[0], size[1])?;
            Rect {
                origin: [0, 0],
                size,
            }
        };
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
            self.build_shared_halation(p, space, options, peak.as_ref(), camera_field.as_ref())?;
        let enlarger = p
            .enlarger_diffusion
            .as_ref()
            .filter(|plan| !p.scan_film && shared_grid(plan, size));
        let deps = Dependencies::new(
            p,
            TileStage::Output,
            wide_grain.is_some(),
            halation_field.is_some(),
        );
        let output_eval = output.expand(size, deps.halo);
        let mut density_workspace_bytes = 0;
        let density = if let Some(grain) = wide_grain {
            let mut work = output_eval;
            if let Some(plan) = enlarger {
                let low = diffusion_crop(plan, output_eval)
                    .expand([plan.small_w, plan.small_h], low_radius(plan));
                let input = diffusion_samples(plan, low, size);
                let origin = std::array::from_fn(|a| work.origin[a].min(input.origin[a]));
                work = Rect {
                    origin,
                    size: std::array::from_fn(|a| work.end()[a].max(input.end()[a]) - origin[a]),
                };
            }
            let work = work.expand(size, layered_grain::iir_apron(grain));
            let reference = self
                .grain_reference
                .map(|r| {
                    p.border_135.as_ref().map_or(r, |border| {
                        r.in_canvas([border.content[0], border.content[1]], size[0])
                    })
                })
                .unwrap_or_default();
            let grain =
                layered_grain::TiledGrain::new(self, grain, work, size[0], reference, options)?;
            density_workspace_bytes = grain.workspace_bytes();
            let deps = Dependencies::new(p, TileStage::Density, false, halation_field.is_some());
            let side = self.tile_side_for_stage(
                p,
                TileStage::Density,
                false,
                halation_field
                    .as_ref()
                    .map_or(0, SharedHalationField::grid_pixels),
            )?;
            for mut core in tiles(work.size, side) {
                options.check_cancelled()?;
                for axis in 0..2 {
                    core.origin[axis] += work.origin[axis];
                }
                let eval = core.expand(size, deps.halo);
                let tile = Tile {
                    eval,
                    pixels: TilePixels::Source,
                    stage: TileStage::Density,
                    peak: peak.as_ref(),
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

        let enlarger_field = enlarger
            .map(|plan| {
                self.build_diffusion_field(
                    p,
                    plan,
                    space,
                    options,
                    DiffusionScan {
                        stage: TileStage::EnlargerGrid,
                        output: region.map(|_| output_eval),
                        peak: peak.as_ref(),
                        camera: camera_field.as_ref(),
                        halation: halation_field.as_ref(),
                        density: density.as_ref(),
                    },
                )
            })
            .transpose()?;
        let side = self.tile_side_for_stage(
            p,
            TileStage::Output,
            density.is_some(),
            halation_field
                .as_ref()
                .map_or(0, SharedHalationField::grid_pixels),
        )?;
        let mut output_tiles = 0;
        for core in tiles(size, side).filter_map(|core| core.intersection(output)) {
            options.check_cancelled()?;
            let eval = core.expand(size, deps.halo);
            let tile = Tile {
                eval,
                pixels: density
                    .as_ref()
                    .map_or(TilePixels::Source, TilePixels::Density),
                stage: TileStage::Output,
                peak: peak.as_ref(),
                camera_field: camera_field.as_ref(),
                halation_field: halation_field.as_ref(),
                enlarger_field: enlarger_field.as_ref(),
                workspace: &workspace,
            };
            consume(&tile, options, core)?;
            output_tiles += 1;
            tracing::debug!(target: "emulora_gpu::tiled_export::output_core", origin = ?core.origin, size = ?core.size, "output core completed");
        }
        options.check_cancelled()?;
        Ok(TiledExecution {
            core_side: side,
            output_tiles,
            peak_output_readback_bytes: 0,
            wide_iir_carry: density.is_some(),
            density_workspace_bytes,
            internal_cpu_readback_bytes: workspace.internal_readback_bytes.get(),
            internal_cpu_density_readback_bytes: workspace.density_readback_bytes.get(),
        })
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
