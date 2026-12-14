//! Experimental full-frame far-bounce grid. Near scatter retains its exact
//! full-resolution apron. Tile schedules share one GPU grid and one phase.
use super::*;
use crate::{DiffusionGpuPlan, FilmParams, HalationGpuParams};
use tiled::{Dependencies, DiffusionField, Rect, TileStage, TileWorkspace};
use tiled_pages::copy_rgb;
use wgpu::util::DeviceExt;

pub(super) struct SharedHalationField {
    grid: DiffusionField<'static, wgpu::Buffer>,
    amount: [f32; 3],
    normalize: bool,
}

impl WgpuBackend {
    /// Explicit RGB16 prototype. Never changes the retained legacy model by default.
    pub fn configure_shared_halation(&mut self, enabled: bool) {
        self.shared_halation = enabled;
    }

    /// A stride is returned only when the measured model is eligible for the
    /// request's radius, grid size and estimated tap-count cost.
    pub fn shared_halation_stride(
        &self,
        p: &FilmParams<'_, impl crate::FilmSource>,
    ) -> Option<u32> {
        let h = p.halation.filter(|_| self.shared_halation)?;
        let canvas = tiled::canvas(p);
        let sigma = h.halation_first_sigma_px;
        if !(32.0..=4096.0).contains(&sigma)
            || !(1..=16).contains(&h.halation_n_bounces)
            || !(0.0..=1.0).contains(&h.halation_bounce_decay)
            || h.halation_a_tot
                .into_iter()
                .any(|a| !a.is_finite() || a < 0.0)
            || !h.halation_a_tot.into_iter().any(|amount| amount > 0.0)
        {
            return None;
        }
        // At least eight coarse samples per first-bounce sigma. A power of
        // two represents the half-pixel mapping exactly on practical extents.
        let factor = (sigma / 8.0) as u32;
        let stride = (1 << factor.ilog2()).min(32);
        let grid = canvas.map(|n| n.div_ceil(stride));
        if grid.into_iter().any(|n| n < 2) || !tiled::plane_fits(grid, &self.device.limits(), false)
        {
            return None;
        }
        // The area and filtered planes coexist. Bound their global memory
        // separately from negative snapshots and finite-size FIR scratch.
        if u64::from(grid[0]) * u64::from(grid[1]) > (64 * 1024 * 1024) / (2 * 12) {
            return None;
        }
        let taps: u64 = (1..=h.halation_n_bounces)
            .map(|b| u64::from(fir_blur_radius(sigma * (b as f32).sqrt())) * 2 + 1)
            .sum();
        let pixels = |[w, h]: [u32; 2]| u64::from(w) * u64::from(h);
        let apron = u64::from(Dependencies::new(p, TileStage::Output, false, false).halo);
        let side = u64::from(self.tiled_export.max_core_side.clamp(1, 1024));
        let dims = canvas.map(u64::from);
        let total = |n: u64| n.saturating_add(n.div_ceil(side).saturating_mul(2 * apron));
        let legacy = total(dims[0])
            .saturating_mul(total(dims[1]))
            .saturating_mul(2 * taps);
        // Full-resolution pre-scan/reconstruction, plus two coarse FIR axes.
        let coarse = pixels(canvas)
            .saturating_mul(24)
            .saturating_add(pixels(grid).saturating_mul(2 * taps.div_ceil(u64::from(stride))));
        (legacy > coarse.saturating_mul(2)).then_some(stride)
    }

    pub(super) fn build_shared_halation(
        &self,
        p: &FilmParams<'_, impl crate::FilmSource>,
        space: emulora_math::colorspace::RgbColorSpace,
        options: FilmRenderOptions<'_>,
        peak: Option<&wgpu::Buffer>,
        camera: Option<&DiffusionField<'_>>,
    ) -> Result<Option<SharedHalationField>, OutputError> {
        let Some(stride) = self.shared_halation_stride(p) else {
            return Ok(None);
        };
        let h = p.halation.expect("checked by the planner");
        let size = tiled::canvas(p);
        let small = size.map(|n| n.div_ceil(stride));
        let plan = halo_plan(h, stride, small);
        let grid = Rect {
            origin: [0, 0],
            size: small,
        };
        let area = plane(&self.device, "halation coarse area", grid);
        let workspace = TileWorkspace::default();
        let stage = TileStage::HalationGrid(stride);
        let deps = Dependencies::new(p, stage, false, true);
        let side = self.tile_side_for_stage(p, stage, false, area.size() / 12)?;
        let options = FilmRenderOptions {
            source: None,
            isolate_photo_caches: true,
            ..options
        };
        for low in tiled::tiles(small, (side / stride).max(1)) {
            options.check_cancelled()?;
            let [x, y] = low.origin.map(|n| n * stride);
            let [right, bottom] = low.end();
            let core = Rect {
                origin: [x, y],
                size: [
                    (right * stride).min(size[0]) - x,
                    (bottom * stride).min(size[1]) - y,
                ],
            };
            let eval = core.expand(size, deps.halo);
            let tile = Tile {
                eval,
                stage,
                pixels: tiled::TilePixels::Source,
                peak,
                camera_field: camera,
                halation_field: None,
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
                    copy_rgb(self, encoder, (reduced.buffer, low), (&area, grid), low);
                    Ok(())
                },
                Ok,
            )?;
        }
        drop(workspace);

        let filtered = if area.size() <= 12_000_000 {
            // A small field uses one FIR dispatch schedule. Reuse the
            // gathered area buffer directly instead of copying it.
            let blur = build_diffusion_blur(&self.device, &plan, small, self, None, Some(area));
            let mut encoder = self.device.create_command_encoder(&Default::default());
            blur.encode(&mut encoder);
            self.submit_tile(encoder, options)?;
            blur.small_acc
        } else {
            // Blur over finite apron tiles in the globally aligned coarse plane.
            // This retains just two global planes even when the output is large.
            let filtered = plane(&self.device, "halation coarse filtered", grid);
            let radius = plan
                .sigmas
                .iter()
                .copied()
                .map(fir_blur_radius)
                .max()
                .unwrap_or(0);
            let deps = Dependencies { halo: radius };
            let side = self.tile_side(small, &deps, false)?.min(192);
            let scratch = TileWorkspace::default();
            for core in tiled::tiles(small, side) {
                options.check_cancelled()?;
                let eval = core.expand(small, radius);
                let blur = build_diffusion_blur(
                    &self.device,
                    &plan,
                    eval.size,
                    self,
                    Some(&scratch),
                    None,
                );
                let mut encoder = self.device.create_command_encoder(&Default::default());
                copy_rgb(
                    self,
                    &mut encoder,
                    (&area, grid),
                    (&blur.small_in, eval),
                    eval,
                );
                blur.encode(&mut encoder);
                copy_rgb(
                    self,
                    &mut encoder,
                    (&blur.small_acc, eval),
                    (&filtered, grid),
                    core,
                );
                self.submit_tile(encoder, options)?;
            }
            filtered
        };
        options.check_cancelled()?;
        tracing::debug!(target: "emulora_gpu::shared_halation",
            stride, grid = ?small, grid_bytes = filtered.size(),
            internal_readback_bytes = 0, "shared halation grid completed");
        Ok(Some(SharedHalationField {
            grid: DiffusionField {
                plan: Cow::Owned(plan),
                values: filtered,
            },
            amount: h.halation_a_tot,
            normalize: h.halation_renormalize,
        }))
    }
}

fn plane(device: &wgpu::Device, label: &str, rect: Rect) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: rect.samples() as u64 * 4,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn halo_plan(h: HalationGpuParams, stride: u32, [small_w, small_h]: [u32; 2]) -> DiffusionGpuPlan {
    let sigmas = (1..=h.halation_n_bounces)
        .map(|b| {
            let d = stride as f64;
            let variance = f64::from(h.halation_first_sigma_px).powi(2) * f64::from(b);
            // Area box and bilinear reconstruction contribute (d²−1)/4 px².
            ((variance - (d * d - 1.0) / 4.0).sqrt() / d) as f32
        })
        .collect();
    let weights: Vec<_> = (0..h.halation_n_bounces)
        .map(|i| h.halation_bounce_decay.powi(i as i32))
        .collect();
    let sum: f32 = weights.iter().sum();
    DiffusionGpuPlan {
        d: stride,
        small_w,
        small_h,
        p_s: 1.0,
        sigmas,
        coeffs: weights.into_iter().map(|w| [w / sum; 3]).collect(),
    }
}

impl SharedHalationField {
    pub(super) fn grid_pixels(&self) -> u64 {
        self.grid.values.size() / 12
    }

    pub(super) fn encode(
        &self,
        backend: &WgpuBackend,
        encoder: &mut wgpu::CommandEncoder,
        [width, height]: [u32; 2],
        origin: [u32; 2],
        exposure: &wgpu::Buffer,
    ) {
        let pipe = backend.cached_pipeline(
            include_str!("../../emulora-shaders/wgsl/halation_shared_mix.wgsl"),
            DIFFUSION_GRID_LAYOUT,
        );
        let plan = &self.grid.plan;
        let mut words = vec![
            width,
            height,
            plan.small_w,
            plan.small_h,
            origin[0],
            origin[1],
            plan.d,
            0,
        ];
        words.extend(self.amount.map(f32::to_bits));
        words.push(0);
        words.extend(self.amount.map(|a| {
            if self.normalize {
                (1.0 / (1.0 + a)).to_bits()
            } else {
                1f32.to_bits()
            }
        }));
        words.push(0);
        let params = backend
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("halation_shared_mix_params"),
                contents: bytemuck::cast_slice(&words),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bind = backend
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("halation_shared_mix_bind"),
                layout: &pipe.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.grid.values.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: exposure.as_entire_binding(),
                    },
                ],
            });
        GridJob {
            pipeline: pipe,
            bg: bind,
            out_w: width,
            out_h: height,
        }
        .encode(encoder);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Isolate the far-bounce optics from film/color non-linearity. The legacy
    // reference is the same GPU FIR bank at stride 1.
    fn field(backend: &WgpuBackend, input: &[f32], size: [u32; 2], stride: u32) -> Vec<f32> {
        let small = size.map(|n| n.div_ceil(stride));
        let h = HalationGpuParams {
            scatter_amount: 0.0,
            scatter_core_px: 0.0,
            scatter_tail_px: 0.0,
            scatter_tail_weight: [0.0; 3],
            halation_amount: 1.0,
            halation_strength_avg: 1.0,
            halation_a_tot: [1.0; 3],
            halation_first_sigma_px: 52.0,
            halation_n_bounces: 2,
            halation_bounce_decay: 0.5,
            halation_renormalize: false,
        };
        let device = &backend.device;
        let plan = halo_plan(h, stride, small);
        let upload = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("halo fixture"),
            contents: bytemuck::cast_slice(input),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let work = TileWorkspace::default();
        let extent = Rect {
            origin: [0, 0],
            size,
        };
        let full = work.plane(device, "halo test result", extent);
        let blur = build_diffusion_blur(device, &plan, small, backend, None, None);
        let mut commands = device.create_command_encoder(&Default::default());
        build_diffusion_downsample(
            backend,
            size,
            small,
            stride,
            &upload,
            &blur.small_in,
            [0, 0],
        )
        .encode(&mut commands);
        blur.encode(&mut commands);
        let halo = SharedHalationField {
            grid: DiffusionField {
                plan: Cow::Owned(plan),
                values: blur.small_acc,
            },
            amount: h.halation_a_tot,
            normalize: false,
        };
        halo.encode(backend, &mut commands, size, [0, 0], &full);
        backend
            .read_tile_buffer(commands, &full, &work, Default::default())
            .unwrap()
    }

    #[test]
    fn shared_far_bounce_preserves_energy_dc_step_and_tail() {
        let Some(backend) = WgpuBackend::new() else {
            assert!(std::env::var_os("EMULORA_REQUIRE_GPU").is_none());
            return;
        };
        println!("halo adapter: {:?}", backend.device.adapter_info());
        let [w, h] = [641, 593];
        let [cx, cy] = [319, 293];
        let pixels = (w * h) as usize;
        let mut input = vec![0.0; pixels * 3];
        input[((cy * w + cx) * 3) as usize..((cy * w + cx) * 3 + 3) as usize]
            .copy_from_slice(&[4.0, 1.0, 0.25]);
        let exact = field(&backend, &input, [w, h], 1);
        let coarse = field(&backend, &input, [w, h], 4);
        let radial = |frame: &[f32], channel: usize| {
            let mut bins = [0.0; 512];
            for (i, pixels) in frame.as_chunks::<3>().0.iter().enumerate() {
                let dx = ((i as u32 % w) as f64) - f64::from(cx);
                let dy = ((i as u32 / w) as f64) - f64::from(cy);
                bins[(dx * dx + dy * dy).sqrt() as usize] += f64::from(pixels[channel]);
            }
            let sum = bins.iter().sum::<f64>();
            let radius = |p| {
                let mut mass = 0.0;
                bins.iter()
                    .position(|&v| {
                        mass += v;
                        mass >= p * sum
                    })
                    .unwrap()
            };
            [
                sum,
                radius(0.5) as f64,
                radius(0.9) as f64,
                bins[104..].iter().sum::<f64>() / sum,
            ]
        };
        for (c, impulse_energy) in [4.0, 1.0, 0.25].into_iter().enumerate() {
            let a = radial(&exact, c);
            let b = radial(&coarse, c);
            println!("channel={c} [energy,R50,R90,tail>=104px] apron={a:?} shared={b:?}");
            assert!(((b[0] - impulse_energy) / impulse_energy).abs() <= 0.03);
            for i in [1, 2] {
                assert!(((b[i] - a[i]) / a[i]).abs() <= 0.10);
            }
            assert!((b[3] - a[3]).abs() <= 0.03 && b[3] > 0.04);
        }

        for (i, p) in input.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            *p = [if (i as u32 % w) < cx { 0.15 } else { 0.65 }, 0.41, 1.2];
        }
        let exact = field(&backend, &input, [w, h], 1);
        let coarse = field(&backend, &input, [w, h], 4);
        let mut dc_max = 0.0f32;
        let mut step_max = 0.0f32;
        for (a, b) in exact
            .as_chunks::<3>()
            .0
            .iter()
            .zip(coarse.as_chunks::<3>().0)
        {
            dc_max = dc_max.max((b[1] - 0.41).abs()).max((b[2] - 1.2).abs());
            step_max = step_max.max((a[0] - b[0]).abs());
        }
        println!("shared step max={step_max:.9e}, constant max={dc_max:.9e}");
        assert!(dc_max < 2e-6);
        assert!(step_max < 0.005);
    }
}
