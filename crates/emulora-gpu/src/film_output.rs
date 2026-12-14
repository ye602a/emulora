//! Consumers of the completed physical-chain image. The physical passes live
//! in one implementation; these methods only choose the final transfer route.
use super::tiled::{Rect, TileWorkspace};
use super::*;
use crate::OutputRequestError;
use emulora_math::colorspace::RgbColorSpace;
use wgpu::util::DeviceExt;

/// A mapping registered on the same submission as the output writes. The
/// backend's existing submission wait drives its completion; no second queue
/// wait is needed when the CPU result is collected.
struct OutputReadback {
    buffer: wgpu::Buffer,
    mapping: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

/// Observations from one successful RGB16 request, excluding the final
/// RGB16 transfer. Internal bytes count mapped payloads, not GPU copies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rgb16Execution {
    pub tiled: bool,
    pub wide_iir_carry: bool,
    pub internal_cpu_readback_bytes: u64,
    pub internal_cpu_density_readback_bytes: u64,
}

impl WgpuBackend {
    /// Cumulative bytes requested for CPU mapping by this backend's film
    /// chain. Excludes transfers encoded independently by an output consumer.
    pub fn film_readback_bytes(&self) -> u64 {
        self.film_readback_bytes
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Cap the allocations used by the tiled wide-grain density pages and
    /// carry workspace. Going over budget returns the existing device-limit
    /// error and never selects a narrower filter.
    pub fn configure_density_workspace_budget_bytes(&mut self, bytes: u64) {
        self.density_workspace_budget = bytes;
    }

    pub fn plans_tiled_rgb16(
        &self,
        canvas: [u32; 2],
        highlight_boost: bool,
        region: Option<DisplayRegion>,
    ) -> bool {
        region.is_none() && self.plans_tiled_canvas(canvas, highlight_boost)
    }

    pub fn plans_tiled_canvas(&self, canvas: [u32; 2], highlight_boost: bool) -> bool {
        tiled::should_tile(
            canvas,
            highlight_boost,
            &self.device.limits(),
            self.tiled_export,
        )
    }

    pub fn run_film_chain_rgb16_reported(
        &self,
        p: &crate::FilmChainParams<'_>,
        space: RgbColorSpace,
        options: FilmRenderOptions<'_>,
        region: Option<DisplayRegion>,
    ) -> Result<(Rgb16Image, Rgb16Execution), OutputRequestError> {
        OutputRequestError::check_color_output(space, p.output_cctf_encoding)?;
        Ok(self.read_film_rgb16_reported(p, space, options, region)?)
    }

    /// Read the pre-grain density stage for the explicit cross-backend fixture.
    #[cfg(feature = "parity-lab")]
    pub fn parity_pregrain_density(
        &self,
        p: &crate::FilmChainParams<'_>,
        space: RgbColorSpace,
    ) -> Result<Vec<f32>, OutputError> {
        crate::output::validate_rgb_image(p.image)?;
        let eval = tiled::Rect {
            origin: [0, 0],
            size: tiled::canvas(p),
        };
        self.read_tile_f32(
            p,
            space,
            FilmRenderOptions {
                isolate_photo_caches: true,
                ..Default::default()
            },
            &Tile {
                eval,
                stage: TileStage::Density,
                pixels: tiled::TilePixels::Source,
                peak: None,
                camera_field: None,
                halation_field: None,
                enlarger_field: None,
                workspace: &TileWorkspace::default(),
            },
            None,
        )
    }

    pub fn run_film_chain_with_options(
        &self,
        p: &crate::FilmChainParams<'_>,
        options: FilmRenderOptions<'_>,
    ) -> Result<ImageBuf, OutputError> {
        self.run_film_chain_region(p, options, None)
    }

    /// Full physical development followed by an optional display crop/reduction
    /// and f32 readback. A display crop never changes upstream grain geometry.
    pub fn run_film_chain_region(
        &self,
        p: &crate::FilmChainParams<'_>,
        options: FilmRenderOptions<'_>,
        region: Option<DisplayRegion>,
    ) -> Result<ImageBuf, OutputError> {
        self.read_film_input(FilmInput::Single(p), RgbColorSpace::Srgb, options, region)
    }

    /// Render with the transfer and gamut of the explicitly supplied output space.
    pub fn run_film_chain_region_in_color_space(
        &self,
        p: &crate::FilmChainParams<'_>,
        space: RgbColorSpace,
        options: FilmRenderOptions<'_>,
        region: Option<DisplayRegion>,
    ) -> Result<ImageBuf, OutputRequestError> {
        OutputRequestError::check_color_output(space, p.output_cctf_encoding)?;
        Ok(self.read_film_input(FilmInput::Single(p), space, options, region)?)
    }

    /// Develop the full canvas in GPU tiles and read back only their FP32 cores.
    /// The returned host image is contiguous; no full-frame output is staged
    /// on the GPU. Grain, optical effects and the film border share one canvas.
    pub fn render_tiled_f32(
        &self,
        p: &crate::FilmChainParams<'_>,
        space: RgbColorSpace,
        options: FilmRenderOptions<'_>,
    ) -> Result<(ImageBuf, TiledExecution), OutputRequestError> {
        self.render_tiled_f32_crop(p, space, options, None)
    }

    /// Read back just the native-resolution pixels of a tiled crop.
    pub fn render_tiled_f32_crop(
        &self,
        p: &crate::FilmChainParams<'_>,
        space: RgbColorSpace,
        options: FilmRenderOptions<'_>,
        crop: Option<[u32; 4]>,
    ) -> Result<(ImageBuf, TiledExecution), OutputRequestError> {
        OutputRequestError::check_color_output(space, p.output_cctf_encoding)?;
        let [canvas_width, canvas_height] = tiled::canvas(p);
        let [x, y, width, height] = crop.unwrap_or([0, 0, canvas_width, canvas_height]);
        let region = crop.map(|crop| DisplayRegion {
            crop,
            width,
            height,
        });
        if let Some(region) = region {
            region.validate(canvas_width, canvas_height)?;
        }
        let mut data = vec![0.; output_channel_count(width, height)? as usize];
        let mut peak_readback = 0;
        let mut execution =
            self.visit_output_tiles(p, space, options, region, |tile, options, core| {
                let destination = Rect {
                    origin: [core.origin[0] - x, core.origin[1] - y],
                    size: core.size,
                };
                peak_readback = peak_readback.max(core.samples() as u64 * 4);
                let input = FilmInput::Tiled(p, tile);
                self.with_film_output_impl(
                    input,
                    space,
                    options,
                    None,
                    |_, encoder, output| {
                        let relative = core.relative_to(tile.eval);
                        let source = Rect {
                            origin: [relative.crop[0], relative.crop[1]],
                            size: core.size,
                        };
                        let buffer = tile.workspace.buffer(
                            &self.device,
                            "film_f32_tile_readback",
                            core.samples() as u64 * 4,
                            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        );
                        for (row, src) in source.rows(output.width).enumerate() {
                            let bytes = src.len() as u64 * 4;
                            encoder.copy_buffer_to_buffer(
                                output.buffer,
                                src.start as u64 * 4,
                                &buffer,
                                row as u64 * bytes,
                                bytes,
                            );
                        }
                        Ok(self.map_output_on_submit(encoder, buffer))
                    },
                    |readback| {
                        self.read_completed_output(&readback, |bytes| {
                            let samples: &[f32] = bytemuck::cast_slice(bytes);
                            #[cfg(not(feature = "precision-f64"))]
                            destination.write(&mut data, width, samples);
                            #[cfg(feature = "precision-f64")]
                            for (row, samples) in destination
                                .rows(width)
                                .zip(samples.chunks_exact(core.size[0] as usize * 3))
                            {
                                for (dst, &src) in data[row].iter_mut().zip(samples) {
                                    *dst = f64::from(src);
                                }
                            }
                        })
                    },
                )
            })?;
        execution.peak_output_readback_bytes = peak_readback;
        Ok((ImageBuf::from_data(width, height, data), execution))
    }

    /// Prepare each layer on this device and read back the one finished frame.
    /// Layer matrices must use the same spectral basis as `params.front`.
    pub fn run_multiple_exposures(
        &self,
        params: &crate::FilmChainParams<'_>,
        layers: &[crate::PreparedExposureLayer<'_>],
        space: RgbColorSpace,
        options: FilmRenderOptions<'_>,
    ) -> Result<ImageBuf, OutputRequestError> {
        options.check_cancelled()?;
        OutputRequestError::check_color_output(space, params.output_cctf_encoding)?;
        let first = crate::validate_exposure_layers(layers.iter().map(|layer| layer.exposure))?;
        let expected = [params.image.width, params.image.height];
        let actual = [first.width, first.height];
        if actual != expected {
            return Err(OutputRequestError::ExposureSizeMismatch {
                layer: 0,
                expected,
                actual,
            });
        }
        Ok(self.read_film_input(FilmInput::Multiple(params, layers), space, options, None)?)
    }

    pub(super) fn read_film_input(
        &self,
        input: FilmInput<'_, '_>,
        space: RgbColorSpace,
        options: FilmRenderOptions<'_>,
        region: Option<DisplayRegion>,
    ) -> Result<ImageBuf, OutputError> {
        self.with_film_output_impl(
            input,
            space,
            options,
            region,
            |_, encoder, output| {
                Ok((
                    self.stage_output_readback(encoder, output.buffer),
                    output.width,
                    output.height,
                ))
            },
            |(readback, width, height)| {
                let samples = self.read_completed_output(&readback, |bytes| {
                    let source: &[f32] = bytemuck::cast_slice(bytes);
                    #[cfg(not(feature = "precision-f64"))]
                    let samples = source.to_vec();
                    #[cfg(feature = "precision-f64")]
                    let samples = source.iter().copied().map(f64::from).collect();
                    samples
                })?;
                Ok(ImageBuf::from_data(width, height, samples))
            },
        )
    }

    /// Exact f32 -> RGB16 quantization on the GPU. Only packed
    /// 16-bit samples cross the output readback boundary. Full-canvas exports
    /// automatically tile above the configured plane limit or device limits.
    /// Display crops and reductions continue to use the resident output path.
    pub fn run_film_chain_rgb16(
        &self,
        p: &crate::FilmChainParams<'_>,
        options: FilmRenderOptions<'_>,
        region: Option<DisplayRegion>,
    ) -> Result<Rgb16Image, OutputError> {
        self.read_film_rgb16(p, RgbColorSpace::Srgb, options, region)
    }

    /// Render and pack RGB16 for the explicitly supplied output space, with
    /// the same full-canvas tile selection as the sRGB entry point.
    pub fn run_film_chain_rgb16_in_color_space(
        &self,
        p: &crate::FilmChainParams<'_>,
        space: RgbColorSpace,
        options: FilmRenderOptions<'_>,
        region: Option<DisplayRegion>,
    ) -> Result<Rgb16Image, OutputRequestError> {
        OutputRequestError::check_color_output(space, p.output_cctf_encoding)?;
        Ok(self.read_film_rgb16(p, space, options, region)?)
    }

    fn read_film_rgb16(
        &self,
        p: &crate::FilmChainParams<'_>,
        space: RgbColorSpace,
        options: FilmRenderOptions<'_>,
        region: Option<DisplayRegion>,
    ) -> Result<Rgb16Image, OutputError> {
        self.read_film_rgb16_reported(p, space, options, region)
            .map(|(image, _)| image)
    }

    fn read_film_rgb16_reported(
        &self,
        p: &crate::FilmChainParams<'_>,
        space: RgbColorSpace,
        options: FilmRenderOptions<'_>,
        region: Option<DisplayRegion>,
    ) -> Result<(Rgb16Image, Rgb16Execution), OutputError> {
        if self.plans_tiled_rgb16(tiled::canvas(p), p.highlight_boost.is_some(), region) {
            let [width, height] = tiled::canvas(p);
            let mut data = vec![0; output_channel_count(width, height)? as usize];
            let execution =
                self.visit_output_tiles(p, space, options, None, |tile, options, core| {
                    let block = self.read_rgb16_input(
                        FilmInput::Tiled(p, tile),
                        space,
                        options,
                        Some(core.relative_to(tile.eval)),
                    )?;
                    core.write(&mut data, width, &block.data);
                    Ok(())
                })?;
            tracing::debug!(
                target: "emulora_gpu::tiled_export::readback",
                internal_cpu_density_readback_bytes = execution.internal_cpu_density_readback_bytes,
                internal_cpu_readback_bytes = execution.internal_cpu_readback_bytes,
                wide_iir_carry = execution.wide_iir_carry,
                core_side = execution.core_side,
                output_rgb16_bytes = data.len() as u64 * 2,
            );
            return Ok((
                Rgb16Image {
                    width,
                    height,
                    data,
                },
                Rgb16Execution {
                    tiled: true,
                    wide_iir_carry: execution.wide_iir_carry,
                    internal_cpu_readback_bytes: execution.internal_cpu_readback_bytes,
                    internal_cpu_density_readback_bytes: execution
                        .internal_cpu_density_readback_bytes,
                },
            ));
        }
        let workspace = TileWorkspace::default();
        let halo = if self.shared_halation_stride(p).is_some() {
            crate::output::validate_rgb_image(p.image)?;
            let (peak, camera) = self.prepare_tiled_front(p, space, options, &workspace)?;
            self.build_shared_halation(p, space, options, peak.as_ref(), camera.as_ref())?
        } else {
            None
        };
        let input = halo
            .as_ref()
            .map_or(FilmInput::Single(p), |f| FilmInput::SharedHalation(p, f));
        let image = self.read_rgb16_input(input, space, options, region)?;
        Ok((
            image,
            Rgb16Execution {
                internal_cpu_readback_bytes: workspace.internal_readback_bytes.get(),
                ..Rgb16Execution::default()
            },
        ))
    }

    pub(super) fn read_rgb16_input(
        &self,
        input: FilmInput<'_, '_>,
        space: RgbColorSpace,
        options: FilmRenderOptions<'_>,
        region: Option<DisplayRegion>,
    ) -> Result<Rgb16Image, OutputError> {
        let workspace = match input {
            FilmInput::Tiled(_, t) => Some(t.workspace),
            _ => None,
        };
        let (resident_region, core) = if workspace.is_some() {
            (None, region)
        } else {
            (region, None)
        };
        self.with_film_output_impl(
            input,
            space,
            options,
            resident_region,
            |_, encoder, output| {
                let (width, height) =
                    core.map_or((output.width, output.height), |r| (r.width, r.height));
                let channels = output_channel_count(width, height)?;
                let crop = core.map(|core| [output.width, core.crop[0], core.crop[1], width]);
                let packed =
                    self.encode_rgb16(encoder, output.buffer, channels, crop, workspace)?;
                Ok((
                    self.stage_output_readback_in_workspace(encoder, &packed, workspace),
                    width,
                    height,
                    channels,
                ))
            },
            |(readback, width, height, channels)| {
                let data = self.read_completed_output(&readback, |bytes| {
                    let mut data = Vec::with_capacity(channels as usize);
                    for word in bytes.as_chunks::<4>().0 {
                        let packed = u32::from_le_bytes(*word);
                        data.push(packed as u16);
                        if data.len() < channels as usize {
                            data.push((packed >> 16) as u16);
                        }
                    }
                    data
                })?;
                Ok(Rgb16Image {
                    width,
                    height,
                    data,
                })
            },
        )
    }

    /// Record a same-device consumer of the final interleaved RGB f32 buffer.
    /// The callback runs while commands are being encoded, after the physical
    /// and optional display passes. The engine submits and waits for all of
    /// them before returning the callback value or recycling its work buffers.
    ///
    /// Copy into host-owned buffers/textures inside this callback. Retaining the
    /// engine's buffer or submitting its consumers later violates this lease.
    /// No full-image CPU readback is allocated for this route.
    pub fn with_film_output<R>(
        &self,
        p: &crate::FilmChainParams<'_>,
        options: FilmRenderOptions<'_>,
        region: Option<DisplayRegion>,
        consume: impl FnOnce(
            &wgpu::Device,
            &mut wgpu::CommandEncoder,
            FilmOutput<'_>,
        ) -> Result<R, OutputError>,
    ) -> Result<R, OutputError> {
        self.with_film_output_impl(
            FilmInput::Single(p),
            RgbColorSpace::Srgb,
            options,
            region,
            consume,
            Ok,
        )
    }

    /// Scoped output with the transfer and gamut of the supplied space. The
    /// consumer already has that space and receives the applied encoding flag.
    pub fn with_film_output_in_color_space<R>(
        &self,
        p: &crate::FilmParams<'_, impl crate::FilmSource>,
        space: RgbColorSpace,
        options: FilmRenderOptions<'_>,
        region: Option<DisplayRegion>,
        consume: impl FnOnce(
            &wgpu::Device,
            &mut wgpu::CommandEncoder,
            FilmOutput<'_>,
        ) -> Result<R, OutputError>,
    ) -> Result<R, OutputRequestError> {
        OutputRequestError::check_color_output(space, p.output_cctf_encoding)?;
        Ok(self.with_film_output_impl(FilmInput::Single(p), space, options, region, consume, Ok)?)
    }

    /// Visit native-resolution GPU cores intersecting the requested crop.
    /// A reduced display region still exposes native pixels so the consumer
    /// can apply its own output transfer and sampling across core boundaries.
    /// Record all uses of the borrowed buffer inside the callback.
    pub fn with_tiled_film_output(
        &self,
        p: &crate::FilmParams<'_, impl crate::FilmSource>,
        space: RgbColorSpace,
        options: FilmRenderOptions<'_>,
        region: Option<DisplayRegion>,
        mut consume: impl FnMut(
            &wgpu::Device,
            &mut wgpu::CommandEncoder,
            FilmOutput<'_>,
            TileCore,
        ) -> Result<(), OutputError>,
    ) -> Result<TiledExecution, OutputRequestError> {
        OutputRequestError::check_color_output(space, p.output_cctf_encoding)?;
        Ok(
            self.visit_output_tiles(p, space, options, region, |tile, options, core| {
                let relative = core.relative_to(tile.eval);
                self.with_film_output_impl(
                    FilmInput::Tiled(p, tile),
                    space,
                    options,
                    None,
                    |device, encoder, output| {
                        consume(
                            device,
                            encoder,
                            output,
                            TileCore {
                                canvas_origin: core.origin,
                                local_origin: [relative.crop[0], relative.crop[1]],
                                size: core.size,
                            },
                        )
                    },
                    Ok,
                )
            })?,
        )
    }

    #[cfg(feature = "parity-lab")]
    pub(super) fn read_tile_f32(
        &self,
        p: &crate::FilmChainParams<'_>,
        space: RgbColorSpace,
        options: FilmRenderOptions<'_>,
        tile: &Tile<'_>,
        region: Option<DisplayRegion>,
    ) -> Result<Vec<f32>, OutputError> {
        self.with_film_output_impl(
            FilmInput::Tiled(p, tile),
            space,
            options,
            region,
            |_, encoder, output| {
                let bytes = &tile.workspace.internal_readback_bytes;
                bytes.set(bytes.get() + output.buffer.size());
                if tile.stage == TileStage::Density {
                    let count = &tile.workspace.density_readback_bytes;
                    count.set(count.get() + output.buffer.size());
                }
                Ok(self.stage_output_readback_in_workspace(
                    encoder,
                    output.buffer,
                    Some(tile.workspace),
                ))
            },
            |readback| {
                self.read_completed_output(&readback, |bytes| bytemuck::cast_slice(bytes).to_vec())
            },
        )
    }

    pub(super) fn finish_tiled_stage<Encoded, R>(
        &self,
        mut encoder: wgpu::CommandEncoder,
        options: FilmRenderOptions<'_>,
        output: FilmOutput<'_>,
        callbacks: (
            impl FnOnce(
                &wgpu::Device,
                &mut wgpu::CommandEncoder,
                FilmOutput<'_>,
            ) -> Result<Encoded, OutputError>,
            impl FnOnce(Encoded) -> Result<R, OutputError>,
        ),
    ) -> Result<R, OutputError> {
        options.check_cancelled()?;
        let encoded = callbacks.0(&self.device, &mut encoder, output)?;
        self.submit_tile(encoder, options)?;
        let result = callbacks.1(encoded)?;
        options.check_cancelled()?;
        Ok(result)
    }

    pub(super) fn submit_tile(
        &self,
        encoder: wgpu::CommandEncoder,
        options: FilmRenderOptions<'_>,
    ) -> Result<(), OutputError> {
        let submitted = self.submit_with_options([encoder.finish()], options)?;
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submitted),
                timeout: None,
            })
            .map_err(|_| OutputError::GpuFailure)?;
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn read_tile_buffer(
        &self,
        mut encoder: wgpu::CommandEncoder,
        source: &wgpu::Buffer,
        workspace: &TileWorkspace,
        options: FilmRenderOptions<'_>,
    ) -> Result<Vec<f32>, OutputError> {
        let readback =
            self.stage_output_readback_in_workspace(&mut encoder, source, Some(workspace));
        self.submit_tile(encoder, options)?;
        let bytes = &workspace.internal_readback_bytes;
        bytes.set(bytes.get() + source.size());
        let data =
            self.read_completed_output(&readback, |bytes| bytemuck::cast_slice(bytes).to_vec())?;
        options.check_cancelled()?;
        Ok(data)
    }

    fn stage_output_readback(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Buffer,
    ) -> OutputReadback {
        self.stage_output_readback_in_workspace(encoder, source, None)
    }

    fn stage_output_readback_in_workspace(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Buffer,
        workspace: Option<&TileWorkspace>,
    ) -> OutputReadback {
        // Keep the existing integrated-GPU direct-map route. Those work planes
        // are never pooled and stay owned through map completion and unmap.
        let buffer = if source.usage().contains(wgpu::BufferUsages::MAP_READ) {
            source.clone()
        } else {
            let usage = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ;
            let target = workspace.map_or_else(
                || {
                    self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("film_output_readback"),
                        size: source.size(),
                        usage,
                        mapped_at_creation: false,
                    })
                },
                |ws| ws.buffer(&self.device, "film_output_readback", source.size(), usage),
            );
            encoder.copy_buffer_to_buffer(source, 0, &target, 0, source.size());
            target
        };
        self.map_output_on_submit(encoder, buffer)
    }

    fn map_output_on_submit(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        buffer: wgpu::Buffer,
    ) -> OutputReadback {
        self.film_readback_bytes
            .fetch_add(buffer.size(), std::sync::atomic::Ordering::Relaxed);
        let (tx, mapping) = std::sync::mpsc::channel();
        // Starting the map while encoding would make the buffer unavailable
        // to this command. wgpu defers it until immediately after submission,
        // so the one existing wait completes both GPU writes and mapping.
        encoder.map_buffer_on_submit(&buffer, wgpu::MapMode::Read, .., move |result| {
            let _ = tx.send(result);
        });
        OutputReadback { buffer, mapping }
    }

    fn read_completed_output<R>(
        &self,
        readback: &OutputReadback,
        read: impl FnOnce(&[u8]) -> R,
    ) -> Result<R, OutputError> {
        // Native poll completes this submission's mapping callbacks before
        // returning. A concurrent polling thread may be delivering the tiny
        // callback; receive its result without waiting for unrelated GPU work.
        readback
            .mapping
            .recv()
            .map_err(|_| OutputError::GpuFailure)?
            .map_err(|_| OutputError::GpuFailure)?;
        let buffer = &readback.buffer;
        let slice = buffer.slice(..);
        let mapped = slice
            .get_mapped_range()
            .map_err(|_| OutputError::GpuFailure)?;
        let result = read(&mapped);
        drop(mapped);
        buffer.unmap();
        Ok(result)
    }

    pub(super) fn encode_display_region_in_workspace(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Buffer,
        size: [u32; 2],
        region: DisplayRegion,
        workspace: Option<&TileWorkspace>,
        unclamped_linear: bool,
    ) -> Result<wgpu::Buffer, OutputError> {
        let bytes = output_channel_count(region.width, region.height)? as u64 * 4;
        let groups = [region.width.div_ceil(16), region.height.div_ceil(16)];
        self.check_output_limits(bytes, groups)?;
        let target = self.output_storage_in_workspace("film_display_region", bytes, workspace);
        let mut params = region.uniform(size[0], size[1]);
        params[2] = u32::from(unclamped_linear);
        let uniform = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("film_display_region_params"),
                contents: bytemuck::cast_slice(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        self.encode_output_kernel(
            encoder,
            include_str!("../../emulora-shaders/wgsl/film_display.wgsl"),
            source,
            &target,
            &uniform,
            groups,
        );
        Ok(target)
    }

    fn encode_rgb16(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Buffer,
        channels: u32,
        crop: Option<[u32; 4]>,
        workspace: Option<&TileWorkspace>,
    ) -> Result<wgpu::Buffer, OutputError> {
        let pairs = channels.div_ceil(2);
        let groups = pairs.div_ceil(256);
        let x = groups.min(self.device.limits().max_compute_workgroups_per_dimension);
        let y = groups.div_ceil(x);
        let bytes = pairs as u64 * 4;
        self.check_output_limits(bytes, [x, y])?;
        // The original kernel computes first = pair * 2 using u32.
        if x as u64 * y as u64 * 256 * 2 > u32::MAX as u64 {
            return Err(OutputError::ChannelCountOverflow);
        }
        let target = self.output_storage_in_workspace("film_packed_rgb16", bytes, workspace);
        let params = [channels, x * 256, 0, 0];
        let tiled_params;
        let bytes = if let Some(crop) = crop {
            tiled_params = [params, crop];
            bytemuck::bytes_of(&tiled_params)
        } else {
            bytemuck::bytes_of(&params)
        };
        let uniform = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("film_rgb16_params"),
                contents: bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        self.encode_output_kernel(
            encoder,
            if crop.is_some() {
                tiled_shaders::quantize_core()
            } else {
                include_str!("../../emulora-shaders/wgsl/film_quantize.wgsl")
            },
            source,
            &target,
            &uniform,
            [x, y],
        );
        Ok(target)
    }

    fn check_output_limits(&self, bytes: u64, groups: [u32; 2]) -> Result<(), OutputError> {
        let limits = self.device.limits();
        if bytes > limits.max_buffer_size
            || bytes > limits.max_storage_buffer_binding_size
            || groups
                .iter()
                .any(|&g| g == 0 || g > limits.max_compute_workgroups_per_dimension)
        {
            return Err(OutputError::DeviceLimitExceeded);
        }
        Ok(())
    }

    #[cfg(test)]
    fn output_storage(&self, label: &'static str, bytes: u64) -> wgpu::Buffer {
        self.output_storage_in_workspace(label, bytes, None)
    }

    fn output_storage_in_workspace(
        &self,
        label: &'static str,
        bytes: u64,
        workspace: Option<&TileWorkspace>,
    ) -> wgpu::Buffer {
        let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        // Match the backend's existing primary-buffer mapping policy. Devices
        // without this optional feature retain their ordinary staging path.
        if self
            .device
            .features()
            .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
        {
            usage |= wgpu::BufferUsages::MAP_READ;
        }
        if let Some(ws) = workspace {
            return ws.buffer(&self.device, label, bytes, usage);
        }
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage,
            mapped_at_creation: false,
        })
    }

    fn encode_output_kernel(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        shader: &'static str,
        source: &wgpu::Buffer,
        target: &wgpu::Buffer,
        uniform: &wgpu::Buffer,
        groups: [u32; 2],
    ) {
        let pipeline = self.cached_pipeline(
            shader,
            &[
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: false },
                wgpu::BufferBindingType::Uniform,
            ],
        );
        let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("film_output_bindings"),
            layout: &pipeline.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: source.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: target.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("film_output_consumer"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline.pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups(groups[0], groups[1], 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_mapping_completes_with_its_submission_and_abandoned_encoding_recovers() {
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
                eprintln!("SKIP: no Vulkan adapter for output mapping test: {error}");
                return;
            }
        };
        for direct in [false, true] {
            let mapping_feature = wgpu::Features::MAPPABLE_PRIMARY_BUFFERS;
            if direct && !adapter.features().contains(mapping_feature) {
                eprintln!("SKIP: optional primary-buffer mapping is unavailable");
                continue;
            }
            let mut descriptor = WgpuBackend::device_descriptor(&adapter);
            descriptor.required_features.set(mapping_feature, direct);
            let (device, queue) = pollster::block_on(adapter.request_device(&descriptor))
                .expect("output mapping device");
            let backend = WgpuBackend::from_device(device, queue);
            let source = backend.output_storage("output mapping fixture", 20);
            assert_eq!(
                source.usage().contains(wgpu::BufferUsages::MAP_READ),
                direct
            );

            // Abandoning an encoded output must not map the buffer early and
            // prevent a later GPU request from using it.
            {
                let mut encoder = backend.device.create_command_encoder(&Default::default());
                let abandoned = backend.stage_output_readback(&mut encoder, &source);
                assert!(matches!(
                    abandoned.mapping.try_recv(),
                    Err(std::sync::mpsc::TryRecvError::Empty)
                ));
                drop(encoder);
                drop(abandoned);
            }

            let shader = backend.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("output mapping fixture"),
                source: wgpu::ShaderSource::Wgsl(
                    "@group(0) @binding(0) var<storage, read_write> result: array<u32>;\n\
                     @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) p: vec3<u32>) {\n\
                     result[p.x] = 1048577u + p.x; }".into(),
                ),
            });
            let pipeline =
                backend
                    .device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("output mapping fixture"),
                        layout: None,
                        module: &shader,
                        entry_point: Some("main"),
                        compilation_options: Default::default(),
                        cache: None,
                    });
            let bindings = backend
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("output mapping fixture"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: source.as_entire_binding(),
                    }],
                });
            let mut encoder = backend.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bindings, &[]);
                pass.dispatch_workgroups(5, 1, 1);
            }
            let readback = backend.stage_output_readback(&mut encoder, &source);
            assert_eq!(
                readback.buffer == source,
                direct,
                "direct mapping must not allocate a staging copy"
            );
            let submitted = backend.submit([encoder.finish()]);
            backend
                .device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submitted),
                    timeout: Some(std::time::Duration::from_secs(30)),
                })
                .expect("one output submission wait");
            readback
                .mapping
                .try_recv()
                .expect("this submission's mapping callback must already have run")
                .expect("output mapping");
            let mapped = readback.buffer.slice(..).get_mapped_range().unwrap();
            assert_eq!(
                bytemuck::cast_slice::<u8, u32>(&mapped),
                &[1048577, 1048578, 1048579, 1048580, 1048581]
            );
            drop(mapped);
            readback.buffer.unmap();
        }
    }
}
