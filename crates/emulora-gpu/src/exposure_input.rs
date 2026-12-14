use wgpu::util::DeviceExt;

use super::{CachedPipelineRef, DispatchJob, WgpuBackend, scalars_to_f32};
use crate::{FilmParams, PreparedExposureLayer};
use emulora_math::image::ImageBuf;

#[derive(Clone, Copy)]
pub(super) enum FilmInput<'p, 'a, I = ImageBuf> {
    Single(&'p FilmParams<'a, I>),
    SharedHalation(
        &'p FilmParams<'a, I>,
        &'p super::shared_halation::SharedHalationField,
    ),
    Tiled(&'p FilmParams<'a, I>, &'p super::Tile<'p>),
    Multiple(&'p FilmParams<'a, I>, &'p [PreparedExposureLayer<'a>]),
}

/// Shared uniform layout of the Hanatos and Mallett front shaders.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct FrontUniform {
    width: u32,
    height: u32,
    lut_size: u32,
    _pad: u32,
    col0: [f32; 4],
    col1: [f32; 4],
    col2: [f32; 4],
}

impl FrontUniform {
    pub(super) fn new([width, height]: [u32; 2], lut_size: u32, m: &[[f64; 3]; 3]) -> Self {
        Self {
            width,
            height,
            lut_size,
            _pad: 0,
            col0: [m[0][0] as f32, m[1][0] as f32, m[2][0] as f32, 0.0],
            col1: [m[0][1] as f32, m[1][1] as f32, m[2][1] as f32, 0.0],
            col2: [m[0][2] as f32, m[1][2] as f32, m[2][2] as f32, 0.0],
        }
    }
}

impl WgpuBackend {
    pub(super) fn stage_exposure_layer(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        image: &ImageBuf,
        front: &FrontUniform,
        input_buffer: &wgpu::Buffer,
        front_buffer: &wgpu::Buffer,
    ) {
        let pixels = scalars_to_f32(&image.data);
        for (label, bytes, destination) in [
            (
                "exposure_layer_rgb",
                bytemuck::cast_slice(&pixels),
                input_buffer,
            ),
            (
                "exposure_layer_front",
                bytemuck::bytes_of(front),
                front_buffer,
            ),
        ] {
            let upload = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytes,
                    usage: wgpu::BufferUsages::COPY_SRC,
                });
            // A cancelled encoder drops its staging buffers without leaving
            // pending queue writes to the private working planes.
            encoder.copy_buffer_to_buffer(&upload, 0, destination, 0, bytes.len() as u64);
        }
    }

    pub(super) fn exposure_accumulation_pipeline(&self) -> CachedPipelineRef {
        self.cached_pipeline(
            include_str!("../../emulora-shaders/wgsl/add_scaled.wgsl"),
            &[
                wgpu::BufferBindingType::Uniform,
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: false },
            ],
        )
    }

    pub(super) fn exposure_accumulation(
        &self,
        pipeline: &CachedPipelineRef,
        raw: &wgpu::Buffer,
        sum: &wgpu::Buffer,
        n_pixels: u32,
        weight: f32,
        first: bool,
    ) -> DispatchJob {
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct Params {
            n_pixels: u32,
            scale: f32,
            clear_first: u32,
            _pad: u32,
        }
        let uniform = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("exposure_accumulate_params"),
                contents: bytemuck::bytes_of(&Params {
                    n_pixels,
                    scale: weight,
                    clear_first: u32::from(first),
                    _pad: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("exposure_accumulate"),
            layout: &pipeline.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: raw.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: sum.as_entire_binding(),
                },
            ],
        });
        DispatchJob {
            _params_buf: uniform,
            pipeline: pipeline.clone(),
            bg,
        }
    }
}
