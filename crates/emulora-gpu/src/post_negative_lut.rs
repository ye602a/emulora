use crate::FilmParams;
use emulora_math::spectral::{CMF_X, CMF_Y, CMF_Z};
use wgpu::util::DeviceExt;

use super::{WgpuBackend, sanitize_spectral_inputs};

const SIZE: u32 = 49;
macro_rules! with_pointwise {
    ($shader:literal) => {
        concat!(
            include_str!($shader),
            include_str!("../../emulora-shaders/wgsl/post_negative_lut_pointwise.wgsl"),
            include_str!("../../emulora-shaders/wgsl/spectral_pointwise.wgsl"),
            include_str!("../../emulora-shaders/wgsl/negative_bleach.wgsl"),
            include_str!("../../emulora-shaders/wgsl/density_curve_pointwise.wgsl"),
        )
    };
}
const BAKE: &str = with_pointwise!("../../emulora-shaders/wgsl/post_negative_lut_bake.wgsl");
const APPLY: &str = with_pointwise!("../../emulora-shaders/wgsl/post_negative_lut_apply.wgsl");
const APPLY_FAST: &str =
    include_str!("../../emulora-shaders/wgsl/post_negative_lut_apply_fast.wgsl");

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PostNegativeLutStats {
    /// Submitted frames that sampled the LUT, including frames that baked it.
    pub applies: u64,
    /// Submitted bakes. A cache hit increments only `applies`.
    pub bakes: u64,
}

pub(super) struct CachedPostNegativeLut {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    baked: Option<BakedInputs>,
}

pub(super) struct BakedInputs {
    key: Vec<Box<[u8]>>,
    uniform: wgpu::Buffer,
    spectra: wgpu::Buffer,
    log_exposure: wgpu::Buffer,
    curves: wgpu::Buffer,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct BakeParams {
    pub counts: [u32; 4],
    pub lo: [f32; 4],
    pub span: [f32; 4],
    pub print_flash_norm: [f32; 4],
    pub print_bleach_gamma: [f32; 4],
    pub scan_col0: [f32; 4],
    pub scan_col1: [f32; 4],
    pub scan_col2: [f32; 4],
    pub scan_bw: [f32; 4],
    pub scan_norm: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ApplyFastParams {
    lo: [f32; 4],
    inv_span: [f32; 4],
    pixels: u32,
    skip_clamp: u32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ApplyParams {
    inv_span: [f32; 4],
    pixels: u32,
    display_toe: f32,
    guard_ap0: u32,
    _pad: u32,
}

pub(super) fn domain(p: &FilmParams<'_, impl crate::FilmSource>) -> ([f32; 4], [f32; 4]) {
    let (mut lo, mut hi) = ([0.0; 4], [0.0; 4]);
    for c in 0..3 {
        let (min, max) = p
            .film_density_curves_normalized
            .iter()
            .map(|row| row[c])
            .filter(|v| v.is_finite())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), v| {
                (min.min(v), max.max(v))
            });
        let (min, max) = if min < max { (min, max) } else { (0.0, 3.5) };
        let (low, high) = if p.grain.is_some() {
            (min - 0.25, (max * 1.25).max(max + 0.65))
        } else {
            (min - 0.05, max + 0.10)
        };
        lo[c] = low as f32;
        hi[c] = (high as f32).max(lo[c] + 0.5);
    }
    (lo, hi)
}

impl CachedPostNegativeLut {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("post_negative_lut"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: SIZE,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("post_negative_lut_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            _texture: texture,
            view,
            sampler,
            baked: None,
        }
    }

    /// Return new cache contents only when this encoder contains a bake.
    /// The caller commits it after submission, in queue order.
    #[allow(
        clippy::too_many_arguments,
        reason = "Explicit encode inputs and GPU work planes."
    )]
    pub(super) fn encode(
        &self,
        gpu: &WgpuBackend,
        encoder: &mut wgpu::CommandEncoder,
        p: &FilmParams<'_, impl crate::FilmSource>,
        params: BakeParams,
        domain_hi: [f32; 4],
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        pixels: u32,
        ap0_output: bool,
    ) -> Option<BakedInputs> {
        let bleach = p.negative_bleach;
        let [remap_m, remap_q] = p.bw_xyz_remap.map_or([0.0; 2], |(m, q)| [m, q]);
        let scalars = [
            u64::from(p.scan_film),
            p.print_normalization_factor.to_bits(),
            u64::from(bleach.is_some()),
            u64::from(bleach.map_or(0, |b| b.amount.to_bits())),
            u64::from(bleach.map_or(0, |b| b.cyan_max.to_bits())),
            u64::from(bleach.map_or(0, |b| b.cyan_coupling.to_bits())),
            u64::from(p.print_bleach_bypass.to_bits()),
            p.print_gamma.to_bits(),
            p.scan_normalization.to_bits(),
            u64::from(p.bw_xyz_remap.is_some()),
            remap_m.to_bits(),
            remap_q.to_bits(),
            u64::from(params.scan_bw[3].to_bits()),
        ];
        let dependencies = [
            bytemuck::cast_slice(&scalars),
            bytemuck::cast_slice(p.film_channel_density),
            bytemuck::cast_slice(p.film_base_density),
            bytemuck::cast_slice(p.print_illuminant),
            bytemuck::cast_slice(p.print_sensitivity),
            bytemuck::cast_slice(&p.preflash),
            bytemuck::cast_slice(p.print_log_exposure),
            bytemuck::cast_slice(p.print_density_curves),
            bytemuck::cast_slice(p.print_channel_density),
            bytemuck::cast_slice(p.print_base_density),
            bytemuck::cast_slice(p.viewing_illuminant),
            bytemuck::cast_slice(p.scan_xyz_to_rgb),
            bytemuck::cast_slice(&params.lo),
            bytemuck::cast_slice(&domain_hi),
        ];
        let hit = self.baked.as_ref().filter(|cached| {
            cached
                .key
                .iter()
                .map(AsRef::as_ref)
                .eq(dependencies.iter().copied())
        });
        let publication = hit.is_none().then(|| {
            let key = dependencies.into_iter().map(Into::into).collect();
            let baked = BakedInputs::new(gpu, p, &params, key);
            self.bake(gpu, encoder, &baked);
            baked
        });
        let inputs = hit.or(publication.as_ref()).unwrap();

        let mut inv_span = [0.0; 4];
        for (inverse, span) in inv_span.iter_mut().zip(params.span).take(3) {
            *inverse = span.recip();
        }
        let display_toe = if p.scan_film {
            0.0
        } else if p.output_cctf_encoding {
            0.12
        } else {
            0.0
        };
        let guard_ap0 = p.scan_film && ap0_output;
        if display_toe == 0.0
            && !guard_ap0
            && pixels.div_ceil(256) <= gpu.device.limits().max_compute_workgroups_per_dimension
        {
            let fast = ApplyFastParams {
                lo: params.lo,
                inv_span,
                pixels,
                skip_clamp: u32::from(params.scan_bw[3] != 0.0),
                _pad: [0; 2],
            };
            let uniform = upload(
                &gpu.device,
                "post_negative_lut_apply_fast",
                std::slice::from_ref(&fast),
                wgpu::BufferUsages::UNIFORM,
            );
            dispatch(
                gpu,
                encoder,
                APPLY_FAST,
                [
                    (UNIFORM, uniform.as_entire_binding()),
                    (READ, input.as_entire_binding()),
                    (WRITE, output.as_entire_binding()),
                    (
                        wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        wgpu::BindingResource::TextureView(&self.view),
                    ),
                    (
                        wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        wgpu::BindingResource::Sampler(&self.sampler),
                    ),
                ],
                [pixels.div_ceil(256), 1, 1],
            );
        } else {
            let apply = ApplyParams {
                inv_span,
                pixels,
                display_toe,
                guard_ap0: u32::from(guard_ap0),
                _pad: 0,
            };
            let uniform = upload(
                &gpu.device,
                "post_negative_lut_apply",
                std::slice::from_ref(&apply),
                wgpu::BufferUsages::UNIFORM,
            );
            dispatch(
                gpu,
                encoder,
                APPLY,
                [
                    (UNIFORM, uniform.as_entire_binding()),
                    (READ, input.as_entire_binding()),
                    (WRITE, output.as_entire_binding()),
                    (
                        wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        wgpu::BindingResource::TextureView(&self.view),
                    ),
                    (
                        wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        wgpu::BindingResource::Sampler(&self.sampler),
                    ),
                    (UNIFORM, inputs.uniform.as_entire_binding()),
                    (READ, inputs.spectra.as_entire_binding()),
                    (READ, inputs.log_exposure.as_entire_binding()),
                    (READ, inputs.curves.as_entire_binding()),
                ],
                [pixels.div_ceil(1024), 1, 1],
            );
        }
        publication
    }

    pub(super) fn publish(&mut self, inputs: BakedInputs) {
        self.baked = Some(inputs);
    }

    fn bake(&self, gpu: &WgpuBackend, encoder: &mut wgpu::CommandEncoder, inputs: &BakedInputs) {
        dispatch(
            gpu,
            encoder,
            BAKE,
            [
                (UNIFORM, inputs.uniform.as_entire_binding()),
                (READ, inputs.spectra.as_entire_binding()),
                (READ, inputs.log_exposure.as_entire_binding()),
                (READ, inputs.curves.as_entire_binding()),
                (
                    wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    wgpu::BindingResource::TextureView(&self.view),
                ),
            ],
            [SIZE.div_ceil(4); 3],
        );
    }
}

impl BakedInputs {
    fn new(
        gpu: &WgpuBackend,
        p: &FilmParams<'_, impl crate::FilmSource>,
        params: &BakeParams,
        key: Vec<Box<[u8]>>,
    ) -> Self {
        let (cd, bd) = if p.scan_film {
            (p.film_channel_density, p.film_base_density)
        } else {
            (p.print_channel_density, p.print_base_density)
        };
        let print_dependencies = if p.scan_film {
            [&[][..]; 4]
        } else {
            [
                bytemuck::cast_slice(p.film_channel_density),
                bytemuck::cast_slice(p.film_base_density),
                bytemuck::cast_slice(p.print_illuminant),
                bytemuck::cast_slice(p.print_sensitivity),
            ]
        };
        let sources = [
            print_dependencies[0],
            print_dependencies[1],
            print_dependencies[2],
            print_dependencies[3],
            bytemuck::cast_slice(cd),
            bytemuck::cast_slice(bd),
            bytemuck::cast_slice(p.viewing_illuminant),
        ];
        let spectra =
            gpu.constant_storage("post_negative_lut_spectra", &sources, None, false, || {
                let mut rows =
                    Vec::with_capacity((params.counts[0] + params.counts[1]) as usize * 8);
                if !p.scan_film {
                    pack_rows(
                        &mut rows,
                        p.film_channel_density,
                        p.film_base_density,
                        p.print_illuminant,
                        |wl| {
                            p.print_sensitivity
                                .get(wl)
                                .map_or([0.0; 3], |row| row.map(|v| v as f32))
                        },
                    );
                }
                pack_rows(&mut rows, cd, bd, p.viewing_illuminant, |wl| {
                    [CMF_X[wl], CMF_Y[wl], CMF_Z[wl]]
                });
                rows
            });
        let (log_exposure, curves) = if p.scan_film || params.counts[2] == 0 {
            // The direct scan/empty curve never reads these bindings.
            (spectra.clone(), spectra.clone())
        } else {
            (
                gpu.profile_table("print_log_exp", p.print_log_exposure, false, None, false),
                gpu.profile_table(
                    "print_curves",
                    p.print_density_curves.as_flattened(),
                    true,
                    None,
                    false,
                ),
            )
        };
        let uniform = upload(
            &gpu.device,
            "post_negative_lut_bake",
            std::slice::from_ref(params),
            wgpu::BufferUsages::UNIFORM,
        );
        Self {
            key,
            uniform,
            spectra,
            log_exposure,
            curves,
        }
    }
}

fn pack_rows(
    rows: &mut Vec<f32>,
    cd: &[[f64; 3]],
    bd: &[f64],
    illuminant: &[f64],
    response: impl Fn(usize) -> [f32; 3],
) {
    let (dye, base) = sanitize_spectral_inputs(cd, bd, cd.len());
    for (wl, (dye, base)) in dye.as_chunks::<3>().0.iter().zip(base).enumerate() {
        let [r, g, b] = response(wl);
        let light = illuminant.get(wl).copied().unwrap_or_default() as f32;
        rows.extend([dye[0], dye[1], dye[2], base, r, g, b, light]);
    }
}

const fn buffer(ty: wgpu::BufferBindingType) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty,
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}
const UNIFORM: wgpu::BindingType = buffer(wgpu::BufferBindingType::Uniform);
const READ: wgpu::BindingType = buffer(wgpu::BufferBindingType::Storage { read_only: true });
const WRITE: wgpu::BindingType = buffer(wgpu::BufferBindingType::Storage { read_only: false });

fn upload<T: bytemuck::Pod>(
    device: &wgpu::Device,
    label: &str,
    values: &[T],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(values),
        usage,
    })
}

fn dispatch<const N: usize>(
    gpu: &WgpuBackend,
    encoder: &mut wgpu::CommandEncoder,
    shader: &'static str,
    bindings: [(wgpu::BindingType, wgpu::BindingResource<'_>); N],
    groups: [u32; 3],
) {
    let cache = gpu.get_or_compile_pipeline(shader, || {
        bindings
            .iter()
            .enumerate()
            .map(|(i, (ty, _))| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                ty: *ty,
                visibility: wgpu::ShaderStages::COMPUTE,
                count: None,
            })
            .collect()
    });
    let pipeline = &cache[&(shader.as_ptr() as usize)];
    let mut index = 0;
    let entries = bindings.map(|(_, resource)| {
        let binding = index;
        index += 1;
        wgpu::BindGroupEntry { binding, resource }
    });
    let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("post_negative_lut"),
        layout: &pipeline.bind_group_layout,
        entries: &entries,
    });
    let mut pass = encoder.begin_compute_pass(&Default::default());
    pass.set_pipeline(&pipeline.pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
}
