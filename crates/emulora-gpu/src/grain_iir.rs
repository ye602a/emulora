//! Wide grain blur only. All image/state arithmetic stays on the GPU;
//! host f64 is used solely to prepare 24 small coefficient words, as in Lab.
use super::*;
use wgpu::util::DeviceExt;

pub(super) type GrainJob = (DispatchJob, (u32, u32));

pub(super) fn supported_by(backend: wgpu::Backend, features: wgpu::Features) -> bool {
    // Passthrough is shared by several backends, but this checked-in kernel
    // contains only Vulkan SPIR-V, not Metal MSL, DX12 DXIL or browser WGSL.
    backend == wgpu::Backend::Vulkan && features.contains(wgpu::Features::PASSTHROUGH_SHADERS)
}

fn pipeline(backend: &WgpuBackend, segmented: bool) -> CachedPipelineRef {
    const SPIRV: &[u8] = include_bytes!("../../emulora-shaders/vulkan/grain_iir.spv");
    const CARRY: &[u8] = include_bytes!("../../emulora-shaders/vulkan/grain_iir_carry.spv");
    if backend.portable_iir {
        let shader = if segmented {
            concat!(
                include_str!("../../emulora-shaders/wgsl/grain_iir_state.wgsl"),
                include_str!("../../emulora-shaders/wgsl/grain_iir_segment.wgsl")
            )
        } else {
            concat!(
                include_str!("../../emulora-shaders/wgsl/grain_iir_state.wgsl"),
                include_str!("../../emulora-shaders/wgsl/grain_iir_axes.wgsl")
            )
        };
        let types = [
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
        ];
        return backend.cached_pipeline(shader, &types[..4 + usize::from(segmented)]);
    }
    let spirv = if segmented { CARRY } else { SPIRV };
    assert!(
        supported_by(
            backend.device.adapter_info().backend,
            backend.device.features()
        ),
        "wide grain IIR requires validated Vulkan SPIR-V; narrow FIR remains available on other backends"
    );
    let mut cache = backend.pipeline_cache.lock().unwrap();
    let key = spirv.as_ptr() as usize;
    let item = cache.entry(key).or_insert_with(|| {
        let types = [
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
        ];
        let entries: Vec<_> = types[..4 + usize::from(segmented)]
            .iter()
            .enumerate()
            .map(|(i, ty)| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: *ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = backend
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("grain_iir_layout"),
                entries: &entries,
            });
        // SAFETY: checked-in shader is compiled/validated with pinned glslang;
        // bindings match both selected layouts. Invocations own entire
        // lines (or page segments), including their disjoint carry records,
        // and check the local line count before indexing.
        let module = unsafe {
            backend.device.create_shader_module_passthrough(
                wgpu::ShaderModuleDescriptorPassthrough {
                    label: Some("grain_iir_precise"),
                    // wgpu 30 validates passthrough entry points from this metadata.
                    entry_points: std::borrow::Cow::Borrowed(&[
                        wgpu::PassthroughShaderEntryPoint {
                            name: std::borrow::Cow::Borrowed("main"),
                            workgroup_size: (256, 1, 1),
                        },
                    ]),
                    spirv: Some(wgpu::util::make_spirv_raw(spirv)),
                    ..Default::default()
                },
            )
        };
        let pl = backend
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let pipeline = backend
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("grain_iir_precise"),
                layout: Some(&pl),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        CachedPipeline {
            bind_group_layout: layout,
            pipeline,
        }
    });
    CachedPipelineRef {
        layout: item.bind_group_layout.clone(),
        pipeline: item.pipeline.clone(),
    }
}

fn coefficients(sigma: f64) -> [f64; 4] {
    let q = if sigma >= 2.5 {
        0.98711 * sigma - 0.96330
    } else {
        3.97156 - 4.14554 * (1.0 - 0.26891 * sigma).sqrt()
    };
    let q2 = q * q;
    let q3 = q2 * q;
    let b0 = 1.57825 + 2.44413 * q + 1.4281 * q2 + 0.422205 * q3;
    let b1 = 2.44413 * q + 2.85619 * q2 + 1.26661 * q3;
    let b2 = -(1.4281 * q2 + 1.26661 * q3);
    let b3 = 0.422205 * q3;
    [1.0 - (b1 + b2 + b3) / b0, b1 / b0, b2 / b0, b3 / b0]
}

#[allow(
    clippy::too_many_arguments,
    reason = "The IIR pass binds the two buffers and takes axis, geometry and radii directly."
)]
pub(super) fn append_pass(
    jobs: &mut Vec<GrainJob>,
    backend: &WgpuBackend,
    width: u32,
    height: u32,
    sigmas: [f32; 3],
    axis: u32,
    src: &wgpu::Buffer,
    dst: &wgpu::Buffer,
) {
    let device = &backend.device;
    let shader = pipeline(backend, false);
    let meta = [
        width,
        height,
        axis,
        0,
        (sigmas[0] >= 3.0) as u32,
        (sigmas[1] >= 3.0) as u32,
        (sigmas[2] >= 3.0) as u32,
        0,
    ];
    let pb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("grain_iir_params"),
        contents: bytemuck::cast_slice(&meta),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let cb = coefficient_buffer(device, sigmas, backend.portable_iir);
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("grain_iir"),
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
                resource: cb.as_entire_binding(),
            },
        ],
    });
    let total = ((if axis == 0 { width } else { height }) * 3).div_ceil(256);
    let x = total.min(65535);
    jobs.push((
        DispatchJob {
            _params_buf: pb,
            pipeline: shader,
            bg,
        },
        (x, total.div_ceil(x)),
    ));
}

// Solve the real pole as a distance from one to avoid cancellation near DC.
fn factor([g, a, b, c]: [f64; 4]) -> [f64; 4] {
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..60 {
        let x = (lo + hi) * 0.5;
        let value = g + x * ((-3.0 + 2.0 * a + b) + x * ((3.0 - a) - x));
        if value > 0.0 {
            lo = x;
        } else {
            hi = x;
        }
    }
    let gain = (lo + hi) * 0.5;
    let rho_squared = c / (1.0 - gain);
    [gain, rho_squared, g / gain, 0.0]
}

fn coefficient_buffer(device: &wgpu::Device, sigmas: [f32; 3], portable: bool) -> wgpu::Buffer {
    let mut pairs = Vec::with_capacity(24);
    for sigma in sigmas {
        for value in if sigma >= 3.0 {
            let c = coefficients(sigma as f64);
            if portable { factor(c) } else { c }
        } else {
            [1.0, 0.0, 0.0, 0.0]
        } {
            let hi = value as f32;
            pairs.extend([hi, (value - hi as f64) as f32]);
        }
    }
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("grain_iir_coefficients"),
        contents: bytemuck::cast_slice(&pairs),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

pub(super) struct SegmentPipeline<'a> {
    backend: &'a WgpuBackend,
    shader: CachedPipelineRef,
    coefficients: wgpu::Buffer,
    enabled: [u32; 3],
}

impl<'a> SegmentPipeline<'a> {
    pub(super) fn new(backend: &'a WgpuBackend, sigmas: [f32; 3]) -> Self {
        Self {
            backend,
            shader: pipeline(backend, true),
            coefficients: coefficient_buffer(&backend.device, sigmas, backend.portable_iir),
            enabled: sigmas.map(|sigma| u32::from(sigma >= 3.0)),
        }
    }

    pub(super) fn job(
        &self,
        [width, height]: [u32; 2],
        axis: usize,
        reverse: bool,
        initial: bool,
        [source, target, carry]: [&wgpu::Buffer; 3],
    ) -> GrainJob {
        let [red, green, blue] = self.enabled;
        let mode = u32::from(reverse) | (u32::from(initial) << 1);
        let params = [width, height, axis as u32, mode, red, green, blue, 0];
        let device = &self.backend.device;
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("grain_iir_segment_params"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let entries = [&uniform, source, target, &self.coefficients, carry]
            .map(wgpu::Buffer::as_entire_binding);
        let [
            uniform_binding,
            source_binding,
            target_binding,
            coefficients_binding,
            carry_binding,
        ] = entries;
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grain_iir_segment"),
            layout: &self.shader.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_binding,
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: source_binding,
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: target_binding,
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: coefficients_binding,
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: carry_binding,
                },
            ],
        });
        let lines = if axis == 0 { width } else { height };
        (
            DispatchJob {
                _params_buf: uniform,
                pipeline: self.shader.clone(),
                bg,
            },
            ((lines * 3).div_ceil(256), 1),
        )
    }
}

pub(super) fn carry_bytes(lines: u32) -> u64 {
    // Three channels, three high/low recurrence values per line.
    u64::from(lines) * 3 * 3 * 8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precise_iir_requires_vulkan_even_when_passthrough_is_available() {
        for backend in wgpu::Backend::ALL {
            assert!(
                !supported_by(backend, wgpu::Features::empty()),
                "{backend:?}"
            );
            assert_eq!(
                supported_by(backend, wgpu::Features::PASSTHROUGH_SHADERS),
                backend == wgpu::Backend::Vulkan,
                "passthrough availability alone does not select the shader language: {backend:?}",
            );
        }
    }

    // Independent f64 recurrence using the *rounded* f32 forward plane,
    // following pinned Lab's gpu_vulkan_smoke.cpp numerical contract.
    fn reference(input: &[f32], w: usize, h: usize, sigma: f64, mask: u32, axis: u32) -> Vec<f32> {
        let q = 0.98711 * sigma - 0.96330;
        let b0 = 1.57825 + 2.44413 * q + 1.4281 * q * q + 0.422205 * q * q * q;
        let b = [
            2.44413 * q + 2.85619 * q * q + 1.26661 * q * q * q,
            -(1.4281 * q * q + 1.26661 * q * q * q),
            0.422205 * q * q * q,
        ];
        let c = [
            1.0 - (b[0] + b[1] + b[2]) / b0,
            b[0] / b0,
            b[1] / b0,
            b[2] / b0,
        ];
        let mut out = input.to_vec();
        for line in 0..if axis == 0 { w } else { h } {
            for channel in 0..3 {
                if mask & (1 << channel) == 0 {
                    continue;
                }
                let base = if axis == 0 {
                    line * 3 + channel
                } else {
                    line * w * 3 + channel
                };
                let stride = if axis == 0 { w * 3 } else { 3 };
                let length = if axis == 0 { h } else { w };
                let mut history = [input[base] as f64; 3];
                for i in 0..length {
                    let v = c[0] * input[base + i * stride] as f64
                        + c[1] * history[0]
                        + c[2] * history[1]
                        + c[3] * history[2];
                    out[base + i * stride] = v as f32;
                    history = [v, history[0], history[1]];
                }
                history = [out[base + (length - 1) * stride] as f64; 3];
                for i in (0..length).rev() {
                    let v = c[0] * out[base + i * stride] as f64
                        + c[1] * history[0]
                        + c[2] * history[1]
                        + c[3] * history[2];
                    out[base + i * stride] = v as f32;
                    history = [v, history[0], history[1]];
                }
            }
        }
        out
    }

    fn render(
        backend: &WgpuBackend,
        input: &[f32],
        w: u32,
        h: u32,
        sigmas: [f32; 3],
        axes: &[u32],
    ) -> Vec<f32> {
        let size = (input.len() * 4) as u64;
        let a = backend
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(input),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let b = backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let output = backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut jobs = Vec::new();
        for (i, axis) in axes.iter().enumerate() {
            let (src, dst) = if i % 2 == 0 { (&a, &b) } else { (&b, &a) };
            append_pass(&mut jobs, backend, w, h, sigmas, *axis, src, dst);
        }
        let mut encoder = backend.device.create_command_encoder(&Default::default());
        for (job, groups) in jobs {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&job.pipeline.pipeline);
            pass.set_bind_group(0, &job.bg, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
        }
        encoder.copy_buffer_to_buffer(
            if axes.len().is_multiple_of(2) { &a } else { &b },
            0,
            &output,
            0,
            size,
        );
        backend.queue.submit(Some(encoder.finish()));
        let slice = output.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
        backend
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("GPU work completion");
        rx.recv().unwrap().unwrap();
        bytemuck::cast_slice(&slice.get_mapped_range().expect("completed buffer mapping")).to_vec()
    }

    #[cfg(all(feature = "parity-lab", target_os = "windows"))]
    fn axial_power(signal: &[f32], length: usize) -> Vec<f64> {
        (0..=length / 2)
            .map(|f| {
                let omega = std::f64::consts::TAU * f as f64 / length as f64;
                let (re, im) =
                    signal
                        .iter()
                        .step_by(3)
                        .enumerate()
                        .fold((0.0, 0.0), |(re, im), (x, &v)| {
                            let (sin, cos) = (x as f64 * omega).sin_cos();
                            (re + f64::from(v) * cos, im + f64::from(v) * sin)
                        });
                re * re + im * im
            })
            .collect()
    }

    #[cfg(all(feature = "parity-lab", target_os = "windows"))]
    fn round_aperture_power(length: usize, pitch_um: f64) -> Vec<f64> {
        // The 48 um circular aperture is discretized by pixel coverage.
        // Symmetry gives a separable cosine sum for its 2-D DFT.
        let radius = 24.0 / pitch_um;
        let extent = radius.ceil() as usize + 1;
        let weights: Vec<Vec<f64>> = (0..extent)
            .map(|x| {
                (0..extent)
                    .map(|y| {
                        let mut hits = 0;
                        for sx in 0..16 {
                            for sy in 0..16 {
                                let dx = x as f64 + (sx as f64 + 0.5) / 16.0 - 0.5;
                                let dy = y as f64 + (sy as f64 + 0.5) / 16.0 - 0.5;
                                hits += usize::from(dx * dx + dy * dy <= radius * radius);
                            }
                        }
                        (hits * if x == 0 { 1 } else { 2 } * if y == 0 { 1 } else { 2 }) as f64
                    })
                    .collect()
            })
            .collect();
        let count: f64 = weights.iter().flatten().sum();
        let cosines: Vec<Vec<f64>> = (0..=length / 2)
            .map(|f| {
                (0..extent)
                    .map(|x| (std::f64::consts::TAU * (f * x) as f64 / length as f64).cos())
                    .collect()
            })
            .collect();
        let mut power = Vec::with_capacity(cosines.len().pow(2));
        for cy in &cosines {
            let by_x: Vec<f64> = weights
                .iter()
                .map(|row| row.iter().zip(cy).map(|(a, b)| a * b).sum())
                .collect();
            for cx in &cosines {
                let amplitude = by_x.iter().zip(cx).map(|(a, b)| a * b).sum::<f64>() / count;
                power.push(amplitude * amplitude);
            }
        }
        power
    }

    #[cfg(all(feature = "parity-lab", target_os = "windows"))]
    fn aperture_metrics(
        actual: &[f64],
        expected: &[f64],
        aperture: &[f64],
        sigma: f32,
    ) -> [f64; 3] {
        let n = expected.len();
        let mut sums = [0.0; 4];
        let mut bands = [[0.0; 2]; 6];
        for (y, (ay, ey)) in actual.iter().zip(expected).enumerate() {
            for (x, (ax, ex)) in actual.iter().zip(expected).enumerate() {
                let w = aperture[y * n + x];
                let a = ay * ax * w;
                let b = ey * ex * w;
                let copies = if x == 0 { 1.0 } else { 2.0 } * if y == 0 { 1.0 } else { 2.0 };
                sums[0] += copies * a;
                sums[1] += copies * b;
                sums[2] += copies * (a - b).powi(2);
                sums[3] += copies * b * b;
                let radial =
                    ((x * x + y * y) as f64).sqrt() * f64::from(sigma) / (2 * n - 1) as f64;
                let band = [0.125, 0.25, 0.5, 1.0, 2.0].partition_point(|&limit| limit <= radial);
                bands[band][0] += copies * a;
                bands[band][1] += copies * b;
            }
        }
        let worst_band = bands
            .into_iter()
            .filter(|b| b[1] >= sums[1] * 0.01)
            .map(|b| (b[0] / b[1] - 1.0).abs())
            .fold(0.0, f64::max);
        [
            (sums[2] / sums[3]).sqrt(),
            ((sums[0] / sums[1]).sqrt() - 1.0).abs(),
            worst_band,
        ]
    }

    #[cfg(all(feature = "parity-lab", target_os = "windows"))]
    #[test]
    #[ignore = "native DX12/Vulkan qualification with actual GPU readback"]
    fn portable_poles_dx12_vulkan_against_f64() {
        let backends = [wgpu::Backend::Vulkan, wgpu::Backend::Dx12].map(|api| {
            let backend = WgpuBackend::new_portable_parity(api).expect("native GPU required");
            let info = backend.device.adapter_info();
            assert_eq!(api, info.backend);
            assert_eq!(info.device_type, wgpu::DeviceType::DiscreteGpu);
            println!("pole adapter: {info:?}");
            backend
        });
        let ids = backends.each_ref().map(|b| {
            let info = b.device.adapter_info();
            (info.vendor, info.device, info.device_pci_bus_id)
        });
        assert_eq!(ids[0], ids[1]);
        const PSF_LENGTH: usize = 2049;
        let apertures = [3.0, 6.0].map(|pitch| round_aperture_power(PSF_LENGTH, pitch));
        let mut failures = Vec::new();
        for sigma in [3.0f32, 12.0, 24.0, 48.0, 130.0, 260.0] {
            let mut max = [0.0f64; 2];
            let mut sum = [0.0; 2];
            let mut cross_max = 0.0f32;
            let mut cross_sq = 0.0;
            let mut count = 0;
            for (w, h) in [(1, 1), (1, 2049), (2049, 1), (97, 59), (513, 35), (45, 537)] {
                for pattern in 0..4 {
                    let input: Vec<f32> = (0..w * h * 3)
                        .map(|i| {
                            let x = i / 3 % w;
                            let y = i / 3 / w;
                            let base = [-0.25, 1.8, 5.0][i % 3];
                            match pattern {
                                0 => base,
                                1 => base + if x >= w / 2 && y >= h / 2 { 0.16 } else { 0.0 },
                                2 => {
                                    base + if (x == 0 && y == 0) || (x == w - 1 && y == h - 1) {
                                        0.5
                                    } else {
                                        0.0
                                    }
                                }
                                _ => {
                                    base + ((i as u32).wrapping_mul(2246822519) % 997) as f32
                                        * 0.0002
                                }
                            }
                        })
                        .collect();
                    for axes in [&[1][..], &[0][..], &[1, 0][..], &[0, 1][..]] {
                        let expected = axes.iter().fold(input.clone(), |samples, &axis| {
                            reference(&samples, w, h, f64::from(sigma), 5, axis)
                        });
                        let actual = backends.each_ref().map(|b| {
                            render(b, &input, w as u32, h as u32, [sigma, 0.0, sigma], axes)
                        });
                        for (i, ((vk, dx), expected)) in
                            actual[0].iter().zip(&actual[1]).zip(expected).enumerate()
                        {
                            for (api, value) in [vk, dx].into_iter().enumerate() {
                                assert!(value.is_finite());
                                if i % 3 == 1 || pattern == 0 {
                                    assert_eq!(value.to_bits(), input[i].to_bits());
                                }
                                let delta = f64::from(*value) - f64::from(expected);
                                max[api] = max[api].max(delta.abs());
                                sum[api] += delta * delta;
                            }
                            let delta = vk - dx;
                            cross_max = cross_max.max(delta.abs());
                            cross_sq += f64::from(delta).powi(2);
                            count += 1;
                        }
                    }
                }
            }
            let [vk_rms, dx_rms] = sum.map(|sq| (sq / count as f64).sqrt());
            let cross_rms = (cross_sq / count as f64).sqrt();
            let mut impulse = vec![0.0; PSF_LENGTH * 3];
            impulse[(PSF_LENGTH / 2) * 3] = 1.0;
            let target = reference(&impulse, PSF_LENGTH, 1, f64::from(sigma), 1, 1);
            let reference_power = axial_power(&target, PSF_LENGTH);
            let spectrum_errors = backends.each_ref().map(|b| {
                let samples = render(b, &impulse, PSF_LENGTH as u32, 1, [sigma, 0.0, 0.0], &[1]);
                let power = axial_power(&samples, PSF_LENGTH);
                apertures
                    .each_ref()
                    .map(|aperture| aperture_metrics(&power, &reference_power, aperture, sigma))
            });
            println!(
                "sigma={sigma} samples={count} Vulkan max={:.9e} rmse={vk_rms:.9e} DX12 max={:.9e} rmse={dx_rms:.9e} cross_max={cross_max:.9e} cross_rmse={cross_rms:.9e} pitches_3_6um_spectrum_L2/aperture_RMS/worst_band={spectrum_errors:?}",
                max[0], max[1]
            );
            if max.into_iter().any(|m| m > 2e-6)
                || vk_rms > 2e-7
                || dx_rms > 2e-7
                || spectrum_errors
                    .into_iter()
                    .flatten()
                    .any(|[p, a, band]| p > 0.05 || a > 0.02 || band > 0.10)
            {
                failures.push(sigma);
            }
        }
        assert!(
            failures.is_empty(),
            "unqualified sigma values: {failures:?}"
        );
    }

    /// Full 1,215-case precision check should run explicitly on Vulkan hardware.
    #[test]
    #[ignore = "explicit Vulkan hardware qualification: 1215 precision cases"]
    fn actual_gpu_iir_matches_f64_reference() {
        let backend = WgpuBackend::new().expect("real GPU required; never skip");
        let mut count = 0;
        let mut max_error = 0.0f64;
        for (w, h) in [
            (1, 1),
            (1, 2),
            (2, 1),
            (2, 3),
            (5, 7),
            (257, 3),
            (3, 257),
            (6048, 3),
            (3, 6048),
        ] {
            for sigma in [3.0, 12.0, 130.0] {
                for mask in [0u32, 1, 2, 4, 7] {
                    for pattern in 0..3 {
                        let input: Vec<f32> = (0..w * h * 3)
                            .map(|i| {
                                let c = i % 3;
                                if pattern == 0 {
                                    [-0.25, 0.5, 1.5][c]
                                } else if pattern == 1 {
                                    ((i as f64 * 0.17).sin() * 0.2 + 0.4 + c as f64 * 0.3) as f32
                                } else {
                                    if i / 3 == w * h / 2 {
                                        1.0 + c as f32
                                    } else {
                                        0.0
                                    }
                                }
                            })
                            .collect();
                        for axes in [&[0u32][..], &[1u32][..], &[1u32, 0][..]] {
                            let sigmas = std::array::from_fn(|c| {
                                if mask & (1 << c) != 0 {
                                    sigma as f32
                                } else {
                                    0.0
                                }
                            });
                            let actual = render(&backend, &input, w as u32, h as u32, sigmas, axes);
                            let mut expected = input.clone();
                            for axis in axes {
                                expected = reference(&expected, w, h, sigma, mask, *axis);
                            }
                            for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
                                let error = (*a as f64 - *e as f64).abs();
                                max_error = max_error.max(error);
                                let tolerance =
                                    4.0 * f32::EPSILON as f64 * (*e as f64).abs().max(1.0);
                                assert!(
                                    a.is_finite() && error <= tolerance,
                                    "{w}x{h}, sigma={sigma}, mask={mask}, pattern={pattern}, axes={axes:?}, i={i}: GPU={a}, f64={e}, error={error}, tolerance={tolerance}"
                                );
                                if mask & (1 << (i % 3)) == 0 {
                                    assert_eq!(*a, input[i], "inactive channel must be exact");
                                }
                            }
                            count += 1;
                        }
                    }
                }
            }
        }
        println!(
            "real GPU IIR: {count} cases passed, max absolute error {max_error}; Lab tolerance 4*f32::EPSILON*max(1,abs(reference))"
        );
    }
}
