use std::path::Path;
use std::sync::{atomic::AtomicBool, mpsc};
use std::time::Duration;

use emulora_core::{
    border_135::Border135,
    gamut_compression::{Cam16UcsExport, Cam16UcsExportError, OutputGamutCompress},
    host::{FrameOutput, FrameSource, GpuConfig, RenderSession, Route, Sink},
    params::{OutputGamutCompressParams, RuntimeParams},
    pipeline::Pipeline,
    profile::load_profile_by_name,
};
use emulora_gpu::{
    DisplayRegion, FilmRenderOptions, OutputError,
    cpu_backend::CpuBackend,
    wgpu_backend::{TiledExportConfig, WgpuBackend},
};
use emulora_math::{
    colorspace::{RgbColorSpace, mat3_product_f64},
    image::ImageBuf,
    precision::{from_f32, to_f32},
};

fn gpu() -> Option<WgpuBackend> {
    let gpu = WgpuBackend::new();
    if gpu.is_none() {
        assert!(
            std::env::var_os("EMULORA_REQUIRE_GPU").is_none(),
            "Vulkan required"
        );
        eprintln!("SKIP: Vulkan unavailable");
    }
    gpu
}

fn scan_fixture(base_offset: f64, neutral_dyes: bool) -> (Pipeline, ImageBuf) {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let mut film = load_profile_by_name(&data, "kodak_portra_400").unwrap();
    let print = load_profile_by_name(&data, "kodak_portra_endura").unwrap();
    // A synthetic neutral transmission gain exercises the linear transport
    // without relying on an optical sharpening overshoot.
    for row in &mut film.data.base_density_rows {
        for value in row {
            *value += base_offset;
        }
    }
    for value in &mut film.data.base_density {
        *value += base_offset;
    }
    if neutral_dyes {
        film.data.base_density.fill(base_offset);
        for row in &mut film.data.base_density_rows {
            row.fill(base_offset);
        }
        for row in &mut film.data.channel_density {
            row.fill(0.55);
        }
    }
    let mut params = RuntimeParams::default();
    params.io.scan_film = true;
    params.io.input_color_space = "sRGB".into();
    params.io.output_color_space = "sRGB".into();
    params.io.output_gamut_compress.algorithm = "off".into();
    params.io.output_cctf_encoding = false;
    params.camera.auto_exposure = false;
    params.film_render.grain.active = false;
    params.film_render.halation.active = false;
    params.film_render.dir_couplers.active = false;
    params.film_render.glare.active = false;
    params.scanner.unsharp_mask = [0.0; 2];
    let samples: [[f32; 3]; 12] = [
        [0.0; 3],
        [0.01; 3],
        [0.04; 3],
        [0.12; 3],
        [0.25; 3],
        [1.0; 3],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
        [1.0, 0.0, 1.0],
    ];
    let mut input = ImageBuf::new(samples.len() as u32, 1);
    for (x, pixel) in samples.into_iter().enumerate() {
        input.set(x as u32, 0, pixel.map(from_f32));
    }
    (
        Pipeline::new_with_spectral(film, print, params, &data).unwrap(),
        input,
    )
}

fn values(image: &ImageBuf) -> Vec<f32> {
    image.data.iter().copied().map(to_f32).collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

fn stats(label: &str, samples: &[f32]) {
    assert!(samples.iter().all(|value| value.is_finite()));
    let min = samples.iter().copied().fold(f32::INFINITY, f32::min);
    let max = samples.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let count = |f: fn(f32) -> bool| samples.iter().copied().filter(|v| f(*v)).count();
    println!(
        "{label}: channels={} min={min:.9} max={max:.9} <0={} >1={} =0={} =1={}",
        samples.len(),
        count(|v| v < 0.0),
        count(|v| v > 1.0),
        count(|v| v == 0.0),
        count(|v| v == 1.0)
    );
}

const AP1_TO_AP0: [[f64; 3]; 3] = [
    [0.6954522414, 0.1406786965, 0.1638690622],
    [0.0447945634, 0.8596711185, 0.0955343182],
    [-0.0055258826, 0.0040252103, 1.0015006723],
];

fn convert_rgb(image: &mut ImageBuf, matrix: [[f64; 3]; 3]) {
    for pixel in image.data.as_chunks_mut::<3>().0 {
        *pixel = emulora_core::mallett::apply(&matrix, pixel.map(|v| v as f64))
            .map(emulora_math::precision::from_f64);
    }
}

#[test]
fn native_acescg_matches_ap0_reference_for_paper_and_slide() {
    let cpu = RenderSession::cpu();
    let vulkan = gpu().map(|gpu| {
        let (device, queue) = gpu.compute_device();
        println!("ACEScg Vulkan adapter: {:?}", device.adapter_info());
        let config = GpuConfig {
            tiled_rgb16: TiledExportConfig {
                soft_plane_limit_bytes: 64 * 1024,
                max_core_side: 8,
            },
            ..Default::default()
        };
        RenderSession::from_shared_device(device.clone(), queue.clone(), None, config).unwrap()
    });
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let ap0_to_ap1 = mat3_product_f64(
        RgbColorSpace::AcesCg.xyz_to_rgb(),
        RgbColorSpace::Aces2065.rgb_to_xyz(),
    );
    let patches = [
        [0.015, 0.015, 0.015],
        [0.18, 0.18, 0.18],
        [0.8, 0.8, 0.8],
        [0.65, 0.12, 0.06],
        [0.12, 0.55, 0.13],
        [0.06, 0.14, 0.65],
        [0.75, 0.65, 0.12],
    ];
    let mut ap1 = ImageBuf::new(19, 13);
    for (i, pixel) in ap1.data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        *pixel = patches[(i + i / 19) % patches.len()].map(from_f32);
    }
    let mut ap0 = ap1.clone();
    convert_rgb(&mut ap0, AP1_TO_AP0);
    let render = |session: &RenderSession, pipeline: &Pipeline, input, sink| {
        let (output, receipt) = session
            .plan(
                pipeline,
                FrameSource::Single(input),
                sink,
                Default::default(),
            )
            .unwrap()
            .render()
            .unwrap();
        assert_eq!(receipt.gpu_resident, session.backend().is_gpu());
        let FrameOutput::Float(output) = output else {
            panic!("expected float output");
        };
        output
    };

    for (stock, scan_film) in [("kodak_portra_400", false), ("kodak_ektachrome_100", true)] {
        let film = load_profile_by_name(&data, stock).unwrap();
        let paper = load_profile_by_name(&data, "kodak_portra_endura").unwrap();
        for method in ["hanatos2025", "mallett2019"] {
            let mut params = RuntimeParams::default();
            params.settings.rgb_to_raw_method = method.into();
            params.io.scan_film = scan_film;
            params.io.input_color_space = "ACEScg".into();
            params.io.output_color_space = "AP1".into();
            params.io.output_cctf_encoding = false;
            params.io.output_unclamped_linear = true;
            params.io.output_gamut_compress.algorithm = "off".into();
            params.film_render.grain.active = false;
            params.film_render.halation.active = false;
            params.film_render.glare.active = false;
            params.print_render.glare.active = false;
            params.scanner.unsharp_mask = [0.0; 2];
            let native =
                Pipeline::new_with_spectral(film.clone(), paper.clone(), params, &data).unwrap();
            let mut reference = native.params.clone();
            reference.io.input_color_space = "ACES2065-1".into();
            reference.io.output_color_space = "ACES2065-1".into();
            let reference = native.refreshed(reference).unwrap();
            let standard = |pipeline: &Pipeline| {
                let mut params = pipeline.params.clone();
                params.io.output_unclamped_linear = false;
                pipeline.refreshed(params).unwrap()
            };
            let native_standard = standard(&native);
            let reference_standard = standard(&reference);

            for (label, session, sink) in [
                ("CPU", Some(&cpu), Sink::Float),
                ("Vulkan whole", vulkan.as_ref(), Sink::Float),
                ("Vulkan tiled", vulkan.as_ref(), Sink::TiledExportF32),
            ] {
                let Some(session) = session else { continue };
                let expected = render(session, &reference, &ap0, sink);
                let mut expected_ap1 = expected.clone();
                convert_rgb(&mut expected_ap1, ap0_to_ap1);
                let direct = values(&render(session, &native, &ap1, sink));
                let reference_ap1 = values(&expected_ap1);
                let error = max_diff(&direct, &reference_ap1);
                println!("{stock} {method} {label} unclamped max AP1 error: {error:.9}");
                assert!(direct.iter().chain(&reference_ap1).all(|v| v.is_finite()) && error < 1e-5);

                let standard = values(&render(session, &native_standard, &ap1, sink));
                // Clipping depends on the RGB basis, so this parity fixture
                // keeps its output inside both RGB cubes.
                assert!(
                    direct
                        .iter()
                        .chain(&values(&expected))
                        .all(|v| (0.0..=1.0).contains(v))
                );
                assert_eq!(standard, direct);
                if session.backend().is_gpu() && matches!(sink, Sink::Float) {
                    let (output, receipt) = session
                        .plan(
                            &native_standard,
                            FrameSource::Single(&ap1),
                            Sink::Rgb16 { region: None },
                            Default::default(),
                        )
                        .unwrap()
                        .render()
                        .unwrap();
                    let FrameOutput::Rgb16(packed) = output else {
                        panic!("expected packed RGB16 output");
                    };
                    assert!(receipt.gpu_resident);
                    assert_eq!(packed.data.len(), standard.len());
                    for (code, sample) in packed.data.into_iter().zip(&standard) {
                        assert!(code.abs_diff((f64::from(*sample) * 65535.0).round() as u16) <= 1);
                    }
                }
                let mut standard_reference = render(session, &reference_standard, &ap0, sink);
                convert_rgb(&mut standard_reference, ap0_to_ap1);
                let standard_error = max_diff(&standard, &values(&standard_reference));
                println!("{stock} {method} {label} standard max AP1 error: {standard_error:.9}");
                assert!(standard_error < 1e-5);
            }
        }
    }
}

#[test]
fn step1_linear_scan() {
    let Some(mut gpu) = gpu() else { return };
    gpu.configure_tiled_export(TiledExportConfig {
        max_core_side: 5,
        ..Default::default()
    });
    println!("step1 adapter {:?}", gpu.compute_device().0.adapter_info());
    for (label, offset, neutral) in [("neutral", -0.31, true), ("saturated", -0.9, false)] {
        let (mut pipeline, input) = scan_fixture(offset, neutral);
        let render = |pipeline: &Pipeline| {
            let cpu = values(&pipeline.try_process(input.clone(), &CpuBackend).unwrap());
            let gpu = values(
                &pipeline
                    .process_resident_with_options(&input, &gpu, Default::default())
                    .unwrap()
                    .unwrap(),
            );
            (cpu, gpu)
        };
        let render_tiled = |pipeline: &Pipeline| {
            let (image, execution) = pipeline
                .try_with_resident_color_params(&input, |params, space| {
                    gpu.render_tiled_f32(params, space, Default::default())
                })
                .unwrap()
                .unwrap()
                .unwrap();
            assert_eq!(execution.output_tiles, 3);
            values(&image)
        };
        let before = render(&pipeline);
        let tiled_before = render_tiled(&pipeline);
        let mut params = pipeline.params.clone();
        params.io.output_unclamped_linear = true;
        assert!(pipeline.refresh_in_place(params.clone()));
        let after = render(&pipeline);
        let tiled_after = render_tiled(&pipeline);
        stats(&format!("step1 {label} before CPU"), &before.0);
        stats(&format!("step1 {label} before Vulkan"), &before.1);
        stats(&format!("step1 {label} after CPU"), &after.0);
        stats(&format!("step1 {label} after Vulkan"), &after.1);
        println!(
            "step1 {label} CPU before->after {:.9}, Vulkan before->after {:.9}, CPU/Vulkan before {:.9} after {:.9}",
            max_diff(&before.0, &after.0),
            max_diff(&before.1, &after.1),
            max_diff(&before.0, &before.1),
            max_diff(&after.0, &after.1),
        );
        println!(
            "step1 {label} Vulkan whole/tiled before {:.9} after {:.9}",
            max_diff(&before.1, &tiled_before),
            max_diff(&after.1, &tiled_after),
        );
        assert_eq!(before.1, tiled_before);
        assert_eq!(after.1, tiled_after);
        println!(
            "step1 {label} CPU before {:?} after {:?}",
            before.0.as_chunks::<3>().0,
            after.0.as_chunks::<3>().0
        );
        println!(
            "step1 {label} Vulkan before {:?} after {:?}",
            before.1.as_chunks::<3>().0,
            after.1.as_chunks::<3>().0
        );
        assert!(
            before
                .0
                .iter()
                .chain(&before.1)
                .all(|v| (0.0..=1.0).contains(v))
        );
        assert!(max_diff(&before.0, &before.1) < 2e-5 && max_diff(&after.0, &after.1) < 2e-5);
        assert!(after.1.iter().any(|v| *v > 1.0));
        if neutral {
            for (patch, target) in [(0, 2.04), (1, 1.406)] {
                assert!(
                    after.1[patch * 3..patch * 3 + 3]
                        .iter()
                        .all(|v| (v - target).abs() < 0.005)
                );
            }
            let reduced = pipeline
                .try_with_resident_color_params(&input, |params, space| {
                    gpu.run_film_chain_region_in_color_space(
                        params,
                        space,
                        Default::default(),
                        Some(DisplayRegion {
                            crop: [0, 0, 2, 1],
                            width: 1,
                            height: 1,
                        }),
                    )
                })
                .unwrap()
                .unwrap()
                .unwrap();
            let average: Vec<_> = (0..3)
                .map(|channel| (after.1[channel] + after.1[channel + 3]) * 0.5)
                .collect();
            assert_eq!(values(&reduced), average);
        } else {
            assert!(after.0.iter().any(|v| *v < 0.0) && after.1.iter().any(|v| *v < 0.0));
        }

        params.io.output_cctf_encoding = true;
        assert!(pipeline.refresh_in_place(params.clone()));
        let encoded = render(&pipeline);
        params.io.output_unclamped_linear = false;
        assert!(pipeline.refresh_in_place(params.clone()));
        assert_eq!(render(&pipeline), encoded);

        if neutral {
            // A bright edge plus scanner sharpening produces signed AP1
            // samples and over-white highlights in the same float render.
            params.io.input_color_space = "ACEScg".into();
            params.io.output_color_space = "ACEScg".into();
            params.io.output_cctf_encoding = false;
            params.io.output_unclamped_linear = true;
            params.scanner.unsharp_mask = [1.0, 2.0];
            assert!(pipeline.refresh_in_place(params));
            let (cpu, whole) = render(&pipeline);
            let tiled = render_tiled(&pipeline);
            for (label, samples) in [
                ("CPU", cpu),
                ("Vulkan whole", whole),
                ("Vulkan tiled", tiled),
            ] {
                stats(&format!("extended ACEScg {label}"), &samples);
                assert!(samples.iter().any(|v| *v < 0.0));
                assert!(samples.iter().any(|v| *v > 1.0));
            }
        }
    }
}

fn sample_gpu_memory<T>(
    device: &emulora_gpu::wgpu::Device,
    render: impl FnOnce() -> T,
) -> (T, u64, u64, u64) {
    let report = || {
        device
            .generate_allocator_report()
            .expect("Vulkan allocator report")
    };
    let baseline = report().total_allocated_bytes;
    std::thread::scope(|scope| {
        let (done, wait) = mpsc::channel::<()>();
        let sampler = scope.spawn(move || {
            let (mut live, mut reserved) = (0, 0);
            loop {
                let current = report();
                live = live.max(current.total_allocated_bytes);
                reserved = reserved.max(current.total_reserved_bytes);
                if wait.recv_timeout(Duration::from_millis(1))
                    == Err(mpsc::RecvTimeoutError::Disconnected)
                {
                    break;
                }
            }
            (live, reserved)
        });
        let output = render();
        drop(done);
        let (live, reserved) = sampler.join().unwrap();
        (output, baseline, live, reserved)
    })
}

fn tiled_fixture(highlights: bool) -> (Pipeline, ImageBuf) {
    let (mut pipeline, patches) = scan_fixture(if highlights { -0.9 } else { 0.0 }, false);
    let mut params = pipeline.params.clone();
    params.io.output_unclamped_linear = true;
    params.film_render.grain.active = true;
    params.film_render.grain.gpu_multilayer = true;
    params.film_render.grain.blur = 0.8;
    params.film_render.halation.active = true;
    params.film_render.halation.boost_ev = 0.6;
    params.film_render.halation.halation_first_sigma_um = [130.0, 100.0, 75.0];
    params.border_135 = Some(Border135 {
        overscan: [23, 19, 17, 11],
        ..Default::default()
    });
    assert!(pipeline.refresh_in_place(params));
    let mut photo = ImageBuf::new(1021, 713);
    for y in 0..photo.height {
        for x in 0..photo.width {
            let patch = (x / 131 + 3 * (y / 119)) % patches.width;
            let sample = patches.get(patch, 0);
            let exposure = if x.abs_diff(y + 19) < 3 {
                5.0
            } else {
                0.96 + (x % 41) as f32 / 260.0
            };
            photo.set(x, y, sample.map(|v| v * from_f32(exposure)));
        }
    }
    (pipeline, photo)
}

#[test]
fn step2_tiled_f32() {
    let Some(mut gpu) = gpu() else { return };
    let tiles = TiledExportConfig {
        soft_plane_limit_bytes: 64 * 1024,
        max_core_side: 127,
    };
    gpu.configure_tiled_export(tiles);
    for highlights in [false, true] {
        let (pipeline, photo) = tiled_fixture(highlights);
        let label = if highlights { "highlights" } else { "standard" };
        pipeline.try_with_resident_color_params(&photo, |params, space| {
            assert!(params.grain.as_ref().unwrap().layers.is_some());
            assert!(params.halation.is_some() && params.border_135.is_some());
            let device = gpu.compute_device().0;
            let whole = || gpu.run_film_chain_region_in_color_space(params, space, Default::default(), None);
            let packed = || gpu.run_film_chain_rgb16_reported(params, space, Default::default(), None);
            let (whole, baseline, live, reserved) = sample_gpu_memory(device, whole);
            let whole = whole.unwrap();
            let (packed, packed_baseline, packed_live, packed_reserved) = sample_gpu_memory(device, packed);
            let (packed, packed_report) = packed.unwrap();
            assert!(packed_report.tiled);
            let (tiled, tiled_baseline, tiled_live, tiled_reserved) = sample_gpu_memory(device, || {
                gpu.render_tiled_f32(params, space, Default::default())
            });
            let (tiled, execution) = tiled.unwrap();
            assert_eq!((whole.width, whole.height), (tiled.width, tiled.height));
            assert_eq!(execution.output_tiles, 54);
            assert_eq!(execution.core_side, 127);
            assert_eq!(execution.internal_cpu_density_readback_bytes, 0);
            // Highlight boost reduces tile peaks on the GPU before development.
            assert_eq!(execution.internal_cpu_readback_bytes, 0);
            let whole_samples = values(&whole);
            let tiled_samples = values(&tiled);
            let packed_samples: Vec<_> = packed.data.into_iter().map(|code| f32::from(code) / 65535.0).collect();
            stats(&format!("step2 {label} before whole FP32"), &whole_samples);
            stats(&format!("step2 {label} before tiled RGB16"), &packed_samples);
            println!("step2 {label} canvas={}x{}, whole GPU baseline/live/reserved={baseline}/{live}/{reserved}, RGB16 tiled {packed_baseline}/{packed_live}/{packed_reserved}, max packed/whole={:.9}",
                whole.width, whole.height, max_diff(&packed_samples, &whole_samples));
            stats(&format!("step2 {label} after tiled FP32"), &tiled_samples);
            let delta = max_diff(&whole_samples, &tiled_samples);
            let max_seam_delta = whole_samples.as_chunks::<3>().0.iter().zip(tiled_samples.as_chunks::<3>().0)
                .enumerate().filter(|(i, _)| {
                    let x = *i as u32 % whole.width;
                    let y = *i as u32 / whole.width;
                    [x, y].into_iter().any(|coord| coord % execution.core_side <= 1 || coord % execution.core_side >= execution.core_side - 2)
                })
                .map(|(_, (before, after))| max_diff(before, after)).fold(0.0, f32::max);
            println!("step2 {label} after tiled FP32 GPU baseline/live/reserved={tiled_baseline}/{tiled_live}/{tiled_reserved}, max whole/tiled={delta:.9}, max seam={max_seam_delta:.9}, {execution:?}");
            assert!(delta < 2e-5);
            assert!(tiled_samples.iter().any(|&v| v < 0.0));
            assert_eq!(tiled_samples.iter().any(|&v| v > 1.0), highlights);
        }).unwrap().unwrap();
    }

    let (mut pipeline, photo) = tiled_fixture(true);
    let mut params = pipeline.params.clone();
    params.film_render.grain.blur = 64.0;
    assert!(pipeline.refresh_in_place(params));
    let (device, queue) = gpu.compute_device();
    let session = RenderSession::from_shared_device(
        device.clone(),
        queue.clone(),
        None,
        GpuConfig {
            tiled_rgb16: tiles,
            ..Default::default()
        },
    )
    .unwrap();
    let source = || FrameSource::Single(&photo);
    let options = FilmRenderOptions::default();
    let whole = session
        .plan(&pipeline, source(), Sink::Float, options)
        .unwrap()
        .render()
        .unwrap()
        .0;
    let plan = session
        .plan(&pipeline, source(), Sink::TiledExportF32, options)
        .unwrap();
    assert_eq!(plan.summary().route, Route::TiledF32);
    let (tiled, receipt) = plan.render().unwrap();
    assert_eq!(receipt.executed.route, Route::TiledF32);
    assert!(receipt.wide_iir_carry && receipt.gpu_resident);
    assert_eq!(receipt.internal_cpu_density_readback_bytes, Some(0));
    let (FrameOutput::Float(whole), FrameOutput::Float(tiled)) = (whole, tiled) else {
        panic!("float output required");
    };
    let delta = max_diff(&values(&whole), &values(&tiled));
    println!("step2 wide IIR whole / tiled {delta:.9}");
    assert!(delta < 2e-5);

    let stop = AtomicBool::new(true);
    let cancelled = session.plan(
        &pipeline,
        source(),
        Sink::TiledExportF32,
        FilmRenderOptions {
            cancellation: Some(&stop),
            ..options
        },
    );
    assert!(matches!(
        cancelled,
        Err(emulora_core::host::RenderError::Output(
            OutputError::Cancelled
        ))
    ));
}

fn scan_output(pipeline: &mut Pipeline, space: RgbColorSpace, unclamped: bool, cam16ucs: bool) {
    let mut params = pipeline.params.clone();
    params.io.output_color_space = space.name().into();
    params.io.output_unclamped_linear = unclamped;
    params.io.output_gamut_compress.algorithm = if cam16ucs { "cam16ucs" } else { "off" }.into();
    assert!(pipeline.refresh_in_place(params));
}

const RAMP_EDGE: usize = 1024;

fn edge_curvature(samples: &[f32]) -> f32 {
    let pixels = samples.as_chunks::<3>().0;
    pixels[RAMP_EDGE - 16..=RAMP_EDGE + 16]
        .windows(3)
        .flat_map(|p| (0..3).map(move |i| (p[2][i] - 2.0 * p[1][i] + p[0][i]).abs()))
        .fold(0.0, f32::max)
}

#[test]
fn step3_export_boundary_cam16ucs() {
    let gpu = gpu();
    let (mut pipeline, photo) = scan_fixture(-0.9, false);
    let mut sources = Vec::new();
    for source in [
        RgbColorSpace::Srgb,
        RgbColorSpace::Aces2065,
        RgbColorSpace::AcesCg,
    ] {
        scan_output(&mut pipeline, source, true, false);
        sources.push((
            source,
            values(&pipeline.try_process(photo.clone(), &CpuBackend).unwrap()),
        ));
    }
    for target in [
        RgbColorSpace::Srgb,
        RgbColorSpace::DisplayP3,
        RgbColorSpace::AdobeRgb,
    ] {
        scan_output(&mut pipeline, target, false, false);
        let hard = values(&pipeline.try_process(photo.clone(), &CpuBackend).unwrap());
        scan_output(&mut pipeline, target, false, true);
        let legacy = values(&pipeline.try_process(photo.clone(), &CpuBackend).unwrap());
        let legacy_gpu = gpu.as_ref().map(|gpu| {
            values(
                &pipeline
                    .process_resident_with_options(&photo, gpu, Default::default())
                    .unwrap()
                    .unwrap(),
            )
        });
        stats(&format!("step3 {target:?} before hard"), &hard);
        stats(&format!("step3 {target:?} before legacy CPU"), &legacy);
        println!(
            "step3 {target:?} hard/legacy max={:.9}",
            max_diff(&hard, &legacy)
        );
        scan_output(&mut pipeline, target, true, false);
        let mut boundary = values(&pipeline.try_process(photo.clone(), &CpuBackend).unwrap());
        let same_space = Cam16UcsExport::new(target, target).unwrap();
        same_space.compress_in_place(&mut boundary).unwrap();
        assert_eq!(boundary, legacy);
        for (source, samples) in &sources {
            let mut mapped = samples.clone();
            Cam16UcsExport::new(*source, target)
                .unwrap()
                .compress_in_place(&mut mapped)
                .unwrap();
            stats(&format!("step3 {source:?} -> {target:?} after"), &mapped);
            let delta_hard = max_diff(&mapped, &hard);
            let delta_legacy = max_diff(&mapped, &legacy);
            let delta_gpu = legacy_gpu.as_ref().map(|gpu| max_diff(&mapped, gpu));
            println!(
                "step3 {source:?} -> {target:?} after/hard={delta_hard:.9} after/legacy CPU={delta_legacy:.9} after/legacy Vulkan={delta_gpu:.9?}"
            );
            assert!(delta_hard > 0.4 && delta_legacy < 0.0005);
            if let Some(delta) = delta_gpu {
                assert!(delta < 0.0005);
            }
        }
        let ramp: Vec<_> = (0..=2 * RAMP_EDGE)
            .flat_map(|i| [0.75 + i as f32 / 4096.0, 0.12, 0.045])
            .collect();
        let hard_ramp: Vec<_> = ramp.iter().map(|&v| v.clamp(0.0, 1.0)).collect();
        let legacy_compressor =
            OutputGamutCompress::build(&OutputGamutCompressParams::default(), target.name());
        let legacy_ramp: Vec<_> = ramp
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|pixel| {
                legacy_compressor
                    .compress(pixel.map(f64::from))
                    .map(|v| (v as f32).clamp(0.0, 1.0))
            })
            .collect();
        stats(&format!("step3 {target:?} before hard ramp"), &hard_ramp);
        stats(
            &format!("step3 {target:?} before legacy ramp"),
            &legacy_ramp,
        );
        println!(
            "step3 {target:?} ramp curvature hard {:.9} legacy {:.9}",
            edge_curvature(&hard_ramp),
            edge_curvature(&legacy_ramp)
        );
        let mut batched_ramp = ramp.clone();
        for batch in batched_ramp.chunks_mut(127 * 3) {
            same_space.compress_in_place(batch).unwrap();
        }
        let mut boundary_ramp = ramp;
        same_space.compress_in_place(&mut boundary_ramp).unwrap();
        stats(&format!("step3 {target:?} after ramp"), &boundary_ramp);
        println!(
            "step3 {target:?} ramp after curvature {:.9} after/hard max {:.9}, after/legacy max {:.9}",
            edge_curvature(&boundary_ramp),
            max_diff(&boundary_ramp, &hard_ramp),
            max_diff(&boundary_ramp, &legacy_ramp)
        );
        assert_eq!(boundary_ramp, legacy_ramp);
        println!(
            "step3 {target:?} ramp full buffer/batches max {:.9}",
            max_diff(&boundary_ramp, &batched_ramp)
        );
        assert_eq!(boundary_ramp, batched_ramp);
        assert!(edge_curvature(&boundary_ramp) < edge_curvature(&hard_ramp) / 100.0);
        assert!(boundary_ramp.iter().all(|&v| v > 0.0 && v < 1.0));
    }

    let export = Cam16UcsExport::new(RgbColorSpace::Srgb, RgbColorSpace::Srgb).unwrap();
    let mut signed = [-0.3; 3];
    export.compress_in_place(&mut signed).unwrap();
    assert_eq!(signed, [0.0; 3]);
    let mut extreme = [f32::MAX, -f32::MAX, f32::MAX, -4.0, 2.0, -4.0];
    export.compress_in_place(&mut extreme).unwrap();
    assert!(extreme.iter().all(|v| (0.0..=1.0).contains(v)));
    assert_eq!(
        export.compress_in_place(&mut [0.0]),
        Err(Cam16UcsExportError::InvalidRgbLength)
    );
    let mut invalid = [0.2, 0.5, 0.9, 0.0, f32::INFINITY, 0.0];
    let before = invalid;
    assert_eq!(
        export.compress_in_place(&mut invalid),
        Err(Cam16UcsExportError::NonFiniteSample)
    );
    assert_eq!(invalid, before);
    assert!(matches!(
        Cam16UcsExport::new(RgbColorSpace::Srgb, RgbColorSpace::Aces2065),
        Err(Cam16UcsExportError::UnsupportedTarget)
    ));
}

#[test]
fn cam16ucs_accepts_extended_acescg_as_a_source_only() {
    let ap1 = [
        0.18, 0.18, 0.18, 1.4, 0.7, -0.02, -0.01, 0.2, 0.1, 0.1, 0.05, 1.7,
    ];
    let mut ap0 = ImageBuf::from_data(4, 1, ap1.map(from_f32).to_vec());
    convert_rgb(&mut ap0, AP1_TO_AP0);
    for target in [
        RgbColorSpace::Srgb,
        RgbColorSpace::DisplayP3,
        RgbColorSpace::AdobeRgb,
    ] {
        let mut native = ap1;
        let mut reference = values(&ap0);
        Cam16UcsExport::new(RgbColorSpace::AcesCg, target)
            .unwrap()
            .compress_in_place(&mut native)
            .unwrap();
        Cam16UcsExport::new(RgbColorSpace::Aces2065, target)
            .unwrap()
            .compress_in_place(&mut reference)
            .unwrap();
        assert!(native.iter().all(|v| (0.0..=1.0).contains(v)));
        assert!(max_diff(&native, &reference) < 1e-5, "{target:?}");
    }
    assert!(matches!(
        Cam16UcsExport::new(RgbColorSpace::Srgb, RgbColorSpace::AcesCg),
        Err(Cam16UcsExportError::UnsupportedAcesCgTarget)
    ));
}
