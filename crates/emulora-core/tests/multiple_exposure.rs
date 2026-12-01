use std::{path::Path, sync::atomic::AtomicBool};

use emulora_core::{
    params::RuntimeParams,
    pipeline::{ExposureLayer, Pipeline},
    profile::load_profile_by_name,
};
use emulora_gpu::{
    ComputeBackend, FilmRenderOptions, FilmSubmissionPolicy, OutputError, OutputRequestError,
    SourceIdentity, cpu_backend::CpuBackend, wgpu_backend::WgpuBackend,
};
use emulora_math::{
    image::ImageBuf,
    precision::{from_f32, srgb_encode, to_f64},
};

fn pipeline(stock: &str, params: RuntimeParams) -> Pipeline {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    Pipeline::new_with_spectral(
        load_profile_by_name(&data, stock).unwrap(),
        load_profile_by_name(&data, "kodak_portra_endura").unwrap(),
        params,
        &data,
    )
    .unwrap()
}

fn deterministic_recipe() -> RuntimeParams {
    let mut params = RuntimeParams::default();
    params.io.input_color_space = "sRGB".into();
    params.camera.auto_exposure = false;
    params.film_render.grain.active = false;
    params.film_render.halation.active = false;
    params.film_render.dir_couplers.active = false;
    params.film_render.glare.active = false;
    params.print_render.glare.active = false;
    params.scanner.unsharp_mask = [0.0; 2];
    params
}

fn fixture(reverse: bool) -> ImageBuf {
    let mut image = ImageBuf::new(33, 25);
    for y in 0..image.height {
        for x in 0..image.width {
            let mix = ((19 * x + 7 * y) % 101) as f32 / 100.0;
            let rgb = if reverse {
                [0.03 + 0.2 * mix, 0.01 + 0.08 * mix, 0.02 + 0.3 * mix]
            } else {
                [0.05 + 1.1 * mix, 0.05 + 0.85 * mix, 0.04 + 0.45 * mix]
            };
            image.set(x, y, rgb.map(from_f32));
        }
    }
    image
}

fn assert_same_bits(left: &ImageBuf, right: &ImageBuf) {
    assert_eq!([left.width, left.height], [right.width, right.height]);
    assert_eq!(
        left.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        right.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
    );
}

fn gpu() -> Option<WgpuBackend> {
    let backend = WgpuBackend::new();
    if backend.is_none() {
        assert!(
            std::env::var_os("EMULORA_REQUIRE_GPU").is_none(),
            "Vulkan multiple-exposure test cannot be skipped"
        );
        eprintln!("SKIP: no Vulkan device for multiple exposure");
    }
    backend
}

#[test]
fn duplicate_half_exposures_equal_one_frame_with_optics_and_grain() {
    let mut params = deterministic_recipe();
    params.camera.auto_exposure = true;
    params.camera.exposure_compensation_ev = 0.4;
    params.camera.filter_uv = [0.5, 410.0, 8.0];
    params.camera.film_format_mm = 4.0;
    params.camera.diffusion_filter.active = true;
    params.camera.lens_blur_um = 120.0;
    params.film_render.halation.active = true;
    params.film_render.halation.boost_ev = 1.5;
    params.film_render.halation.protect_ev = -1.0;
    params.film_render.dir_couplers.active = true;
    params.film_render.grain.active = true;
    params.film_render.grain.gpu_multilayer = true;
    params.io.upscale_factor = 0.75;
    let pipe = pipeline("kodak_portra_400", params);
    let image = fixture(false);
    let copy = image.clone();
    let single = [ExposureLayer {
        image: &image,
        weight: 1.0,
    }];
    let halves = [
        ExposureLayer {
            image: &image,
            weight: 0.5,
        },
        ExposureLayer {
            image: &copy,
            weight: 0.5,
        },
    ];
    let check = |backend: &dyn ComputeBackend| {
        let reference = pipe.try_process(image.clone(), backend).unwrap();
        let once = pipe
            .try_process_multiple_exposures(&single, backend, Default::default())
            .unwrap();
        assert_same_bits(&reference, &once);
        let twice = pipe
            .try_process_multiple_exposures(&halves, backend, Default::default())
            .unwrap();
        assert_same_bits(&reference, &twice);
    };
    check(&CpuBackend);
    if let Some(gpu) = gpu() {
        check(&gpu);
    }
}

#[test]
fn added_light_reaches_the_negative_shoulder_before_scan_encoding() {
    let mut params = deterministic_recipe();
    params.io.scan_film = true;
    params.io.output_cctf_encoding = false;
    params.io.output_gamut_compress.algorithm = "off".into();
    let pipe = pipeline("kodak_portra_400", params);
    let exposures = [
        0.045, 0.09, 0.18, 0.36, 0.72, 1.44, 2.88, 5.76, 11.52, 23.04, 46.08, 92.16,
    ];
    let width = exposures.len() as u32;
    let dark = ImageBuf::from_data(width, 1, vec![from_f32(0.03); exposures.len() * 3]);
    let bright = ImageBuf::from_data(
        width,
        1,
        exposures
            .into_iter()
            .flat_map(|level| [from_f32(level - 0.03); 3])
            .collect(),
    );
    let combined = pipe
        .try_process_multiple_exposures(
            &[
                ExposureLayer {
                    image: &dark,
                    weight: 1.0,
                },
                ExposureLayer {
                    image: &bright,
                    weight: 1.0,
                },
            ],
            &CpuBackend,
            Default::default(),
        )
        .unwrap();

    // Identically coloured neutral inputs are homogeneous through the spectral
    // front pass. Directly rendering their full scene-linear sum is an oracle.
    let reference = pipe
        .try_process(
            ImageBuf::from_data(
                width,
                1,
                exposures
                    .into_iter()
                    .flat_map(|level| [from_f32(level); 3])
                    .collect(),
            ),
            &CpuBackend,
        )
        .unwrap();
    for (&actual, &expected) in combined.data.iter().zip(&reference.data) {
        assert!((to_f64(actual) - to_f64(expected)).abs() < 1e-5);
    }
    let dark_scan = pipe.try_process(dark, &CpuBackend).unwrap();
    let bright_scan = pipe.try_process(bright, &CpuBackend).unwrap();
    let max_display_mix_error = (0..width)
        .map(|x| {
            let display = |image: &ImageBuf| to_f64(srgb_encode(image.get(x, 0)[1]));
            (display(&combined) - f64::midpoint(display(&dark_scan), display(&bright_scan))).abs()
        })
        .fold(0.0, f64::max);
    assert!(
        max_display_mix_error > 0.05,
        "maximum error of sRGB blend: {max_display_mix_error}"
    );

    // Compare per-stop optical density growth. The highlight samples above
    // RGB=1 still differ, then progressively compress as the film saturates.
    let density: Vec<_> = (0..width)
        .map(|x| -to_f64(combined.get(x, 0)[1]).log10())
        .collect();
    let midtone_increment = density[5] - density[4];
    let shoulder_increment = density[10] - density[9];
    assert!(density[7] - density[5] > 0.03, "{density:?}");
    assert!(
        shoulder_increment > 0.0 && shoulder_increment < 0.6 * midtone_increment,
        "{density:?}",
    );
}

#[test]
fn three_layers_match_vulkan_and_never_touch_a_single_frame_negative() {
    let Some(gpu) = gpu() else {
        return;
    };
    gpu.configure_negative_cache(true);
    let mut params = deterministic_recipe();
    params.camera.auto_exposure = true;
    params.io.output_color_space = "Display P3".into();
    let pipe = pipeline("kodak_portra_400", params);
    let image = fixture(false);
    let other = fixture(true);
    let layers = [
        ExposureLayer {
            image: &image,
            weight: 0.3,
        },
        ExposureLayer {
            image: &other,
            weight: 0.7,
        },
        ExposureLayer {
            image: &image,
            weight: 0.25,
        },
    ];
    let cancel = AtomicBool::new(false);
    let options = FilmRenderOptions {
        source: Some(SourceIdentity(700)),
        cancellation: Some(&cancel),
        submission_policy: FilmSubmissionPolicy::CooperativeStages,
        ..Default::default()
    };
    let single = pipe
        .process_resident_with_options(&image, &gpu, options)
        .unwrap()
        .unwrap();
    let before = gpu.negative_cache_stats();
    assert_eq!(before.stores, 1);
    let multiple = pipe
        .try_process_multiple_exposures(&layers, &gpu, options)
        .unwrap();
    assert_eq!(gpu.negative_cache_stats(), before);
    assert_ne!(multiple.data, single.data);

    let cpu = pipe
        .try_process_multiple_exposures(&layers, &CpuBackend, options)
        .unwrap();
    let max_error = multiple
        .data
        .iter()
        .zip(&cpu.data)
        .map(|(&actual, &expected)| (to_f64(actual) - to_f64(expected)).abs())
        .fold(0.0, f64::max);
    assert!(
        max_error < 0.0005,
        "CPU/Vulkan maximum channel error {max_error}"
    );
    let cached = pipe
        .process_resident_with_options(&image, &gpu, options)
        .unwrap()
        .unwrap();
    assert_same_bits(&single, &cached);
    assert_eq!(gpu.negative_cache_stats().hits, before.hits + 1);
}

#[test]
fn rejects_bad_requests_and_zero_weight_contributes_no_exposure() {
    let pipe = pipeline("kodak_portra_400", deterministic_recipe());
    let image = fixture(false);
    let small = ImageBuf::new(5, 4);
    let unit = ExposureLayer {
        image: &image,
        weight: 1.0,
    };
    let render = |layers: &[ExposureLayer<'_>]| {
        pipe.try_process_multiple_exposures(layers, &CpuBackend, Default::default())
    };
    assert_eq!(
        render(&[]).err(),
        Some(OutputRequestError::EmptyExposureLayers)
    );
    assert_eq!(
        render(&[
            unit,
            ExposureLayer {
                image: &small,
                weight: 0.0
            }
        ])
        .err(),
        Some(OutputRequestError::ExposureSizeMismatch {
            layer: 1,
            expected: [33, 25],
            actual: [5, 4]
        }),
    );
    for weight in [-0.25, f32::INFINITY, f32::NAN] {
        assert_eq!(
            render(&[ExposureLayer {
                image: &image,
                weight
            }])
            .err(),
            Some(OutputRequestError::InvalidExposureWeight { layer: 0 })
        );
    }
    let cancelled = AtomicBool::new(true);
    assert_eq!(
        pipe.try_process_multiple_exposures(
            &[unit],
            &CpuBackend,
            FilmRenderOptions {
                cancellation: Some(&cancelled),
                ..Default::default()
            }
        )
        .err(),
        Some(OutputRequestError::Render(OutputError::Cancelled))
    );

    let other = fixture(true);
    let ignored = ExposureLayer {
        image: &other,
        weight: 0.0,
    };
    let gpu = gpu();
    for backend in std::iter::once(&CpuBackend as &dyn ComputeBackend)
        .chain(gpu.as_ref().map(|gpu| gpu as &dyn ComputeBackend))
    {
        let render = |layers: &[ExposureLayer<'_>]| {
            pipe.try_process_multiple_exposures(layers, backend, Default::default())
                .unwrap()
        };
        assert_same_bits(&render(&[ignored, unit, ignored]), &render(&[unit]));
        let no_light = ImageBuf::new(image.width, image.height);
        assert_same_bits(
            &render(&[ignored]),
            &pipe.try_process(no_light, backend).unwrap(),
        );
    }
}
