//! Real-device parity on bundled film profiles, plus synchronous resident
//! preview timings. Timings include encoding, submission and GPU completion.

use std::{path::Path, time::Instant};

use emulora_core::{
    calibrated_output_v1::positive_scan_v1,
    params::RuntimeParams,
    pipeline::Pipeline,
    profile,
    stock_setup::{StockDefaults, StockRoute},
};
use emulora_gpu::{
    ComputeBackend, FilmRenderOptions, SourceIdentity, cpu_backend, wgpu, wgpu_backend::WgpuBackend,
};
use emulora_math::{
    image::ImageBuf,
    precision::{from_f32, to_f32},
};

const PORTRA: &str = "kodak_portra_400";
const PRO_400H: &str = "fujifilm_pro_400h";
const STOCKS: [(&str, StockRoute); 7] = [
    (PORTRA, StockRoute::Paper),
    ("kodak_gold_200", StockRoute::Paper),
    ("kodak_ektar_100", StockRoute::Paper),
    ("fujifilm_provia_100f", StockRoute::Slide),
    ("kodak_doublex", StockRoute::Paper),
    (PRO_400H, StockRoute::Paper),
    (PRO_400H, StockRoute::NegativeScan),
];

fn pipeline(stock: &str, route: StockRoute, grain: bool, space: &str) -> Pipeline {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let mut params = RuntimeParams::default();
    params.camera.auto_exposure = false;
    params.camera.film_format_mm = 36.0;
    params.io.input_color_space = "sRGB".into();
    params.io.output_color_space = space.into();
    params.io.output_cctf_encoding = space == "sRGB";
    params.io.output_unclamped_linear = space != "sRGB";
    params.io.output_gamut_compress.algorithm = "off".into();
    params.io.scan_film = route != StockRoute::Paper;
    params.enlarger.print_exposure_compensation = false;
    params.enlarger.diffusion_filter.active = false;
    params.film_render.halation.active = true;
    params.film_render.dir_couplers.active = true;
    params.film_render.grain.active = grain;
    params.film_render.grain.sublayers_active = true;
    params.film_render.grain.gpu_multilayer = true;
    if route == StockRoute::NegativeScan {
        params.film_render.glare.active = false;
        params.scanner.unsharp_mask = [0.0, 0.0];
    }
    let paper = if stock == "kodak_doublex" {
        "ilford_multigrade_iv_rc"
    } else {
        "kodak_portra_endura"
    };
    Pipeline::new_with_spectral_and_stock_defaults(
        profile::load_profile_by_name(&data, stock).unwrap(),
        profile::load_profile_by_name(&data, paper).unwrap(),
        params,
        &data,
        StockDefaults::Physical(route),
    )
    .unwrap()
}

fn image(width: u32, height: u32) -> ImageBuf {
    let mut image = ImageBuf::new(width, height);
    let patches = [
        [1.0, 1.0, 1.0],
        [1.0, 0.70, 0.45],
        [0.65, 0.85, 1.0],
        [1.0, 0.15, 0.08],
        [0.12, 1.0, 0.20],
        [0.15, 0.25, 1.0],
        [1.0, 0.8, 0.12],
        [0.85, 0.2, 1.0],
    ];
    for y in 0..height {
        let patch = patches[(y as usize * patches.len()) / height as usize];
        for x in 0..width {
            let ev = -8.0 + 12.0 * x as f32 / (width - 1) as f32;
            let brightness = 0.18 * ev.exp2();
            image.set(x, y, patch.map(|v| from_f32(brightness * v)));
        }
    }
    image
}

fn parity(backend: &WgpuBackend) -> Vec<String> {
    let image = image(161, 104);
    let mut failures = Vec::new();
    for (stock, route) in STOCKS {
        for grain in [false, true] {
            for space in ["sRGB", "ACEScg", "ACES2065-1"] {
                if space == "ACES2065-1" && route != StockRoute::NegativeScan {
                    continue;
                }
                let pipe = pipeline(stock, route, grain, space);
                let before = backend.post_negative_lut_stats();
                let (analytic, approx) = pipe
                    .try_with_resident_color_params(&image, |p, space| {
                        assert_eq!(p.grain.is_some(), grain);
                        assert_eq!(p.scan_film, route != StockRoute::Paper);
                        let render = |interactive_lut| {
                            backend
                                .run_film_chain_region_in_color_space(
                                    p,
                                    space,
                                    FilmRenderOptions {
                                        interactive_lut,
                                        ..Default::default()
                                    },
                                    None,
                                )
                                .unwrap()
                                .data
                                .into_iter()
                                .map(to_f32)
                                .collect::<Vec<_>>()
                        };
                        (render(false), render(true))
                    })
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    backend.post_negative_lut_stats().applies,
                    before.applies + 1
                );
                let label = format!("{stock} {route:?} grain={grain} {space}");
                compare(&label, &analytic, &approx, &mut failures);
                if space == "ACEScg" {
                    let to_display_srgb = |samples: &[f32]| -> Vec<f32> {
                        // AP1 (ACEScg) linear -> sRGB linear (D65 Bradford), then sRGB OETF
                        const M: [[f32; 3]; 3] = [
                            [1.705_051, -0.6217921, -0.0832588],
                            [-0.1302564, 1.1408048, -0.0105484],
                            [-0.0240033, -0.128_969, 1.1529723],
                        ];
                        let enc = |x: f32| {
                            let c = x.clamp(0.0, 1.0);
                            if c <= 0.0031308 {
                                12.92 * c
                            } else {
                                1.055 * c.powf(1.0 / 2.4) - 0.055
                            }
                        };
                        let mut out = Vec::with_capacity(samples.len());
                        for rgb in samples.as_chunks::<3>().0 {
                            for row in M {
                                out.push(enc(row[0] * rgb[0] + row[1] * rgb[1] + row[2] * rgb[2]));
                            }
                        }
                        out
                    };
                    compare_with_limit(
                        &format!("{label} -> display sRGB"),
                        &to_display_srgb(&analytic),
                        &to_display_srgb(&approx),
                        0.5,
                        4.0,
                        &mut failures,
                    );
                }
                if space == "ACES2065-1" {
                    let worst = compare(
                        &format!("{label} calibrated positive"),
                        &positive_scan_v1(&analytic, stock, None).unwrap(),
                        &positive_scan_v1(&approx, stock, None).unwrap(),
                        &mut failures,
                    );
                    if let Some(i) = worst {
                        println!(
                            "TRANSMISSION exact={:?} lut={:?}",
                            &analytic[i..i + 3],
                            &approx[i..i + 3]
                        );
                    }
                }
            }
        }
    }
    failures
}

fn compare(
    label: &str,
    analytic: &[f32],
    approx: &[f32],
    failures: &mut Vec<String>,
) -> Option<usize> {
    compare_with_limit(label, analytic, approx, 0.5, 2.0, failures)
}

fn compare_with_limit(
    label: &str,
    analytic: &[f32],
    approx: &[f32],
    rms_limit: f64,
    max_limit: f32,
    failures: &mut Vec<String>,
) -> Option<usize> {
    assert_eq!(analytic.len(), approx.len());
    assert!(analytic.iter().chain(approx).all(|v| v.is_finite()));
    // Count signed RGB8-sized steps for linear wide gamut. Clipping to byte
    // range here would hide errors on negative and over-white samples.
    let mut max = 0.0f32;
    let mut squared = 0.0;
    let mut fp32_max = 0.0f32;
    let mut worst = 0;
    for (i, (&a, &b)) in analytic.iter().zip(approx).enumerate() {
        let delta = ((a * 255.0).round() - (b * 255.0).round()).abs();
        if delta > max {
            max = delta;
            worst = i;
        }
        squared += f64::from(delta).powi(2);
        fp32_max = fp32_max.max((a - b).abs());
    }
    let rms = (squared / analytic.len() as f64).sqrt();
    let result =
        format!("{label} rms_rgb8={rms:.6} max_rgb8_delta={max:.0} max_linear_delta={fp32_max:.7}");
    println!("PARITY {result}");
    if rms > rms_limit || max > max_limit {
        let pixel = worst / 3 * 3;
        println!(
            "WORST pixel={} channel={} exact={:?} lut={:?}",
            pixel / 3,
            worst % 3,
            &analytic[pixel..pixel + 3],
            &approx[pixel..pixel + 3]
        );
        failures.push(result);
        Some(pixel)
    } else {
        None
    }
}

fn fp32_kernel_parity(backend: &WgpuBackend) {
    let density = image(39, 29);
    let max_delta = |a: &ImageBuf, b: &ImageBuf| {
        assert_eq!(a.data.len(), b.data.len());
        a.data
            .iter()
            .zip(&b.data)
            .map(|(&a, &b)| (to_f32(a) - to_f32(b)).abs())
            .fold(0.0, f32::max)
    };
    // Cross a workgroup boundary at the end of the image and include the
    // >128 wavelength tail. NaN spectral densities exclude their whole row.
    for count in [81, 137] {
        let mut cd = vec![[0.13, 0.24, 0.33]; count];
        cd[16][1] = f64::NAN;
        let mut bd = vec![0.08; count];
        bd[count - 2] = f64::NAN;
        let illum: Vec<_> = (0..count).map(|i| 0.3 + i as f64 / count as f64).collect();
        let sensitivity = vec![[0.8, 0.43, 0.62]; count];
        let preflash = [0.001, 0.0, 0.025];
        let print_gpu =
            backend.print_spectral(&density, &cd, &bd, &illum, &sensitivity, 0.012, preflash);
        let print_cpu = cpu_backend::print_spectral_cpu(
            &density,
            &cd,
            &bd,
            &illum,
            &sensitivity,
            0.012,
            preflash,
        );
        let delta = max_delta(&print_gpu, &print_cpu);
        println!("FP32 print {count} wavelengths max_delta={delta:.9}");
        assert!(delta < 1e-5);
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let scan_gpu =
            backend.scan_spectral(&density, &cd, &bd, &illum, 15.0, &identity, &identity);
        let scan_cpu =
            cpu_backend::scan_spectral_cpu(&density, &cd, &bd, &illum, 15.0, &identity, &identity);
        let delta = max_delta(&scan_gpu, &scan_cpu);
        println!("FP32 scan {count} wavelengths max_delta={delta:.9}");
        assert!(delta < 1e-5);
    }

    let mut samples = density;
    samples
        .data
        .iter_mut()
        .for_each(|v| *v = from_f32(to_f32(*v).min(1.0)));
    for sigma in [0.2f32, 0.9, 4.5, 12.0] {
        let actual = backend.gaussian_blur_gpu(&samples, sigma);
        let radius = (3.0 * sigma).ceil() as i32;
        let sigma = f64::from(sigma);
        let kernel: Vec<_> = (-radius..=radius)
            .map(|d| (-f64::from(d * d) / (2.0 * sigma * sigma)).exp())
            .collect();
        let sum: f64 = kernel.iter().sum();
        let kernel: Vec<_> = kernel.iter().map(|w| (w / sum) as f32).collect();
        let pass = |input: &ImageBuf, horizontal| {
            let mut out = ImageBuf::new(input.width, input.height);
            for y in 0..input.height {
                for x in 0..input.width {
                    let mut rgb = [0.0; 3];
                    for (d, &weight) in (-radius..=radius).zip(&kernel) {
                        let (dx, dy) = if horizontal { (d, 0) } else { (0, d) };
                        let sx = (x as i32 + dx).clamp(0, input.width as i32 - 1) as u32;
                        let sy = (y as i32 + dy).clamp(0, input.height as i32 - 1) as u32;
                        for (sum, value) in rgb.iter_mut().zip(input.get(sx, sy)) {
                            *sum += weight * to_f32(value);
                        }
                    }
                    out.set(x, y, rgb.map(from_f32));
                }
            }
            out
        };
        let reference = pass(&pass(&samples, true), false);
        let delta = max_delta(&reference, &actual);
        println!("FP32 gaussian sigma={sigma:.2} max_delta={delta:.9}");
        assert!(delta < 1e-6);
    }
}

fn timed(
    backend: &WgpuBackend,
    pipe: &Pipeline,
    image: &ImageBuf,
    source: SourceIdentity,
    interactive_lut: bool,
) -> f64 {
    pipe.try_with_resident_color_params(image, |p, space| {
        assert!(p.halation.is_some() && p.dir_couplers.is_some() && p.grain.is_some());
        let start = Instant::now();
        backend
            .with_film_output_in_color_space(
                p,
                space,
                FilmRenderOptions {
                    source: Some(source),
                    interactive_lut,
                    ..Default::default()
                },
                None,
                |_, _, _| Ok(()),
            )
            .unwrap();
        start.elapsed().as_secs_f64() * 1000.0
    })
    .unwrap()
    .unwrap()
}

fn benchmarks(backend: &WgpuBackend) {
    for output_space in ["sRGB", "ACEScg"] {
        let mut pipe = pipeline(PORTRA, StockRoute::Paper, true, output_space);
        backend.configure_negative_cache(true);
        backend.configure_work_images(true);
        for (width, height) in [(1280, 853), (2560, 1707), (3840, 2560)] {
            let image = image(width, height);
            let source = SourceIdentity(
                u128::from(width) + if output_space == "ACEScg" { 100_000 } else { 0 },
            );
            timed(backend, &pipe, &image, source, true);
            let lut = backend.post_negative_lut_stats();
            let neg = backend.negative_cache_stats();
            let mut warm = [0.0; 3];
            for print in [0.94, 1.01, 1.08] {
                pipe.params.enlarger.print_exposure = print;
                warm[0] += timed(backend, &pipe, &image, source, false);
                warm[1] += timed(backend, &pipe, &image, source, true);
                warm[2] += timed(backend, &pipe, &image, source, true);
            }
            let after = backend.post_negative_lut_stats();
            assert_eq!(
                (after.bakes - lut.bakes, after.applies - lut.applies),
                (3, 6)
            );
            assert_eq!(backend.negative_cache_stats().hits - neg.hits, 9);
            assert_eq!(
                backend.work_image_bytes(),
                u64::from(width) * u64::from(height) * 12 * 5
            );
            let mut cold = [0.0; 2];
            for ev in [0.15, 0.25, 0.35] {
                for (i, interactive) in [false, true].into_iter().enumerate() {
                    pipe.params.camera.exposure_compensation_ev = ev;
                    backend.clear_negative_cache();
                    cold[i] += timed(backend, &pipe, &image, source, interactive);
                }
            }
            assert_eq!(backend.post_negative_lut_stats().bakes, after.bakes);
            assert_eq!(backend.negative_cache_stats().misses - neg.misses, 6);
            println!(
                "BENCH [{output_space}] {width}x{height} warm exact={:.3} rebake={:.3} hit={:.3} ms speedup={:.3}/{:.3}x; cold exact={:.3} lut={:.3} ms speedup={:.3}x",
                warm[0] / 3.0,
                warm[1] / 3.0,
                warm[2] / 3.0,
                warm[0] / warm[1],
                warm[0] / warm[2],
                cold[0] / 3.0,
                cold[1] / 3.0,
                cold[0] / cold[1],
            );
        }
    }
    let pipe = pipeline(PORTRA, StockRoute::Paper, true, "ACEScg");
    let gesture = image(1280, 853);
    let settled = image(2560, 1707);
    for slots in [1, 2] {
        backend.clear_negative_cache();
        backend.configure_negative_cache_slots(slots);
        let draw = |image: &ImageBuf| timed(backend, &pipe, image, SourceIdentity(1), true);
        draw(&gesture);
        draw(&settled);
        let before = backend.negative_cache_stats();
        let mut milliseconds = 0.0;
        for _ in 0..3 {
            milliseconds += draw(&gesture) + draw(&settled);
        }
        let after = backend.negative_cache_stats();
        let hits = after.hits - before.hits;
        assert_eq!(hits, if slots == 2 { 6 } else { 0 });
        println!(
            "SLOTS {slots} hits={hits}/6 round_trip={:.3} ms",
            milliseconds / 3.0
        );
    }
}

#[test]
#[ignore = "requires Vulkan GPU"]
fn interactive_lut_parity_and_benchmarks() {
    let backend = WgpuBackend::new().expect("a real Vulkan GPU is required");
    let info = backend.compute_device().0.adapter_info();
    assert_eq!(info.backend, wgpu::Backend::Vulkan, "{info:?}");
    assert_ne!(info.device_type, wgpu::DeviceType::Cpu, "{info:?}");
    println!("ADAPTER {info:?}");
    fp32_kernel_parity(&backend);
    let failures = parity(&backend);
    assert!(
        failures.is_empty(),
        "LUT parity failed:\n{}",
        failures.join("\n")
    );
    benchmarks(&backend);
}
