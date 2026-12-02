//! Cross-device-friendly observations captured from the v0.3.0 render routes.
use std::path::Path;

use emulora_core::{
    border_135::{Border135, FilmGate, GateFormat, RollAxis},
    params::{PaperGrade, RuntimeParams},
    pipeline::Pipeline,
    profile::load_profile_by_name,
};
use emulora_gpu::wgpu_backend::{GrainReference, TiledExportConfig, WgpuBackend};
use emulora_math::{image::ImageBuf, precision::from_f32};
use serde::{Deserialize, Serialize};
#[cfg(feature = "precision-f64")]
use {
    emulora_core::{
        color_reference::ColorReference,
        stages::{filming, printing},
    },
    emulora_gpu::cpu_backend::CpuBackend,
    emulora_math::{precision::to_f64, spectral::ILLUMINANT_D65},
};

#[derive(Debug, Serialize, Deserialize)]
struct Observation {
    route: String,
    size: [u32; 2],
    // Min, max and mean, followed by spatially distributed RGB samples.
    statistics: Vec<f64>,
}

fn observe(route: &str, size: [u32; 2], data: impl Iterator<Item = f64>) -> Observation {
    let values: Vec<_> = data.collect();
    assert_eq!(values.len(), (size[0] * size[1] * 3) as usize);
    assert!(values.iter().all(|v| v.is_finite()));
    let mut statistics = Vec::new();
    for channel in 0..3 {
        let samples = values.iter().skip(channel).step_by(3).copied();
        statistics.extend([
            samples.clone().fold(f64::INFINITY, f64::min),
            samples.clone().fold(f64::NEG_INFINITY, f64::max),
            samples.sum::<f64>() / (values.len() / 3) as f64,
        ]);
    }
    for i in 0..11 {
        let pixel = (values.len() / 3 - 1) * i / 10;
        statistics.extend_from_slice(&values[pixel * 3..pixel * 3 + 3]);
    }
    Observation {
        route: route.into(),
        size,
        statistics,
    }
}

#[cfg(feature = "precision-f64")]
fn float(route: &str, image: &ImageBuf) -> Observation {
    observe(
        route,
        [image.width, image.height],
        image.data.iter().copied().map(to_f64),
    )
}

fn fixture() -> ImageBuf {
    let mut photo = ImageBuf::new(73, 51);
    for y in 0..photo.height {
        for x in 0..photo.width {
            let p = ((x * 17 + y * 59 + x * y) % 241) as f32 / 254.0 + 0.02;
            photo.set(x, y, [p * 0.31, p * 0.82, p * 0.63].map(from_f32));
        }
    }
    photo.set(36, 16, [4., 3., 2.].map(from_f32));
    photo
}

fn pipeline(gray: bool, gate: Option<GateFormat>, wide: bool) -> Pipeline {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let (film, paper) = if gray {
        ("kodak_tri_x_400", "ilford_multigrade_iv_rc")
    } else {
        ("kodak_portra_400", "kodak_portra_endura")
    };
    let mut params = RuntimeParams::default();
    params.camera.auto_exposure = false;
    params.film_render.halation.active = false;
    params.film_render.dir_couplers.active = false;
    params.film_render.glare.active = false;
    params.print_render.glare.active = false;
    params.scanner.unsharp_mask = [0.0; 2];
    params.io.output_color_space = "Display P3".into();
    params.film_render.grain.active = true;
    params.film_render.grain.gpu_multilayer = true;
    params.film_render.grain.blur_dye_clouds_um = if wide { 120.0 } else { 0.0 };
    params.film_render.grain.blur = if wide { 64.0 } else { 0.7 };
    params.film_render.grain.micro_structure = if wide { [340.0, 30000.0] } else { [0.0; 2] };
    if gray {
        params.print_render.paper_grade = Some(PaperGrade::Two);
    }
    params.border_135 = gate.map(|format| Border135 {
        gate: Some(FilmGate {
            format,
            axis: RollAxis::Horizontal,
        }),
        overscan: [5, 7, 6, 9],
        edge_exposure_centi_ev: Some(-110),
        ..Default::default()
    });
    Pipeline::new_with_spectral(
        load_profile_by_name(&data, film).unwrap(),
        load_profile_by_name(&data, paper).unwrap(),
        params,
        &data,
    )
    .unwrap()
}

fn golden(path: &str, actual: &[Observation], serialized: &str, tolerance: f64) {
    // Capture is explicit so ordinary tests cannot rewrite expected evidence.
    if let Some(root) = std::env::var_os("EMULORA_V03_CAPTURE_DIR") {
        let path = Path::new(&root).join(path);
        std::fs::write(path, serde_json::to_string_pretty(actual).unwrap() + "\n").unwrap();
        return;
    }
    let expected: Vec<Observation> = serde_json::from_str(serialized).unwrap();
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(expected) {
        assert_eq!(got.route, want.route);
        assert_eq!(got.size, want.size);
        assert_eq!(got.statistics.len(), want.statistics.len());
        for (i, (&a, b)) in got.statistics.iter().zip(want.statistics).enumerate() {
            assert!(
                (a - b).abs() <= tolerance,
                "{} statistic {i}: {a} versus {b}",
                got.route
            );
        }
    }
}

#[cfg(feature = "precision-f64")]
#[test]
fn v03_cpu_f64_exposure_density_and_print() {
    println!("backend_id=cpu-f64 route=whole");
    let photo = fixture();
    let cpu = CpuBackend;
    let mut rows = Vec::new();
    for (name, gray, wide) in [("portra-wide", false, true), ("trix-grade2", true, false)] {
        let p = pipeline(gray, None, wide);
        let color = ColorReference::compute(
            &p.film,
            &p.print,
            &p.params,
            p.print_illuminant_slice(),
            p.print_exposure_factor(),
        );
        let log_h = filming::expose(
            &photo,
            &p.film,
            &p.params,
            &cpu,
            p.tc_lut(),
            None,
            &ILLUMINANT_D65,
            color.filming_exposure_correction,
        );
        let density = filming::develop(&log_h, &p.film, &p.params, &cpu);
        let paper_h = printing::expose_calibrated(
            &density,
            &p.film,
            &p.print,
            &p.params,
            &cpu,
            p.print_illuminant_slice(),
            p.print_exposure_factor(),
            p.preflash_raw(),
            color.printing_exposure_correction,
        );
        let rgb = p.try_process_borrowed(&photo, &cpu).unwrap();
        for (stage, image) in [
            ("film-log-h", &log_h),
            ("film-density", &density),
            ("paper-log-h", &paper_h),
            ("display-p3", &rgb),
        ] {
            rows.push(float(&format!("{name}/{stage}"), image));
        }
    }
    golden(
        "cpu-f64.json",
        &rows,
        include_str!("fixtures/v03/cpu-f64.json"),
        0.00005,
    );
}

// Future host-adapter probes use the same report after reading actual pixels.
#[derive(Serialize)]
struct BackendProbe<'a> {
    backend_id: &'a str,
    status: &'a str,
    adapter: Option<&'a str>,
    readback_rgb16: Option<[u16; 3]>,
}

impl BackendProbe<'_> {
    fn emit(&self) {
        println!("{}", serde_json::to_string(self).unwrap());
    }
}

#[test]
fn v03_vulkan_whole_and_tiled_rgb16() {
    for backend_id in ["Dx12", "Metal"] {
        BackendProbe {
            backend_id,
            status: "unverified_on_this_host",
            adapter: None,
            readback_rgb16: None,
        }
        .emit();
    }
    let Some(mut gpu) = WgpuBackend::new() else {
        assert!(
            std::env::var_os("EMULORA_REQUIRE_GPU").is_none(),
            "Vulkan required"
        );
        eprintln!("SKIP: no Vulkan device");
        return;
    };
    let info = gpu.compute_device().0.adapter_info();
    assert_eq!(format!("{:?}", info.backend), "Vulkan");
    println!(
        "backend_id={:?} type={:?} adapter={} vendor={:#06x} device={:#06x} driver={} {}",
        info.backend,
        info.device_type,
        info.name,
        info.vendor,
        info.device,
        info.driver,
        info.driver_info
    );
    let photo = fixture();
    gpu.configure_grain_reference(Some(GrainReference::new(
        [0.997, -0.034, 0.3, 0.034, 0.997, -0.2],
        [photo.width, photo.height],
        photo.width,
    )));
    let gate_120 = GateFormat::Roll120 {
        along_tenth_mm: 560,
        across_tenth_mm: 420,
    };
    let mut rows = Vec::new();
    for (name, gray, gate, wide) in [
        (
            "portra-135-narrow",
            false,
            Some(GateFormat::FullFrame36),
            false,
        ),
        (
            "portra-135-wide",
            false,
            Some(GateFormat::FullFrame36),
            true,
        ),
        ("portra-120-wide", false, Some(gate_120), true),
        ("trix-grade2", true, None, false),
    ] {
        let p = pipeline(gray, gate, wide);
        let mut whole: Option<Vec<u16>> = None;
        for tiled in [false, true] {
            let route = if tiled { "tiled" } else { "whole" };
            gpu.configure_tiled_export(TiledExportConfig {
                soft_plane_limit_bytes: if tiled { 0 } else { u64::MAX },
                max_core_side: 37,
            });
            let image = p
                .try_with_resident_color_params(&photo, |prepared, space| {
                    if wide {
                        assert!(prepared.grain.as_ref().unwrap().grain_blur >= 3.0);
                    }
                    gpu.run_film_chain_rgb16_in_color_space(
                        prepared,
                        space,
                        Default::default(),
                        None,
                    )
                })
                .unwrap()
                .unwrap()
                .unwrap();
            if rows.is_empty() {
                BackendProbe {
                    backend_id: "Vulkan",
                    status: "verified",
                    adapter: Some(&info.name),
                    readback_rgb16: Some(image.data[..3].try_into().unwrap()),
                }
                .emit();
            }
            if let Some(expected) = whole.as_ref() {
                let max = image
                    .data
                    .iter()
                    .zip(expected)
                    .map(|(a, b): (&u16, &u16)| a.abs_diff(*b))
                    .max();
                assert!(max.unwrap() <= 1, "{name} {route}: maximum error {max:?}");
            } else {
                whole = Some(image.data.clone());
            }
            rows.push(observe(
                &format!("{name}/{route}/rgb16"),
                [image.width, image.height],
                image.data.iter().copied().map(f64::from),
            ));
        }
    }
    golden(
        "vulkan-rgb16.json",
        &rows,
        include_str!("fixtures/v03/vulkan-rgb16.json"),
        8.0,
    );
}

#[test]
fn a_host_can_still_exhaustively_match_legacy_output_error() {
    use emulora_gpu::OutputError::*;
    fn handling(error: emulora_gpu::OutputError) -> &'static str {
        match error {
            UnsupportedNegativeBleach
            | UnsupportedNegativeHue
            | SurfaceRequiresSpectral
            | PaperGradeRequiresSpectral
            | CameraFilterRequiresSpectral
            | UnsupportedFilmBorder
            | UnsupportedGrainIir => "unsupported",
            Cancelled => "cancelled",
            InvalidImageData
            | InvalidFilmBorder
            | EmptyDimensions
            | CropOutOfBounds
            | EnlargementUnsupported => "invalid",
            DeviceLimitExceeded
            | GpuFailure
            | ChannelCountOverflow
            | ReductionAccumulatorOverflow => "failed",
        }
    }
    assert_eq!(handling(DeviceLimitExceeded), "failed");
}
