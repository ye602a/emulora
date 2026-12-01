//! Same-device, full-chain comparisons across independent output tile grids.
use std::path::Path;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use emulora_core::{
    border_135::{
        Border135, FilmGate, FilmImprint, GateFormat, LightLeak, RollAxis, ScanRegistration,
    },
    params::RuntimeParams,
    pipeline::Pipeline,
    profile::load_profile_by_name,
};
use emulora_gpu::{
    FilmRenderOptions, OutputRequestError, SourceIdentity,
    output::{OutputError, Rgb16Image},
    wgpu_backend::{GrainReference, TiledExportConfig, WgpuBackend},
};
use emulora_math::{colorspace::RgbColorSpace, image::ImageBuf, precision::from_f32};
use tracing::{Event, Metadata, Subscriber, span};

fn backend() -> Option<WgpuBackend> {
    let backend = WgpuBackend::new();
    if backend.is_none() {
        assert!(
            std::env::var_os("EMULORA_REQUIRE_GPU").is_none(),
            "Vulkan GPU required"
        );
        eprintln!("SKIP: no Vulkan device");
    }
    backend
}

fn fixture(width: u32, height: u32) -> ImageBuf {
    let mut image = ImageBuf::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let v = if x < width / 2 && y < height / 2 {
                0.22
            } else if x.abs_diff(y + 37) < 3 {
                0.86
            } else if x > width - 14 {
                if (x + y).is_multiple_of(2) { 0.8 } else { 0.02 }
            } else {
                0.04 + 0.8 * (x + y) as f32 / (width + height) as f32
            };
            image.set(x, y, [v, v * 0.71, v * 0.46].map(from_f32));
        }
    }
    image.set(width - 29, height / 3 + 11, [9.0, 5.0, 3.0].map(from_f32));
    image.set(width / 2, height / 2, [0.0; 3].map(from_f32));
    image
}

fn pipeline(slide: bool, gate: GateFormat, axis: RollAxis, wide: bool) -> Pipeline {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let film = load_profile_by_name(
        &data,
        if slide {
            "kodak_ektachrome_100"
        } else {
            "kodak_portra_400"
        },
    )
    .unwrap();
    let paper = load_profile_by_name(&data, "kodak_portra_endura").unwrap();
    let mut p = RuntimeParams::default();
    p.io.scan_film = slide;
    p.io.output_color_space = "Display P3".into();
    p.camera.auto_exposure = true;
    p.camera.lens_blur_um = 55.0;
    p.camera.diffusion_filter.active = true;
    p.camera.diffusion_filter.spatial_scale = if wide { 4.0 } else { 0.38 };
    p.enlarger.diffusion_filter.active = !slide;
    p.enlarger.diffusion_filter.spatial_scale = if wide { 2.0 } else { 0.25 };
    p.film_render.halation.active = true;
    p.film_render.halation.boost_ev = 1.2;
    p.film_render.dir_couplers.active = true;
    p.film_render.grain.active = true;
    p.film_render.grain.gpu_multilayer = true;
    p.film_render.grain.blur_dye_clouds_um = if wide { 120.0 } else { 0.8 };
    p.film_render.grain.blur = if wide { 64.0 } else { 0.7 };
    p.film_render.grain.micro_structure = if wide {
        [340.0, 8000.0]
    } else {
        [50.0, 6500.0]
    };
    p.film_render.grain.output_sampling = Some(if wide { [1.0, 0.74] } else { [1.25, 0.86] });
    p.film_render.glare.active = true;
    p.print_render.glare.active = true;
    p.scanner.lens_blur = 1.2;
    p.scanner.unsharp_mask = [0.8, 0.5];
    p.border_135 = Some(Border135 {
        gate: Some(FilmGate { format: gate, axis }),
        registration: ScanRegistration {
            offset_px: [3, -2],
            rotation_centi_degrees: 225,
        },
        overscan: [31, 47, 25, 44],
        edge_exposure_centi_ev: Some(-129),
        light_leak: Some(LightLeak {
            center_tenth_mm: [-110, 85],
            sigma_tenth_mm: [34, 15],
            exposure_milli: [30, 50, 70],
        }),
        imprint: Some(FilmImprint {
            text: "FRAME 17".to_string().try_into().unwrap(),
            origin_tenth_mm: [-80, -147],
            height_tenth_mm: 24,
            exposure_milli: [85, 50, 20],
        }),
    });
    Pipeline::new_with_spectral(film, paper, p, &data).unwrap()
}

fn render(
    gpu: &WgpuBackend,
    pipeline: &Pipeline,
    photo: &ImageBuf,
    options: FilmRenderOptions<'_>,
) -> Result<Rgb16Image, OutputRequestError> {
    pipeline
        .try_with_resident_color_params(photo, |prepared, space| {
            assert_eq!(space, RgbColorSpace::DisplayP3);
            assert!(prepared.dir_couplers.is_some());
            assert!(prepared.grain.as_ref().unwrap().layers.is_some());
            gpu.run_film_chain_rgb16_in_color_space(prepared, space, options, None)
        })?
        .expect("spectral GPU route")
}

fn configure(gpu: &mut WgpuBackend, tiled: bool, side: u32) {
    gpu.configure_tiled_export(TiledExportConfig {
        soft_plane_limit_bytes: if tiled { 64 * 1024 } else { u64::MAX },
        max_core_side: side,
    });
}

fn compare(resident: &Rgb16Image, tiled: &Rgb16Image, side: u32) {
    assert_eq!(
        (tiled.width, tiled.height),
        (resident.width, resident.height)
    );
    let mut max_error = 0;
    let mut seam_count = 0;
    let mut seam_squares = 0.0;
    let mut changed = 0;
    let mut max_location = [0, 0];
    let mut residuals = [0.0; 2];
    let mut counts = [0; 2];
    for (pixel, (a, b)) in resident
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .zip(tiled.data.as_chunks::<3>().0)
        .enumerate()
    {
        let [x, y] = [pixel as u32 % resident.width, pixel as u32 / resident.width];
        let near_seam = |coord: u32, end: u32| {
            let boundary = coord / side * side;
            (boundary > 0 && coord - boundary < 16)
                || (boundary + side < end && boundary + side - coord <= 16)
        };
        let on_seam = near_seam(x, resident.width) || near_seam(y, resident.height);
        for (&lhs, &rhs) in a.iter().zip(b) {
            let error = lhs.abs_diff(rhs);
            changed += usize::from(error > 0);
            if error > max_error {
                max_error = error;
                max_location = [x, y];
            }
            let residual = f64::from(rhs) - f64::from(lhs);
            if on_seam {
                seam_count += 1;
                seam_squares += residual * residual;
            }
            if x.abs_diff(side) <= 16 && y < side / 2 {
                let which = usize::from(x >= side);
                residuals[which] += residual;
                counts[which] += 1;
            }
        }
    }
    let rms = (seam_squares / f64::from(seam_count)).sqrt();
    let step = (residuals[0] / f64::from(counts[0]) - residuals[1] / f64::from(counts[1])).abs();
    println!(
        "{}x{}, core {side}, changed channels {changed}, max {max_error} at {max_location:?}, seam RMS {rms:.5}, flat seam step {step:.5}",
        tiled.width, tiled.height
    );
    assert!(seam_count > 0 && counts.iter().all(|&n| n > 0));
    assert!(max_error <= 1 && rms <= 0.10 && step <= 0.05);
}

#[test]
fn paper_and_slide_match_with_finite_halos_and_exact_wide_iir() {
    let Some(mut gpu) = backend() else { return };
    let (device, _) = gpu.compute_device();
    println!("Vulkan adapter: {}", device.adapter_info().name);
    let photo = fixture(419, 301);
    for (slide, gate, axis, wide) in [
        (false, GateFormat::FullFrame36, RollAxis::Horizontal, false),
        (true, GateFormat::HalfFrame17, RollAxis::Vertical, true),
        (false, GateFormat::Xpan65, RollAxis::Horizontal, true),
        (
            true,
            GateFormat::Roll120 {
                along_tenth_mm: 560,
                across_tenth_mm: 420,
            },
            RollAxis::Vertical,
            false,
        ),
    ] {
        gpu.configure_grain_reference(Some(GrainReference::new(
            [0.997, -0.034, 0.3, 0.034, 0.997, -0.2],
            [photo.width, photo.height],
            photo.width,
        )));
        println!("slide={slide}, gate={gate:?}, wide={wide}");
        let recipe = pipeline(slide, gate, axis, wide);
        if wide {
            recipe
                .try_with_resident_color_params(&photo, |prepared, _| {
                    assert_eq!(prepared.grain.as_ref().unwrap().grain_blur, 64.0);
                    assert!(prepared.diffusion.as_ref().unwrap().d > 1);
                    if !slide {
                        assert!(prepared.enlarger_diffusion.as_ref().unwrap().d > 1);
                    }
                })
                .unwrap()
                .unwrap();
        }
        configure(&mut gpu, false, 1024);
        let reference = render(&gpu, &recipe, &photo, Default::default()).unwrap();
        for side in [83, 137] {
            configure(&mut gpu, true, side);
            let actual = render(&gpu, &recipe, &photo, Default::default()).unwrap();
            compare(&reference, &actual, side);
        }
    }
}

#[derive(Default)]
struct TileProgress {
    completed: AtomicUsize,
    cancel: AtomicBool,
}

struct CancelAfterFirstTile {
    progress: Arc<TileProgress>,
    thread: std::thread::ThreadId,
}

impl Subscriber for CancelAfterFirstTile {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.target() == "emulora_gpu::tiled_export::output_core"
    }

    fn max_level_hint(&self) -> Option<tracing::metadata::LevelFilter> {
        Some(tracing::metadata::LevelFilter::DEBUG)
    }

    fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
        span::Id::from_u64(1)
    }
    fn record(&self, _: &span::Id, _: &span::Record<'_>) {}
    fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}
    fn enter(&self, _: &span::Id) {}
    fn exit(&self, _: &span::Id) {}

    fn event(&self, event: &Event<'_>) {
        if self.enabled(event.metadata()) && std::thread::current().id() == self.thread {
            self.progress.completed.fetch_add(1, Ordering::Relaxed);
            self.progress.cancel.store(true, Ordering::Release);
        }
    }
}

#[test]
fn tiled_export_bypasses_existing_negative_and_cancels_between_cores() {
    let Some(mut gpu) = backend() else { return };
    let photo = fixture(293, 217);
    let recipe = pipeline(false, GateFormat::FullFrame36, RollAxis::Horizontal, false);
    let options = FilmRenderOptions {
        source: Some(SourceIdentity(123)),
        ..Default::default()
    };
    gpu.configure_negative_cache(true);
    configure(&mut gpu, false, 1024);
    let resident = render(&gpu, &recipe, &photo, options).unwrap();
    let before = gpu.negative_cache_stats();
    assert_eq!(before.stores, 1);
    assert!(before.resident_bytes > 0);

    configure(&mut gpu, true, 91);
    let tiled = render(&gpu, &recipe, &photo, options).unwrap();
    compare(&resident, &tiled, 91);
    let cold = FilmRenderOptions {
        source: Some(SourceIdentity(124)),
        ..options
    };
    render(&gpu, &recipe, &photo, cold).unwrap();
    assert_eq!(gpu.negative_cache_stats(), before);

    let progress = Arc::new(TileProgress::default());
    tracing::subscriber::set_global_default(CancelAfterFirstTile {
        progress: progress.clone(),
        thread: std::thread::current().id(),
    })
    .unwrap();
    let result = render(
        &gpu,
        &recipe,
        &photo,
        FilmRenderOptions {
            cancellation: Some(&progress.cancel),
            ..options
        },
    );
    assert!(
        matches!(
            result,
            Err(OutputRequestError::Render(OutputError::Cancelled))
        ),
        "completed {} output cores and returned {:?}",
        progress.completed.load(Ordering::Acquire),
        result.as_ref().map(|frame| [frame.width, frame.height])
    );
    assert_eq!(progress.completed.load(Ordering::Acquire), 1);
    assert_eq!(gpu.negative_cache_stats(), before);

    configure(&mut gpu, false, 1024);
    let cached = render(&gpu, &recipe, &photo, options).unwrap();
    assert_eq!(resident.data, cached.data);
    let recovered = gpu.negative_cache_stats();
    assert_eq!(recovered.hits, before.hits + 1);
    assert_eq!(recovered.stores, before.stores);
}
