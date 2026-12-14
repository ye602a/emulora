//! Same-device, full-chain comparisons across independent output tile grids.
use std::path::Path;
use std::sync::{
    Arc, Mutex,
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
use tracing::{
    Event, Metadata, Subscriber,
    field::{Field, Visit},
    span,
};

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
            true,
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
            let (actual, progress) = render_traced(&gpu, &recipe, &photo, Default::default(), None);
            let actual = actual.unwrap();
            compare(&reference, &actual, progress.check_readback(wide, &actual));
        }
    }
}

const OUTPUT_CORE: &str = "emulora_gpu::tiled_export::output_core";
const IIR_BATCH: &str = "emulora_gpu::tiled_export::iir_batch";
const READBACK: &str = "emulora_gpu::tiled_export::readback";

#[derive(Debug, Default)]
struct Readback {
    internal_bytes: Option<u64>,
    density_bytes: Option<u64>,
    output_bytes: Option<u64>,
    core_side: Option<u32>,
    wide: Option<bool>,
}

impl Visit for Readback {
    fn record_debug(&mut self, _: &Field, _: &dyn std::fmt::Debug) {}
    fn record_u64(&mut self, field: &Field, value: u64) {
        match field.name() {
            "internal_cpu_readback_bytes" => self.internal_bytes = Some(value),
            "internal_cpu_density_readback_bytes" => self.density_bytes = Some(value),
            "output_rgb16_bytes" => self.output_bytes = Some(value),
            "core_side" => self.core_side = Some(value.try_into().unwrap()),
            _ => {}
        }
    }
    fn record_bool(&mut self, field: &Field, value: bool) {
        if field.name() == "wide_iir_carry" {
            self.wide = Some(value);
        }
    }
}

#[derive(Default)]
struct TileProgress {
    completed: AtomicUsize,
    iir_batches: AtomicUsize,
    readback: Mutex<Option<Readback>>,
    cancel: AtomicBool,
}

impl TileProgress {
    fn check_readback(&self, wide: bool, image: &Rgb16Image) -> u32 {
        let locked = self.readback.lock().unwrap();
        let readback = locked
            .as_ref()
            .expect("forced tiled route emitted no readback record");
        let batches = self.iir_batches.load(Ordering::Relaxed);
        assert_eq!(readback.wide, Some(wide));
        assert_eq!(batches > 0, wide);
        assert_eq!(readback.density_bytes, Some(0));
        assert_eq!(readback.output_bytes, Some(image.data.len() as u64 * 2));
        println!(
            "route=tiled wide_iir_carry={wide} iir_batches={batches} internal_cpu_density_readback_bytes={} internal_cpu_readback_bytes={} output_rgb16_bytes={}",
            readback.density_bytes.unwrap(),
            readback.internal_bytes.unwrap(),
            readback.output_bytes.unwrap(),
        );
        readback.core_side.unwrap()
    }
}

struct TileObserver {
    progress: Arc<TileProgress>,
    cancel_at: Option<&'static str>,
}

impl Subscriber for TileObserver {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        matches!(metadata.target(), OUTPUT_CORE | IIR_BATCH | READBACK)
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
        let target = event.metadata().target();
        match target {
            OUTPUT_CORE => {
                self.progress.completed.fetch_add(1, Ordering::Relaxed);
            }
            IIR_BATCH => {
                self.progress.iir_batches.fetch_add(1, Ordering::Relaxed);
            }
            READBACK => {
                let mut readback = Readback::default();
                event.record(&mut readback);
                let mut previous = self.progress.readback.lock().unwrap();
                assert!(previous.replace(readback).is_none());
            }
            _ => {}
        }
        if self.cancel_at == Some(target) {
            self.progress.cancel.store(true, Ordering::Release);
        }
    }
}

fn render_traced(
    gpu: &WgpuBackend,
    recipe: &Pipeline,
    photo: &ImageBuf,
    options: FilmRenderOptions<'_>,
    cancel_at: Option<&'static str>,
) -> (Result<Rgb16Image, OutputRequestError>, Arc<TileProgress>) {
    let progress = Arc::new(TileProgress::default());
    let result = tracing::subscriber::with_default(
        TileObserver {
            progress: progress.clone(),
            cancel_at,
        },
        || {
            render(
                gpu,
                recipe,
                photo,
                FilmRenderOptions {
                    cancellation: cancel_at.map(|_| &progress.cancel).or(options.cancellation),
                    ..options
                },
            )
        },
    );
    (result, progress)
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

    let (result, progress) = render_traced(&gpu, &recipe, &photo, options, Some(OUTPUT_CORE));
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

#[test]
fn wide_iir_cancellation_discards_pages_and_same_device_recovers() {
    let Some(mut gpu) = backend() else { return };
    let photo = fixture(214, 171);
    let recipe = pipeline(false, GateFormat::FullFrame36, RollAxis::Horizontal, true);
    let options = FilmRenderOptions::default();
    configure(&mut gpu, false, 1024);
    let whole = render(&gpu, &recipe, &photo, options).unwrap();
    configure(&mut gpu, true, 71);
    let (aborted, progress) = render_traced(&gpu, &recipe, &photo, options, Some(IIR_BATCH));
    assert!(matches!(
        aborted,
        Err(OutputRequestError::Render(OutputError::Cancelled))
    ));
    assert_eq!(progress.iir_batches.load(Ordering::Acquire), 1);
    assert_eq!(progress.completed.load(Ordering::Acquire), 0);
    assert!(progress.readback.lock().unwrap().is_none());
    let (done, progress) = render_traced(&gpu, &recipe, &photo, options, None);
    let done = done.unwrap();
    compare(&whole, &done, progress.check_readback(true, &done));
}

#[test]
#[ignore = "12 MP hardware qualification; run explicitly on Vulkan"]
fn wide_iir_12mp_has_no_density_readback() {
    let mut gpu = backend().expect("explicit hardware qualification requires Vulkan");
    let info = gpu.compute_device().0.adapter_info();
    println!(
        "Vulkan adapter: {} ({:?}), driver {} {}",
        info.name, info.device_type, info.driver, info.driver_info
    );
    let photo = fixture(4001, 2999);
    let mut recipe = pipeline(false, GateFormat::FullFrame36, RollAxis::Horizontal, true);
    // This fixture isolates wide multilayer grain on a 12 MP output canvas.
    recipe.params.border_135 = None;
    recipe.params.camera.diffusion_filter.active = false;
    recipe.params.enlarger.diffusion_filter.active = false;
    recipe.params.film_render.halation.active = false;
    configure(&mut gpu, false, 1024);
    let t = std::time::Instant::now();
    let reference = render(&gpu, &recipe, &photo, Default::default()).unwrap();
    println!("route=whole elapsed_ms={}", t.elapsed().as_millis());
    configure(&mut gpu, true, 768);
    let t = std::time::Instant::now();
    let (actual, progress) = render_traced(&gpu, &recipe, &photo, Default::default(), None);
    println!("route=tiled elapsed_ms={}", t.elapsed().as_millis());
    let actual = actual.unwrap();
    compare(&reference, &actual, progress.check_readback(true, &actual));
}

fn wide_halation_fixture(photo: &ImageBuf) -> Pipeline {
    let mut recipe = pipeline(false, GateFormat::FullFrame36, RollAxis::Horizontal, false);
    let p = &mut recipe.params;
    p.border_135 = None;
    p.camera.auto_exposure = false;
    p.camera.diffusion_filter.active = false;
    p.enlarger.diffusion_filter.active = false;
    p.film_render.dir_couplers.active = false;
    p.film_render.grain.active = false;
    p.film_render.glare.active = false;
    p.print_render.glare.active = false;
    p.scanner.lens_blur = 0.0;
    p.scanner.unsharp_mask = [0.0; 2];
    let pitch = emulora_core::stages::filming::pixel_size_um(
        p.camera.film_format_mm,
        photo.width,
        photo.height,
    );
    let h = &mut p.film_render.halation;
    h.active = true;
    h.boost_ev = 0.0;
    h.halation_first_sigma_um = [52.0 * f64::from(pitch); 3];
    h.halation_spatial_scale = 1.0;
    h.halation_strength = [0.07, 0.025, 0.005];
    h.halation_n_bounces = 2;
    h.halation_bounce_decay = 0.5;
    recipe
}

fn selected_halo(gpu: &WgpuBackend, p: &Pipeline, source: &ImageBuf) -> Option<u32> {
    p.try_with_resident_color_params(source, |p, _| gpu.shared_halation_stride(p))
        .unwrap()
        .unwrap()
}

fn render_halation(
    gpu: &WgpuBackend,
    recipe: &Pipeline,
    source: &ImageBuf,
) -> Result<(Rgb16Image, emulora_gpu::wgpu_backend::Rgb16Execution), OutputRequestError> {
    recipe
        .try_with_resident_color_params(source, |p, space| {
            gpu.run_film_chain_rgb16_reported(p, space, Default::default(), None)
        })?
        .expect("spectral halo fixture")
}

#[test]
fn shared_halation_uses_one_phase_across_odd_tiles_and_keeps_small_aprons() {
    let Some(mut gpu) = backend() else { return };
    let source = fixture(467, 359);
    let recipe = wide_halation_fixture(&source);
    gpu.configure_shared_halation(true);
    configure(&mut gpu, false, 127);
    assert_eq!(selected_halo(&gpu, &recipe, &source), Some(4));
    let mut narrow = recipe.clone();
    narrow.params.film_render.halation.halation_first_sigma_um = [65.0; 3];
    assert_eq!(selected_halo(&gpu, &narrow, &source), None);
    let (whole, whole_report) = render_halation(&gpu, &recipe, &source).unwrap();
    assert!(!whole_report.tiled);
    for side in [83, 127] {
        configure(&mut gpu, true, side);
        let (tiles, report) = render_halation(&gpu, &recipe, &source).unwrap();
        assert!(report.tiled);
        assert_eq!(report.internal_cpu_readback_bytes, 0);
        compare(&whole, &tiles, side);
    }
}

#[test]
#[ignore = "12 and 24 MP real Vulkan cost gate; run explicitly"]
fn shared_halation_12_and_24_mp_cost_and_seams() {
    use std::time::{Duration, Instant};

    for [w, h] in [[4001, 2999], [6001, 3999]] {
        let source = fixture(w, h);
        let recipe = wide_halation_fixture(&source);
        let mut gpu = WgpuBackend::new().expect("Vulkan hardware required");
        let info = gpu.compute_device().0.adapter_info();
        println!("{w}x{h} adapter={info:?}");
        assert_eq!(info.device_type, emulora_gpu::wgpu::DeviceType::DiscreteGpu);
        let mut stats = Vec::new();
        let mut outputs = Vec::new();
        for shared in [false, true] {
            configure(&mut gpu, true, 768);
            gpu.configure_shared_halation(shared);
            let stride = selected_halo(&gpu, &recipe, &source);
            assert_eq!(stride, shared.then_some(4));
            drop(render_halation(&gpu, &recipe, &source).unwrap().0);
            let device = gpu.compute_device().0;
            let poll_peak = || {
                device
                    .generate_allocator_report()
                    .expect("Vulkan allocator report")
            };
            let start_report = poll_peak();
            let stop = AtomicBool::new(false);
            let (last, times, peak) = std::thread::scope(|scope| {
                let sampler = scope.spawn(|| {
                    let mut peak = [0u64; 2];
                    while !stop.load(Ordering::Acquire) {
                        let current = poll_peak();
                        peak[0] = peak[0].max(current.total_allocated_bytes);
                        peak[1] = peak[1].max(current.total_reserved_bytes);
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    peak
                });
                let mut last = None;
                let mut times = Vec::new();
                let result = (0..3).try_for_each(|_| {
                    drop(last.take());
                    let start = Instant::now();
                    last = Some(render_halation(&gpu, &recipe, &source)?.0);
                    times.push(start.elapsed().as_secs_f64() * 1000.0);
                    Ok::<(), OutputRequestError>(())
                });
                stop.store(true, Ordering::Release);
                let peak = sampler.join().unwrap();
                result.unwrap();
                (last.unwrap(), times, peak)
            });
            let mut sorted = times;
            sorted.sort_by(f64::total_cmp);
            println!(
                "{w}x{h} shared={shared} stride={stride:?} samples_ms={sorted:.2?} p50_ms={:.2} peak_live_bytes={} peak_reserved_bytes={} baseline_live_bytes={}",
                sorted[1], peak[0], peak[1], start_report.total_allocated_bytes
            );
            stats.push((sorted[1], peak[0]));
            outputs.push(last);
        }
        let tiled = outputs.pop().unwrap();
        let apron = outputs.pop().unwrap();
        let (max, squares) =
            apron
                .data
                .iter()
                .zip(&tiled.data)
                .fold((0, 0.0), |(max, squares), (a, b)| {
                    let d = a.abs_diff(*b);
                    (max.max(d), squares + f64::from(d).powi(2))
                });
        println!(
            "{w}x{h} apron/shared model delta RGB16_max={max} RMSE={:.7}",
            (squares / tiled.data.len() as f64).sqrt()
        );
        drop(apron);
        let progress = Arc::new(TileProgress::default());
        let (sample, _) = tracing::subscriber::with_default(
            TileObserver {
                progress: Arc::clone(&progress),
                cancel_at: None,
            },
            || render_halation(&gpu, &recipe, &source).unwrap(),
        );
        let side = progress.check_readback(false, &sample);
        assert_eq!(sample, tiled);
        drop(sample);
        configure(&mut gpu, false, 768);
        let start = Instant::now();
        let whole = render_halation(&gpu, &recipe, &source).unwrap().0;
        println!(
            "{w}x{h} shared_whole_ms={:.2}",
            start.elapsed().as_secs_f64() * 1000.0
        );
        compare(&whole, &tiled, side);
        // P2 is a 24+ MP product cost gate. At 12 MP retain the timing
        // control and require a live-memory win; the measured time can trade
        // off against memory because the shared prepass has a fixed cost.
        if w == 6001 {
            assert!(
                stats[1].0 < stats[0].0,
                "24 MP elapsed time regression: {stats:?}"
            );
        } else {
            assert!(
                stats[1].1 < stats[0].1,
                "12 MP live-peak regression: {stats:?}"
            );
        }
        // A speed win may trade memory, but a >20% live peak increase fails the gate.
        assert!(
            stats[1].1 <= stats[0].1 + stats[0].1 / 5,
            "GPU live peak regression: {stats:?}"
        );
    }
}

#[test]
fn resident_roi_consumes_only_intersecting_cores_without_intermediate_readbacks() {
    use emulora_gpu::DisplayRegion;

    let Some(mut gpu) = backend() else { return };
    configure(&mut gpu, true, 137);
    let photo = fixture(627, 463);
    for scan_film in [false, true] {
        let mut pipeline = pipeline(
            scan_film,
            GateFormat::FullFrame36,
            RollAxis::Horizontal,
            true,
        );
        pipeline.params.border_135 = None;
        // Wide IIR with a bounded ROI apron, plus narrow dye-cloud FIR.
        pipeline.params.film_render.grain.blur = 4.25;
        pipeline.params.film_render.grain.blur_dye_clouds_um = 12.0;
        pipeline.params.film_render.grain.micro_structure = [0.0, 0.0];
        let crop = [131, 129, 227, 177];
        let display = DisplayRegion {
            crop,
            width: 89,
            height: 73,
        };
        let [x, y, width, height] = crop;
        let options = FilmRenderOptions::default();
        pipeline
            .try_with_resident_color_params(&photo, |params, space| {
                let mut pixels = 0;
                let stats = gpu
                    .with_tiled_film_output(
                        params,
                        space,
                        options,
                        Some(display),
                        |_, _, output, core| {
                            let [gx, gy] = core.canvas_origin;
                            let [lx, ly] = core.local_origin;
                            let [w, h] = core.size;
                            assert!(
                                gx >= x && gy >= y && gx + w <= x + width && gy + h <= y + height
                            );
                            assert!(lx + w <= output.width && ly + h <= output.height);
                            pixels += w * h;
                            Ok(())
                        },
                    )
                    .unwrap();
                let covered = |origin: u32, extent: u32| {
                    (origin + extent).div_ceil(stats.core_side) - origin / stats.core_side
                };
                assert_eq!(
                    stats.output_tiles,
                    u64::from(covered(x, width) * covered(y, height))
                );
                assert_eq!(pixels, width * height);
                assert!(stats.wide_iir_carry);
                assert_eq!(stats.peak_output_readback_bytes, 0);
                assert_eq!(stats.internal_cpu_readback_bytes, 0);
                assert_eq!(stats.internal_cpu_density_readback_bytes, 0);
                let expected = gpu
                    .run_film_chain_region_in_color_space(
                        params,
                        space,
                        options,
                        Some(DisplayRegion {
                            crop,
                            width,
                            height,
                        }),
                    )
                    .unwrap();
                // Explicit test readback reuses the same tiled scheduler and reads only its cores.
                let (actual, _) = gpu
                    .render_tiled_f32_crop(params, space, options, Some(crop))
                    .unwrap();
                let worst = actual
                    .data
                    .iter()
                    .zip(&expected.data)
                    .map(|(a, b)| emulora_math::precision::to_f32((a - b).abs()))
                    .fold(0., f32::max);
                eprintln!(
                    "Vulkan ROI scan_film={scan_film}, {} cores, max FP32 error {worst}",
                    stats.output_tiles
                );
                assert!(worst <= 2.0 / 65535., "ROI FP32 error {worst}");
            })
            .unwrap()
            .expect("spectral GPU route");
    }
}

#[test]
#[ignore = "hardware Vulkan, resident input and post-render validation readback"]
fn resident_rgb_matches_host_across_splits_crop_and_border() {
    use emulora_gpu::{
        DisplayRegion, ResidentRgbSource, SceneInput,
        wgpu::{self, util::DeviceExt},
    };
    use emulora_math::precision::to_f32;

    let mut gpu = WgpuBackend::new().expect("hardware Vulkan required");
    configure(&mut gpu, true, 73);
    let (device, _) = gpu.compute_device();
    let info = device.adapter_info();
    eprintln!("{} {:?} {:?}", info.name, info.backend, info.device_type);
    assert_eq!(info.backend, wgpu::Backend::Vulkan);
    assert!(matches!(
        info.device_type,
        wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
    ));
    let photo = fixture(217, 151);
    let bytes: Vec<_> = photo
        .data
        .iter()
        .flat_map(|&x| to_f32(x).to_ne_bytes())
        .collect();
    let mut film = pipeline(false, GateFormat::FullFrame36, RollAxis::Horizontal, false);
    let border = film.params.border_135;
    for chunk in [bytes.len(), 101 * 12] {
        let buffers = bytes
            .chunks(chunk)
            .map(|contents| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("RGB32F test scene"),
                    contents,
                    usage: wgpu::BufferUsages::COPY_SRC,
                })
            })
            .collect();
        let source = ResidentRgbSource::new([photo.width, photo.height], buffers).unwrap();
        let scene = SceneInput::Resident(&source);
        film.params.camera.auto_exposure = true;
        assert_eq!(
            film.try_with_scene_color_params(scene, |_, _| panic!("metered GPU input")),
            Err(OutputRequestError::ResidentAutoExposure)
        );
        film.params.camera.auto_exposure = false;
        for bordered in [false, true] {
            film.params.border_135 = if bordered { border } else { None };
            // Odd offsets and extents cut through the first and last tile.
            let [x, y, width, height] = if bordered {
                [7, 11, 259, 219]
            } else {
                [5, 9, 201, 131]
            };
            let region = DisplayRegion {
                crop: [x, y, width, height],
                width,
                height,
            };
            for tiled in [false, true] {
                let expected = film
                    .try_with_resident_color_params(&photo, |p, space| {
                        if tiled {
                            gpu.render_tiled_f32_crop(
                                p,
                                space,
                                Default::default(),
                                Some(region.crop),
                            )
                            .unwrap()
                            .0
                        } else {
                            gpu.run_film_chain_region_in_color_space(
                                p,
                                space,
                                Default::default(),
                                Some(region),
                            )
                            .unwrap()
                        }
                    })
                    .unwrap()
                    .unwrap();
                let before = gpu.film_readback_bytes();
                assert!(before > 0, "host readback must exercise the counter");
                let result = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("test-owned output"),
                    size: u64::from(width * height) * 12,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                film.try_with_scene_color_params(scene, |p, space| {
                    if tiled {
                        let stats = gpu
                            .with_tiled_film_output(
                                p,
                                space,
                                Default::default(),
                                Some(region),
                                |_, encoder, out, core| {
                                    let [gx, gy] = core.canvas_origin;
                                    let [lx, ly] = core.local_origin;
                                    let [w, h] = core.size;
                                    for row in 0..h {
                                        let src = (ly + row) * out.width + lx;
                                        let dst = (gy - y + row) * width + gx - x;
                                        encoder.copy_buffer_to_buffer(
                                            out.buffer,
                                            u64::from(src) * 12,
                                            &result,
                                            u64::from(dst) * 12,
                                            u64::from(w) * 12,
                                        );
                                    }
                                    Ok(())
                                },
                            )
                            .unwrap();
                        assert!(stats.output_tiles > 1);
                        assert_eq!(stats.peak_output_readback_bytes, 0);
                        assert_eq!(stats.internal_cpu_readback_bytes, 0);
                        assert_eq!(stats.internal_cpu_density_readback_bytes, 0);
                    } else {
                        gpu.with_film_output_in_color_space(
                            p,
                            space,
                            Default::default(),
                            Some(region),
                            |_, encoder, out| {
                                encoder.copy_buffer_to_buffer(
                                    out.buffer,
                                    0,
                                    &result,
                                    0,
                                    result.size(),
                                );
                                Ok(())
                            },
                        )
                        .unwrap();
                    }
                })
                .unwrap()
                .unwrap();
                assert_eq!(gpu.film_readback_bytes(), before);
                // Only the test maps its own copy, after the render has returned.
                let (tx, rx) = std::sync::mpsc::channel();
                result
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                rx.recv().unwrap().unwrap();
                let mapped = result.slice(..).get_mapped_range().unwrap();
                assert_eq!(mapped.len(), expected.data.len() * 4);
                let worst = mapped
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(&expected.data)
                    .map(|(pixel, &v)| {
                        let delta = (f32::from_ne_bytes(*pixel) - to_f32(v)).abs();
                        assert!(delta.is_finite());
                        delta
                    })
                    .fold(0., f32::max);
                eprintln!(
                    "buffers={} border={bordered} tiled={tiled} max_abs={worst:e} film_readback_bytes=0",
                    bytes.len().div_ceil(chunk)
                );
                assert!(worst <= 1e-6);
                drop(mapped);
                result.unmap();
            }
        }
    }
}
