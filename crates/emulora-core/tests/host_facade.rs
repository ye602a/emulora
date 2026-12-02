use std::{
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use emulora_core::{
    host::{
        BackendId, FilmRenderOptions, FrameOutput, FrameSource, GpuConfig, RenderError,
        RenderSession, Route, Sink, SourceIdentity,
    },
    params::RuntimeParams,
    pipeline::Pipeline,
    profile::load_profile_by_name,
};
use emulora_gpu::{OutputError, OutputRequestError, wgpu, wgpu_backend::WgpuBackend};
use emulora_math::{image::ImageBuf, precision::from_f32};

fn pipeline(wide: bool) -> Pipeline {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let mut params = RuntimeParams::default();
    params.camera.auto_exposure = false;
    params.film_render.halation.active = false;
    params.film_render.dir_couplers.active = false;
    params.film_render.grain.active = wide;
    params.film_render.grain.gpu_multilayer = wide;
    params.film_render.grain.blur = 64.0;
    params.film_render.grain.blur_dye_clouds_um = 120.0;
    Pipeline::new_with_spectral(
        load_profile_by_name(&data, "kodak_portra_400").unwrap(),
        load_profile_by_name(&data, "kodak_portra_endura").unwrap(),
        params,
        &data,
    )
    .unwrap()
}

#[test]
fn cpu_plan_preserves_old_float_and_only_publishes_success() {
    let cpu = RenderSession::cpu();
    let film = pipeline(false);
    let input = ImageBuf::from_data(33, 19, vec![from_f32(0.21); 33 * 19 * 3]);
    let source = || FrameSource::Single(&input);
    let flag = AtomicBool::new(false);
    let options = FilmRenderOptions {
        cancellation: Some(&flag),
        ..Default::default()
    };
    let plan = cpu.plan(&film, source(), Sink::Float, options).unwrap();
    assert_eq!(plan.summary().canvas, [33, 19]);
    assert_eq!(plan.summary().route, Route::WholeFrame);
    assert!(matches!(plan.summary().backend, BackendId::Cpu { .. }));
    let old = film.try_process_borrowed(&input, cpu.backend()).unwrap();
    let report = plan
        .render_into(|out| {
            let FrameOutput::Float(image) = out else {
                panic!("float sink")
            };
            assert_eq!(image.data, old.data);
            Ok(())
        })
        .unwrap();
    assert!(!report.gpu_resident);
    assert_eq!(report.internal_cpu_readback_bytes, Some(0));
    let plan = cpu.plan(&film, source(), Sink::Float, options).unwrap();
    flag.store(true, Ordering::Release);
    assert!(matches!(
        plan.render_into(|_| panic!("cancelled render published")),
        Err(RenderError::Output(OutputError::Cancelled))
    ));
    assert!(matches!(
        cpu.plan(&film, source(), Sink::Float, Default::default())
            .unwrap()
            .render_into(|_| Err(std::io::Error::other("sink failed"))),
        Err(RenderError::Sink(_)),
    ));
}

#[test]
fn shared_vulkan_plan_enforces_budgets_and_reports_the_executed_route() {
    let Some(host) = WgpuBackend::new() else {
        assert!(
            std::env::var_os("EMULORA_REQUIRE_GPU").is_none(),
            "Vulkan required"
        );
        return;
    };
    let (device, queue) = host.compute_device();
    let info = device.adapter_info();
    let gate = Arc::new(Mutex::new(()));
    let attach = |config| {
        RenderSession::from_shared_device(
            device.clone(),
            queue.clone(),
            Some(Arc::clone(&gate)),
            config,
        )
        .unwrap()
    };
    let whole = attach(GpuConfig::default());
    assert_eq!(
        whole.backend_id(),
        &BackendId::Gpu {
            api: wgpu::Backend::Vulkan,
            adapter: info.name,
            device_type: info.device_type,
        }
    );
    assert_eq!(
        whole.backend().wgpu_backend().unwrap().compute_device(),
        (device, queue)
    );

    let film = pipeline(true);
    let mut input = ImageBuf::new(91, 67);
    for (i, v) in input.data.iter_mut().enumerate() {
        *v = from_f32(0.05 + (i % 67) as f32 / 100.0);
    }
    let source = || FrameSource::Single(&input);
    let render = |session: &RenderSession, expected| {
        let plan = session
            .plan(
                &film,
                source(),
                Sink::Rgb16 { region: None },
                Default::default(),
            )
            .unwrap();
        assert_eq!(plan.summary().route, expected);
        let (frame, receipt) = plan.render().unwrap();
        let FrameOutput::Rgb16(frame) = frame else {
            panic!("RGB16 sink")
        };
        assert_eq!(receipt.executed.route, expected);
        assert_eq!(receipt.internal_cpu_density_readback_bytes, Some(0));
        assert_eq!(receipt.internal_cpu_readback_bytes, Some(0));
        assert_eq!(receipt.wide_iir_carry, expected == Route::TiledRgb16);
        (frame, receipt)
    };
    let (expected, _) = render(&whole, Route::WholeFrame);
    let mut config = GpuConfig::default();
    config.tiled_rgb16.soft_plane_limit_bytes = 0;
    config.tiled_rgb16.max_core_side = 47;
    let tiled = attach(config);
    let (actual, report) = render(&tiled, Route::TiledRgb16);
    assert_eq!(actual, expected);
    println!("{report:?}; RGB16 exact");
    config.budgets.tiled_density_workspace = 0;
    let limited = attach(config);
    let result = limited
        .plan(
            &film,
            source(),
            Sink::Rgb16 { region: None },
            Default::default(),
        )
        .unwrap()
        .render();
    assert!(matches!(
        result,
        Err(RenderError::Request(OutputRequestError::Render(
            OutputError::DeviceLimitExceeded
        )))
    ));

    config = GpuConfig {
        retain_work_images: true,
        retain_negative: true,
        ..Default::default()
    };
    config.budgets.idle_work_images = 0;
    config.budgets.retained_negative = 0;
    let capped = attach(config);
    let options = FilmRenderOptions {
        source: Some(SourceIdentity(4)),
        ..Default::default()
    };
    let (size, receipt) = capped
        .plan(&film, source(), Sink::Gpu { region: None }, options)
        .unwrap()
        .render_gpu(|callback_device, _, output| {
            assert_eq!(device, callback_device);
            Ok([output.width, output.height])
        })
        .unwrap();
    assert_eq!(size, [91, 67]);
    assert!(receipt.gpu_resident);
    assert_eq!(receipt.internal_cpu_readback_bytes, Some(0));
    let backend = capped.backend().wgpu_backend().unwrap();
    assert_eq!(backend.work_image_bytes(), 0);
    assert_eq!(backend.negative_cache_stats().resident_bytes, 0);
}
