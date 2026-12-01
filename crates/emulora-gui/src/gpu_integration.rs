use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetupCreateNew};
use eframe::{UserEvent, wgpu};
use emulora_gpu::{ComputeBackend, cpu_backend::CpuBackend, wgpu_backend::WgpuBackend};
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, StartCause, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::WindowId;

use crate::App;

pub(crate) fn configuration() -> WgpuConfiguration {
    let mut setup = WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| {
        let mut descriptor = film_device_descriptor(adapter).unwrap_or_else(|| {
            let required_limits = if adapter.get_info().backend == wgpu::Backend::Gl {
                wgpu::Limits::downlevel_webgl2_defaults()
            } else {
                wgpu::Limits::default()
            };
            wgpu::DeviceDescriptor {
                required_limits,
                ..Default::default()
            }
        });
        descriptor.label = Some("Emulora UI and film device");
        descriptor.required_limits.max_texture_dimension_2d =
            adapter.limits().max_texture_dimension_2d;
        descriptor
    });
    // Keep eframe's native Metal selection on macOS for CAMetalLayer color management.
    if !cfg!(target_os = "macos") {
        let prefer_integrated = setup.power_preference == wgpu::PowerPreference::LowPower;
        setup.native_adapter_selector = Some(Arc::new(move |adapters, surface| {
            adapters
                .iter()
                .filter(|adapter| {
                    surface.is_none_or(|surface| adapter.is_surface_supported(surface))
                })
                .max_by_key(|adapter| {
                    let preferred_gpu = if prefer_integrated {
                        wgpu::DeviceType::IntegratedGpu
                    } else {
                        wgpu::DeviceType::DiscreteGpu
                    };
                    (
                        film_device_descriptor(adapter).is_some(),
                        adapter.get_info().device_type == preferred_gpu,
                    )
                })
                .cloned()
                .ok_or_else(|| "No wgpu adapter can present to the Emulora window.".into())
        }));
    }
    WgpuConfiguration {
        wgpu_setup: setup.into(),
        ..Default::default()
    }
}

fn film_device_descriptor(adapter: &wgpu::Adapter) -> Option<wgpu::DeviceDescriptor<'static>> {
    let descriptor = WgpuBackend::device_descriptor(adapter);
    let limits = &descriptor.required_limits;
    // The engine advertises adapter-specific limits. Its 1D pixel kernels still
    // require 1024 invocations, and wide grain requires Vulkan SPIR-V passthrough.
    (descriptor
        .required_features
        .contains(wgpu::Features::PASSTHROUGH_SHADERS)
        && limits.max_compute_invocations_per_workgroup >= 1024
        && limits.max_compute_workgroup_size_x >= 1024
        && limits.check_limits(&adapter.limits()))
    .then_some(descriptor)
}

pub(crate) fn run(
    options: eframe::NativeOptions,
    initial_image: Option<PathBuf>,
) -> eframe::Result<()> {
    let event_loop = EventLoop::<UserEvent>::with_user_event().build()?;
    let submission_lock = Arc::new(Mutex::new(()));
    let worker_lock = Arc::clone(&submission_lock);
    let mut app_created = false;
    let mut app = SharedDeviceApp {
        app: eframe::create_native(
            "Emulora",
            options,
            Box::new(|cc| {
                let requested = std::env::var("EMULORA_BACKEND")
                    .ok()
                    .map(|value| value.to_ascii_lowercase());
                let use_gpu = match requested.as_deref() {
                    None | Some("wgpu") => true,
                    Some("cuda") => {
                        tracing::warn!(
                            "EMULORA_BACKEND=cuda is retired; selecting the default backend"
                        );
                        true
                    }
                    _ => false,
                };
                let (backend, notice): (Arc<dyn ComputeBackend>, _) = if use_gpu
                    && let Some(state) = &cc.wgpu_render_state
                    && state
                        .device
                        .features()
                        .contains(wgpu::Features::PASSTHROUGH_SHADERS)
                {
                    tracing::info!(adapter = %state.adapter.get_info().name, "using shared Vulkan device");
                    (
                        Arc::new(WgpuBackend::from_device_with_submission_lock(
                            state.device.clone(),
                            state.queue.clone(),
                            Some(worker_lock),
                        )),
                        None,
                    )
                } else {
                    (
                        Arc::new(CpuBackend),
                        use_gpu.then_some(
                            "Film preview is using the CPU. The display adapter lacks Vulkan film compute support.",
                        ),
                    )
                };
                let mut app = App::new(backend, initial_image);
                app.backend_notice = notice;
                app_created = true;
                Ok(Box::new(app))
            }),
            &event_loop,
        ),
        submission_lock,
    };
    event_loop.run_app(&mut app)?;
    drop(app);
    if !app_created {
        return Err(eframe::Error::AppCreation(
            std::io::Error::other(
                "Could not start the wgpu window. Try EMULORA_GUI_RENDERER=glow.",
            )
            .into(),
        ));
    }
    Ok(())
}

// eframe 0.37 owns the surface configuration and presentation calls. Guard
// the event callbacks that can reach them with the film worker's submit lock.
// App callbacks start the film worker asynchronously and never wait for its
// GPU work while the event handler holds this lock.
struct SharedDeviceApp<'a> {
    app: eframe::EframeWinitApplication<'a>,
    submission_lock: Arc<Mutex<()>>,
}

impl ApplicationHandler<UserEvent> for SharedDeviceApp<'_> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let _guard = self.submission_lock.lock().unwrap();
        self.app.resumed(event_loop);
    }

    fn suspended(&mut self, event_loop: &ActiveEventLoop) {
        let _guard = self.submission_lock.lock().unwrap();
        self.app.suspended(event_loop);
    }

    fn new_events(&mut self, event_loop: &ActiveEventLoop, cause: StartCause) {
        let _guard = self.submission_lock.lock().unwrap();
        self.app.new_events(event_loop, cause);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        let _guard = self.submission_lock.lock().unwrap();
        self.app.window_event(event_loop, id, event);
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, event: UserEvent) {
        let _guard = self.submission_lock.lock().unwrap();
        self.app.user_event(event_loop, event);
    }

    fn device_event(&mut self, event_loop: &ActiveEventLoop, id: DeviceId, event: DeviceEvent) {
        let _guard = self.submission_lock.lock().unwrap();
        self.app.device_event(event_loop, id, event);
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        self.app.about_to_wait(event_loop);
    }

    fn exiting(&mut self, event_loop: &ActiveEventLoop) {
        let _guard = self.submission_lock.lock().unwrap();
        self.app.exiting(event_loop);
    }
}
