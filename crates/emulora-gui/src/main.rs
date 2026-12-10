// Minimal interactive preview for emulora.
//
// Loads an image, exposes the most impactful runtime parameters as
// egui controls, and re-renders the full GPU-resident pipeline whenever
// a control changes. The output texture is uploaded to egui once per
// render; the panel scales it to fit.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use eframe::egui;
use emulora_core::host::{FrameOutput, FrameSource, RenderSession, Sink};
use emulora_core::params::RuntimeParams;
use emulora_core::pipeline::{ExposureLayer, Pipeline};
use emulora_core::profile;
use emulora_math::colorspace::{RgbColorSpace, XYZ_TO_SRGB_F64, mat3_mul, mat3_product_f64};
use emulora_math::image::ImageBuf;
use emulora_math::precision::{TransferFunction, from_f32, srgb_encode, to_f32};
use emulora_photo_input::{PhotoColor, PhotoFormat, PhotoPixels};
use rayon::prelude::*;

mod gpu_integration;

const PREVIEW_DEBOUNCE: Duration = Duration::from_millis(120);
const IN_FLIGHT_REPAINT: Duration = Duration::from_millis(16);
const PREVIEW_TEXTURE_MAX_DIM: usize = 8192;

fn main() -> eframe::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();
    if let Err(err) = embedded_bundle::setup() {
        eprintln!("[emulora] embedded bundle setup failed: {err:#}");
    }
    let initial_image = std::env::args().nth(1).map(PathBuf::from);

    let icon =
        eframe::icon_data::from_png_bytes(include_bytes!("../../../assets/emulora-icon.png"))
            .expect("valid embedded Emulora icon");
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1400.0, 900.0])
            .with_icon(icon),
        renderer: gui_renderer(),
        wgpu_options: gpu_integration::configuration(),
        ..Default::default()
    };
    if options.renderer == eframe::Renderer::Wgpu {
        return gpu_integration::run(options, initial_image);
    }
    eframe::run_native(
        "Emulora",
        options,
        Box::new(|_| {
            let backend = Arc::new(RenderSession::standalone());
            Ok(Box::new(App::new(backend, initial_image)))
        }),
    )
}

#[cfg(embed_bundle)]
mod embedded_bundle {
    use std::io::Write;
    use std::path::{Path, PathBuf};

    use anyhow::{Context, Result};

    include!(env!("EMULORA_EMBED_MANIFEST"));

    pub fn setup() -> Result<()> {
        let root = cache_root().join(BUNDLE_ID);
        let data_dir = root.join("data");
        let f64_cli = root.join(f64_cli_name());
        let marker = root.join(".ready");

        if !marker.is_file() || !data_dir.join("profiles").is_dir() || !f64_cli.is_file() {
            std::fs::create_dir_all(&data_dir)
                .with_context(|| format!("creating {}", data_dir.display()))?;
            for (rel, bytes) in DATA_FILES {
                write_file(&data_dir.join(rel), bytes)?;
            }
            write_file(&f64_cli, F64_EXE)?;
            write_file(&marker, BUNDLE_ID.as_bytes())?;
        }

        // This runs before any worker threads are spawned.
        unsafe {
            std::env::set_var("EMULORA_DATA_DIR", &data_dir);
            std::env::set_var("EMULORA_F64_CLI", &f64_cli);
        }
        Ok(())
    }

    fn cache_root() -> PathBuf {
        std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
            .join("emulora")
            .join("embedded")
    }

    fn f64_cli_name() -> &'static str {
        if cfg!(windows) {
            "emulora-f64.exe"
        } else {
            "emulora-f64"
        }
    }

    fn write_file(path: &Path, bytes: &[u8]) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let mut file =
            std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
        file.write_all(bytes)
            .with_context(|| format!("writing {}", path.display()))?;
        Ok(())
    }
}

#[cfg(not(embed_bundle))]
mod embedded_bundle {
    use anyhow::Result;

    pub fn setup() -> Result<()> {
        Ok(())
    }
}

fn gui_renderer() -> eframe::Renderer {
    match std::env::var("EMULORA_GUI_RENDERER") {
        Ok(v) if v.eq_ignore_ascii_case("glow") => eframe::Renderer::Glow,
        _ => eframe::Renderer::Wgpu,
    }
}

/// One entry in the film / paper combo box. `stock` is the filename
/// stem (the unique key the profile loader expects); `display` is the
/// human-readable label from the profile's `info.name`, falling back
/// to the stock id when missing.
#[derive(Debug, Clone)]
struct ProfileEntry {
    hanatos_surface: bool,
    hue_material: bool,
    graded_paper: bool,
    monochrome: bool,
    color_paper: bool,
    stock: String,
    display: String,
}

struct App {
    backend: Arc<RenderSession>,
    backend_notice: Option<&'static str>,
    data_dir: PathBuf,
    /// Profiles where `info.support == "film"`.
    films: Vec<ProfileEntry>,
    /// Profiles where `info.support == "paper"` (or other print-stage
    /// supports).
    papers: Vec<ProfileEntry>,
    film_name: String,
    print_name: String,
    /// Development-time family (minutes) of the selected film / paper —
    /// non-trivial only for B&W stocks. Drives the dev-time pickers.
    film_dev_times: Vec<f64>,
    negative_bleach_available: bool,
    print_dev_times: Vec<f64>,
    params: RuntimeParams,
    image_path: Option<PathBuf>,
    image: Option<Arc<ImageBuf>>,
    second_exposure: Option<SecondExposure>,
    second_exposure_error: Option<String>,
    /// Last rendered output with its encoding, independent of pending edits.
    output_image: Option<(ImageBuf, PhotoColor)>,
    output_tex: Option<egui::TextureHandle>,
    pipeline_cache: Option<((String, String), Pipeline)>,
    last_render_ms: f32,
    last_pipeline_build_ms: f32,
    last_input_clone_ms: f32,
    last_scale_ms: f32,
    last_preview_ms: f32,
    last_worker_total_ms: f32,
    status: String,
    /// Set when any control change should trigger a re-render. The
    /// next `update()` tick dispatches the render onto a worker
    /// thread so the UI stays responsive while the pipeline (up to
    /// ~500 ms on 6 MP) runs in the background.
    dirty: bool,
    /// Marked when the user changes a param while a previous render
    /// is still in flight. After that render finishes we re-arm
    /// `dirty` so the latest state gets a fresh pass instead of
    /// dropping the user's mid-render edits on the floor.
    pending_dirty: bool,
    dirty_since: Option<Instant>,
    /// Current preview zoom multiplier on top of the fit-to-panel
    /// scale (1.0 = fit). Mouse wheel adjusts it around the cursor,
    /// drag pans, double-click resets.
    zoom: f32,
    /// Pan offset (screen pixels) added to the preview centre.
    pan: egui::Vec2,
    /// macOS-only: tag the wgpu CAMetalLayer's `colorspace` as sRGB on
    /// the first `update()` tick (it's not yet wired up at
    /// `App::new` time). Set to `true` once the call succeeds so we
    /// don't retry every frame.
    #[cfg(target_os = "macos")]
    metal_colorspace_tagged: bool,
    /// In-flight pipeline render. `Some` while the worker thread is
    /// running; main thread polls the receiver each frame and
    /// uploads the resulting texture once it lands. Decoupling the
    /// render from the UI thread is what keeps sliders responsive —
    /// the 250–500 ms pipeline used to block input handling.
    render_job: Option<RenderJob>,
    /// In-flight f64 export job. `Some` while the subprocess is
    /// running; the `update()` loop polls the receiver each frame and
    /// surfaces success/failure in `status` when the worker thread
    /// completes. Joined eagerly to release the thread.
    export_job: Option<ExportJob>,
}

/// One in-flight preview render. The worker owns a Pipeline + the
/// ImageBuf clone and, when it finishes, sends back the output buffer
/// plus the two timings the status bar shows.
struct RenderJob {
    rx: mpsc::Receiver<Result<RenderResult, String>>,
    handle: Option<JoinHandle<()>>,
    superseded: bool,
}

struct SecondExposure {
    path: PathBuf,
    image: Arc<ImageBuf>,
    weight: f32,
}

struct RenderResult {
    receipt: emulora_core::host::RenderReceipt,
    output: ImageBuf,
    color: PhotoColor,
    preview: PreviewTextureData,
    input_clone_ms: f32,
    scale_ms: f32,
    pipeline_build_ms: f32,
    render_ms: f32,
    preview_ms: f32,
    worker_total_ms: f32,
}

struct PreviewTextureData {
    size: [usize; 2],
    rgba: Vec<u8>,
}

/// One in-flight f64 export. The worker thread owns the child
/// process and polls `cancel` in its wait loop. On completion the
/// worker sends `Ok(elapsed_seconds, output_filename)` or `Err(msg)`;
/// `Err("cancelled")` is also produced when the cancel flag is set.
/// The join handle is held so we can `join()` after consuming the
/// message and on `on_exit` to drain the worker before the process dies.
struct ExportJob {
    rx: mpsc::Receiver<Result<(f32, String), String>>,
    handle: Option<JoinHandle<()>>,
    cancel: Arc<AtomicBool>,
    started_at: Instant,
}

impl App {
    fn new(backend: Arc<RenderSession>, initial_image: Option<PathBuf>) -> Self {
        let data_dir = pick_data_dir();
        let (films, papers) = scan_profiles(&data_dir);
        let film_name = pick_default_stock(&films, "kodak_gold_200");
        // Load the default film once to derive two start-up choices:
        //   - the paired print paper (`target_print`): each profile is
        //     tuned against a specific paper, so a generic default gives a
        //     colour-shifted preview (Kodak Gold pairs with Portra Endura,
        //     not Fujifilm Crystal Archive).
        //   - whether to scan the film directly: positive/slide stocks have
        //     no print paper and must be scanned (see the film-change
        //     handler in `controls_panel`).
        let film_profile = profile::load_profile_by_name(&data_dir, &film_name).ok();
        let print_name = film_profile
            .as_ref()
            .and_then(|f| f.info.target_print.clone())
            .filter(|t| papers.iter().any(|p| &p.stock == t))
            .unwrap_or_else(|| pick_default_stock(&papers, "fujifilm_crystal_archive_typeii"));
        let mut params = RuntimeParams::default();
        params.io.scan_film = film_profile.as_ref().is_some_and(|f| f.is_positive());
        let film_dev_times = film_profile
            .as_ref()
            .map(|f| f.data.development_time.clone())
            .unwrap_or_default();
        let print_dev_times = profile_dev_times(&data_dir, &print_name);

        let mut app = Self {
            backend,
            backend_notice: None,
            data_dir,
            films,
            papers,
            film_name,
            print_name,
            negative_bleach_available: film_profile
                .as_ref()
                .is_some_and(|p| p.supports_negative_bleach()),
            film_dev_times,
            print_dev_times,
            params,
            image_path: None,
            image: None,
            second_exposure: None,
            second_exposure_error: None,
            output_image: None,
            output_tex: None,
            pipeline_cache: None,
            last_render_ms: 0.0,
            last_pipeline_build_ms: 0.0,
            last_input_clone_ms: 0.0,
            last_scale_ms: 0.0,
            last_preview_ms: 0.0,
            last_worker_total_ms: 0.0,
            pending_dirty: false,
            dirty_since: None,
            zoom: 1.0,
            pan: egui::Vec2::ZERO,
            render_job: None,
            status: String::from("Load an image to start."),
            dirty: false,
            #[cfg(target_os = "macos")]
            metal_colorspace_tagged: false,
            export_job: None,
        };
        if let Some(p) = initial_image {
            app.load_image_from_path(&p);
        }
        app
    }

    fn load_image_from_path(&mut self, path: &Path) {
        let t = Instant::now();
        match emulora_photo_input::load_photo(path) {
            Ok(photo) => {
                self.params.io.input_color_space = photo
                    .primaries
                    .color_space()
                    .unwrap_or(RgbColorSpace::ProPhotoRgb)
                    .name()
                    .into();
                self.params.io.input_cctf_decoding = false;
                let img = photo.pixels;
                self.status = format!(
                    "Loaded {} × {} ({:.1} MP) in {:.0} ms",
                    img.width,
                    img.height,
                    (img.pixel_count() as f64 / 1e6),
                    t.elapsed().as_secs_f32() * 1000.0
                );
                self.image = Some(Arc::new(img));
                self.image_path = Some(path.to_path_buf());
                self.clear_second_exposure();
                self.dirty = true;
            }
            Err(e) => {
                self.status = format!("Load error: {e:#}");
            }
        }
    }

    fn load_second_exposure(&mut self, path: &Path) {
        let Some(first) = &self.image else { return };
        let photo = match emulora_photo_input::load_photo(path) {
            Ok(photo) => photo,
            Err(err) => {
                self.second_exposure_error =
                    Some(format!("Could not load second exposure: {err:#}"));
                return;
            }
        };
        let image = photo.pixels;
        if (image.width, image.height) != (first.width, first.height) {
            self.second_exposure_error = Some(format!(
                "Second exposure is {} × {}. Match the first image's {} × {} dimensions.",
                image.width, image.height, first.width, first.height
            ));
            return;
        }
        let space = photo
            .primaries
            .color_space()
            .unwrap_or(RgbColorSpace::ProPhotoRgb);
        if space.name() != self.params.io.input_color_space {
            self.second_exposure_error = Some(format!(
                "Second exposure is {}. Match the first image's {} color space.",
                space.name(),
                self.params.io.input_color_space
            ));
            return;
        }
        self.second_exposure_error = None;
        self.second_exposure = Some(SecondExposure {
            path: path.to_path_buf(),
            image: Arc::new(image),
            weight: 0.5,
        });
        self.exposure_changed();
    }

    fn clear_second_exposure(&mut self) {
        self.second_exposure_error = None;
        if self.second_exposure.take().is_some() {
            self.exposure_changed();
        }
    }

    fn exposure_changed(&mut self) {
        // Leave the preview visible while rendering, but keep Save from writing it.
        self.output_image = None;
        if let Some(job) = &mut self.render_job {
            job.superseded = true;
        }
        self.dirty = true;
    }

    fn preview_pipeline(
        &mut self,
        film_name: &str,
        print_name: &str,
        params: &RuntimeParams,
    ) -> Result<(Pipeline, f32), String> {
        let t = Instant::now();
        let effective_print_name = if params.io.scan_film {
            film_name
        } else {
            print_name
        };
        let key = (film_name.to_owned(), effective_print_name.to_owned());
        if let Some((profiles, pipeline)) = &self.pipeline_cache
            && profiles == &key
            && let Some(refreshed) = pipeline.refreshed(params.clone())
        {
            return Ok((refreshed, t.elapsed().as_secs_f32() * 1000.0));
        }

        let film = profile::load_profile_by_name(&self.data_dir, film_name)
            .map_err(|e| format!("film profile '{film_name}': {e}"))?;
        let print = profile::load_profile_by_name(&self.data_dir, effective_print_name)
            .map_err(|e| format!("print profile '{effective_print_name}': {e}"))?;
        let pipeline = Pipeline::new_with_spectral(film, print, params.clone(), &self.data_dir)
            .map_err(|e| format!("pipeline build: {e}"))?;
        self.pipeline_cache = Some((key, pipeline.clone()));
        Ok((pipeline, t.elapsed().as_secs_f32() * 1000.0))
    }

    /// Spawn a render on a worker thread. The UI stays interactive
    /// during the 250–500 ms pipeline run (previously this blocked
    /// the main thread, dropping mid-drag slider events). If a job
    /// is already in flight, mark `pending_dirty` so the latest
    /// params get re-rendered as soon as the in-flight one returns.
    fn dispatch_render(&mut self, ctx: &egui::Context) {
        if self.render_job.is_some() {
            self.pending_dirty = true;
            return;
        }
        let t_clone = Instant::now();
        let Some(image) = self.image.as_ref().cloned() else {
            return;
        };
        let second = self
            .second_exposure
            .as_ref()
            .map(|layer| (Arc::clone(&layer.image), layer.weight));
        let input_clone_ms = t_clone.elapsed().as_secs_f32() * 1000.0;
        let film_name = self.film_name.clone();
        let print_name = self.print_name.clone();
        let mut params = self.params.clone();
        let working_factor = params.io.upscale_factor;
        params.io.upscale_factor = 1.0;
        let (pipeline, pipeline_build_ms) =
            match self.preview_pipeline(&film_name, &print_name, &params) {
                Ok(p) => p,
                Err(msg) => {
                    eprintln!("[emulora] render error: {msg}");
                    self.status = format!("Render error: {msg}");
                    return;
                }
            };
        let backend = self.backend.clone();
        let preview_max_side = ctx
            .input(|input| input.max_texture_side)
            .min(PREVIEW_TEXTURE_MAX_DIM);
        let (tx, rx) = mpsc::channel();
        let ctx_for_worker = ctx.clone();
        let handle = std::thread::Builder::new()
            .name("emulora-render".into())
            .spawn(move || {
                // A panic inside the pipeline must still produce a channel
                // message — otherwise the receiver only sees a disconnect
                // and the user gets a uselessly vague status line.
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let t_total = Instant::now();
                    let t_scale = Instant::now();
                    let scaled_image =
                        emulora_core::pipeline::resize_working_image(&image, working_factor);
                    let scaled_second = second.as_ref().and_then(|(image, _)| {
                        emulora_core::pipeline::resize_working_image(image, working_factor)
                    });
                    let scale_ms = t_scale.elapsed().as_secs_f32() * 1000.0;
                    let t = Instant::now();
                    let primary = scaled_image.as_ref().unwrap_or(&image);
                    let layers = second.as_ref().map(|(image, weight)| {
                        [
                            ExposureLayer {
                                image: primary,
                                weight: 1.0 - weight,
                            },
                            ExposureLayer {
                                image: scaled_second.as_ref().unwrap_or(image),
                                weight: *weight,
                            },
                        ]
                    });
                    let source = layers
                        .as_ref()
                        .map_or(FrameSource::Single(primary), |layers| {
                            FrameSource::Exposures(layers)
                        });
                    let (output, receipt) = backend
                        .plan(&pipeline, source, Sink::Float, Default::default())
                        .and_then(|plan| plan.render())
                        .map_err(|e| e.to_string())?;
                    let FrameOutput::Float(output) = output else {
                        unreachable!("float sink")
                    };
                    let render_ms = t.elapsed().as_secs_f32() * 1000.0;
                    let t_preview = Instant::now();
                    let color = PhotoColor::output(
                        &pipeline.params.io.output_color_space,
                        pipeline.params.io.output_cctf_encoding,
                    )
                    .map_err(|e| e.to_string())?;
                    let preview = make_preview_texture_data(&output, preview_max_side, color);
                    let preview_ms = t_preview.elapsed().as_secs_f32() * 1000.0;
                    let worker_total_ms = t_total.elapsed().as_secs_f32() * 1000.0;
                    Ok(RenderResult {
                        output,
                        receipt,
                        color,
                        preview,
                        input_clone_ms,
                        scale_ms,
                        pipeline_build_ms,
                        render_ms,
                        preview_ms,
                        worker_total_ms,
                    })
                }))
                .unwrap_or_else(|panic| Err(panic_message(&panic)));
                let _ = tx.send(result);
                ctx_for_worker.request_repaint();
            })
            .expect("OS thread spawn");
        self.render_job = Some(RenderJob {
            rx,
            handle: Some(handle),
            superseded: false,
        });
    }

    /// Central-panel preview with mouse-wheel zoom (centred on the
    /// cursor) and click-drag pan. Double-click resets to fit.
    /// `self.zoom = 1.0` means fit-to-panel; values >1 zoom in.
    fn draw_preview_with_zoom(&mut self, ui: &mut egui::Ui, tex: &egui::TextureHandle) {
        let avail = ui.available_size();
        let img_size = tex.resolution_vec2();
        let fit_scale = (avail.x / img_size.x).min(avail.y / img_size.y).min(1.0);
        let scale = fit_scale * self.zoom;
        let drawn_size = img_size * scale;

        let response = ui.allocate_response(avail, egui::Sense::click_and_drag());
        let rect = response.rect;

        // Two zoom sources, never combined:
        //   1. trackpad pinch (`zoom_delta` — already a multiplier
        //      around 1.0, smoothed by egui per frame)
        //   2. mouse wheel scroll (`smooth_scroll_delta.y` — egui's
        //      per-frame integrated scroll). Don't add `raw_scroll_delta`
        //      on top; `smooth` already accumulates the raw events.
        // Both are anchored on the cursor so the pixel under the
        // pointer stays put.
        let (pinch, scroll) = ui.input(|i| {
            if response.hovered() {
                (i.zoom_delta(), i.smooth_scroll_delta.y)
            } else {
                (1.0, 0.0)
            }
        });
        // Scroll → small log-zoom step per notch. 0.0015 keeps a single
        // trackpad swipe feeling like a smooth zoom rather than a leap.
        let scroll_factor = if scroll.abs() > 0.01 {
            (scroll * 0.0015).exp()
        } else {
            1.0
        };
        let factor = pinch * scroll_factor;
        if (factor - 1.0).abs() > 1e-4 {
            let cursor = ui.input(|i| i.pointer.hover_pos());
            let old_zoom = self.zoom;
            self.zoom = (self.zoom * factor).clamp(0.1, 32.0);
            if let Some(cur) = cursor {
                // Keep the image point under the cursor anchored.
                let centre = rect.center() + self.pan;
                let offset_from_centre = cur - centre;
                let scale_ratio = self.zoom / old_zoom;
                self.pan += offset_from_centre * (1.0 - scale_ratio);
            }
        }

        if response.dragged() {
            self.pan += response.drag_delta();
        }
        if response.double_clicked() {
            self.zoom = 1.0;
            self.pan = egui::Vec2::ZERO;
        }

        let centre = rect.center() + self.pan;
        let draw_rect = egui::Rect::from_center_size(centre, drawn_size);
        let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        // Clip to the central panel so panned-off pixels don't leak.
        let painter = ui.painter_at(rect);
        painter.image(tex.id(), draw_rect, uv, egui::Color32::WHITE);

        // Zoom indicator + reset chip in the corner.
        let pct = (self.zoom * fit_scale * 100.0).round() as i32;
        let text = if (self.zoom - 1.0).abs() < 0.001 && self.pan.length_sq() < 1.0 {
            "fit".to_string()
        } else {
            format!("{pct} %  (double-click to reset)")
        };
        let pos = rect.left_top() + egui::vec2(8.0, 8.0);
        painter.text(
            pos,
            egui::Align2::LEFT_TOP,
            text,
            egui::FontId::monospace(12.0),
            egui::Color32::from_rgba_premultiplied(220, 220, 220, 200),
        );
    }

    /// Called once per `update()`. If the in-flight render finished,
    /// upload the texture and unblock the next pass. If more changes
    /// arrived during the render, re-arm `dirty`.
    fn poll_render_job(&mut self, ctx: &egui::Context) {
        let Some(job) = self.render_job.as_mut() else {
            return;
        };
        let result = match job.rx.try_recv() {
            Ok(r) => r,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.render_job = None;
                self.status = "Render error: worker thread vanished".into();
                return;
            }
        };
        if let Some(h) = job.handle.take() {
            let _ = h.join();
        }
        let superseded = job.superseded;
        self.render_job = None;
        if self.pending_dirty {
            self.pending_dirty = false;
            self.dirty = true;
        }
        if superseded {
            return;
        }
        match result {
            Ok(r) => {
                self.last_input_clone_ms = r.input_clone_ms;
                self.last_scale_ms = r.scale_ms;
                self.last_pipeline_build_ms = r.pipeline_build_ms;
                self.last_render_ms = r.render_ms;
                self.last_preview_ms = r.preview_ms;
                self.last_worker_total_ms = r.worker_total_ms;
                self.output_tex = Some(make_texture(ctx, r.preview));
                self.status = format!(
                    "Rendered {} × {} ({:.1} MP) · {}",
                    r.output.width,
                    r.output.height,
                    r.output.pixel_count() as f64 / 1e6,
                    match r.receipt.executed.backend {
                        emulora_core::host::BackendId::Gpu { api, .. } => format!("{api:?}"),
                        _ => String::from("CPU"),
                    }
                );
                self.output_image = Some((r.output, r.color));
            }
            Err(msg) => {
                eprintln!("[emulora] render error: {msg}");
                self.status = format!("Render error: {msg}");
            }
        }
    }

    /// Open a save dialog and write the most recent rendered output to
    /// disk. Suggested filename is the input stem + the chosen film
    /// stock + the chosen extension; the default is 8-bit PNG.
    fn save_dialog(&mut self) {
        let Some((out, color)) = &self.output_image else {
            self.status = "Nothing to save yet — load an image first.".into();
            return;
        };
        let default_name = match &self.image_path {
            Some(p) => {
                let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("emulora");
                format!("{stem}_{}_emulora.png", self.film_name)
            }
            None => "emulora.png".into(),
        };
        let Some(path) = rfd::FileDialog::new()
            .add_filter("Image", &["png", "jpg", "jpeg", "tif", "tiff"])
            .set_file_name(&default_name)
            .save_file()
        else {
            return;
        };
        let t = Instant::now();
        match save_image(out, &path, *color) {
            Ok(()) => {
                self.status = format!(
                    "Saved {} in {:.0} ms",
                    path.file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("(file)"),
                    t.elapsed().as_secs_f32() * 1000.0
                );
            }
            Err(e) => {
                self.status = format!("Save error: {e:#}");
            }
        }
    }

    /// Export the current frame by subprocessing the f64-built
    /// `emulora` CLI. The GUI runs the pipeline at f32 on the GPU
    /// for fast iteration; export re-runs the pipeline at f64 (CPU)
    /// using the same params and writes a standard PNG/TIFF/JPEG.
    ///
    /// The f64 CLI is located via `$EMULORA_F64_CLI`, next to the GUI,
    /// on `PATH`, or in `target/release` relative to `CARGO_MANIFEST_DIR`.
    /// Build it separately with `cargo build --locked --release -p emulora-cli
    /// --features precision-f64 --bin emulora-f64 --target-dir target/f64`.
    /// Point the environment variable at `target/f64/release/emulora-f64`
    /// (`emulora-f64.exe` on Windows), or place the helper next to the GUI.
    fn export_dialog(&mut self, ctx: &egui::Context) {
        let Some(input_path) = self.image_path.clone() else {
            self.status = "Load an image before exporting.".into();
            return;
        };
        let cli_path = match locate_f64_cli() {
            Ok(p) => p,
            Err(e) => {
                self.status = format!("Export: {e}");
                return;
            }
        };
        let stem = input_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("emulora");
        let default_name = format!("{stem}_{}_emulora_f64.png", self.film_name);
        let Some(out_path) = rfd::FileDialog::new()
            .add_filter("Image", &["png", "tif", "tiff", "jpg", "jpeg"])
            .set_file_name(&default_name)
            .save_file()
        else {
            return;
        };

        // Spawn the export on a worker thread so the egui event loop
        // keeps drawing. The cancel flag is shared with the worker so
        // the Cancel button (and `on_exit`) can kill the child cleanly
        // instead of letting it orphan after the GUI window closes.
        //
        // Enlarger + scanner LUTs are toggled on for the export only.
        // The GUI preview runs on wgpu (fast at full spectral
        // integration; LUT round-trip via CPU PCHIP would only slow
        // it down), but the f64 CPU export gets a 5-10× speedup from
        // the LUT path — matching Python's typical export config.
        let film = self.film_name.clone();
        let paper = self.print_name.clone();
        let second = self
            .second_exposure
            .as_ref()
            .map(|layer| (layer.path.clone(), layer.weight));
        let mut params = self.params.clone();
        params.settings.use_enlarger_lut = true;
        params.settings.use_scanner_lut = true;
        let data_dir = self.data_dir.clone();
        let (tx, rx) = mpsc::channel();
        let ctx_for_worker = ctx.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_for_worker = Arc::clone(&cancel);
        let started_at = Instant::now();
        let handle = std::thread::Builder::new()
            .name("emulora-export".into())
            .spawn(move || {
                let res = run_f64_export(
                    &cli_path,
                    &input_path,
                    second
                        .as_ref()
                        .map(|(path, weight)| (path.as_path(), *weight)),
                    &out_path,
                    &film,
                    &paper,
                    &params,
                    &data_dir,
                    &cancel_for_worker,
                );
                let name = out_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("(file)")
                    .to_string();
                let msg = match res {
                    Ok(()) => Ok((started_at.elapsed().as_secs_f32(), name)),
                    Err(e) => Err(format!("{e:#}")),
                };
                let _ = tx.send(msg);
                ctx_for_worker.request_repaint();
            })
            .expect("OS thread spawn");
        self.status = "Exporting at f64 (CPU)…".into();
        self.export_job = Some(ExportJob {
            rx,
            handle: Some(handle),
            cancel,
            started_at,
        });
    }

    /// Request cancellation of the in-flight export. The worker thread
    /// observes the flag in its `try_wait` poll loop and SIGKILLs the
    /// child; `poll_export_job` then drains the resulting error message
    /// on the next `update()` tick.
    fn cancel_export(&mut self) {
        let Some(job) = self.export_job.as_ref() else {
            return;
        };
        if !job.cancel.swap(true, Ordering::SeqCst) {
            self.status = "Cancelling export…".into();
        }
    }

    /// Called once per `update()`. If the export is still in-flight,
    /// refreshes the status with elapsed time and requests a repaint a
    /// second from now (so the timer ticks without us busy-looping).
    /// If the job finished, drains the result into the status bar and
    /// joins the worker thread.
    fn poll_export_job(&mut self, ctx: &egui::Context) {
        let Some(job) = self.export_job.as_mut() else {
            return;
        };
        let msg = match job.rx.try_recv() {
            Ok(m) => m,
            Err(mpsc::TryRecvError::Empty) => {
                let secs = job.started_at.elapsed().as_secs();
                self.status = if job.cancel.load(Ordering::SeqCst) {
                    format!("Cancelling export… ({secs}s)")
                } else {
                    format!("Exporting at f64 (CPU)… ({secs}s)")
                };
                ctx.request_repaint_after(Duration::from_secs(1));
                return;
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.status = "Export error: worker thread vanished".into();
                self.export_job = None;
                return;
            }
        };
        if let Some(h) = job.handle.take() {
            let _ = h.join();
        }
        self.export_job = None;
        self.status = match msg {
            Ok((secs, name)) => format!("Exported (f64 CPU) {name} in {secs:.1} s"),
            Err(e) if e.contains("cancelled") => "Export cancelled.".into(),
            Err(e) => format!("Export error: {e}"),
        };
    }

    fn controls_panel(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("Emulora");
        ui.add_space(6.0);

        // ── File ────────────────────────────────────────────────────────
        ui.horizontal(|ui| {
            if ui.button("Open…").clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("Images", emulora_photo_input::RASTER_EXTENSIONS)
                    .add_filter("Camera RAW", emulora_photo_input::RAW_EXTENSIONS)
                    .pick_file()
            {
                self.load_image_from_path(&path);
            }
            let save_enabled = self.output_image.is_some();
            if ui
                .add_enabled(save_enabled, egui::Button::new("Save…"))
                .on_disabled_hover_text("Render an image first")
                .clicked()
            {
                self.save_dialog();
            }
            let export_busy = self.export_job.is_some();
            if export_busy {
                if ui
                    .button("Cancel")
                    .on_hover_text("Stop the in-flight f64 CPU export and kill the child process.")
                    .clicked()
                {
                    self.cancel_export();
                }
            } else {
                let export_enabled = self.image_path.is_some();
                if ui
                    .add_enabled(export_enabled, egui::Button::new("Export…"))
                    .on_hover_text(
                        "Re-run the pipeline at f64 precision (CPU, via the emulora-f64 \
                         CLI subprocess) and write a PNG/TIFF/JPEG. The live preview stays \
                         at f32 GPU for speed; export trades time for precision.",
                    )
                    .on_disabled_hover_text("Load an image first")
                    .clicked()
                {
                    self.export_dialog(ctx);
                }
            }
        });
        if let Some(p) = &self.image_path {
            ui.label(
                egui::RichText::new(p.file_name().and_then(|s| s.to_str()).unwrap_or("")).small(),
            );
        }
        egui::CollapsingHeader::new("Double Exposure").show(ui, |ui| {
            ui.horizontal(|ui| {
                let has_primary = self.image.is_some();
                if ui
                    .add_enabled(has_primary, egui::Button::new("Open second…"))
                    .on_disabled_hover_text("Open the first image first")
                    .clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("Images", emulora_photo_input::RASTER_EXTENSIONS)
                        .add_filter("Camera RAW", emulora_photo_input::RAW_EXTENSIONS)
                        .pick_file()
                {
                    self.load_second_exposure(&path);
                }
                if self.second_exposure.is_some() && ui.button("Clear").clicked() {
                    self.clear_second_exposure();
                }
            });
            if let Some(layer) = &mut self.second_exposure {
                ui.label(
                    layer
                        .path
                        .file_name()
                        .unwrap_or(layer.path.as_os_str())
                        .to_string_lossy(),
                );
                if ui
                    .add(
                        egui::Slider::new(&mut layer.weight, 0.0..=1.0)
                            .text("Second exposure weight"),
                    )
                    .on_hover_text(
                        "The first exposure uses the remaining weight. At 0.5 the two are equal.",
                    )
                    .changed()
                {
                    self.exposure_changed();
                }
            }
            if let Some(error) = &self.second_exposure_error {
                ui.colored_label(ui.visuals().error_fg_color, error);
            }
        });
        ui.add_space(4.0);

        // ── Profiles ────────────────────────────────────────────────────
        egui::CollapsingHeader::new("Profiles")
            .default_open(true)
            .show(ui, |ui| {
                let film_changed =
                    profile_combo(ui, "film", "Film stock", &self.films, &mut self.film_name);
                if film_changed {
                    self.film_dev_times = Vec::new();
                    self.params.film_render.development_time = None;
                    if let Ok(film) = profile::load_profile_by_name(&self.data_dir, &self.film_name)
                    {
                        self.negative_bleach_available = film.supports_negative_bleach();
                        if !self.negative_bleach_available {
                            self.params.film_render.bleach_bypass = 0.0;
                        }
                        if !film.has_hanatos_surface() {
                            self.params.settings.apply_hanatos2025_adaptation_surface = false;
                        }
                        if !film.is_bw() {
                            self.params.camera.photographic_filter =
                                emulora_core::params::CameraFilter::Off;
                        }
                        // Slide/positive stocks have no print paper — they
                        // are scanned directly. Negatives print onto their
                        // paired `target_print`. Auto-follow the film type
                        // so switching stocks doesn't leave a wrong (or, for
                        // a paperless slide, a failed) render.
                        self.params.io.scan_film = film.is_positive();
                        self.film_dev_times = film.data.development_time.clone();
                        if let Some(target) = film.info.target_print.as_deref()
                            && self.papers.iter().any(|p| p.stock == target)
                            && self.print_name != target
                        {
                            self.print_name = target.to_string();
                            self.print_dev_times =
                                profile_dev_times(&self.data_dir, &self.print_name);
                            self.params.print_render.paper_grade = None;
                            self.params.print_render.development_time = None;
                        }
                    }
                    self.dirty = true;
                }
                if self.negative_bleach_available {
                    self.dirty |= ui.add(egui::Slider::new(&mut self.params.film_render.bleach_bypass, 0.0..=1.0)
                        .text("Negative bleach bypass")).changed();
                    if self.params.film_render.bleach_bypass > 0.0 {
                        self.dirty |= ui.add(egui::Slider::new(
                            &mut self.params.film_render.leuco_cyan_coupling, 0.0..=2.0,
                        ).text("Cyan dye loss")).on_hover_text("1 matches the original look. Lower values reduce the cyan cast on the print.").changed();
                    }
                }
                // B&W stocks are profiled at several development times —
                // pick one (longer = more contrast). Hidden for the
                // single-time / colour case.
                if self.film_dev_times.len() > 1
                    && dev_time_combo(
                        ui,
                        "film_dev_time",
                        "Development time",
                        &self.film_dev_times.clone(),
                        &mut self.params.film_render.development_time,
                    )
                {
                    self.dirty = true;
                }
                // Slide films are scanned directly, so the print paper is
                // unused — disable the picker and say why rather than
                // letting it silently affect nothing.
                if self.params.io.scan_film {
                    ui.label(
                        egui::RichText::new("Film scanned directly (no print paper).")
                            .italics()
                            .small(),
                    );
                }
                let paper_changed = ui
                    .add_enabled_ui(!self.params.io.scan_film, |ui| {
                        profile_combo(
                            ui,
                            "paper",
                            "Print paper",
                            &self.papers,
                            &mut self.print_name,
                        )
                    })
                    .inner;
                if paper_changed {
                    self.print_dev_times = profile_dev_times(&self.data_dir, &self.print_name);
                    self.params.print_render.paper_grade = None;
                    self.params.print_render.development_time = None;
                    self.dirty = true;
                }
                if !self.params.io.scan_film && self.papers.iter().any(|p| p.stock == self.print_name && p.color_paper) {
                    self.dirty |= ui.add(egui::Slider::new(&mut self.params.print_render.bleach_bypass, 0.0..=1.0)
                        .text("Print bleach bypass")).changed();
                }
                if !self.params.io.scan_film
                    && self.films.iter().any(|f| f.stock == self.film_name && f.hue_material)
                    && self.papers.iter().any(|p| p.stock == self.print_name && p.hue_material)
                {
                    let hue = ui.checkbox(&mut self.params.print_render.negative_hue, "Hue from negative")
                        .on_hover_text("Neutral filtration, sRGB output. Recovers fabric hues; grain can increase skin colour variation.");
                    self.dirty |= hue.changed();
                }
                if !self.params.io.scan_film
                    && self
                        .papers
                        .iter()
                        .any(|p| p.stock == self.print_name && p.graded_paper)
                {
                    use emulora_core::params::PaperGrade;
                    let mut grade = self.params.print_render.paper_grade.unwrap_or_default();
                    egui::ComboBox::from_label("Paper grade")
                        .selected_text(grade.label())
                        .show_ui(ui, |ui| {
                            for choice in PaperGrade::ALL {
                                if ui
                                    .selectable_value(&mut grade, choice, choice.label())
                                    .changed()
                                {
                                    self.params.print_render.paper_grade = Some(choice);
                                    self.dirty = true;
                                }
                            }
                        });
                }
                if !self.params.io.scan_film
                    && self.print_dev_times.len() > 1
                    && dev_time_combo(
                        ui,
                        "print_dev_time",
                        "Print development time",
                        &self.print_dev_times.clone(),
                        &mut self.params.print_render.development_time,
                    )
                {
                    self.dirty = true;
                }
            });

        // ── Exposure ────────────────────────────────────────────────────
        egui::CollapsingHeader::new("Exposure")
            .default_open(true)
            .show(ui, |ui| {
                let mut changed = false;
                changed |= ui
                    .checkbox(&mut self.params.camera.auto_exposure, "Auto exposure")
                    .changed();
                if self
                    .films
                    .iter()
                    .any(|f| f.stock == self.film_name && f.monochrome)
                {
                    use emulora_core::params::CameraFilter;
                    let camera = &mut self.params.camera;
                    let options = [
                        (CameraFilter::Off, "Original stock response"),
                        (CameraFilter::Clear, "Measured response, clear lens"),
                        (CameraFilter::Wratten8, "No. 8 yellow"),
                        (CameraFilter::Wratten12, "No. 12 deep yellow"),
                        (CameraFilter::Wratten25, "No. 25 red"),
                        (CameraFilter::Wratten29, "No. 29 deep red"),
                    ];
                    let selected = options
                        .iter()
                        .find(|(f, _)| *f == camera.photographic_filter)
                        .unwrap()
                        .1;
                    egui::ComboBox::from_label("Camera filter")
                        .selected_text(selected)
                        .show_ui(ui, |ui| {
                            for (filter, name) in options {
                                changed |= ui
                                    .selectable_value(&mut camera.photographic_filter, filter, name)
                                    .changed();
                            }
                        });
                    if camera.photographic_filter.has_glass() {
                        changed |= ui
                            .checkbox(&mut camera.compensate_filter, "Compensate filter exposure")
                            .on_hover_text(
                                "Restore the unfiltered neutral reference exposure for this film.",
                            )
                            .changed();
                    }
                }
                ui.collapsing("UV / IR cut", |ui| {
                    let camera = &mut self.params.camera;
                    for (name, cut, range) in [
                        ("UV", &mut camera.filter_uv, 380.0..=450.0),
                        ("IR", &mut camera.filter_ir, 600.0..=780.0),
                    ] {
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut cut[0], 0.0..=1.0)
                                    .text(format!("{name} strength")),
                            )
                            .changed();
                        if cut[0] > 0.0 {
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut cut[1], range)
                                        .clamping(egui::SliderClamping::Edits)
                                        .text(format!("{name} cutoff (nm)")),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::DragValue::new(&mut cut[2])
                                        .range(0.1..=f32::MAX)
                                        .clamp_existing_to_range(false)
                                        .speed(0.5)
                                        .prefix(format!("{name} transition "))
                                        .suffix(" nm"),
                                )
                                .changed();
                        }
                    }
                });
                if self.params.camera.auto_exposure {
                    let method = &mut self.params.camera.auto_exposure_method;
                    egui::ComboBox::from_label("Metering")
                        .selected_text(method.clone())
                        .show_ui(ui, |ui| {
                            for opt in [
                                "average",
                                "median",
                                "center_weighted",
                                "partial",
                                "matrix",
                                "multi_zone",
                                "highlight_weighted",
                                "balanced",
                                "center",
                                "protect_highlights",
                                "protect_shadows",
                            ] {
                                changed |=
                                    ui.selectable_value(method, opt.to_string(), opt).changed();
                            }
                        });
                }
                changed |= ui
                    .add(
                        egui::Slider::new(
                            &mut self.params.camera.exposure_compensation_ev,
                            -5.0..=5.0,
                        )
                        .text("EV compensation")
                        .step_by(0.1),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut self.params.camera.film_format_mm, 4.0..=120.0)
                            .text("Film format (mm)")
                            .logarithmic(true),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut self.params.camera.lens_blur_um, 0.0..=100.0)
                            .text("Lens blur (µm)"),
                    )
                    .changed();
                if changed {
                    self.dirty = true;
                }
            });

        // ── Halation ────────────────────────────────────────────────────
        egui::CollapsingHeader::new("Halation")
            .default_open(true)
            .show(ui, |ui| {
                let h = &mut self.params.film_render.halation;
                let mut changed = false;
                changed |= ui.checkbox(&mut h.active, "Active").changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut h.halation_amount, 0.0..=3.0)
                            .text("Halation amount"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut h.halation_spatial_scale, 0.1..=5.0)
                            .text("Halation scale"),
                    )
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut h.scatter_amount, 0.0..=3.0).text("Scatter amount"))
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut h.scatter_spatial_scale, 0.1..=5.0)
                            .text("Scatter scale"),
                    )
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut h.halation_n_bounces, 1..=5).text("Bounces"))
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut h.halation_bounce_decay, 0.0..=1.0)
                            .text("Bounce decay"),
                    )
                    .changed();
                changed |= ui
                    .checkbox(&mut h.halation_renormalize, "Renormalize")
                    .changed();
                if changed {
                    self.dirty = true;
                }
            });

        // ── DIR couplers ────────────────────────────────────────────────
        egui::CollapsingHeader::new("DIR couplers")
            .default_open(true)
            .show(ui, |ui| {
                let d = &mut self.params.film_render.dir_couplers;
                let mut changed = false;
                changed |= ui.checkbox(&mut d.active, "Active").changed();
                changed |= ui
                    .add(egui::Slider::new(&mut d.amount, 0.0..=2.0).text("Amount"))
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut d.diffusion_size_um, 0.0..=100.0)
                            .text("Diffusion size (µm)"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut d.diffusion_tail_um, 0.0..=400.0)
                            .text("Diffusion tail (µm)"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut d.diffusion_tail_weight, 0.0..=1.0)
                            .text("Tail weight"),
                    )
                    .changed();
                if changed {
                    self.dirty = true;
                }
            });

        // ── Diffusion filter (lens) ─────────────────────────────────────
        egui::CollapsingHeader::new("Diffusion filter (lens)")
            .default_open(true)
            .show(ui, |ui| {
                let df = &mut self.params.camera.diffusion_filter;
                let mut changed = false;
                changed |= ui.checkbox(&mut df.active, "Active").changed();
                egui::ComboBox::from_label("Family")
                    .selected_text(df.filter_family.clone())
                    .show_ui(ui, |ui| {
                        for fam in ["black_pro_mist", "glimmerglass", "pro_mist", "cinebloom"] {
                            changed |= ui
                                .selectable_value(&mut df.filter_family, fam.to_string(), fam)
                                .changed();
                        }
                    });
                changed |= ui
                    .add(egui::Slider::new(&mut df.strength, 0.0..=2.0).text("Strength"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut df.spatial_scale, 0.1..=3.0).text("Spatial scale"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut df.halo_warmth, -1.5..=1.5).text("Halo warmth"))
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut df.core_intensity, 0.0..=2.0).text("Core intensity"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut df.halo_intensity, 0.0..=2.0).text("Halo intensity"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut df.bloom_intensity, 0.0..=2.0)
                            .text("Bloom intensity"),
                    )
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut df.halo_size, 0.1..=3.0).text("Halo size"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut df.bloom_size, 0.1..=3.0).text("Bloom size"))
                    .changed();
                if changed {
                    self.dirty = true;
                }
            });

        // ── Grain ───────────────────────────────────────────────────────
        egui::CollapsingHeader::new("Grain")
            .default_open(true)
            .show(ui, |ui| {
                let g = &mut self.params.film_render.grain;
                let mut changed = false;
                changed |= ui.checkbox(&mut g.active, "Active").changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut g.agx_particle_area_um2, 0.05..=1.0)
                            .text("Particle area (µm²)"),
                    )
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut g.blur, 0.0..=3.0).text("Post-blur σ"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut g.n_sub_layers, 1..=4).text("Sub-layers"))
                    .changed();
                if changed {
                    self.dirty = true;
                }
            });

        // ── Glare ───────────────────────────────────────────────────────
        egui::CollapsingHeader::new("Glare")
            .default_open(false)
            .show(ui, |ui| {
                let g = self.params.scan_glare_mut();
                let mut changed = false;
                changed |= ui.checkbox(&mut g.active, "Active").changed();
                changed |= ui
                    .add(egui::Slider::new(&mut g.percent, 0.0..=0.2).text("Percent"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut g.roughness, 0.0..=2.0).text("Roughness"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut g.blur, 0.0..=5.0).text("Blur σ (px)"))
                    .changed();
                if changed {
                    self.dirty = true;
                }
            });

        // ── Print curves (s023 morph) ───────────────────────────────────
        if !self.params.io.scan_film {
            egui::CollapsingHeader::new("Print curves")
                .default_open(false)
                .show(ui, |ui| {
                    let m = &mut self.params.print_render.density_curves_morph;
                    let mut changed = false;
                    changed |= ui
                        .checkbox(&mut m.active, "Morph density curves")
                        .on_hover_text(
                            "Rebuild the print density curves from the profile's parametric \
                             model with coupled-gamma morphing. Off = evaluate the fitted curve without morphing.",
                        )
                        .changed();
                    if m.active {
                        changed |= ui
                            .add(egui::Slider::new(&mut m.gamma_factor, 0.5..=2.0).text("Gamma"))
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut m.gamma_factor_fast, 0.5..=2.0)
                                    .text("Gamma fast"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut m.gamma_factor_slow, 0.5..=2.0)
                                    .text("Gamma slow"),
                            )
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut m.gamma_factor_red, 0.5..=2.0).text("Gamma R"))
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut m.gamma_factor_green, 0.5..=2.0).text("Gamma G"),
                            )
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut m.gamma_factor_blue, 0.5..=2.0).text("Gamma B"))
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut m.developer_exhaustion, 0.0..=1.0)
                                    .text("Developer exhaustion"),
                            )
                            .changed();
                    }
                    if changed {
                        self.dirty = true;
                    }
                });
        }

        // ── Scanner ─────────────────────────────────────────────────────
        egui::CollapsingHeader::new("Scanner")
            .default_open(false)
            .show(ui, |ui| {
                let s = &mut self.params.scanner;
                let mut changed = false;
                changed |= ui
                    .add(egui::Slider::new(&mut s.lens_blur, 0.0..=5.0).text("Lens blur σ (px)"))
                    .changed();
                let [mut sigma, mut amount] = s.unsharp_mask;
                changed |= ui
                    .add(egui::Slider::new(&mut sigma, 0.0..=3.0).text("Unsharp σ (px)"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut amount, 0.0..=2.0).text("Unsharp amount"))
                    .changed();
                if changed {
                    s.unsharp_mask = [sigma, amount];
                }
                changed |= ui
                    .checkbox(&mut s.white_correction, "White correction")
                    .changed();
                if s.white_correction {
                    changed |= ui
                        .add(egui::Slider::new(&mut s.white_level, 0.5..=1.0).text("White level"))
                        .changed();
                }
                changed |= ui
                    .checkbox(&mut s.black_correction, "Black correction")
                    .changed();
                if s.black_correction {
                    changed |= ui
                        .add(egui::Slider::new(&mut s.black_level, 0.0..=0.5).text("Black level"))
                        .changed();
                }
                if changed {
                    self.dirty = true;
                }
            });

        // ── Color management ────────────────────────────────────────────
        egui::CollapsingHeader::new("Color management")
            .default_open(false)
            .show(ui, |ui| {
                let working_output = RgbColorSpace::from_name(&self.params.io.output_color_space)
                    .is_some_and(RgbColorSpace::is_linear_working_space);
                let algo = &mut self.params.io.output_gamut_compress.algorithm;
                let mut changed = false;
                // Only the ported modes are offered; cam16ucs is upstream's
                // default, oklch the lighter perceptual option. Enabling either
                // drops the preview off the GPU-resident fast path.
                egui::ComboBox::from_label("Gamut compression")
                    .selected_text(algo.clone())
                    .show_ui(ui, |ui| {
                        let choices: &[_] = if working_output {
                            &["off", "aces_rgc"]
                        } else {
                            &["off", "oklch", "oklrab", "cam16ucs", "aces_rgc"]
                        };
                        for &opt in choices {
                            changed |= ui.selectable_value(algo, opt.to_string(), opt).changed();
                        }
                    });
                // Input gamut compression — baked into the tc_lut at build time,
                // so changing it rebuilds the LUT on the next pass. "xy" is the
                // ACES-RGC-style radial compression toward the spectral locus.
                let in_algo = &mut self.params.io.input_gamut_compress.algorithm;
                egui::ComboBox::from_label("Input gamut compression")
                    .selected_text(in_algo.clone())
                    .show_ui(ui, |ui| {
                        for opt in ["off", "xy"] {
                            changed |= ui.selectable_value(in_algo, opt.to_string(), opt).changed();
                        }
                    });
                // CAT16 (vs CAT02) for the input chromatic adaptation feeding
                // Hanatos — better blue/violet behavior; matches upstream >=0.3.3.
                changed |= ui
                    .checkbox(
                        &mut self.params.settings.use_cat16,
                        "CAT16 input adaptation",
                    )
                    .changed();
                // RGB → film raw spectral upsampler. hanatos2025 is the default
                // spectral LUT; arctic2026beta04 is the new memory-color
                // reflectance LUT; mallett2019 is a faster matrix basis.
                let method = &mut self.params.settings.rgb_to_raw_method;
                egui::ComboBox::from_label("RGB→raw upsampling")
                    .selected_text(method.clone())
                    .show_ui(ui, |ui| {
                        for opt in ["hanatos2025", "arctic2026beta04", "mallett2019"] {
                            changed |= ui.selectable_value(method, opt.to_string(), opt).changed();
                        }
                    });
                if method == "hanatos2025" {
                    if self
                        .films
                        .iter()
                        .any(|f| f.stock == self.film_name && f.hanatos_surface)
                    {
                        changed |= ui
                            .checkbox(
                                &mut self.params.settings.apply_hanatos2025_adaptation_surface,
                                "Stock colour correction",
                            )
                            .changed();
                    }
                } else {
                    self.params.settings.apply_hanatos2025_adaptation_surface = false;
                }
                if changed {
                    self.dirty = true;
                }
            });

        // ── Enlarger ────────────────────────────────────────────────────
        if !self.params.io.scan_film {
            egui::CollapsingHeader::new("Enlarger")
                .default_open(false)
                .show(ui, |ui| {
                    let e = &mut self.params.enlarger;
                    let mut changed = false;
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut e.print_exposure, 0.1..=5.0)
                                .text("Print exposure")
                                .logarithmic(true),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut e.m_filter_shift, -50.0..=50.0)
                                .text("Magenta filter shift"),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut e.y_filter_shift, -50.0..=50.0)
                                .text("Yellow filter shift"),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut e.preflash_exposure, 0.0..=0.5)
                                .text("Preflash exposure"),
                        )
                        .on_hover_text(
                            "Uniform low pre-exposure of the print through the film base. \
                             Lifts shadow density and lowers print contrast. 0 = off.",
                        )
                        .changed();
                    if e.preflash_exposure > 0.0 {
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut e.preflash_m_filter_shift, -50.0..=50.0)
                                    .text("Preflash magenta shift"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut e.preflash_y_filter_shift, -50.0..=50.0)
                                    .text("Preflash yellow shift"),
                            )
                            .changed();
                    }
                    if changed {
                        self.dirty = true;
                    }
                });
        }

        // ── Output ──────────────────────────────────────────────────────
        egui::CollapsingHeader::new("Output")
            .default_open(false)
            .show(ui, |ui| {
                let io = &mut self.params.io;
                let mut changed = false;
                let mut scan_film = io.scan_film;
                changed |= ui
                    .checkbox(&mut scan_film, "Scan film (skip printing)")
                    .on_hover_text(
                        "Scan the developed film directly instead of printing onto paper. \
                         Auto-enabled for positive/slide stocks (no print paper); toggle \
                         manually to scan a negative as-is.",
                    )
                    .changed();
                if changed {
                    io.scan_film = scan_film;
                }
                changed |= ui
                    .add(
                        egui::Slider::new(&mut io.upscale_factor, 0.1..=1.0)
                            .text("Working resolution"),
                    )
                    .on_hover_text(
                        "Resize the working image before processing (Python upscale_factor). \
                         Lower = faster preview + export at reduced resolution; 1.0 = full \
                         resolution. The diffusion-filter cost scales with this.",
                    )
                    .changed();
                egui::ComboBox::new("output_color_space", "Color space")
                    .selected_text(&io.output_color_space)
                    .show_ui(ui, |ui| {
                        for space in RgbColorSpace::ALL {
                            if space != RgbColorSpace::Aces2065 {
                                let selected = ui
                                    .selectable_value(
                                        &mut io.output_color_space,
                                        space.name().into(),
                                        space.name(),
                                    )
                                    .changed();
                                if selected && space.is_linear_working_space() {
                                    io.output_cctf_encoding = false;
                                    if !matches!(
                                        io.output_gamut_compress.algorithm.as_str(),
                                        "off" | "aces_rgc"
                                    ) {
                                        io.output_gamut_compress.algorithm = "off".into();
                                    }
                                }
                                changed |= selected;
                            }
                        }
                    });
                let working_output = RgbColorSpace::from_name(&io.output_color_space)
                    .is_some_and(RgbColorSpace::is_linear_working_space);
                changed |= ui
                    .add_enabled(
                        !working_output,
                        egui::Checkbox::new(&mut io.output_cctf_encoding, "Encode output transfer"),
                    )
                    .changed();
                if changed {
                    self.dirty = true;
                }
            });

        // ── Metrics ─────────────────────────────────────────────────────
        ui.add_space(10.0);
        ui.separator();
        ui.add_space(6.0);
        ui.monospace(format!(
            "render:        {:>6.1} ms   {}",
            self.last_render_ms,
            fps_label(self.last_render_ms)
        ));
        ui.monospace(format!(
            "pipeline build:{:>6.1} ms",
            self.last_pipeline_build_ms
        ));
        ui.monospace(format!(
            "clone/scale:   {:>6.1} / {:>5.1} ms",
            self.last_input_clone_ms, self.last_scale_ms
        ));
        ui.monospace(format!("preview pack:  {:>6.1} ms", self.last_preview_ms));
        ui.monospace(format!(
            "worker total:  {:>6.1} ms",
            self.last_worker_total_ms
        ));
        ui.monospace(format!("backend: {}", self.backend.backend().name()));
        ui.label(egui::RichText::new(&self.status).small());
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        // First-paint hook: tag the wgpu Metal layer's colorspace as sRGB.
        // Has to happen here (not in `App::new`) because the CAMetalLayer
        // isn't wired up at construction time.
        #[cfg(target_os = "macos")]
        if !self.metal_colorspace_tagged {
            match tag_metal_layer_srgb(frame) {
                Ok(()) => {
                    eprintln!("[emulora] CAMetalLayer.colorspace = sRGB — tagged OK");
                    self.metal_colorspace_tagged = true;
                }
                Err(e) => {
                    eprintln!("[emulora] colorspace tag attempt: {e}");
                }
            }
        }
        let _ = frame;

        if self.dirty && self.image.is_some() {
            let now = Instant::now();
            let dirty_since = *self.dirty_since.get_or_insert(now);
            if self.render_job.is_some() {
                self.pending_dirty = true;
                self.dirty = false;
                self.dirty_since = None;
            } else {
                let elapsed = now.saturating_duration_since(dirty_since);
                if elapsed >= PREVIEW_DEBOUNCE {
                    self.dispatch_render(&ctx);
                    self.dirty = false;
                    self.dirty_since = None;
                } else {
                    ctx.request_repaint_after(PREVIEW_DEBOUNCE - elapsed);
                }
            }
        }
        if self.render_job.is_some() {
            ctx.request_repaint_after(IN_FLIGHT_REPAINT);
        }
        self.poll_render_job(&ctx);
        self.poll_export_job(&ctx);
        egui::Panel::right("controls")
            .resizable(false)
            .exact_size(340.0)
            .show(ui, |ui| {
                if let Some(notice) = self.backend_notice {
                    ui.label(notice);
                }
                egui::ScrollArea::vertical().show(ui, |ui| self.controls_panel(ui, &ctx));
            });
        egui::CentralPanel::default().show(ui, |ui| {
            // Clone the texture handle (cheap — internally `Arc`) so we
            // can take `&mut self` to mutate `zoom` / `pan` from the
            // closure without a borrow conflict on `self.output_tex`.
            let tex = self.output_tex.clone();
            if let Some(tex) = tex {
                self.draw_preview_with_zoom(ui, &tex);
            } else {
                ui.centered_and_justified(|ui| {
                    ui.label(egui::RichText::new("Drop or open an image to start.").size(18.0));
                });
            }
        });

        // Accept drag-and-dropped image files.
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| {
                    let path = f.path();
                    (!path.as_os_str().is_empty()).then(|| path.to_path_buf())
                })
                .collect()
        });
        if let Some(path) = dropped.into_iter().next() {
            self.load_image_from_path(&path);
        }
    }

    /// Called once when the window is closing. If an export is still
    /// in-flight, set the cancel flag and join the worker thread so
    /// the child process is SIGKILLed before the GUI exits. Without
    /// this the f64 CLI orphans into its own process group and keeps
    /// hammering the CPU long after the window is gone.
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        let Some(job) = self.export_job.take() else {
            return;
        };
        job.cancel.store(true, Ordering::SeqCst);
        if let Some(h) = job.handle {
            let _ = h.join();
        }
    }
}

/// Extract the human-readable payload from a caught panic. Panics carry
/// either a `&str` (literal messages) or a `String` (formatted ones);
/// anything else gets a generic label.
fn panic_message(panic: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = panic.downcast_ref::<&str>() {
        format!("panic: {s}")
    } else if let Some(s) = panic.downcast_ref::<String>() {
        format!("panic: {s}")
    } else {
        "panic (no message)".to_string()
    }
}

/// Find the data directory. Probes, in order:
///   1. `$EMULORA_DATA_DIR` — explicit override.
///   2. `<exe>/../Resources/data` — macOS `.app` bundle layout
///      (`Foo.app/Contents/MacOS/<exe>` → `Contents/Resources/data`).
///   3. `<exe>/data` — data shipped next to the binary.
///   4. `./data` — current working directory.
///   5. `<CARGO_MANIFEST_DIR>/../../data` — workspace root, for
///      `cargo run -p emulora-gui`.
///
/// Finder launches apps with `cwd=/`, so the exe-relative probes (2–3)
/// matter for a double-clicked `.app`. Falls back to `./data` so the
/// downstream loader surfaces a clear "profiles not found" error.
fn pick_data_dir() -> PathBuf {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = std::env::var_os("EMULORA_DATA_DIR") {
        candidates.push(PathBuf::from(dir));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("..").join("Resources").join("data"));
        candidates.push(dir.join("data"));
    }
    candidates.push(PathBuf::from("data"));
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        candidates.push(PathBuf::from(manifest).join("..").join("..").join("data"));
    }
    candidates
        .into_iter()
        .find(|p| p.is_dir())
        .unwrap_or_else(|| PathBuf::from("data"))
}

/// Scan `<data_dir>/profiles/*.json`, parse each profile's `info`, and
/// bucket the results by `info.support`. Films go into the first vec,
/// papers (and any other print-stage supports) into the second.
/// Each entry carries the filename stem (the unique loader key) plus a
/// human-readable display label.
fn scan_profiles(data_dir: &Path) -> (Vec<ProfileEntry>, Vec<ProfileEntry>) {
    let mut films = Vec::new();
    let mut papers = Vec::new();
    let dir = data_dir.join("profiles");
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return (films, papers);
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_lossy = name.to_string_lossy().to_string();
        let Some(stem) = name_lossy.strip_suffix(".json") else {
            continue;
        };
        let stock = stem.to_string();
        // Cheap probe: just deserialize the file's `info` field. We
        // could skip the rest of the profile but `Profile` already does
        // the right thing — and we pay this once at startup.
        let (
            display,
            is_paper,
            monochrome,
            color_paper,
            graded_paper,
            hue_material,
            hanatos_surface,
        ) = match profile::load_profile_by_name(data_dir, &stock) {
            Ok(p) => {
                let display = p.info.name.clone().unwrap_or_else(|| stock.clone());
                let is_paper = p.info.support == "paper" || p.info.stage == "printing";
                (
                    display,
                    is_paper,
                    p.is_bw(),
                    is_paper && p.is_color(),
                    p.data.paper_grades.is_some(),
                    p.is_color()
                        && if is_paper {
                            !p.is_positive()
                        } else {
                            p.is_negative()
                        },
                    p.has_hanatos_surface(),
                )
            }
            Err(_) => (stock.clone(), false, false, false, false, false, false),
        };
        let entry = ProfileEntry {
            hanatos_surface,
            hue_material,
            graded_paper,
            stock,
            display,
            monochrome,
            color_paper,
        };
        if is_paper {
            papers.push(entry);
        } else {
            films.push(entry);
        }
    }
    films.sort_by(|a, b| a.display.cmp(&b.display));
    papers.sort_by(|a, b| a.display.cmp(&b.display));
    (films, papers)
}

/// Combo box that picks one of `entries` by its `stock` id (the
/// underlying file stem) while showing `display` (the human-readable
/// name) as the label. Falls back to showing the raw stock id if no
/// entry with the current `selected_stock` exists.
/// Development-time family of a profile (empty for colour stocks or on
/// load failure — the picker hides itself for ≤1 entries either way).
fn profile_dev_times(data_dir: &Path, stock: &str) -> Vec<f64> {
    profile::load_profile_by_name(data_dir, stock)
        .map(|p| p.data.development_time)
        .unwrap_or_default()
}

/// Development-time picker for a B&W development-time family. `selection`
/// of `None` means the profile's default (the floor-middle entry, matching
/// upstream's `select_development_time`). Returns true when changed.
fn dev_time_combo(
    ui: &mut egui::Ui,
    salt: &str,
    label: &str,
    times: &[f64],
    selection: &mut Option<f64>,
) -> bool {
    // Same resolution as the render path, so the combo always highlights
    // exactly the entry the pipeline will use.
    let current_idx = profile::development_time_index(times, *selection);
    let mut changed = false;
    ui.label(label);
    egui::ComboBox::from_id_salt(salt)
        .selected_text(format!("{} min", times[current_idx]))
        .width(ui.available_width().min(280.0))
        .show_ui(ui, |ui| {
            for (i, t) in times.iter().enumerate() {
                if ui
                    .selectable_label(i == current_idx, format!("{t} min"))
                    .clicked()
                    && i != current_idx
                {
                    *selection = Some(*t);
                    changed = true;
                }
            }
        });
    changed
}

fn profile_combo(
    ui: &mut egui::Ui,
    salt: &str,
    label: &str,
    entries: &[ProfileEntry],
    selected_stock: &mut String,
) -> bool {
    ui.label(label);
    let display = entries
        .iter()
        .find(|e| &e.stock == selected_stock)
        .map(|e| e.display.clone())
        .unwrap_or_else(|| selected_stock.clone());
    let prev = selected_stock.clone();
    egui::ComboBox::from_id_salt(salt)
        .selected_text(&display)
        .width(ui.available_width().min(280.0))
        .show_ui(ui, |ui| {
            for entry in entries {
                ui.selectable_value(selected_stock, entry.stock.clone(), &entry.display);
            }
        });
    prev != *selected_stock
}

fn fps_label(ms: f32) -> &'static str {
    if ms < 16.0 {
        "60 fps"
    } else if ms < 33.0 {
        "30 fps"
    } else if ms < 67.0 {
        "15 fps"
    } else if ms < 200.0 {
        "5 fps"
    } else if ms < 400.0 {
        "2 fps"
    } else {
        ""
    }
}

fn pick_default_stock(entries: &[ProfileEntry], preferred: &str) -> String {
    if entries.iter().any(|e| e.stock == preferred) {
        preferred.to_string()
    } else {
        entries
            .first()
            .map(|e| e.stock.clone())
            .unwrap_or_else(|| preferred.to_string())
    }
}

/// Save the rendered pixels with their own encoding and original quantization.
fn save_image(out: &ImageBuf, path: &Path, color: PhotoColor) -> Result<()> {
    let format = PhotoFormat::from_path(path)?;
    if format == PhotoFormat::Tiff {
        let codes: Vec<u16> = out
            .data
            .par_iter()
            .map(|&v| (to_f32(v).clamp(0.0, 1.0) * 65535.0).round() as u16)
            .collect();
        format.write(
            path,
            color,
            out.width,
            out.height,
            PhotoPixels::Rgb16(&codes),
        )
    } else {
        let codes: Vec<u8> = out
            .data
            .par_iter()
            .map(|&v| (to_f32(v).clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        format.write(
            path,
            color,
            out.width,
            out.height,
            PhotoPixels::Rgb8(&codes),
        )
    }
}

/// Convert the pipeline's post-sRGB-encoded RGB ImageBuf into an RGBA preview.
/// The full output remains available for saving, but the interactive texture is
/// capped so a large RAW does not force a full-size upload into egui every pass.
fn make_preview_texture_data(
    out: &ImageBuf,
    max_side: usize,
    color: PhotoColor,
) -> PreviewTextureData {
    let src_w = out.width as usize;
    let src_h = out.height as usize;
    let max_src_dim = src_w.max(src_h).max(1);
    let scale_num = max_side.min(max_src_dim);
    let w = ((src_w * scale_num + max_src_dim / 2) / max_src_dim).max(1);
    let h = ((src_h * scale_num + max_src_dim / 2) / max_src_dim).max(1);
    let to_srgb = (color.space != RgbColorSpace::Srgb).then(|| {
        let (rgb_to_xyz, _) = color.space.d65_matrices();
        mat3_product_f64(XYZ_TO_SRGB_F64, rgb_to_xyz).map(|row| row.map(|v| v as f32))
    });
    let convert = to_srgb.is_some() || color.transfer != TransferFunction::Srgb;
    let mut rgba = vec![0u8; w * h * 4];
    rgba.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let gy = if h == src_h {
                y as f32
            } else {
                (y as f32 + 0.5) * (src_h as f32 / h as f32) - 0.5
            };
            let y0 = gy.floor().clamp(0.0, (src_h - 1) as f32) as usize;
            let y1 = (y0 + 1).min(src_h - 1);
            let ty = (gy - y0 as f32).clamp(0.0, 1.0);

            for x in 0..w {
                let gx = if w == src_w {
                    x as f32
                } else {
                    (x as f32 + 0.5) * (src_w as f32 / w as f32) - 0.5
                };
                let x0 = gx.floor().clamp(0.0, (src_w - 1) as f32) as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let tx = (gx - x0 as f32).clamp(0.0, 1.0);
                let p00 = (y0 * src_w + x0) * 3;
                let p10 = (y0 * src_w + x1) * 3;
                let p01 = (y1 * src_w + x0) * 3;
                let p11 = (y1 * src_w + x1) * 3;
                let dst = x * 4;

                let mut sample = std::array::from_fn(|c| {
                    let v00 = to_f32(out.data[p00 + c]);
                    let v10 = to_f32(out.data[p10 + c]);
                    let v01 = to_f32(out.data[p01 + c]);
                    let v11 = to_f32(out.data[p11 + c]);
                    let top = v00 + (v10 - v00) * tx;
                    let bot = v01 + (v11 - v01) * tx;
                    top + (bot - top) * ty
                });
                if convert {
                    let linear =
                        sample.map(|v| to_f32(color.transfer.decode(from_f32(v.clamp(0.0, 1.0)))));
                    let linear = to_srgb.map_or(linear, |matrix| mat3_mul(&matrix, linear));
                    sample = linear.map(|v| to_f32(srgb_encode(from_f32(v.clamp(0.0, 1.0)))));
                }
                for c in 0..3 {
                    row[dst + c] = (sample[c].clamp(0.0, 1.0) * 255.0).round() as u8;
                }
                row[dst + 3] = 255;
            }
        });
    PreviewTextureData { size: [w, h], rgba }
}

/// Upload the sRGB preview independently of the saved output primaries.
fn make_texture(ctx: &egui::Context, preview: PreviewTextureData) -> egui::TextureHandle {
    let color_image = egui::ColorImage::from_rgba_unmultiplied(preview.size, &preview.rgba);
    ctx.load_texture("emulora-output", color_image, egui::TextureOptions::LINEAR)
}

/// Locate the f64-built `emulora` CLI binary. Search order:
///   1. `$EMULORA_F64_CLI` — explicit override, full path.
///   2. `emulora-f64` next to the running GUI executable (release
///      builds: both binaries live in `target/release/`).
///   3. `emulora-f64` on `$PATH`.
///   4. `target/release/emulora-f64` relative to `CARGO_MANIFEST_DIR`
///      (handy when running via `cargo run`).
///
/// Returns a path that exists and is executable, or an explanatory
/// error pointing to the build command.
fn locate_f64_cli() -> Result<PathBuf, String> {
    if let Ok(p) = std::env::var("EMULORA_F64_CLI") {
        let path = PathBuf::from(&p);
        if path.is_file() {
            return Ok(path);
        }
        return Err(format!("EMULORA_F64_CLI points at {p} but no such file"));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        for name in f64_cli_names() {
            let p = dir.join(name);
            if p.is_file() {
                return Ok(p);
            }
        }
    }
    for name in f64_cli_names() {
        if let Some(p) = which_on_path(name) {
            return Ok(p);
        }
    }
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        for name in f64_cli_names() {
            let p = PathBuf::from(&manifest)
                .join("..")
                .join("..")
                .join("target")
                .join("release")
                .join(name);
            if p.is_file() {
                return Ok(p);
            }
        }
    }
    Err("no f64 CLI found. Build it with \
         `cargo build --locked --release -p emulora-cli --features precision-f64 \
         --bin emulora-f64 --target-dir target/f64`, then set EMULORA_F64_CLI \
         to target/f64/release/emulora-f64 (emulora-f64.exe on Windows), \
         or place the helper next to the GUI."
        .into())
}

fn f64_cli_names() -> &'static [&'static str] {
    if cfg!(windows) {
        &["emulora-f64.exe", "emulora-f64"]
    } else {
        &["emulora-f64"]
    }
}

/// Minimal PATH lookup so we don't pull in the `which` crate for one call.
fn which_on_path(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// RAII guard so the params tempfile is unlinked on every code path
/// (early `?` return, panic during `Command::output`, normal exit).
/// Without this, a failed `serde_json::to_writer` or a panic mid-spawn
/// would leak user-state JSON into the OS temp dir.
struct TempPath(PathBuf);

impl Drop for TempPath {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Run the f64 CLI as a child process. Writes the current
/// `RuntimeParams` to a temp JSON file, invokes
/// `emulora-f64 process …`, polls for completion while watching
/// `cancel`, and surfaces the CLI's stderr verbatim on failure. If
/// `cancel` is set the child is SIGKILLed and `Err("cancelled")` is
/// returned — this prevents the orphan-process / system-freeze bug
/// where closing the GUI mid-export left the CPU pipeline running.
#[allow(
    clippy::too_many_arguments,
    reason = "Pass the selected export route and worker paths through the existing CLI boundary."
)]
fn run_f64_export(
    cli_path: &Path,
    input: &Path,
    second: Option<(&Path, f32)>,
    output: &Path,
    film: &str,
    paper: &str,
    params: &emulora_core::params::RuntimeParams,
    data_dir: &Path,
    cancel: &AtomicBool,
) -> Result<()> {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let temp = TempPath(std::env::temp_dir().join(format!(
        "emulora-export-{}-{nanos}.json",
        std::process::id()
    )));
    {
        let f = std::fs::File::create(&temp.0)
            .with_context(|| format!("creating params tempfile {}", temp.0.display()))?;
        serde_json::to_writer(std::io::BufWriter::new(f), params)
            .context("serializing params to JSON")?;
    }

    let mut cmd = std::process::Command::new(cli_path);
    // Force the CPU backend: the wgpu shaders run f32 even in a
    // precision-f64 build (WGSL has no f64). Letting the child default
    // to GPU would silently demote the export back to f32 math.
    cmd.env("EMULORA_BACKEND", "cpu")
        .arg("process")
        .arg(input)
        .arg("-o")
        .arg(output)
        .arg("--film")
        .arg(film)
        .arg("--paper")
        .arg(paper)
        .arg("--params")
        .arg(&temp.0)
        .arg("--data-dir")
        .arg(data_dir)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    if params.io.scan_film {
        cmd.arg("--scan-film");
    }
    if let Some((path, weight)) = second {
        cmd.arg("--exposure-layer")
            .arg(path)
            .arg("--exposure-weight")
            .arg((1.0 - weight).to_string())
            .arg("--exposure-weight")
            .arg(weight.to_string());
    }

    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawning {}", cli_path.display()))?;

    // Poll loop. 100 ms is responsive to a Cancel click without
    // burning CPU while the export grinds through CPU f64 math.
    let status = loop {
        if let Some(s) = child.try_wait().context("waiting for f64 CLI")? {
            break s;
        }
        if cancel.load(Ordering::SeqCst) {
            let _ = child.kill();
            let _ = child.wait();
            anyhow::bail!("cancelled");
        }
        std::thread::sleep(Duration::from_millis(100));
    };

    // The child has exited; piped buffers are drained safely.
    let mut stderr_buf = String::new();
    if let Some(mut s) = child.stderr.take() {
        use std::io::Read;
        let _ = s.read_to_string(&mut stderr_buf);
    }

    if !status.success() {
        let trimmed = stderr_buf.trim();
        let code = status
            .code()
            .map(|c| c.to_string())
            .unwrap_or_else(|| "(signal)".into());
        anyhow::bail!(
            "f64 CLI exited {code} — {}",
            if trimmed.is_empty() {
                "(no stderr)"
            } else {
                trimmed
            }
        );
    }
    Ok(())
}

/// macOS only: walk from the eframe `RawWindowHandle` down to the
/// `CAMetalLayer` and tag its colorspace as sRGB. Without this the
/// metal layer's `colorspace` is null and macOS treats the framebuffer
/// pixels as raw display primaries — sRGB content rendered into a
/// wide-gamut panel comes out oversaturated. Setting the layer's
/// colorspace makes the OS gamut-map exactly like it does for a
/// regular sRGB-tagged PNG opened in Preview, so what you see in the
/// GUI matches what you export.
#[cfg(target_os = "macos")]
fn tag_metal_layer_srgb<H: raw_window_handle::HasWindowHandle>(h: &H) -> Result<(), String> {
    use core_graphics::color_space::{CGColorSpace, kCGColorSpaceSRGB};
    use foreign_types::ForeignType;
    use objc2::msg_send;
    use objc2::runtime::AnyObject;
    use raw_window_handle::RawWindowHandle;

    let handle = h
        .window_handle()
        .map_err(|e| format!("no window handle: {e}"))?;
    let RawWindowHandle::AppKit(appkit) = handle.as_raw() else {
        return Err("not an AppKit window".into());
    };
    let ns_view: *mut AnyObject = appkit.ns_view.as_ptr().cast();
    if ns_view.is_null() {
        return Err("ns_view is null".into());
    }

    // `kCGColorSpaceSRGB` is an extern static CFStringRef, accessing it
    // is unsafe in the 2024 edition's stricter model.
    let srgb_cs = unsafe { CGColorSpace::create_with_name(kCGColorSpaceSRGB) }
        .ok_or_else(|| "CGColorSpaceCreateWithName(sRGB) returned null".to_string())?;
    // `foreign_types::ForeignType::as_ptr` returns the opaque
    // `CGColorSpaceRef` (i.e. `*mut sys::CGColorSpace`). `setColorspace:`
    // is declared as taking a `CGColorSpaceRef`, whose ObjC type encoding
    // is `^{CGColorSpace=}`. A bare `*mut c_void` encodes as `^v`, which
    // objc2's debug-build argument-encoding verification rejects (the
    // release build skips that check, which is why only debug crashed).
    // Cast through a zero-field opaque struct whose `Encode` matches the
    // expected `^{CGColorSpace=}` so both builds pass the same pointer.
    #[repr(C)]
    struct CGColorSpaceOpaque {
        _private: [u8; 0],
    }
    // A pointer to this type encodes as `^{CGColorSpace=}` — what
    // `setColorspace:` expects. `RefEncode` (not `Encode`) is the trait
    // objc2 consults for a `*const T` argument.
    unsafe impl objc2::RefEncode for CGColorSpaceOpaque {
        const ENCODING_REF: objc2::Encoding =
            objc2::Encoding::Pointer(&objc2::Encoding::Struct("CGColorSpace", &[]));
    }
    let cs_ref = srgb_cs.as_ptr() as *const CGColorSpaceOpaque;

    // Only `CAMetalLayer` has a `colorspace` property; calling
    // `setColorspace:` on a plain `CALayer` is an unrecognized selector
    // (crash), so we always gate on `respondsToSelector:`.
    let selector = objc2::sel!(setColorspace:);
    unsafe {
        let root_layer: *mut AnyObject = msg_send![ns_view, layer];
        if root_layer.is_null() {
            return Err("ns_view.layer is null".into());
        }
        // Find the CAMetalLayer. wgpu-hal 24 (the raw-window-metal
        // approach) does NOT replace the view's layer: when the root
        // layer isn't already a CAMetalLayer — the default for an
        // eframe/winit NSView — it installs the metal layer as a
        // *sublayer*. So the root layer is a plain CALayer with no
        // `colorspace`; the layer we must tag is the metal sublayer.
        // (Older eframe set the view's own layer to the CAMetalLayer, so
        // check the root first and fall back to scanning sublayers.)
        let metal_layer = if msg_send![root_layer, respondsToSelector: selector] {
            root_layer
        } else {
            let sublayers: *mut AnyObject = msg_send![root_layer, sublayers];
            let mut found: *mut AnyObject = std::ptr::null_mut();
            if !sublayers.is_null() {
                let count: usize = msg_send![sublayers, count];
                for i in 0..count {
                    let sub: *mut AnyObject = msg_send![sublayers, objectAtIndex: i];
                    if !sub.is_null() && msg_send![sub, respondsToSelector: selector] {
                        found = sub;
                        break;
                    }
                }
            }
            found
        };
        if metal_layer.is_null() {
            // The metal sublayer may not exist yet on the first frame;
            // the caller retries until this succeeds.
            return Err("no CAMetalLayer on the view or its sublayers yet".into());
        }
        // CAMetalLayer.colorspace is `retain`-strong, so ObjC takes its
        // own reference; we can let `srgb_cs` drop after the call.
        let _: () = msg_send![metal_layer, setColorspace: cs_ref];
        tracing::info!("tagged CAMetalLayer.colorspace = sRGB");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_window_device_renders_in_the_gui_worker() {
        let Some(host) = emulora_gpu::wgpu_backend::WgpuBackend::new() else {
            assert!(
                std::env::var_os("EMULORA_REQUIRE_GPU").is_none(),
                "Vulkan required"
            );
            return;
        };
        let (device, queue) = host.compute_device();
        let session =
            gpu_integration::attach_film_device(device, queue, Arc::new(std::sync::Mutex::new(())))
                .unwrap();
        let gpu = session.backend().wgpu_backend().unwrap();
        assert_eq!(gpu.compute_device(), (device, queue));
        let mut app = App::new(Arc::new(session), None);
        app.data_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        app.image = Some(Arc::new(ImageBuf::from_data(
            31,
            23,
            vec![emulora_math::precision::from_f32(0.18); 31 * 23 * 3],
        )));
        app.params.camera.auto_exposure = false;
        app.params.film_render.grain.active = false;
        let ctx = egui::Context::default();
        app.dispatch_render(&ctx);
        app.render_job
            .as_mut()
            .unwrap()
            .handle
            .take()
            .unwrap()
            .join()
            .unwrap();
        app.poll_render_job(&ctx);
        let (image, _) = app.output_image.as_ref().expect(&app.status);
        assert_eq!((image.width, image.height), (31, 23));
        assert!(image.data.iter().all(|value| value.is_finite()));
        assert!(app.status.ends_with("Vulkan"), "{}", app.status);
    }

    #[test]
    fn paper_grade_picker_follows_the_active_print_stock() {
        let mut app = App::new(Arc::new(RenderSession::cpu()), None);
        let ctx = egui::Context::default();
        for (scan, paper, visible) in [
            (false, "ilford_multigrade_iv_rc", true),
            (true, "ilford_multigrade_iv_rc", false),
            (false, "kodak_2302", false),
        ] {
            app.params.io.scan_film = scan;
            app.print_name = paper.into();
            let mut frame = ctx.run_ui(Default::default(), |ui| app.controls_panel(ui, &ctx));
            frame.textures_delta.clear();
            assert_eq!(
                frame.shapes.iter().any(
                    |s| matches!(&s.shape, egui::Shape::Text(t) if t.galley.text()=="Paper grade")
                ),
                visible
            );
        }
    }

    #[test]
    fn successive_photo_inputs_set_their_own_linear_primaries() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = App::new(Arc::new(RenderSession::cpu()), None);
        let rgb = image::RgbImage::from_pixel(16, 16, image::Rgb([128u8; 3]));
        for (name, space, expected) in [
            ("照片.JPG", "sRGB", 0.21586),
            ("linear.tiff", "ProPhoto RGB", 128.0 / 255.0),
            ("again.png", "sRGB", 0.21586),
        ] {
            let path = dir.path().join(name);
            rgb.save(&path).unwrap();
            app.load_image_from_path(&path);
            assert_eq!(app.image_path.as_ref(), Some(&path));
            assert_eq!(app.params.io.input_color_space, space);
            assert!(!app.params.io.input_cctf_decoding);
            assert!((app.image.as_ref().unwrap().data[0] - expected).abs() < 0.001);
        }
    }

    #[test]
    fn double_exposure_updates_the_save_buffer_and_keeps_valid_inputs_on_error() {
        let dir = tempfile::tempdir().unwrap();
        let first = dir.path().join("第一张 底片.png");
        let second = dir.path().join("第二张 底片.png");
        let wrong_size = dir.path().join("wrong size.png");
        let wrong_space = dir.path().join("wrong space.tiff");
        for (path, width, rgb) in [
            (&first, 16, [51, 84, 117]),
            (&second, 16, [189, 167, 155]),
            (&wrong_size, 8, [128; 3]),
            (&wrong_space, 16, [128; 3]),
        ] {
            image::RgbImage::from_pixel(width, 16, image::Rgb(rgb))
                .save(path)
                .unwrap();
        }

        let mut app = App::new(Arc::new(RenderSession::cpu()), None);
        let ctx = egui::Context::default();
        let finish_render = |app: &mut App| {
            app.render_job
                .as_mut()
                .unwrap()
                .handle
                .take()
                .unwrap()
                .join()
                .unwrap();
            app.poll_render_job(&ctx);
        };
        app.params.camera.auto_exposure = false;
        app.params.film_render.grain.active = false;
        app.params.io.upscale_factor = 0.5;
        app.load_image_from_path(&first);
        app.dispatch_render(&ctx);
        finish_render(&mut app);
        let first_pixel = app.output_image.as_ref().unwrap().0.data[0];

        app.dispatch_render(&ctx);
        app.load_second_exposure(&second);
        assert_eq!(app.second_exposure.as_ref().unwrap().weight, 0.5);
        finish_render(&mut app);
        assert!(
            app.output_image.is_none(),
            "pending single render was obsolete"
        );
        app.dispatch_render(&ctx);
        finish_render(&mut app);
        let (combined, _) = app.output_image.as_ref().unwrap();
        assert_eq!((combined.width, combined.height), (8, 8));
        let half_pixel = combined.data[0];
        assert!((half_pixel - first_pixel).abs() > 0.05);

        for (path, error) in [(&wrong_size, "8 × 16"), (&wrong_space, "ProPhoto RGB")] {
            app.load_second_exposure(path);
            assert!(app.second_exposure_error.as_ref().unwrap().contains(error));
            assert_eq!(app.second_exposure.as_ref().unwrap().path, second);
            assert_eq!(app.output_image.as_ref().unwrap().0.data[0], half_pixel);
        }

        app.second_exposure.as_mut().unwrap().weight = 1.0;
        app.exposure_changed();
        assert!(app.output_image.is_none());
        app.dispatch_render(&ctx);
        finish_render(&mut app);
        assert!((app.output_image.as_ref().unwrap().0.data[0] - half_pixel).abs() > 0.01);

        app.clear_second_exposure();
        assert!(app.second_exposure_error.is_none());
        assert!(app.output_image.is_none());
        app.dispatch_render(&ctx);
        finish_render(&mut app);
        assert_eq!(app.output_image.as_ref().unwrap().0.data[0], first_pixel);
    }

    #[test]
    fn print_controls_follow_preview_route() {
        let mut app = App::new(Arc::new(RenderSession::cpu()), None);
        let ctx = egui::Context::default();
        for (scan_film, stock, filtered, paper) in [
            (true, "kodak_doublex", true, "kodak_portra_endura"),
            (false, "kodak_doublex", false, "kodak_portra_endura"),
            (true, "kodak_gold_200", false, "kodak_portra_endura"),
            (false, "kodak_gold_200", false, "kodak_portra_endura"),
            (false, "fujifilm_provia_100f", false, "kodak_portra_endura"),
            (
                false,
                "ilford_hp5_plus_400",
                false,
                "ilford_multigrade_iv_rc",
            ),
        ] {
            app.print_name = paper.into();
            app.film_name = stock.into();
            app.params.camera.photographic_filter = if filtered {
                emulora_core::params::CameraFilter::Wratten25
            } else {
                emulora_core::params::CameraFilter::Off
            };
            app.params.io.scan_film = scan_film;
            let mut frame = ctx.run_ui(Default::default(), |ui| app.controls_panel(ui, &ctx));
            frame.textures_delta.clear();
            let labels: Vec<_> = frame
                .shapes
                .iter()
                .filter_map(|s| match &s.shape {
                    egui::Shape::Text(t) => Some(t.galley.text()),
                    _ => None,
                })
                .collect();
            assert_eq!(
                labels.contains(&"Print bleach bypass"),
                !scan_film && paper == "kodak_portra_endura"
            );
            assert!(labels.contains(&"UV / IR cut"));
            assert_eq!(
                labels.contains(&"Camera filter"),
                matches!(stock, "kodak_doublex" | "ilford_hp5_plus_400")
            );
            assert_eq!(labels.contains(&"Compensate filter exposure"), filtered);
            assert_eq!(
                labels.contains(&"Hue from negative"),
                !scan_film && stock == "kodak_gold_200"
            );
            assert!(labels.contains(&"Glare"));
            assert_eq!(labels.contains(&"Enlarger"), !scan_film);
            assert_eq!(labels.contains(&"Print curves"), !scan_film);
        }
    }
}
