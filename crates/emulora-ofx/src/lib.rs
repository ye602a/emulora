//! Minimal OpenFX discovery and versioned Mock Host transport.
#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicPtr, Ordering};

use emulora_core::{
    host::{
        FrameOutput, FrameSource, RenderError, RenderSession, Sink, TemporalGrain, TemporalMode,
    },
    params::RuntimeParams,
    pipeline::Pipeline,
    profile::load_profile_by_name,
};
use emulora_gpu::OutputError;
use emulora_math::{
    image::ImageBuf,
    precision::{from_f32, to_f32},
};

pub const OK: c_int = 0;
pub const FAILED: c_int = 1;
pub const MISSING_HOST_FEATURE: c_int = 4;
pub const UNSUPPORTED: c_int = 5;
pub const FORMAT: c_int = 7;
pub const MEMORY: c_int = 8;
pub const BAD_HANDLE: c_int = 9;
pub const VALUE: c_int = 11;
pub const REPLY_DEFAULT: c_int = 14;

pub const MOCK_SUITE: &CStr = c"org.emulora.MockRenderSuite";
pub const RGBA_F32_LINEAR: c_int = 1;
pub const STRAIGHT: c_int = 0;
pub const PREMULTIPLIED: c_int = 1;
pub const FROZEN: c_int = 0;
pub const INDEPENDENT: c_int = 1;
pub const CORRELATED: c_int = 2;

type Handle = *mut c_void;

// OpenFX core ABI definitions adapted from OpenFX 1.5.1 (BSD-3-Clause).
// Copyright OpenFX and contributors to the OpenFX project.
#[repr(C)]
pub struct OfxHost {
    pub host: Handle,
    pub fetch_suite: Option<unsafe extern "C" fn(Handle, *const c_char, c_int) -> *const c_void>,
}

#[repr(C)]
pub struct OfxPlugin {
    pub plugin_api: *const c_char,
    pub api_version: c_int,
    pub plugin_identifier: *const c_char,
    pub plugin_version_major: c_uint,
    pub plugin_version_minor: c_uint,
    pub set_host: unsafe extern "C" fn(*mut OfxHost),
    pub main_entry: unsafe extern "C" fn(*const c_char, *const c_void, Handle, Handle) -> c_int,
}

// The only instances constructed by this library are immutable descriptors
// with process-lifetime C string literals and function pointers.
struct StaticPlugin(OfxPlugin);
// SAFETY: the descriptor's raw pointers target immutable static C strings.
unsafe impl Sync for StaticPlugin {}

static HOST: AtomicPtr<OfxHost> = AtomicPtr::new(ptr::null_mut());
static PLUGIN: StaticPlugin = StaticPlugin(OfxPlugin {
    plugin_api: c"OfxImageEffectPluginAPI".as_ptr(),
    api_version: 1,
    plugin_identifier: c"org.emulora.film".as_ptr(),
    plugin_version_major: 0,
    plugin_version_minor: 4,
    set_host,
    main_entry,
});

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
}

impl Rect {
    fn size(self) -> Result<[u32; 2], c_int> {
        Ok([
            (i64::from(self.x2) - i64::from(self.x1))
                .try_into()
                .map_err(|_| VALUE)?,
            (i64::from(self.y2) - i64::from(self.y1))
                .try_into()
                .map_err(|_| VALUE)?,
        ])
    }

    fn contains(self, other: Self) -> bool {
        self.x1 <= other.x1 && self.y1 <= other.y1 && other.x2 <= self.x2 && other.y2 <= self.y2
    }

    fn intersect(self, other: Self) -> Self {
        Self {
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
            x2: self.x2.min(other.x2),
            y2: self.y2.min(other.y2),
        }
    }
}

/// The first pixel in bounds may be at either end of the allocation.
/// The host owns the allocation and the lease lasts through release_render.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ImageView {
    pub storage: *mut u8,
    pub storage_bytes: usize,
    pub first_pixel: usize,
    pub bounds: Rect,
    pub row_bytes: i32,
    pub format: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Keyframe {
    pub frame: f64,
    pub seed: u64,
    pub exposure_ev: f32,
    pub grain_strength: f32,
    pub temporal_mode: c_int,
    pub correlation_frames: u32,
}

/// V1 request. Source and render window use absolute source pixel coordinates.
/// film_x/y is the film position of (source_domain.x1, source_domain.y1).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RenderRequest {
    pub source: ImageView,
    pub output: ImageView,
    pub source_domain: Rect,
    pub render_window: Rect,
    pub film_x: i64,
    pub film_y: i64,
    pub alpha_mode: c_int,
    pub keyframe: Keyframe,
}

#[repr(C)]
pub struct MockRenderSuiteV1 {
    /// On success write one complete immutable snapshot at the requested time.
    pub acquire_render:
        Option<unsafe extern "C" fn(*const c_void, Handle, *mut RenderRequest) -> c_int>,
    pub release_render: Option<unsafe extern "C" fn(*const c_void, Handle)>,
    pub abort: Option<unsafe extern "C" fn(*const c_void, Handle) -> c_int>,
}

struct Instance {
    film: Pipeline,
    session: RenderSession,
}

#[unsafe(no_mangle)]
pub extern "C" fn OfxGetNumberOfPlugins() -> c_int {
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn OfxGetPlugin(index: c_int) -> *const OfxPlugin {
    if index == 0 { &PLUGIN.0 } else { ptr::null() }
}

/// Construct a mock instance with the built-in Portra 400 / Portra Endura recipe.
///
/// # Safety
/// data_dir is a readable NUL-terminated UTF-8 path. output is a writable
/// handle slot. Successful handles belong to the caller until destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn EmuloraOfxCreate(data_dir: *const c_char, output: *mut Handle) -> c_int {
    ffi_status(|| {
        if output.is_null() || !output.is_aligned() {
            return Err(BAD_HANDLE);
        }
        // SAFETY: this writable slot is supplied by the ABI caller.
        unsafe { output.write(ptr::null_mut()) };
        if data_dir.is_null() {
            return Err(VALUE);
        }
        // SAFETY: caller supplies a C string valid through this call.
        let path = Path::new(
            unsafe { CStr::from_ptr(data_dir) }
                .to_str()
                .map_err(|_| VALUE)?,
        );
        let stock = load_profile_by_name(path, "kodak_portra_400").map_err(|_| FAILED)?;
        let paper = load_profile_by_name(path, "kodak_portra_endura").map_err(|_| FAILED)?;
        let mut params = RuntimeParams::default();
        params.camera.auto_exposure = false;
        params.io.input_color_space = "sRGB".into();
        params.io.output_color_space = "sRGB".into();
        params.io.input_cctf_decoding = false;
        params.io.output_cctf_encoding = false;
        params.film_render.grain.active = false;
        let film = Pipeline::new_with_spectral(stock, paper, params, path).map_err(|_| FAILED)?;
        let instance = Box::new(Instance {
            film,
            session: RenderSession::cpu(),
        });
        // SAFETY: as above, and the host now owns this opaque allocation.
        unsafe { output.write(Box::into_raw(instance).cast()) };
        Ok(())
    })
}

/// # Safety
/// Supply a live instance handle once, after all renders have returned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn EmuloraOfxDestroy(instance: Handle) -> c_int {
    ffi_status(|| {
        let p = instance.cast::<Instance>();
        if p.is_null() || !p.is_aligned() {
            return Err(BAD_HANDLE);
        }
        // SAFETY: caller returns ownership of a quiescent instance.
        drop(unsafe { Box::from_raw(p) });
        Ok(())
    })
}

unsafe extern "C" fn set_host(host: *mut OfxHost) {
    HOST.store(host, Ordering::Release);
}

fn ffi_status(call: impl FnOnce() -> Result<(), c_int>) -> c_int {
    match catch_unwind(AssertUnwindSafe(call)) {
        Ok(Ok(())) => OK,
        Ok(Err(status)) => status,
        Err(_) => FAILED,
    }
}

fn suite() -> Result<&'static MockRenderSuiteV1, c_int> {
    let host = HOST.load(Ordering::Acquire);
    if !host.is_aligned() {
        return Err(BAD_HANDLE);
    }
    // SAFETY: OpenFX holds the host and all returned suites until unload.
    let host = unsafe { host.as_ref() }.ok_or(MISSING_HOST_FEATURE)?;
    let fetch = host.fetch_suite.ok_or(MISSING_HOST_FEATURE)?;
    let suite = unsafe { fetch(host.host, MOCK_SUITE.as_ptr(), 1) }.cast::<MockRenderSuiteV1>();
    if !suite.is_aligned() {
        return Err(MISSING_HOST_FEATURE);
    }
    let suite = unsafe { suite.as_ref() }.ok_or(MISSING_HOST_FEATURE)?;
    if suite.acquire_render.is_none() || suite.release_render.is_none() || suite.abort.is_none() {
        return Err(MISSING_HOST_FEATURE);
    }
    Ok(suite)
}

unsafe extern "C" fn main_entry(
    action: *const c_char,
    instance: *const c_void,
    input: Handle,
    _output: Handle,
) -> c_int {
    ffi_status(|| {
        if action.is_null() {
            return Err(VALUE);
        }
        // SAFETY: OpenFX supplies a valid C action string through the call.
        match unsafe { CStr::from_ptr(action) }.to_bytes() {
            b"OfxActionLoad" => {
                suite()?;
                Ok(())
            }
            b"OfxActionUnload" => {
                HOST.store(ptr::null_mut(), Ordering::Release);
                Ok(())
            }
            b"OfxImageEffectActionRender" => {
                let p = instance.cast::<Instance>();
                if !p.is_aligned() || input.is_null() {
                    return Err(BAD_HANDLE);
                }
                // SAFETY: the mock host presents a live opaque instance.
                let instance_ref = unsafe { p.as_ref() }.ok_or(BAD_HANDLE)?;
                let suite = suite()?;
                let mut request = std::mem::MaybeUninit::uninit();
                let acquire = suite.acquire_render.expect("validated suite");
                let release = suite.release_render.expect("validated suite");
                let abort = suite.abort.expect("validated suite");
                // SAFETY: the host initializes the request on success and leases its images.
                let status = unsafe { acquire(instance, input, request.as_mut_ptr()) };
                if status != OK {
                    return Err(status);
                }
                let _lease = Lease {
                    instance,
                    input,
                    release,
                };
                let request = unsafe { request.assume_init() };
                // SAFETY: the lease holds the source and output spans throughout render.
                unsafe { render(instance_ref, request, || abort(instance, input) != 0) }
            }
            _ => Err(REPLY_DEFAULT),
        }
    })
}

struct Lease {
    instance: *const c_void,
    input: Handle,
    release: unsafe extern "C" fn(*const c_void, Handle),
}

impl Drop for Lease {
    fn drop(&mut self) {
        // SAFETY: paired with exactly one successful acquire.
        unsafe { (self.release)(self.instance, self.input) };
    }
}

struct CheckedImage {
    storage: NonNull<u8>,
    first: i64,
    stride: i64,
    bounds: Rect,
}

const PIXEL_BYTES: i64 = size_of::<[f32; 4]>() as i64;

impl CheckedImage {
    fn new(view: ImageView) -> Result<Self, c_int> {
        if view.format != RGBA_F32_LINEAR {
            return Err(FORMAT);
        }
        let storage = NonNull::new(view.storage).ok_or(BAD_HANDLE)?;
        let [width, height] = view.bounds.size()?;
        let row = i64::from(width) * PIXEL_BYTES;
        let stride = i64::from(view.row_bytes);
        let first = i64::try_from(view.first_pixel).map_err(|_| VALUE)?;
        let allocation = i64::try_from(view.storage_bytes).map_err(|_| VALUE)?;
        if width == 0
            || height == 0
            || stride.abs() < row
            || view.storage_bytes > isize::MAX as usize
        {
            return Err(VALUE);
        }
        let last = first
            .checked_add(i64::from(height - 1) * stride)
            .ok_or(VALUE)?;
        let end = first.max(last).checked_add(row).ok_or(VALUE)?;
        if first.min(last) < 0 || end > allocation {
            return Err(VALUE);
        }
        Ok(Self {
            storage,
            first,
            stride,
            bounds: view.bounds,
        })
    }

    /// Coordinate lies in bounds; lease must make the underlying span valid.
    unsafe fn pixel(&self, x: i32, y: i32) -> *mut [f32; 4] {
        let y = i64::from(y) - i64::from(self.bounds.y1);
        let x = i64::from(x) - i64::from(self.bounds.x1);
        let offset = self.first + y * self.stride + x * PIXEL_BYTES;
        // SAFETY: bounds and the extreme row addresses have been validated.
        unsafe { self.storage.as_ptr().add(offset as usize).cast() }
    }
}

unsafe fn render(
    instance: &Instance,
    request: RenderRequest,
    cancelled: impl Fn() -> bool,
) -> Result<(), c_int> {
    if cancelled() {
        return Err(FAILED);
    }
    let source = CheckedImage::new(request.source)?;
    let output = CheckedImage::new(request.output)?;
    let domain = request.source_domain;
    let [width, height] = domain.size()?;
    let [roi_width, roi_height] = request.render_window.size()?;
    if width == 0 || height == 0 || !source.bounds.contains(domain) {
        return Err(VALUE);
    }
    let roi = request
        .render_window
        .intersect(output.bounds)
        .intersect(domain);
    if roi_width == 0 || roi_height == 0 || roi.x1 >= roi.x2 || roi.y1 >= roi.y2 {
        return Ok(());
    }
    let premultiplied = match request.alpha_mode {
        STRAIGHT => false,
        PREMULTIPLIED => true,
        _ => return Err(FORMAT),
    };
    let k = request.keyframe;
    let mode = match k.temporal_mode {
        FROZEN => TemporalMode::Frozen,
        INDEPENDENT => TemporalMode::Independent,
        CORRELATED => TemporalMode::Correlated {
            spacing: k.correlation_frames,
        },
        _ => return Err(VALUE),
    };
    if !k.exposure_ev.is_finite() || !(-24.0..=24.0).contains(&k.exposure_ev) {
        return Err(VALUE);
    }
    let gain = 2.0_f32.powf(k.exposure_ev);
    let n = width
        .checked_mul(height)
        .filter(|n| *n <= u32::MAX / 3)
        .ok_or(VALUE)? as usize;
    let mut rgb = Vec::new();
    let mut alpha = Vec::new();
    rgb.try_reserve_exact(n * 3).map_err(|_| MEMORY)?;
    alpha.try_reserve_exact(n).map_err(|_| MEMORY)?;
    for y in domain.y1..domain.y2 {
        if cancelled() {
            return Err(FAILED);
        }
        for x in domain.x1..domain.x2 {
            // SAFETY: the full Source RoD is included in the leased source view.
            let [r, g, b, a] = unsafe { source.pixel(x, y).read_unaligned() };
            if !(0.0..=1.0).contains(&a) {
                return Err(VALUE);
            }
            let color = if a == 0.0 {
                [0.0; 3]
            } else {
                let divisor = if premultiplied { a } else { 1.0 };
                [r, g, b].map(|v| v / divisor * gain)
            };
            if !color.into_iter().all(f32::is_finite) {
                return Err(VALUE);
            }
            rgb.extend(color.map(from_f32));
            alpha.push(a);
        }
    }

    if cancelled() {
        return Err(FAILED);
    }
    let rgb = ImageBuf::from_data(width, height, rgb);
    let grain = TemporalGrain {
        origin: [request.film_x, request.film_y],
        frame: k.frame,
        seed: k.seed,
        strength: k.grain_strength,
        mode,
    };
    let (frame, _) = instance
        .session
        .plan(
            &instance.film,
            FrameSource::Video { image: &rgb, grain },
            Sink::Float,
            Default::default(),
        )
        .and_then(|plan| plan.render())
        .map_err(render_status)?;
    let FrameOutput::Float(frame) = frame else {
        return Err(FAILED);
    };
    if [frame.width, frame.height] != [width, height] {
        return Err(FAILED);
    }
    // All inputs are now staged and cancellation can still prevent publication.
    if cancelled() {
        return Err(FAILED);
    }
    for y in roi.y1..roi.y2 {
        for x in roi.x1..roi.x2 {
            let row = (i64::from(y) - i64::from(domain.y1)) as usize;
            let col = (i64::from(x) - i64::from(domain.x1)) as usize;
            let i = row * width as usize + col;
            let a = alpha[i];
            let factor = if premultiplied || a == 0.0 { a } else { 1.0 };
            let i3 = i * 3;
            let rgba = [
                to_f32(frame.data[i3]) * factor,
                to_f32(frame.data[i3 + 1]) * factor,
                to_f32(frame.data[i3 + 2]) * factor,
                a,
            ];
            // SAFETY: ROI is clipped to output bounds, and source reads have ended.
            unsafe { output.pixel(x, y).write_unaligned(rgba) };
        }
    }
    Ok(())
}

fn render_status(error: RenderError) -> c_int {
    match error {
        RenderError::InvalidTemporalGrain | RenderError::Output(OutputError::InvalidImageData) => {
            VALUE
        }
        RenderError::UnsupportedRoute | RenderError::UnsupportedDevice => UNSUPPORTED,
        RenderError::Output(OutputError::DeviceLimitExceeded) => MEMORY,
        _ => FAILED,
    }
}
