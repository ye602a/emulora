use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use emulora_ofx::*;

const DOMAIN: Rect = Rect {
    x1: -9,
    y1: 23,
    x2: 24,
    y2: 44,
};

struct Pixels {
    bytes: Vec<u8>,
    bounds: Rect,
    first: usize,
    stride: i32,
}

impl Pixels {
    fn new(bounds: Rect, flipped: bool) -> Self {
        let row_bytes = (bounds.x2 - bounds.x1) * 16 + 13;
        let h = (bounds.y2 - bounds.y1) as usize;
        Self {
            bytes: vec![0xAC; 6 + row_bytes as usize * h],
            bounds,
            first: 3 + if flipped {
                (h - 1) * row_bytes as usize
            } else {
                0
            },
            stride: if flipped { -row_bytes } else { row_bytes },
        }
    }

    fn view(&mut self) -> ImageView {
        ImageView {
            storage: self.bytes.as_mut_ptr(),
            storage_bytes: self.bytes.len(),
            first_pixel: self.first,
            bounds: self.bounds,
            row_bytes: self.stride,
            format: RGBA_F32_LINEAR,
        }
    }

    fn offset(&self, x: i32, y: i32) -> usize {
        (self.first as i32 + (y - self.bounds.y1) * self.stride + (x - self.bounds.x1) * 16)
            as usize
    }

    fn set(&mut self, x: i32, y: i32, value: [f32; 4]) {
        let offset = self.offset(x, y);
        for (bytes, value) in self.bytes[offset..offset + 16]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(value)
        {
            bytes.copy_from_slice(&value.to_ne_bytes());
        }
    }

    fn get(&self, x: i32, y: i32) -> [f32; 4] {
        let i = self.offset(x, y);
        std::array::from_fn(|c| {
            f32::from_ne_bytes(self.bytes[i + c * 4..i + c * 4 + 4].try_into().unwrap())
        })
    }

    fn assert_padding(&self) {
        let width = (self.bounds.x2 - self.bounds.x1) as usize * 16;
        let stride = self.stride.unsigned_abs() as usize;
        let h = (self.bounds.y2 - self.bounds.y1) as usize;
        assert_eq!(&self.bytes[..3], &[0xAC; 3]);
        for row in self.bytes[3..3 + stride * h].chunks_exact(stride) {
            assert!(row[width..].iter().all(|&v| v == 0xAC));
        }
        assert_eq!(&self.bytes[3 + stride * h..], &[0xAC; 3]);
    }
}

struct Action {
    request: RenderRequest,
    fetch_status: c_int,
    abort_at: usize,
    acquisitions: AtomicUsize,
    releases: AtomicUsize,
    polls: AtomicUsize,
}

unsafe extern "C" fn acquire(
    _: *const c_void,
    action: *mut c_void,
    dst: *mut RenderRequest,
) -> c_int {
    let action = unsafe { &*action.cast::<Action>() };
    action.acquisitions.fetch_add(1, Relaxed);
    if action.fetch_status == OK {
        unsafe { dst.write(action.request) };
    }
    action.fetch_status
}

unsafe extern "C" fn release(_: *const c_void, action: *mut c_void) {
    unsafe { &*action.cast::<Action>() }
        .releases
        .fetch_add(1, Relaxed);
}

unsafe extern "C" fn abort(_: *const c_void, action: *mut c_void) -> c_int {
    let action = unsafe { &*action.cast::<Action>() };
    (action.polls.fetch_add(1, Relaxed) >= action.abort_at).into()
}

static MOCK: MockRenderSuiteV1 = MockRenderSuiteV1 {
    acquire_render: Some(acquire),
    release_render: Some(release),
    abort: Some(abort),
};

unsafe extern "C" fn fetch(
    host: *mut c_void,
    name: *const c_char,
    version: c_int,
) -> *const c_void {
    if host.is_null() || version != 1 || unsafe { CStr::from_ptr(name) } != MOCK_SUITE {
        ptr::null()
    } else {
        (&MOCK as *const MockRenderSuiteV1).cast()
    }
}

struct Host<'a> {
    descriptor: &'a OfxPlugin,
    instance: *mut c_void,
}

impl Host<'_> {
    fn render(&self, request: RenderRequest) {
        assert_eq!(self.try_render(request, OK, usize::MAX), OK);
    }

    fn try_render(&self, request: RenderRequest, fetch_status: c_int, abort_at: usize) -> c_int {
        let mut action = Action {
            request,
            fetch_status,
            abort_at,
            acquisitions: 0.into(),
            releases: 0.into(),
            polls: 0.into(),
        };
        let result = unsafe {
            (self.descriptor.main_entry)(
                c"OfxImageEffectActionRender".as_ptr(),
                self.instance,
                (&mut action as *mut Action).cast(),
                ptr::null_mut(),
            )
        };
        assert_eq!(action.acquisitions.load(Relaxed), 1);
        assert_eq!(
            action.releases.load(Relaxed),
            usize::from(fetch_status == OK)
        );
        result
    }
}

fn pixel_coords(rect: Rect) -> impl Iterator<Item = (i32, i32)> {
    (rect.y1..rect.y2).flat_map(move |y| (rect.x1..rect.x2).map(move |x| (x, y)))
}

fn rms(a: &Pixels, b: &Pixels) -> f64 {
    let sum: f64 = pixel_coords(DOMAIN)
        .map(|(x, y)| {
            let [r, g, b1, _] = a.get(x, y);
            let [r2, g2, b2, _] = b.get(x, y);
            [r - r2, g - g2, b1 - b2]
                .map(|d| f64::from(d).powi(2))
                .into_iter()
                .sum::<f64>()
        })
        .sum();
    (sum / f64::from((DOMAIN.x2 - DOMAIN.x1) * (DOMAIN.y2 - DOMAIN.y1) * 3)).sqrt()
}

#[test]
fn mock_openfx_host_renders_out_of_order_roi_and_video_keyframes() {
    assert_eq!(OfxGetNumberOfPlugins(), 1);
    assert!(OfxGetPlugin(-1).is_null());
    assert!(OfxGetPlugin(1).is_null());
    let descriptor = unsafe { &*OfxGetPlugin(0) };
    assert_eq!(descriptor.api_version, 1);
    assert_eq!(
        unsafe { CStr::from_ptr(descriptor.plugin_api) },
        c"OfxImageEffectPluginAPI"
    );
    let action = |name: &CStr| unsafe {
        (descriptor.main_entry)(name.as_ptr(), ptr::null(), ptr::null_mut(), ptr::null_mut())
    };
    let mut missing = OfxHost {
        host: ptr::null_mut(),
        fetch_suite: Some(fetch),
    };
    unsafe { (descriptor.set_host)(&mut missing) };
    assert_eq!(action(c"OfxActionLoad"), MISSING_HOST_FEATURE);
    let mut host_token = 1u8;
    let mut host = OfxHost {
        host: (&mut host_token as *mut u8).cast(),
        fetch_suite: Some(fetch),
    };
    unsafe { (descriptor.set_host)(&mut host) };
    assert_eq!(action(c"OfxActionLoad"), OK);
    assert_eq!(action(c"OfxActionUnknown"), REPLY_DEFAULT);

    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let path = CString::new(data.to_str().unwrap()).unwrap();
    let mut instance = ptr::null_mut();
    assert_eq!(
        unsafe { EmuloraOfxCreate(ptr::null(), &mut instance) },
        VALUE
    );
    assert!(instance.is_null());
    assert_eq!(
        unsafe { EmuloraOfxCreate(path.as_ptr(), &mut instance) },
        OK
    );
    let host = Host {
        descriptor,
        instance,
    };

    let mut source = Pixels::new(DOMAIN, true);
    for (x, y) in pixel_coords(DOMAIN) {
        let a = match (x + y) % 7 {
            0 => 0.0,
            1 => 0.4,
            _ => 1.0,
        };
        let v = 0.1 + ((x * y).rem_euclid(29) as f32) * 0.005;
        source.set(x, y, [a * v, a * 0.17, a * 0.15, a]);
    }
    source.set(DOMAIN.x1, DOMAIN.y1, [32.0, 40.0, 2.0, 0.0]);
    let mut full = Pixels::new(DOMAIN, false);
    let base = RenderRequest {
        source: source.view(),
        output: full.view(),
        source_domain: DOMAIN,
        render_window: DOMAIN,
        film_x: -581,
        film_y: 345,
        alpha_mode: PREMULTIPLIED,
        keyframe: Keyframe {
            frame: -4.0,
            seed: 650,
            exposure_ev: 0.0,
            grain_strength: 0.035,
            temporal_mode: INDEPENDENT,
            correlation_frames: 4,
        },
    };
    host.render(base);
    let tiles = [
        Rect {
            x1: 4,
            y1: 31,
            ..DOMAIN
        },
        Rect {
            x2: 4,
            y2: 31,
            ..DOMAIN
        },
        Rect {
            y1: 31,
            x2: 4,
            ..DOMAIN
        },
        Rect {
            x1: 4,
            y2: 31,
            ..DOMAIN
        },
    ];
    for rect in tiles.into_iter().chain([tiles[0]]) {
        let mut tile = Pixels::new(rect, true);
        // Destination is a tile-local view, with a global render window.
        host.render(RenderRequest {
            output: tile.view(),
            render_window: rect,
            ..base
        });
        for (x, y) in pixel_coords(rect) {
            assert_eq!(tile.get(x, y), full.get(x, y), "tile mismatch at {x},{y}");
            assert_eq!(tile.get(x, y)[3], source.get(x, y)[3]);
        }
        tile.assert_padding();
    }
    full.assert_padding();
    source.assert_padding();
    assert_eq!(full.get(DOMAIN.x1, DOMAIN.y1), [0.0; 4]);

    // An oversized destination view must preserve pixels outside renderWindow.
    let mut restricted = Pixels::new(DOMAIN, true);
    host.render(RenderRequest {
        output: restricted.view(),
        render_window: tiles[2],
        ..base
    });
    for (x, y) in pixel_coords(DOMAIN) {
        if pixel_coords(tiles[2]).any(|p| p == (x, y)) {
            assert_eq!(restricted.get(x, y), full.get(x, y));
        } else {
            let i = restricted.offset(x, y);
            assert_eq!(&restricted.bytes[i..i + 16], &[0xAC; 16]);
        }
    }
    restricted.assert_padding();

    let get_frame = |keyframe: Keyframe, film_x| {
        let mut output = Pixels::new(DOMAIN, true);
        host.render(RenderRequest {
            keyframe,
            film_x,
            output: output.view(),
            ..base
        });
        output
    };
    let key = base.keyframe;
    let next = get_frame(Keyframe { frame: -3.0, ..key }, base.film_x);
    let repeated = get_frame(key, base.film_x);
    assert_eq!(rms(&full, &repeated), 0.0);
    let independent = rms(&full, &next);
    assert!(independent > 1e-4);
    assert!(rms(&full, &get_frame(key, base.film_x + 1)) > 1e-4);
    let frozen = Keyframe {
        temporal_mode: FROZEN,
        ..key
    };
    assert_eq!(
        rms(
            &get_frame(frozen, base.film_x),
            &get_frame(
                Keyframe {
                    frame: 900.5,
                    ..frozen
                },
                base.film_x
            )
        ),
        0.0
    );
    let correlated = Keyframe {
        temporal_mode: CORRELATED,
        ..key
    };
    let adjacent = rms(
        &get_frame(correlated, base.film_x),
        &get_frame(
            Keyframe {
                frame: -3.0,
                ..correlated
            },
            base.film_x,
        ),
    );
    assert!(
        adjacent > 0.0 && adjacent < independent * 0.4,
        "{adjacent} {independent}"
    );
    let keyed = get_frame(
        Keyframe {
            exposure_ev: 1.0,
            ..key
        },
        base.film_x,
    );
    assert!(rms(&full, &keyed) > 1e-3);

    let mut untouched = Pixels::new(DOMAIN, true);
    let req = RenderRequest {
        output: untouched.view(),
        ..base
    };
    let bad_stride = RenderRequest {
        source: ImageView {
            row_bytes: 0,
            ..req.source
        },
        ..req
    };
    assert_eq!(host.try_render(bad_stride, OK, usize::MAX), VALUE);
    let short = RenderRequest {
        output: ImageView {
            storage_bytes: 24,
            ..req.output
        },
        ..req
    };
    assert_eq!(host.try_render(short, OK, usize::MAX), VALUE);
    let bad_format = RenderRequest {
        output: ImageView {
            format: 99,
            ..req.output
        },
        ..req
    };
    assert_eq!(host.try_render(bad_format, OK, usize::MAX), FORMAT);
    let partial_source = RenderRequest {
        source: ImageView {
            bounds: tiles[0],
            ..req.source
        },
        ..req
    };
    assert_eq!(host.try_render(partial_source, OK, usize::MAX), VALUE);
    let bad_timing = RenderRequest {
        keyframe: Keyframe {
            frame: f64::NAN,
            ..key
        },
        ..req
    };
    assert_eq!(host.try_render(bad_timing, OK, usize::MAX), VALUE);
    assert_eq!(host.try_render(req, MEMORY, usize::MAX), MEMORY);
    assert_eq!(host.try_render(req, OK, 0), FAILED);
    assert_eq!(
        host.try_render(req, OK, (DOMAIN.y2 - DOMAIN.y1) as usize + 2),
        FAILED
    );
    assert!(untouched.bytes.iter().all(|&v| v == 0xAC));

    // Source and destination may alias: all reads precede any output stores.
    host.render(RenderRequest {
        output: base.source,
        ..base
    });
    for (x, y) in pixel_coords(DOMAIN) {
        assert_eq!(source.get(x, y), full.get(x, y));
    }
    assert_eq!(unsafe { EmuloraOfxDestroy(instance) }, OK);
    assert_eq!(action(c"OfxActionUnload"), OK);
}
