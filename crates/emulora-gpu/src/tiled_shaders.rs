//! Tile shader variants share the resident arithmetic. Only address calculations
//! change. Keep the substitutions checked against the shaders they adapt.
use std::sync::OnceLock;

fn substitute(source: &str, old: &str, new: &str) -> String {
    assert_eq!(source.matches(old).count(), 1, "tiled shader anchor: {old}");
    source.replace(old, new)
}

pub(super) fn border(source: &'static str) -> &'static str {
    use super::border_135_shaders as shaders;
    static HANATOS: OnceLock<String> = OnceLock::new();
    static MALLETT: OnceLock<String> = OnceLock::new();
    static PRINT: OnceLock<String> = OnceLock::new();
    static SCAN: OnceLock<String> = OnceLock::new();
    static LATENT: OnceLock<String> = OnceLock::new();
    let (slot, front) = if source == shaders::HANATOS_BORDER {
        (&HANATOS, true)
    } else if source == shaders::MALLETT_BORDER {
        (&MALLETT, true)
    } else if source == shaders::PRINT_BORDER {
        (&PRINT, false)
    } else if source == shaders::SCAN_BORDER {
        (&SCAN, false)
    } else {
        assert_eq!(source, shaders::LATENT_LOG_RAW);
        (&LATENT, false)
    };
    slot.get_or_init(|| {
        let raster = substitute(
            source,
            "vec2<u32>(pixel % film_border.canvas.x, pixel / film_border.canvas.x)",
            "film_border._pad0 + vec2<u32>(pixel % film_border.canvas.x, pixel / film_border.canvas.x)",
        );
        if front {
            // Tiled uploads have a sample at each local position. Keep the
            // full-frame gate checks and the original film-mm arithmetic.
            substitute(&raster, "(source.y * extent.x + source.x) * 3u", "pixel * 3u")
        } else {
            raster
        }
    })
}

const fn geometry_source() -> &'static str {
    "
struct TileCoordinates { origin: vec2<u32>, width: u32, canvas_width: u32 }
fn global_pixel(i: u32) -> u32 {
    let xy = tile_coordinates.origin + vec2<u32>(i % tile_coordinates.width, i / tile_coordinates.width);
    return xy.y * tile_coordinates.canvas_width + xy.x;
}
"
}

pub(super) const GRAIN_REFERENCE: &str =
    include_str!("../../emulora-shaders/wgsl/grain_reference.wgsl");
pub(super) const LAYERED_GRAIN: &str = concat!(
    include_str!("../../emulora-shaders/wgsl/grain_reference.wgsl"),
    include_str!("../../emulora-shaders/wgsl/grain_layers.wgsl")
);
pub(super) const SIMPLE_GRAIN: &str = concat!(
    include_str!("../../emulora-shaders/wgsl/grain_reference.wgsl"),
    include_str!("../../emulora-shaders/wgsl/grain.wgsl")
);
pub(super) const GLARE: &str = include_str!("../../emulora-shaders/wgsl/glare_gen.wgsl");

pub(super) fn random(source: &'static str) -> &'static str {
    static LAYERED: OnceLock<String> = OnceLock::new();
    static SIMPLE: OnceLock<String> = OnceLock::new();
    static GLARE_TILED: OnceLock<String> = OnceLock::new();
    let (slot, binding) = if source == LAYERED_GRAIN {
        (&LAYERED, 4)
    } else if source == SIMPLE_GRAIN {
        (&SIMPLE, 2)
    } else {
        assert_eq!(source, GLARE);
        (&GLARE_TILED, 2)
    };
    slot.get_or_init(|| {
        let shader = if source == GLARE {
            substitute(source, "splitmix32(idx)", "splitmix32(global_pixel(idx))")
        } else {
            let shader = substitute(source, GRAIN_REFERENCE, &substitute(GRAIN_REFERENCE,
                "let p=vec2<f32>(f32(i%width),f32(i/width));",
                "let p=vec2<f32>(tile_coordinates.origin + vec2<u32>(i%tile_coordinates.width,i/tile_coordinates.width));",
            ));
            let shader = substitute(&shader, "if(r.shape.w==0u){return i;}", "if(r.shape.w==0u){return global_pixel(i);}");
            if source == LAYERED_GRAIN {
                substitute(&shader, "select(p.shape.y,", "select(tile_coordinates.canvas_width,")
            } else {
                shader
            }
        };
        format!("{shader}\n{}\n@group(0) @binding({binding}) var<uniform> tile_coordinates: TileCoordinates;", geometry_source())
    })
}

pub(super) fn diffusion_upsample() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        let shader = substitute(
            include_str!("../../emulora-shaders/wgsl/diffusion_upsample_mix.wgsl"),
            "_p2: u32,",
            "_p2: u32,\n    high_origin: vec2<u32>,\n    low_origin: vec2<u32>,\n    low_extent: vec2<u32>,\n    _pad: vec2<u32>,",
        );
        let shader = substitute(&shader, "sy * params.in_w + sx", "(sy - params.low_origin.y) * params.in_w + (sx - params.low_origin.x)");
        let shader = shader.replace("params.in_w - 1u", "params.low_extent.x - 1u")
            .replace("params.in_h - 1u", "params.low_extent.y - 1u");
        let shader = substitute(&shader, "(f32(x) + 0.5)", "(f32(x + params.high_origin.x) + 0.5)");
        substitute(&shader, "(f32(y) + 0.5)", "(f32(y + params.high_origin.y) + 0.5)")
    })
}

pub(super) fn diffusion_downsample() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        let shader = substitute(
            include_str!("../../emulora-shaders/wgsl/downsample_area.wgsl"),
            "sx * params.factor",
            "params._p0 + sx * params.factor",
        );
        substitute(
            &shader,
            "sy * params.factor",
            "params._p1 + sy * params.factor",
        )
    })
}

pub(super) fn quantize_core() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        let shader = substitute(include_str!("../../emulora-shaders/wgsl/film_quantize.wgsl"), "unused1:u32 }", "unused1:u32, crop:vec4<u32> }");
        let shader = substitute(&shader, "@compute @workgroup_size(256)", "fn source_index(channel: u32) -> u32 {\n    let crop = parameters.crop;\n    let pixel = channel / 3u;\n    let x = crop.y + pixel % crop.w;\n    let y = crop.z + pixel / crop.w;\n    return (y * crop.x + x) * 3u + channel % 3u;\n}\n\n@compute @workgroup_size(256)");
        let shader = substitute(&shader, "source[first+1u]", "source[source_index(first+1u)]");
        substitute(&shader, "source[first]", "source[source_index(first)]")
    })
}
