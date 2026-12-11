struct ApplyParams {
    inv_span: vec4<f32>,
    n_pixels: u32,
    display_toe: f32,
    guard_ap0: u32,
}

@group(0) @binding(0) var<uniform> params: ApplyParams;
@group(0) @binding(1) var<storage, read> input_cmy: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_rgb: array<f32>;
@group(0) @binding(3) var lut: texture_3d<f32>;
@group(0) @binding(4) var lut_sampler: sampler;

@group(0) @binding(5) var<uniform> physical: BakeParams;
@group(0) @binding(6) var<storage, read> spectra: array<BakeRow>;
@group(0) @binding(7) var<storage, read> log_exposure: array<f32>;
@group(0) @binding(8) var<storage, read> density_curves: array<f32>;

const SPECTRAL_LANES: u32 = 1024u;

fn decode_channel(e: f32) -> f32 {
    let a = abs(e);
    let v = select(pow((a + 0.055) / 1.055, 2.4), a / 12.92, a <= 0.04045);
    return select(v, -v, e < 0.0);
}

fn decode(value: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(decode_channel(value.x), decode_channel(value.y), decode_channel(value.z));
}

@compute @workgroup_size(1024)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    load_spectra(lid);
    if gid.x >= params.n_pixels {
        return;
    }
    let base = gid.x * 3u;
    let cmy = vec3<f32>(input_cmy[base], input_cmy[base + 1u], input_cmy[base + 2u]);
    let lattice = (cmy - physical.lo.xyz) * params.inv_span.xyz;
    let uvw = clamp(lattice, vec3<f32>(0.0), vec3<f32>(1.0));
    let size = f32(textureDimensions(lut).x);
    let tex_coord = (uvw * (size - 1.0) + 0.5) / size;
    let linear = decode(textureSampleLevel(lut, lut_sampler, tex_coord, 0.0).rgb);
    var rgb = select(clamp(linear, vec3<f32>(0.0), vec3<f32>(1.0)), linear, physical.scan_bw.w != 0.0);
    // Display encoding magnifies errors near the signed shaper's zero
    // crossing, especially for paper. Calibrated AP0 inversion is sensitive
    // at dense transmission and very close to the film's clear base.
    let display_toe = any(abs(linear) < vec3<f32>(params.display_toe));
    let sensitive_ap0 = params.guard_ap0 != 0u &&
        (any(linear < vec3<f32>(0.05)) || all(abs(cmy) < vec3<f32>(0.06)));
    if any(lattice != uvw) || display_toe || sensitive_ap0 {
        rgb = evaluate_post_negative(cmy, physical.scan_bw);
    }
    output_rgb[base] = rgb.x;
    output_rgb[base + 1u] = rgb.y;
    output_rgb[base + 2u] = rgb.z;
}
