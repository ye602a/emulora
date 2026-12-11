struct ApplyParams {
    lo: vec4<f32>,
    inv_span: vec4<f32>,
    n_pixels: u32,
    skip_clamp: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: ApplyParams;
@group(0) @binding(1) var<storage, read> input_cmy: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_rgb: array<f32>;
@group(0) @binding(3) var lut: texture_3d<f32>;
@group(0) @binding(4) var lut_sampler: sampler;

fn decode_channel(e: f32) -> f32 {
    let a = abs(e);
    let v = select(pow((a + 0.055) / 1.055, 2.4), a / 12.92, a <= 0.04045);
    return select(v, -v, e < 0.0);
}

fn decode(value: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(decode_channel(value.x), decode_channel(value.y), decode_channel(value.z));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= params.n_pixels {
        return;
    }
    let base = idx * 3u;
    let cmy = vec3<f32>(input_cmy[base], input_cmy[base + 1u], input_cmy[base + 2u]);
    let uvw = clamp((cmy - params.lo.xyz) * params.inv_span.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
    let size = f32(textureDimensions(lut).x);
    let tex_coord = (uvw * (size - 1.0) + 0.5) / size;
    let linear = decode(textureSampleLevel(lut, lut_sampler, tex_coord, 0.0).rgb);
    let rgb = select(clamp(linear, vec3<f32>(0.0), vec3<f32>(1.0)), linear, params.skip_clamp != 0u);
    output_rgb[base] = rgb.x;
    output_rgb[base + 1u] = rgb.y;
    output_rgb[base + 2u] = rgb.z;
}
