@group(0) @binding(0) var<uniform> physical: BakeParams;
@group(0) @binding(1) var<storage, read> spectra: array<BakeRow>;
@group(0) @binding(2) var<storage, read> log_exposure: array<f32>;
@group(0) @binding(3) var<storage, read> density_curves: array<f32>;
@group(0) @binding(4) var lut: texture_storage_3d<rgba16float, write>;

const SPECTRAL_LANES: u32 = 64u;

fn encode_channel(v: f32) -> f32 {
    let a = abs(v);
    let e = select(1.055 * pow(max(a, 1e-20), 1.0 / 2.4) - 0.055, 12.92 * a, a <= 0.0031308);
    return select(e, -e, v < 0.0);
}

fn encode(value: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(encode_channel(value.x), encode_channel(value.y), encode_channel(value.z));
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    load_spectra(lid);
    let size = textureDimensions(lut).x;
    if any(gid >= vec3<u32>(size)) {
        return;
    }
    let cmy = physical.lo.xyz + (vec3<f32>(gid) / f32(size - 1u)) * physical.span.xyz;
    // Delay the output clamp until after interpolation. Clamping each node
    // first would bleed clipped nodes into their neighbours.
    let rgb = evaluate_post_negative(cmy, vec4<f32>(physical.scan_bw.xyz, 1.0));
    textureStore(lut, gid, vec4<f32>(encode(rgb), 1.0));
}
