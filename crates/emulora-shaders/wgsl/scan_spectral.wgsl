// Scanning stage: density CMY → XYZ via spectral path.
//
// For each pixel:
//   1. Compute spectral density: d = cmy.r * channel_density[wl].r + cmy.g * ... + cmy.b * ...  + base_density[wl]
//   2. Transmittance: light = pow(10, -d) * illuminant[wl]
//   3. XYZ += light * cmf[wl]
//   4. XYZ /= normalization
//   5. RGB = xyz_to_rgb_matrix * XYZ

struct Params {
    width: u32,
    height: u32,
    n_wavelengths: u32,
    normalization: f32,
    col0: vec4<f32>, // w holds negative cyan coupling on film scans, print bypass amount on paper scans
    col1: vec4<f32>,
    col2: vec4<f32>,
    // B&W/slide scanner luminance remap: x=m, y=q, z=enable (0/1).
    // Mirrors ColorReference::xyz_scale — clip(m*Y+q, 0, 1)/(Y+1e-10) on the
    // pre-matrix scan XYZ. Identity (skipped) when z==0.
    // w=skip_clamp (0/1): when 1 the output is NOT clamped to [0,1] —
    // required for unclamped linear output and for downstream color operations
    // that need the out-of-gamut values.
    bw: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> density_cmy: array<f32>;        // [H*W*3]
@group(0) @binding(2) var<storage, read> channel_density: array<f32>;    // [N_WL*3]
@group(0) @binding(3) var<storage, read> base_density: array<f32>;       // [N_WL]
@group(0) @binding(4) var<storage, read> illuminant: array<f32>;         // [N_WL]
@group(0) @binding(5) var<storage, read> cmf_x: array<f32>;             // [N_WL]
@group(0) @binding(6) var<storage, read> cmf_y: array<f32>;             // [N_WL]
@group(0) @binding(7) var<storage, read> cmf_z: array<f32>;             // [N_WL]
@group(0) @binding(8) var<storage, read_write> output_rgb: array<f32>;  // [H*W*3]

var<workgroup> spectral_rows: array<SpectralRow, SHARED_WAVELENGTHS>;

fn load_spectral_row(wl: u32) -> SpectralRow {
    // The observer table can be shorter than the dye spectrum. The CPU
    // integral likewise stops at the last wavelength with a CMF.
    if wl >= arrayLength(&illuminant) || wl >= arrayLength(&cmf_x) {
        return SpectralRow(vec4<f32>(0.0), vec3<f32>(0.0));
    }
    let cd = wl * 3u;
    let density = vec4<f32>(channel_density[cd], channel_density[cd + 1u],
        channel_density[cd + 2u], base_density[wl]);
    return spectral_row(density, illuminant[wl], vec3<f32>(cmf_x[wl], cmf_y[wl], cmf_z[wl]));
}

@compute @workgroup_size(1024)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let shared_count = min(params.n_wavelengths, SHARED_WAVELENGTHS);
    if lid < shared_count {
        spectral_rows[lid] = load_spectral_row(lid);
    }
    // Even lanes outside the image must reach the barrier.
    workgroupBarrier();

    let pixel_idx = gid.x;
    let total_pixels = params.width * params.height;
    if pixel_idx >= total_pixels {
        return;
    }

    let base = pixel_idx * 3u;
    let cmy = vec3<f32>(density_cmy[base], density_cmy[base + 1u], density_cmy[base + 2u]);
    let layer = scan_density_layer(cmy, params.col0.w, params.col1.w, params.col2.w);
    let film_opacity = film_coverage(pixel_idx);

    var xyz = vec3<f32>(0.0);
    for (var wl = 0u; wl < shared_count; wl++) {
        xyz += spectral_sample(spectral_rows[wl], layer.xyz, layer.w, film_opacity);
    }
    for (var wl = SHARED_WAVELENGTHS; wl < params.n_wavelengths; wl++) {
        xyz += spectral_sample(load_spectral_row(wl), layer.xyz, layer.w, film_opacity);
    }

    let result = scan_rgb(xyz / params.normalization, params.col0.xyz, params.col1.xyz, params.col2.xyz, params.bw);
    output_rgb[base] = result.x;
    output_rgb[base + 1u] = result.y;
    output_rgb[base + 2u] = result.z;
}
