// Printing stage: film CMY density → print log-exposure via spectral path.
//
// For each pixel:
//   1. Spectral density from CMY + channel_density + base_density
//   2. Light transmittance = 10^(-density) * enlarger_illuminant
//   3. Raw = sum(light * print_sensitivity) per channel
//   4. Normalize by midgray factor
//   5. log10(raw)

struct Params {
    width: u32,
    height: u32,
    n_wavelengths: u32,
    normalization_factor: f32,
    // Spatially-constant preflash exposure (per channel), added before log10.
    // Zero unless the enlarger preflash is active. vec3 is 16-byte aligned,
    // so it lands at offset 16 right after the four leading scalars.
    preflash: vec3<f32>,
    negative_amount: f32,
    cyan_max: f32,
    cyan_coupling: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> density_cmy: array<f32>;        // [H*W*3]
@group(0) @binding(2) var<storage, read> channel_density: array<f32>;    // [N_WL*3]
@group(0) @binding(3) var<storage, read> base_density: array<f32>;       // [N_WL]
@group(0) @binding(4) var<storage, read> illuminant: array<f32>;         // [N_WL]
@group(0) @binding(5) var<storage, read> sensitivity: array<f32>;        // [N_WL*3]
@group(0) @binding(6) var<storage, read_write> output: array<f32>;       // [H*W*3]

var<workgroup> spectral_rows: array<SpectralRow, SHARED_WAVELENGTHS>;

fn load_spectral_row(wl: u32) -> SpectralRow {
    let cd = wl * 3u;
    if wl >= arrayLength(&illuminant) || cd + 2u >= arrayLength(&sensitivity) {
        return SpectralRow(vec4<f32>(0.0), vec3<f32>(0.0));
    }
    let density = vec4<f32>(channel_density[cd], channel_density[cd + 1u],
        channel_density[cd + 2u], base_density[wl]);
    return spectral_row(density, illuminant[wl], vec3<f32>(sensitivity[cd], sensitivity[cd + 1u], sensitivity[cd + 2u]));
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
    var cmy = vec3<f32>(density_cmy[base], density_cmy[base + 1u], density_cmy[base + 2u]);
    var silver = 0.0;
    if params.negative_amount > 0.0 {
        let layer = negative_bleach_density(cmy, params.negative_amount, params.cyan_max, params.cyan_coupling);
        cmy = layer.xyz;
        silver = layer.w;
    }
    let film_opacity = film_coverage(pixel_idx);

    var raw = vec3<f32>(0.0);
    for (var wl = 0u; wl < shared_count; wl++) {
        raw += spectral_sample(spectral_rows[wl], cmy, silver, film_opacity);
    }
    for (var wl = SHARED_WAVELENGTHS; wl < params.n_wavelengths; wl++) {
        raw += spectral_sample(load_spectral_row(wl), cmy, silver, film_opacity);
    }

    let result = print_log_raw(raw, params.normalization_factor, params.preflash);
    output[base] = result.x;
    output[base + 1u] = result.y;
    output[base + 2u] = result.z;
}
