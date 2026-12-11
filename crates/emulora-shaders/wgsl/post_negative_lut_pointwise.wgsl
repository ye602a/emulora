struct BakeParams {
    counts: vec4<u32>, // film wavelengths (zero for direct scan), scan wavelengths, curve size, uniform grid
    lo: vec4<f32>,
    span: vec4<f32>,
    print_flash_norm: vec4<f32>,
    print_bleach_gamma: vec4<f32>,
    scan_col0: vec4<f32>,
    scan_col1: vec4<f32>,
    scan_col2: vec4<f32>,
    scan_bw: vec4<f32>,
    scan_norm: vec4<f32>,
}

// The CPU packs the original density and response into two vec4s per row
// on a bake miss. Each workgroup shares the prepared wavelength rows.
struct BakeRow {
    density: vec4<f32>,
    response: vec4<f32>, // alpha holds the illuminant
}

var<workgroup> print_rows: array<SpectralRow, SHARED_WAVELENGTHS>;
var<workgroup> scan_rows: array<SpectralRow, SHARED_WAVELENGTHS>;

fn load_spectra(lid: u32) {
    for (var wl = lid; wl < physical.counts.x; wl += SPECTRAL_LANES) {
        let row = spectra[wl];
        print_rows[wl] = spectral_row(row.density, row.response.w, row.response.xyz);
    }
    for (var wl = lid; wl < physical.counts.y; wl += SPECTRAL_LANES) {
        let row = spectra[physical.counts.x + wl];
        scan_rows[wl] = spectral_row(row.density, row.response.w, row.response.xyz);
    }
    workgroupBarrier();
}

fn evaluate_post_negative(input_cmy: vec3<f32>, bw: vec4<f32>) -> vec3<f32> {
    var cmy = input_cmy;
    if physical.counts.x != 0u {
        let bleach = physical.print_bleach_gamma;
        var layer = vec4<f32>(cmy, 0.0);
        if bleach.x > 0.0 {
            layer = negative_bleach_density(cmy, bleach.x, bleach.y, bleach.z);
        }
        var raw = vec3<f32>(0.0);
        for (var wl = 0u; wl < physical.counts.x; wl++) {
            raw += spectral_sample(print_rows[wl], layer.xyz, layer.w, 1.0);
        }
        let log_raw = print_log_raw(raw, physical.print_flash_norm.w, physical.print_flash_norm.xyz);
        cmy = vec3<f32>(
            interp_channel(log_raw.x, bleach.w, 0u, physical.counts.z, physical.counts.w),
            interp_channel(log_raw.y, bleach.w, 1u, physical.counts.z, physical.counts.w),
            interp_channel(log_raw.z, bleach.w, 2u, physical.counts.z, physical.counts.w));
    }
    let layer = scan_density_layer(cmy, physical.scan_col0.w, physical.scan_col1.w, physical.scan_col2.w);
    var xyz = vec3<f32>(0.0);
    for (var wl = 0u; wl < physical.counts.y; wl++) {
        xyz += spectral_sample(scan_rows[wl], layer.xyz, layer.w, 1.0);
    }
    return scan_rgb(xyz / physical.scan_norm.x, physical.scan_col0.xyz, physical.scan_col1.xyz,
        physical.scan_col2.xyz, bw);
}
