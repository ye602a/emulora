const LOG2_10: f32 = 3.3219280948873626;
const SHARED_WAVELENGTHS: u32 = 128u;

struct SpectralRow {
    density: vec4<f32>,
    weight: vec3<f32>,
}

// Bit classification also works with shader compilers that assume x == x.
fn spectral_is_nan(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7fffffffu) > 0x7f800000u;
}

fn spectral_weight(value: f32) -> f32 {
    return select(value, 0.0, spectral_is_nan(value));
}

fn spectral_row(density: vec4<f32>, illuminant: f32, response: vec3<f32>) -> SpectralRow {
    if spectral_is_nan(density.x) || spectral_is_nan(density.y) ||
       spectral_is_nan(density.z) || spectral_is_nan(density.w) {
        return SpectralRow(vec4<f32>(0.0), vec3<f32>(0.0));
    }
    return SpectralRow(density, spectral_weight(illuminant) * vec3<f32>(
        spectral_weight(response.x), spectral_weight(response.y), spectral_weight(response.z)));
}

fn spectral_sample(row: SpectralRow, cmy: vec3<f32>, silver: f32, opacity: f32) -> vec3<f32> {
    let cd = row.density;
    let d = cmy.r * cd.r + cmy.g * cd.g + cmy.b * cd.b + cd.w + silver;
    return exp2(-d * opacity * LOG2_10) * row.weight;
}

fn print_log_raw(raw: vec3<f32>, norm: f32, flash: vec3<f32>) -> vec3<f32> {
    return log(max(raw * norm + flash, vec3<f32>(0.0)) + vec3<f32>(1e-10)) / log(10.0);
}

fn scan_density_layer(input_cmy: vec3<f32>, col0_w: f32, col1_w: f32, col2_w: f32) -> vec4<f32> {
    var cmy = input_cmy;
    var silver = 0.0;
    if col1_w > 0.0 {
        let layer = negative_bleach_density(cmy, col1_w, col2_w, col0_w);
        cmy = layer.xyz;
        silver = layer.w;
    } else if col0_w > 0.0 {
        let d = max(cmy, vec3<f32>(0.0));
        let layers = d / (d + vec3<f32>(0.65));
        let weight = col0_w * (layers.r + layers.g + layers.b) / 3.0;
        cmy = mix(cmy, vec3<f32>(max(cmy.r, max(cmy.g, cmy.b))), weight);
        silver = 0.36 * weight;
    }
    return vec4<f32>(cmy, silver);
}

fn scan_rgb(input_xyz: vec3<f32>, col0: vec3<f32>, col1: vec3<f32>, col2: vec3<f32>, bw: vec4<f32>) -> vec3<f32> {
    var xyz = input_xyz;
    // B&W/slide luminance remap on the pre-matrix XYZ (the combined
    // CAT × xyz_to_rgb matrix is linear, so scaling here == scaling the
    // pre-CAT XYZ as the CPU LUT path does).
    if bw.z != 0.0 {
        let y = xyz.y;
        let scale = clamp(bw.x * y + bw.y, 0.0, 1.0) / (y + 1e-10);
        xyz = xyz * scale;
    }

    // XYZ → RGB via matrix multiply
    let rgb = mat3x3<f32>(col0, col1, col2) * xyz;

    return select(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), rgb, bw.w != 0.0);
}
