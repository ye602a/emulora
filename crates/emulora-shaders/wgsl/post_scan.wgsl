// Final resident-chain post-scan pass:
// Clamp linear RGB to [0, 1] and apply the requested output transfer in place.
// Unclamped linear output bypasses this dispatch entirely.

struct Params {
    n_pixels: u32,
    transfer: u32, // emulora_math::precision::TransferFunction
    _pad: vec2<u32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> rgb: array<f32>;

fn srgb_encode(x_in: f32) -> f32 {
    let x = clamp(x_in, 0.0, 1.0);
    if x <= 0.0031308 {
        return 12.92 * x;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn encode_wide(x_in: f32) -> f32 {
    let x = clamp(x_in, 0.0, 1.0);
    switch params.transfer {
        case 2u: {
            return pow(x, 256.0 / 563.0);
        }
        case 3u: {
            if x <= 1.0 / 512.0 {
                return 16.0 * x;
            }
            return pow(x, 1.0 / 1.8);
        }
        case 4u: {
            if x < 0.018053968510807 {
                return 4.5 * x;
            }
            return 1.09929682680944 * pow(x, 0.45) - 0.09929682680944;
        }
        default: {
            return x;
        }
    }
}

@compute @workgroup_size(1024)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= params.n_pixels {
        return;
    }
    let base = idx * 3u;
    if params.transfer == 1u {
        rgb[base] = srgb_encode(rgb[base]);
        rgb[base + 1u] = srgb_encode(rgb[base + 1u]);
        rgb[base + 2u] = srgb_encode(rgb[base + 2u]);
    } else if params.transfer == 0u {
        rgb[base] = clamp(rgb[base], 0.0, 1.0);
        rgb[base + 1u] = clamp(rgb[base + 1u], 0.0, 1.0);
        rgb[base + 2u] = clamp(rgb[base + 2u], 0.0, 1.0);
    } else {
        rgb[base] = encode_wide(rgb[base]);
        rgb[base + 1u] = encode_wide(rgb[base + 1u]);
        rgb[base + 2u] = encode_wide(rgb[base + 2u]);
    }
}
