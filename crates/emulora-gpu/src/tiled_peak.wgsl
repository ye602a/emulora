@group(0) @binding(0) var<storage, read> tile_peak: array<f32>;
@group(0) @binding(1) var<storage, read_write> canvas_peak: array<f32>;

@compute @workgroup_size(1)
fn main() {
    canvas_peak[0] = max(canvas_peak[0], tile_peak[0]);
}
