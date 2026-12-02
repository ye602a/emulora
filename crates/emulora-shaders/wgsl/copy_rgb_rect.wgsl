// Copy without resampling. Offsets and strides are in interleaved RGB words.
struct CopyRect {
    offsets: vec2<u32>,
    strides: vec2<u32>,
    size: vec2<u32>,
    padding: vec2<u32>,
}
@group(0) @binding(0) var<uniform> params: CopyRect;
@group(0) @binding(1) var<storage, read> source: array<u32>;
@group(0) @binding(2) var<storage, read_write> dest: array<u32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= params.size)) { return; }
    let src_index = params.offsets.x + id.y * params.strides.x + 3u * id.x;
    let dst_index = params.offsets.y + id.y * params.strides.y + 3u * id.x;
    dest[dst_index] = source[src_index];
    dest[dst_index + 1u] = source[src_index + 1u];
    dest[dst_index + 2u] = source[src_index + 2u];
}
