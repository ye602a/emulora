// Keep the same six-word stride as the Vulkan carry buffer. Four words
// retain the three centered states and the physical endpoint of this sweep.
@group(0) @binding(4) var<storage, read_write> carry: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) tid: vec3<u32>) {
    let t = tid.x;
    if t >= line_count() { return; }
    let line = line_at(t);
    if p.enabled[line.channel] == 0u {
        for (var i = 0u; i < line.length; i++) {
            let j = line.base + i * line.stride;
            dst[j] = src[j];
        }
        return;
    }
    let reverse = (p.shape.w & 1u) != 0u;
    let first_segment = (p.shape.w & 2u) != 0u;
    let k = poles(line.channel);
    let j = t * 6u;
    var s = vec3(0.0);
    var offset = src[line.base + select(0u, line.length - 1u, reverse) * line.stride];
    if !first_segment {
        s = vec3(carry[j], carry[j+1u], carry[j+2u]);
        offset = carry[j+3u];
    }
    for (var i = 0u; i < line.length; i++) {
        let ix = line.base + select(i, line.length - 1u - i, reverse) * line.stride;
        s = advance(src[ix] - offset, s, k);
        dst[ix] = s.x + offset;
    }
    carry[j] = s.x;
    carry[j+1u] = s.y;
    carry[j+2u] = s.z;
    carry[j+3u] = offset;
}
