// Counts non-empty pixels per layer and pixels with invalid depth ordering.
// counts[4] is the number of pixels where a later layer is not deeper,
// or a non-empty layer appears after an empty one.
@group(0) @binding(0) var depthLayers: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read_write> counts: array<atomic<u32>, 5>;

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(depthLayers);
  if (id.x >= size.x || id.y >= size.y) { return; }
  if (textureLoad(depthLayers, vec2i(id.xy), i32(id.z), 0).r > 0.0) {
    atomicAdd(&counts[id.z], 1u);
  }
  if (id.z == 0u) {
    var previous = textureLoad(depthLayers, vec2i(id.xy), 0, 0).r;
    var invalid = false;
    for (var layer = 1u; layer < 4u; layer++) {
      let current = textureLoad(depthLayers, vec2i(id.xy), i32(layer), 0).r;
      if (current > 0.0 && (previous <= 0.0 || current <= previous)) {
        invalid = true;
      }
      previous = current;
    }
    if (invalid) { atomicAdd(&counts[4], 1u); }
  }
}
