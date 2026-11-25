// Counts the non-empty pixels (linear depth > 0) of every peeled layer. Dispatched with z = layer.
@group(0) @binding(0) var depthLayers: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read_write> counts: array<atomic<u32>, 4>;

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(depthLayers);
  if (id.x >= size.x || id.y >= size.y) { return; }
  if (textureLoad(depthLayers, vec2i(id.xy), i32(id.z), 0).r > 0.0) {
    atomicAdd(&counts[id.z], 1u);
  }
}
