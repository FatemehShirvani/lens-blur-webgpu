@group(0) @binding(0) var colorLayers: texture_2d_array<f32>;
@group(0) @binding(1) var depthLayers: texture_2d_array<f32>;

struct DisplaySettings { mode: u32, maxDepth: f32, layer: u32, _pad: u32 };
@group(0) @binding(2) var<uniform> settings: DisplaySettings;

@vertex fn vertexMain(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
  let positions = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(positions[index], 0.0, 1.0);
}

@fragment fn fragmentMain(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let pixel = vec2i(position.xy);
  let depth = textureLoad(depthLayers, pixel, settings.layer, 0).r;
  // Empty pixels of deeper layers get a dim checkerboard so they are distinguishable from dark surfaces.
  if (depth <= 0.0 && settings.layer > 0u) {
    let checker = f32(((pixel.x / 12) + (pixel.y / 12)) % 2);
    let gray = 0.07 + 0.05 * checker;
    return vec4f(gray, gray, gray, 1.0);
  }
  if (settings.mode == 0u) {
    return textureLoad(colorLayers, pixel, settings.layer, 0);
  }
  if (depth <= 0.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let gray = 1.0 - clamp(depth / settings.maxDepth, 0.0, 1.0);
  return vec4f(gray, gray, gray, 1.0);
}
