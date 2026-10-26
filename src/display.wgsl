@group(0) @binding(0) var colorTexture: texture_2d<f32>;
@group(0) @binding(1) var depthTexture: texture_2d<f32>;

struct DisplaySettings { mode: u32, maxDepth: f32 };
@group(0) @binding(2) var<uniform> settings: DisplaySettings;

@vertex fn vertexMain(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
  let positions = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(positions[index], 0.0, 1.0);
}

@fragment fn fragmentMain(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let pixel = vec2i(position.xy);
  if (settings.mode == 0u) {
    return textureLoad(colorTexture, pixel, 0);
  }
  let depth = textureLoad(depthTexture, pixel, 0).r;
  if (depth <= 0.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let gray = 1.0 - clamp(depth / settings.maxDepth, 0.0, 1.0);
  return vec4f(gray, gray, gray, 1.0);
}
