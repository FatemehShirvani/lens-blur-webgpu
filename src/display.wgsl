@group(0) @binding(0) var colorLayers: texture_2d_array<f32>;
@group(0) @binding(1) var depthLayers: texture_2d_array<f32>;

const MODE_COLOR = 0u;
const MODE_DEPTH = 1u;
const MODE_LENS = 2u;
const MODE_PINHOLE_ERROR = 3u;
struct DisplaySettings {
  mode: u32,
  maxDepth: f32,        // depth mapped to black in the depth view
  layer: u32,           // layer shown in the color/depth views
  samples: u32,         // lens rays per pixel
  aperture: f32,        // lens diameter E (scene units)
  focusDistance: f32,   // d_f: depth that stays sharp
  tanHalfX: f32,        // tan(fovY / 2) * aspect
  tanHalfY: f32,        // tan(fovY / 2)
};
@group(0) @binding(2) var<uniform> settings: DisplaySettings;
@group(0) @binding(3) var<storage, read> depthRange: array<u32, 2>; // min/max depth bits from range.wgsl

const BACKGROUND = vec3f(0.025, 0.025, 0.03);
const LAYER_COUNT = 4;
const MAX_STEPS = 64.0;

@vertex fn vertexMain(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
  let positions = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(positions[index], 0.0, 1.0);
}

// ---------------------------------------------------------------------------------------------
// Thin-lens ray tracing through the layered image (Lee et al. 2010, Sec. 3.1).
//
// Camera space: lens centered at the origin in the plane z = 0, looking down −z; "depth" is the
// positive linear depth stored in the layers. A pixel whose center ray has direction (dir, −1)
// focuses at F = d_f · (dir, −1). The lens ray from aperture point a = (a.xy, 0) through F, at
// depth z, is P(z) = a + (z / d_f)(F − a). Its projection P.xy / z is linear in w = 1 / z:
//     s(w) = dir + a · (w − 1 / d_f)
// so stepping uniformly in w moves uniformly across the screen.
// ---------------------------------------------------------------------------------------------

struct Screen { size: vec2f, tanHalf: vec2f };

fn toPixel(s: vec2f, screen: Screen) -> vec2i {
  let ndc = s / screen.tanHalf;
  let p = vec2f((ndc.x + 1.0) * 0.5 * screen.size.x, (1.0 - ndc.y) * 0.5 * screen.size.y);
  // Rays leaving the image reuse the border pixels (no data exists outside the view).
  return clamp(vec2i(floor(p)), vec2i(0), vec2i(screen.size) - 1);
}

// Empty samples (depth 0) behave as infinitely far away, so a ray never crosses them.
fn layerDepth(pixel: vec2i, layer: i32) -> f32 {
  let depth = textureLoad(depthLayers, pixel, layer, 0).r;
  return select(depth, 1e30, depth <= 0.0);
}

fn traceLensRay(a: vec2f, dir: vec2f, invFocus: f32, w0: f32, w1: f32, screen: Screen) -> vec3f {
  // Screen-space length of the ray's footprint inside [zMin, zMax]; march about one pixel per step.
  let start = dir + a * (w0 - invFocus);
  let end = dir + a * (w1 - invFocus);
  let footprint = length((end - start) / screen.tanHalf * 0.5 * screen.size);
  let steps = u32(clamp(ceil(footprint), 1.0, MAX_STEPS));

  // diff = rayDepth − layerDepth. A hit is a sign change from in front (< 0) to behind (≥ 0),
  // close enough to count as the same surface rather than a jump across a silhouette.
  var previousDiff: array<f32, LAYER_COUNT>;
  var zPrevious = 1.0 / w0;
  let first = toPixel(start, screen);
  for (var k = 0; k < LAYER_COUNT; k++) { previousDiff[k] = zPrevious - layerDepth(first, k); }

  for (var i = 1u; i <= steps; i++) {
    let w = mix(w0, w1, f32(i) / f32(steps));
    let z = 1.0 / w;
    let pixel = toPixel(dir + a * (w - invFocus), screen);
    let thickness = (z - zPrevious) + 0.02 * z;
    for (var k = 0; k < LAYER_COUNT; k++) {
      let diff = z - layerDepth(pixel, k);
      if (previousDiff[k] < 0.0 && diff >= 0.0 && diff <= thickness) {
        return textureLoad(colorLayers, pixel, k, 0).rgb; // layers are depth-sorted: nearest hit wins
      }
      previousDiff[k] = diff;
    }
    zPrevious = z;
  }
  return BACKGROUND;
}

fn hash(p: vec2f) -> f32 {
  return fract(sin(dot(p, vec2f(12.9898, 78.233))) * 43758.5453);
}

fn lensBlur(pixelCenter: vec2f) -> vec3f {
  if (depthRange[0] == 0xffffffffu) { return BACKGROUND; } // nothing rendered
  let zMin = bitcast<f32>(depthRange[0]) * 0.999;
  let zMax = bitcast<f32>(depthRange[1]) * 1.001;
  let screen = Screen(vec2f(textureDimensions(depthLayers)), vec2f(settings.tanHalfX, settings.tanHalfY));
  let ndc = vec2f(2.0 * pixelCenter.x / screen.size.x - 1.0, 1.0 - 2.0 * pixelCenter.y / screen.size.y);
  let dir = ndc * screen.tanHalf;
  let invFocus = 1.0 / settings.focusDistance;

  // Aperture samples on a golden-angle (Vogel) spiral, rotated per pixel to trade banding for noise.
  let rotation = 6.2831853 * hash(pixelCenter);
  var sum = vec3f(0.0);
  for (var j = 0u; j < settings.samples; j++) {
    let radius = 0.5 * settings.aperture * sqrt((f32(j) + 0.5) / f32(settings.samples));
    let angle = f32(j) * 2.3999632 + rotation;
    let a = radius * vec2f(cos(angle), sin(angle));
    sum += traceLensRay(a, dir, invFocus, 1.0 / zMin, 1.0 / zMax, screen);
  }
  return sum / f32(settings.samples);
}

@fragment fn fragmentMain(@builtin(position) position: vec4f) -> @location(0) vec4f {
  if (settings.mode == MODE_LENS) {
    return vec4f(lensBlur(position.xy), 1.0);
  }
  let pixel = vec2i(position.xy);
  let depth = textureLoad(depthLayers, pixel, settings.layer, 0).r;
  if (settings.mode == MODE_PINHOLE_ERROR) {
    if (depthRange[0] == 0xffffffffu) { return vec4f(0.0, 0.0, 0.0, 1.0); }
    let screen = Screen(vec2f(textureDimensions(depthLayers)), vec2f(settings.tanHalfX, settings.tanHalfY));
    let ndc = vec2f(2.0 * position.x / screen.size.x - 1.0, 1.0 - 2.0 * position.y / screen.size.y);
    let rayColor = traceLensRay(vec2f(0.0), ndc * screen.tanHalf,
      1.0 / settings.focusDistance,
      1.0 / (bitcast<f32>(depthRange[0]) * 0.999),
      1.0 / (bitcast<f32>(depthRange[1]) * 1.001), screen);
    let expected = select(BACKGROUND, textureLoad(colorLayers, pixel, 0, 0).rgb,
      textureLoad(depthLayers, pixel, 0, 0).r > 0.0);
    let error = min(length(rayColor - expected) * 8.0, 1.0);
    return vec4f(error, 0.0, 0.0, 1.0);
  }
  // Empty pixels of deeper layers get a dim checkerboard so they are distinguishable from dark surfaces.
  if (depth <= 0.0 && settings.layer > 0u) {
    let checker = f32(((pixel.x / 12) + (pixel.y / 12)) % 2);
    let gray = 0.07 + 0.05 * checker;
    return vec4f(gray, gray, gray, 1.0);
  }
  if (settings.mode == MODE_COLOR) {
    return textureLoad(colorLayers, pixel, settings.layer, 0);
  }
  if (depth <= 0.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let gray = 1.0 - clamp(depth / settings.maxDepth, 0.0, 1.0);
  return vec4f(gray, gray, gray, 1.0);
}
