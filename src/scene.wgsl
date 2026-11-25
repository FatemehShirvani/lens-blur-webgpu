// Scene pass used for every depth-peeling layer (Lee et al. 2010, Sec. 3.1).

struct Uniforms {
  viewProjection: mat4x4f,
  view: mat4x4f,
  model: mat4x4f,
  color: vec4f,
};
@group(0) @binding(0) var<uniform> uniforms: Uniforms;

const MODE_STANDARD = 0u;
const MODE_UMBRA = 1u;
struct Peel {
  layer: u32,       // index of the layer being written
  mode: u32,        // MODE_STANDARD or MODE_UMBRA
  aperture: f32,    // lens diameter E, in scene units
  pixelScale: f32,  // world-space pixel width per unit of depth: 2 tan(fovY / 2) / height
};
@group(1) @binding(0) var previousDepth: texture_2d<f32>; // linear depth of layer (i - 1); unused for layer 0
@group(1) @binding(1) var<uniform> peel: Peel;

struct VertexInput { @location(0) position: vec3f, @location(1) normal: vec3f };
struct VertexOutput {
  @builtin(position) clipPosition: vec4f,
  @location(0) normal: vec3f,
  @location(1) viewDepth: f32,
};
@vertex fn vertexMain(input: VertexInput) -> VertexOutput {
  var output: VertexOutput;
  let worldPosition = uniforms.model * vec4f(input.position, 1.0);
  output.clipPosition = uniforms.viewProjection * worldPosition;
  output.normal = normalize((uniforms.model * vec4f(input.normal, 0.0)).xyz);
  output.viewDepth = -(uniforms.view * worldPosition).z;
  return output;
}

// Length of the extended umbra behind a pixel captured at depth d (paper Fig. 3): x = d·s / (E − s).
// The pixel footprint s is treated as an occluder of the lens of diameter E; no lens ray reaches
// any point between d and d + x behind it.
fn umbraOffset(d: f32) -> f32 {
  let s = d * peel.pixelScale;
  if (s >= peel.aperture) { return 1e30; } // lens no wider than the pixel: the umbra never ends
  return d * s / (peel.aperture - s);
}

struct FragmentOutput {
  @location(0) color: vec4f,
  @location(1) linearDepth: f32,
};
@fragment fn fragmentMain(input: VertexOutput) -> FragmentOutput {
  if (peel.layer > 0u) {
    let previous = textureLoad(previousDepth, vec2i(input.clipPosition.xy), 0).r;
    // Depth 0 marks "no data": once a pixel is empty it stays empty in every later layer.
    if (previous <= 0.0) { discard; }
    var offset = previous * 1e-5; // tiny tolerance so the previous surface itself is peeled away
    if (peel.mode == MODE_UMBRA) { offset += umbraOffset(previous); }
    if (input.viewDepth <= previous + offset) { discard; }
  }
  let lightDirection = normalize(vec3f(0.35, 0.85, 0.45));
  let diffuse = max(dot(normalize(input.normal), lightDirection), 0.0);
  var output: FragmentOutput;
  output.color = vec4f(uniforms.color.rgb * (0.32 + 0.68 * diffuse), 1.0);
  output.linearDepth = input.viewDepth;
  return output;
}
