struct Uniforms {
  viewProjection: mat4x4f,
  view: mat4x4f,
  model: mat4x4f,
  color: vec4f,
};
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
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
struct FragmentOutput {
  @location(0) color: vec4f,
  @location(1) linearDepth: f32,
};
@fragment fn fragmentMain(input: VertexOutput) -> FragmentOutput {
  let lightDirection = normalize(vec3f(0.35, 0.85, 0.45));
  let diffuse = max(dot(normalize(input.normal), lightDirection), 0.0);
  var output: FragmentOutput;
  output.color = vec4f(uniforms.color.rgb * (0.32 + 0.68 * diffuse), 1.0);
  output.linearDepth = input.viewDepth;
  return output;
}
