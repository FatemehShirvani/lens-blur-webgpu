// Global min/max linear depth over all peeled layers (empty pixels excluded).
// This is the coarsest level of the paper's min/max hierarchy: every lens ray is clamped to it.
// Positive floats keep their order when compared as u32 bit patterns, so integer atomics work.
@group(0) @binding(0) var depthLayers: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read_write> depthRange: array<atomic<u32>, 2>; // [min bits, max bits]

var<workgroup> localMin: atomic<u32>;
var<workgroup> localMax: atomic<u32>;

@compute @workgroup_size(8, 8) fn main(
  @builtin(global_invocation_id) id: vec3u,
  @builtin(local_invocation_index) localIndex: u32,
) {
  if (localIndex == 0u) {
    atomicStore(&localMin, 0xffffffffu);
    atomicStore(&localMax, 0u);
  }
  workgroupBarrier();
  let size = textureDimensions(depthLayers);
  if (id.x < size.x && id.y < size.y) {
    for (var k = 0u; k < textureNumLayers(depthLayers); k++) {
      let depth = textureLoad(depthLayers, vec2i(id.xy), k, 0).r;
      if (depth > 0.0) {
        atomicMin(&localMin, bitcast<u32>(depth));
        atomicMax(&localMax, bitcast<u32>(depth));
      }
    }
  }
  workgroupBarrier();
  if (localIndex == 0u) {
    atomicMin(&depthRange[0], atomicLoad(&localMin));
    atomicMax(&depthRange[1], atomicLoad(&localMax));
  }
}
