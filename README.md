# Real-Time Lens Blur — WebGPU

Starter shell for implementing [*Real-Time Lens Blur Effects and Focus Control*](https://cg.skku.edu/pub/2010-lee-siggraph-xpdof) (Lee, Eisemann, and Seidel, 2010). The paper PDF is kept locally and is not included in this repository.

**Live demo:** https://fatemehshirvani.github.io/lens-blur-webgpu/

## Run

```sh
npm install
npm run dev
```

Open the local URL printed by Vite in a current Chrome or Edge browser. The scene shows ten large colored Stanford Bunnies in staggered foreground, middle, and background rows. Drag on the canvas to rotate the camera; use the mouse wheel to zoom. The default **Lens blur** view shows the depth-of-field result described below.

### Layered representation (depth peeling)

Each frame renders the scene into **four layers**, each holding color (`rgba8unorm`) and positive camera-space Z (`r32float`) in a 2D texture array. Pass *i* reads layer *i − 1*'s depth and discards fragments that are not behind it, so the depth test keeps the next surface along each pixel's ray. Depth 0 marks an empty pixel; once empty, a pixel stays empty in all later layers.

The **Peeling** menu switches between:

- **Standard**: layer *i* is the *i*-th surface along the pixel's ray.
- **Extended umbra** (Lee et al. 2010, Sec. 3.1, Fig. 3): fragments closer than `d + x` are also skipped, with `x = d·s / (E − s)`, where `d` is the previous layer's depth, `s` the pixel's world-space width at `d`, and `E` the lens diameter (**Aperture** slider). Such surfaces lie in the umbra of the captured pixel and no lens ray can reach them, so layers are not wasted on them. If `E ≤ s` (pinhole), nothing behind layer 0 is kept.

**Layer** and **View** choose which layer and channel to display; empty pixels in layers 1–3 are drawn as a dim checkerboard. The line below the canvas reports the percentage of non-empty pixels per layer and a GPU-computed depth-order validation count. A pass means that occupied layers are strictly farther than their predecessors and no surface appears after an empty layer. This checks the peeling data structure, not the accuracy of the final lens blur.

### Lens blur (thin-lens ray tracing through the layers)

The **Lens blur** view traces several rays per pixel (**Lens samples**) from points on a disk of diameter `E` (golden-angle spiral, rotated per pixel). Every ray of a pixel passes through the same point on the focal plane at depth `d_f` (**Focus** slider, or click the scene to focus on the surface under the cursor). Projected to the screen, a lens ray's position is linear in inverse depth, `s(w) = dir + a·(w − 1/d_f)`, so the tracer steps uniformly in `w` at about one pixel per step. At each step it compares the ray depth with all four layer depths at that pixel; the first front-to-back crossing (within a small thickness, to ignore jumps across silhouettes) returns that layer's color. The pixel's color is the average over all rays.

Rays are clamped to the global min/max depth of the layers, computed each frame by a compute pass ([src/range.wgsl](src/range.wgsl)). This is the coarsest level of the paper's min/max hierarchy; the full hierarchy (N-buffers) that narrows each ray further is the next step. The status line shows the smoothed frame interval.

### Validation views

The coverage line includes a depth-order violation count; **0 (PASS)** is required in both peeling modes while orbiting and zooming. **Pinhole error** compares a center-of-lens ray with the sharp layer-0 image. Black means they match; red marks a mismatch. These checks do not prove the accuracy of defocus blur. Also test visually that a small aperture approaches the sharp image and that clicking an object brings it into focus.

## Build

```sh
npm run build
```

The scene uses one mesh loaded from `public/models/stanford-bunny.obj`. The original Stanford Bunny scan is from the [Stanford Computer Graphics Laboratory](https://graphics.stanford.edu/data/3Dscanrep/); this OBJ copy comes from [common-3d-test-models](https://github.com/alecjacobson/common-3d-test-models). The full min/max depth hierarchy, lens aberrations, and expressive focus control are future steps.
