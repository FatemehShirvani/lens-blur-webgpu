# Real-Time Lens Blur — WebGPU

Starter shell for implementing [*Real-Time Lens Blur Effects and Focus Control*](https://cg.skku.edu/pub/2010-lee-siggraph-xpdof) (Lee, Eisemann, and Seidel, 2010). The paper PDF is kept locally and is not included in this repository.

## Run

```sh
npm install
npm run dev
```

Open the local URL printed by Vite in a current Chrome or Edge browser. The scene shows ten large colored Stanford Bunnies in staggered foreground, middle, and background rows. Drag on the canvas to rotate the camera; use the mouse wheel to zoom. There is no depth-of-field effect yet.

### Layered representation (depth peeling)

Each frame renders the scene into **four layers**, each holding color (`rgba8unorm`) and positive camera-space Z (`r32float`) in a 2D texture array. Pass *i* reads layer *i − 1*'s depth and discards fragments that are not behind it, so the depth test keeps the next surface along each pixel's ray. Depth 0 marks an empty pixel; once empty, a pixel stays empty in all later layers.

The **Peeling** menu switches between:

- **Standard**: layer *i* is the *i*-th surface along the pixel's ray.
- **Extended umbra** (Lee et al. 2010, Sec. 3.1, Fig. 3): fragments closer than `d + x` are also skipped, with `x = d·s / (E − s)`, where `d` is the previous layer's depth, `s` the pixel's world-space width at `d`, and `E` the lens diameter (**Aperture** slider). Such surfaces lie in the umbra of the captured pixel and no lens ray can reach them, so layers are not wasted on them. If `E ≤ s` (pinhole), nothing behind layer 0 is kept.

**Layer** and **View** choose which layer and channel to display; empty pixels in layers 1–3 are drawn as a dim checkerboard. The line below the canvas reports the percentage of non-empty pixels per layer, computed on the GPU, for comparing the two peeling modes.

## Build

```sh
npm run build
```

The scene uses one mesh loaded from `public/models/stanford-bunny.obj`. The original Stanford Bunny scan is from the [Stanford Computer Graphics Laboratory](https://graphics.stanford.edu/data/3Dscanrep/); this OBJ copy comes from [common-3d-test-models](https://github.com/alecjacobson/common-3d-test-models). Lens rays, the min/max depth hierarchy, and focus controls are future steps.
