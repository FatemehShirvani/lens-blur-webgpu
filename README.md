# Real-Time Lens Blur — WebGPU

Starter shell for implementing [*Real-Time Lens Blur Effects and Focus Control*](https://cg.skku.edu/pub/2010-lee-siggraph-xpdof) (Lee, Eisemann, and Seidel, 2010). The paper PDF is kept locally and is not included in this repository.

## Run

```sh
npm install
npm run dev
```

Open the local URL printed by Vite in a current Chrome or Edge browser. The scene shows ten large colored Stanford Bunnies in staggered foreground, middle, and background rows. Drag on the canvas to rotate the camera; use the mouse wheel to zoom. There is no depth-of-field effect yet.

Use the **View** menu above the canvas to switch between color and linear depth. The scene pass writes color to an `rgba8unorm` texture and positive camera-space Z distance to an `r32float` texture. The depth view maps zero to white and the current camera distance plus 25 scene units to black; this display range follows zoom and does not alter the stored depth values. Empty pixels are black. A separate `depth24plus` attachment performs visibility testing.

## Build

```sh
npm run build
```

The scene uses one mesh loaded from `public/models/stanford-bunny.obj`. The original Stanford Bunny scan is from the [Stanford Computer Graphics Laboratory](https://graphics.stanford.edu/data/3Dscanrep/); this OBJ copy comes from [common-3d-test-models](https://github.com/alecjacobson/common-3d-test-models). Multiple depth layers, lens rays, and focus controls are future steps.
