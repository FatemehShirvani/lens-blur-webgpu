import { mat4, vec3 } from 'gl-matrix';
import shaderSource from './scene.wgsl?raw';
import displaySource from './display.wgsl?raw';
import coverageSource from './coverage.wgsl?raw';
import rangeSource from './range.wgsl?raw';
import './style.css';

function element<T extends HTMLElement>(selector: string): T {
  const found = document.querySelector<T>(selector);
  if (!found) throw new Error(`Missing page element ${selector}.`);
  return found;
}
const canvas = element<HTMLCanvasElement>('#viewport');
const status = element<HTMLParagraphElement>('#status');
const viewMode = element<HTMLSelectElement>('#view-mode');
const layerSelect = element<HTMLSelectElement>('#layer');
const peelMode = element<HTMLSelectElement>('#peel-mode');
const apertureSlider = element<HTMLInputElement>('#aperture');
const apertureValue = element<HTMLOutputElement>('#aperture-value');
const coverageText = element<HTMLParagraphElement>('#coverage');
const focusSlider = element<HTMLInputElement>('#focus');
const focusValue = element<HTMLOutputElement>('#focus-value');
const samplesSelect = element<HTMLSelectElement>('#samples');

/** Number of depth-peeled layers; four depths fit in one RGBA texture, as in the paper. */
const LAYER_COUNT = 4;
const FIELD_OF_VIEW = Math.PI / 4;

/** Slider 0–100 maps exponentially to a lens diameter E of 0.01–2 scene units. */
function apertureFromSlider(): number {
  return 0.01 * Math.pow(200, Number(apertureSlider.value) / 100);
}

type Mesh = { vertexBuffer: GPUBuffer; indexBuffer: GPUBuffer; indexCount: number };
type SceneObject = { mesh: Mesh; uniformBuffer: GPUBuffer; bindGroup: GPUBindGroup; model: mat4; color: [number, number, number, number] };

function showStatus(message: string, error = false): void {
  status.textContent = message;
  status.classList.toggle('error', error);
}

function createMesh(device: GPUDevice, vertices: Float32Array, indices: Uint32Array): Mesh {
  const vertexBuffer = device.createBuffer({ size: vertices.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  const indexBuffer = device.createBuffer({ size: indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(vertexBuffer, 0, vertices.slice().buffer as ArrayBuffer);
  device.queue.writeBuffer(indexBuffer, 0, indices.slice().buffer as ArrayBuffer);
  return { vertexBuffer, indexBuffer, indexCount: indices.length };
}

async function loadBunny(device: GPUDevice): Promise<Mesh> {
  const response = await fetch(`${import.meta.env.BASE_URL}models/stanford-bunny.obj`);
  if (!response.ok) throw new Error(`Could not load bunny mesh (${response.status}).`);
  const positions: number[] = [];
  const indices: number[] = [];
  for (const line of (await response.text()).split(/\r?\n/)) {
    if (line.startsWith('v ')) {
      const values = line.trim().split(/\s+/);
      positions.push(Number(values[1]), Number(values[2]), Number(values[3]));
    } else if (line.startsWith('f ')) {
      const corners = line.trim().split(/\s+/).slice(1).map((part) => Number(part.split('/')[0]) - 1);
      for (let i = 1; i + 1 < corners.length; i++) indices.push(corners[0], corners[i], corners[i + 1]);
    }
  }
  if (!positions.length || !indices.length) throw new Error('The bunny mesh has no geometry.');

  const minimum = [Infinity, Infinity, Infinity];
  const maximum = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < positions.length; i += 3) for (let axis = 0; axis < 3; axis++) {
    minimum[axis] = Math.min(minimum[axis], positions[i + axis]);
    maximum[axis] = Math.max(maximum[axis], positions[i + axis]);
  }
  const size = Math.max(...maximum.map((value, axis) => value - minimum[axis]));
  const centerX = (minimum[0] + maximum[0]) / 2;
  const centerZ = (minimum[2] + maximum[2]) / 2;
  for (let i = 0; i < positions.length; i += 3) {
    positions[i] = (positions[i] - centerX) / size;
    positions[i + 1] = (positions[i + 1] - minimum[1]) / size;
    positions[i + 2] = (positions[i + 2] - centerZ) / size;
  }

  const normals = new Float32Array(positions.length);
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i] * 3, b = indices[i + 1] * 3, c = indices[i + 2] * 3;
    const ab = vec3.fromValues(positions[b] - positions[a], positions[b + 1] - positions[a + 1], positions[b + 2] - positions[a + 2]);
    const ac = vec3.fromValues(positions[c] - positions[a], positions[c + 1] - positions[a + 1], positions[c + 2] - positions[a + 2]);
    const face = vec3.cross(vec3.create(), ab, ac);
    for (const vertex of [a, b, c]) {
      normals[vertex] += face[0]; normals[vertex + 1] += face[1]; normals[vertex + 2] += face[2];
    }
  }
  const vertices = new Float32Array(positions.length * 2);
  for (let i = 0; i < positions.length; i += 3) {
    const normal = vec3.normalize(vec3.create(), vec3.fromValues(normals[i], normals[i + 1], normals[i + 2]));
    vertices.set(positions.slice(i, i + 3), i * 2);
    vertices.set(normal, i * 2 + 3);
  }
  return createMesh(device, vertices, new Uint32Array(indices));
}

function createFloor(device: GPUDevice): Mesh {
  return createMesh(device, new Float32Array([
    -20, -0.02, -20, 0, 1, 0, 20, -0.02, -20, 0, 1, 0,
     20, -0.02,  20, 0, 1, 0, -20, -0.02, 20, 0, 1, 0,
  ]), new Uint32Array([0, 2, 1, 0, 3, 2]));
}


async function start(): Promise<void> {
  if (!navigator.gpu) return showStatus('WebGPU is unavailable. Use a current Chrome or Edge browser.', true);
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) return showStatus('No WebGPU adapter was found.', true);
  const device = await adapter.requestDevice();
  const context = canvas.getContext('webgpu');
  if (!context) return showStatus('Could not create the WebGPU canvas context.', true);
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });

  // --- Peeling pipeline: group 0 = per-object uniforms, group 1 = previous layer depth + peel settings.
  const objectLayout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
  ] });
  const peelLayout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
    { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
  ] });
  const module = device.createShaderModule({ code: shaderSource });
  const pipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [objectLayout, peelLayout] }),
    vertex: { module, entryPoint: 'vertexMain', buffers: [{ arrayStride: 24, attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },
      { shaderLocation: 1, offset: 12, format: 'float32x3' },
    ] }] },
    fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }, { format: 'r32float' }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
  });
  const peelUniforms = Array.from({ length: LAYER_COUNT }, () =>
    device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
  // Layer 0 never reads a previous layer, but its bind group still needs a texture.
  const dummyDepth = device.createTexture({ size: [1, 1], format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING });

  // --- Display pipeline: shows one layer's color or linear depth.
  const displayModule = device.createShaderModule({ code: displaySource });
  const displayLayout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d-array' } },
    { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' } },
    { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
    { binding: 3, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
  ] });
  const displayPipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [displayLayout] }),
    vertex: { module: displayModule, entryPoint: 'vertexMain' },
    fragment: { module: displayModule, entryPoint: 'fragmentMain', targets: [{ format }] },
    primitive: { topology: 'triangle-list' },
  });
  const displaySettings = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

  // --- Global depth range of all layers (computed on the GPU every frame, read by the lens tracer).
  const rangeModule = device.createShaderModule({ code: rangeSource });
  const rangeLayout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' } },
    { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
  ] });
  const rangePipeline = device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [rangeLayout] }),
    compute: { module: rangeModule, entryPoint: 'main' },
  });
  const rangeBuffer = device.createBuffer({ size: 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const rangeReset = new Uint32Array([0xffffffff, 0]);

  // --- Click-to-focus: reads layer-0 depth under the cursor.
  const focusReadback = device.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  let focusPending = false;

  // --- Coverage statistics: non-empty pixel count per layer, read back a few times per second.
  const coverageModule = device.createShaderModule({ code: coverageSource });
  const coverageLayout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' } },
    { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
  ] });
  const coveragePipeline = device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [coverageLayout] }),
    compute: { module: coverageModule, entryPoint: 'main' },
  });
  const validationBytes = 4 * (LAYER_COUNT + 1);
  const countBuffer = device.createBuffer({ size: validationBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  const readbackBuffer = device.createBuffer({ size: validationBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  let readbackPending = false;

  const bunny = await loadBunny(device);
  const floor = createFloor(device);
  const bunnyScale = 1.4;
  function object(mesh: Mesh, color: [number, number, number, number], x: number, z: number, scale: number): SceneObject {
    const model = mat4.create();
    mat4.translate(model, model, [x, 0, z]);
    const size = mesh === bunny ? scale * bunnyScale : scale;
    mat4.scale(model, model, [size, size, size]);
    const uniformBuffer = device.createBuffer({ size: 208, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const bindGroup = device.createBindGroup({ layout: objectLayout, entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
    ] });
    return { mesh, uniformBuffer, bindGroup, model, color };
  }
  const objects = [
    object(floor, [0.34, 0.36, 0.39, 1], 0, 0, 1),
    // Foreground: large silhouettes for testing partial occlusion.
    object(bunny, [0.95, 0.72, 0.28, 1], -2.3, 3.0, 2.55),
    object(bunny, [0.72, 0.42, 0.9, 1], 2.3, 3.2, 2.45),
    // Middle: a clear focal subject with neighbors at slightly different depths.
    object(bunny, [0.18, 0.55, 0.95, 1], -0.15, 0.5, 2.65),
    object(bunny, [0.95, 0.52, 0.68, 1], -3.1, -0.3, 2.2),
    object(bunny, [0.28, 0.85, 0.42, 1], 3.0, -0.6, 2.35),
    // Background: repeated colored subjects for focus selection.
    object(bunny, [0.98, 0.38, 0.22, 1], -1.65, -3.1, 2.4),
    object(bunny, [0.26, 0.82, 0.8, 1], 1.45, -3.5, 2.4),
    object(bunny, [0.9, 0.85, 0.38, 1], -3.0, -6.3, 2.25),
    object(bunny, [0.65, 0.78, 0.98, 1], 0.0, -6.7, 2.45),
    object(bunny, [0.97, 0.58, 0.24, 1], 3.0, -6.4, 2.3),
  ];

  const target = vec3.fromValues(0, 1.1, -1.5);
  let yaw = 0;
  let pitch = 0.22;
  let distance = 13.5;
  let draggingPointer: number | null = null;
  let lastX = 0;
  let lastY = 0;
  let downX = 0;
  let downY = 0;
  canvas.addEventListener('pointerdown', (event) => {
    if (event.button !== 0) return;
    draggingPointer = event.pointerId;
    lastX = downX = event.clientX;
    lastY = downY = event.clientY;
    canvas.setPointerCapture(event.pointerId);
    canvas.classList.add('dragging');
  });
  canvas.addEventListener('pointermove', (event) => {
    if (event.pointerId !== draggingPointer) return;
    yaw -= (event.clientX - lastX) * 0.005;
    pitch = Math.max(-1.4, Math.min(1.4, pitch + (event.clientY - lastY) * 0.005));
    lastX = event.clientX;
    lastY = event.clientY;
  });
  function stopDragging(event: PointerEvent): void {
    if (event.pointerId !== draggingPointer) return;
    draggingPointer = null;
    canvas.classList.remove('dragging');
  }
  canvas.addEventListener('pointerup', (event) => {
    // A click without dragging sets the focus distance to the surface under the cursor.
    const isClick = event.pointerId === draggingPointer && Math.hypot(event.clientX - downX, event.clientY - downY) < 4;
    stopDragging(event);
    if (isClick) focusAt(event);
  });
  canvas.addEventListener('pointercancel', stopDragging);
  canvas.addEventListener('wheel', (event) => {
    event.preventDefault();
    distance = Math.max(3, Math.min(35, distance * Math.exp(event.deltaY * 0.001)));
  }, { passive: false });

  function updateLabels(): void {
    apertureValue.textContent = `E = ${apertureFromSlider().toFixed(3)}`;
    focusValue.textContent = `d_f = ${Number(focusSlider.value).toFixed(2)}`;
  }
  apertureSlider.addEventListener('input', updateLabels);
  focusSlider.addEventListener('input', updateLabels);
  updateLabels();

  function focusAt(event: PointerEvent): void {
    if (focusPending || !depthLayers) return;
    const rect = canvas.getBoundingClientRect();
    const x = Math.floor((event.clientX - rect.left) * canvas.width / rect.width);
    const y = Math.floor((event.clientY - rect.top) * canvas.height / rect.height);
    if (x < 0 || y < 0 || x >= canvas.width || y >= canvas.height) return;
    focusPending = true;
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture: depthLayers, origin: [x, y, 0] }, { buffer: focusReadback }, [1, 1, 1]);
    device.queue.submit([encoder.finish()]);
    focusReadback.mapAsync(GPUMapMode.READ).then(() => {
      const depth = new Float32Array(focusReadback.getMappedRange())[0];
      focusReadback.unmap();
      if (depth > 0) { // clicking the empty background leaves the focus unchanged
        focusSlider.value = String(Math.min(Number(focusSlider.max), Math.max(Number(focusSlider.min), depth)));
        updateLabels();
      }
    }).catch(() => {}).finally(() => { focusPending = false; });
  }

  // Size-dependent resources: one array layer per peeled layer for color and linear depth.
  let depthAttachment: GPUTexture | undefined;
  let colorLayers: GPUTexture | undefined;
  let depthLayers: GPUTexture | undefined;
  let colorLayerViews: GPUTextureView[] = [];
  let depthLayerViews: GPUTextureView[] = [];
  let peelBindGroups: GPUBindGroup[] = [];
  let displayBindGroup!: GPUBindGroup;
  let coverageBindGroup!: GPUBindGroup;
  let rangeBindGroup!: GPUBindGroup;
  function resize(): void {
    const width = Math.max(1, Math.min(Math.round(canvas.clientWidth * devicePixelRatio), device.limits.maxTextureDimension2D));
    const height = Math.max(1, Math.min(Math.round(canvas.clientHeight * devicePixelRatio), device.limits.maxTextureDimension2D));
    if (canvas.width === width && canvas.height === height && colorLayers) return;
    canvas.width = width;
    canvas.height = height;
    depthAttachment?.destroy();
    colorLayers?.destroy();
    depthLayers?.destroy();
    const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    const newDepthAttachment = device.createTexture({ size: [width, height], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT });
    const newColorLayers = device.createTexture({ size: [width, height, LAYER_COUNT], format: 'rgba8unorm', usage });
    // COPY_SRC lets click-to-focus read a single depth texel back.
    const newDepthLayers = device.createTexture({ size: [width, height, LAYER_COUNT], format: 'r32float', usage: usage | GPUTextureUsage.COPY_SRC });
    depthAttachment = newDepthAttachment;
    colorLayers = newColorLayers;
    depthLayers = newDepthLayers;
    const sliceView = (texture: GPUTexture, layer: number) =>
      texture.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1 });
    colorLayerViews = Array.from({ length: LAYER_COUNT }, (_, i) => sliceView(newColorLayers, i));
    depthLayerViews = Array.from({ length: LAYER_COUNT }, (_, i) => sliceView(newDepthLayers, i));
    // Pass i reads layer i - 1, a different subresource than the one it writes.
    peelBindGroups = Array.from({ length: LAYER_COUNT }, (_, i) => device.createBindGroup({ layout: peelLayout, entries: [
      { binding: 0, resource: i === 0 ? dummyDepth.createView() : depthLayerViews[i - 1] },
      { binding: 1, resource: { buffer: peelUniforms[i] } },
    ] }));
    displayBindGroup = device.createBindGroup({ layout: displayLayout, entries: [
      { binding: 0, resource: newColorLayers.createView({ dimension: '2d-array' }) },
      { binding: 1, resource: newDepthLayers.createView({ dimension: '2d-array' }) },
      { binding: 2, resource: { buffer: displaySettings } },
      { binding: 3, resource: { buffer: rangeBuffer } },
    ] });
    coverageBindGroup = device.createBindGroup({ layout: coverageLayout, entries: [
      { binding: 0, resource: newDepthLayers.createView({ dimension: '2d-array' }) },
      { binding: 1, resource: { buffer: countBuffer } },
    ] });
    rangeBindGroup = device.createBindGroup({ layout: rangeLayout, entries: [
      { binding: 0, resource: newDepthLayers.createView({ dimension: '2d-array' }) },
      { binding: 1, resource: { buffer: rangeBuffer } },
    ] });
  }
  new ResizeObserver(resize).observe(canvas);
  resize();

  // Reused every frame (writeBuffer copies the data immediately).
  const data = new Float32Array(52);
  const peelData = new DataView(new ArrayBuffer(16));
  const settingsData = new DataView(new ArrayBuffer(32));
  const viewModes: Record<string, number> = { color: 0, depth: 1, lens: 2, 'pinhole-error': 3 };
  let frameTimeAverage = 0;
  let lastFrameTime = performance.now();
  let frameIndex = 0;
  let running = true;
  device.lost.then((info) => { running = false; showStatus(`WebGPU device lost: ${info.message || info.reason}`, true); });
  function frame(): void {
    if (!running) return;
    resize();
    const projection = mat4.perspectiveZO(mat4.create(), FIELD_OF_VIEW, canvas.width / canvas.height, 0.1, 100);
    const eye = vec3.fromValues(
      target[0] + distance * Math.cos(pitch) * Math.sin(yaw),
      target[1] + distance * Math.sin(pitch),
      target[2] + distance * Math.cos(pitch) * Math.cos(yaw),
    );
    const view = mat4.lookAt(mat4.create(), eye, target, [0, 1, 0]);
    const viewProjection = mat4.multiply(mat4.create(), projection, view);
    for (const item of objects) {
      data.set(viewProjection, 0);
      data.set(view, 16);
      data.set(item.model, 32);
      data.set(item.color, 48);
      device.queue.writeBuffer(item.uniformBuffer, 0, data);
    }
    // World-space width of one pixel per unit of depth, used for the umbra length.
    const pixelScale = 2 * Math.tan(FIELD_OF_VIEW / 2) / canvas.height;
    for (let i = 0; i < LAYER_COUNT; i++) {
      peelData.setUint32(0, i, true);
      peelData.setUint32(4, peelMode.value === 'umbra' ? 1 : 0, true);
      peelData.setFloat32(8, apertureFromSlider(), true);
      peelData.setFloat32(12, pixelScale, true);
      device.queue.writeBuffer(peelUniforms[i], 0, peelData.buffer as ArrayBuffer);
    }
    const tanHalf = Math.tan(FIELD_OF_VIEW / 2);
    settingsData.setUint32(0, viewModes[viewMode.value] ?? 0, true);
    // Keep the entire bunny group visible in the diagnostic grayscale view as the camera zooms.
    settingsData.setFloat32(4, distance + 25, true);
    settingsData.setUint32(8, Number(layerSelect.value), true);
    settingsData.setUint32(12, Number(samplesSelect.value), true);
    settingsData.setFloat32(16, apertureFromSlider(), true);
    settingsData.setFloat32(20, Number(focusSlider.value), true);
    settingsData.setFloat32(24, tanHalf * canvas.width / canvas.height, true);
    settingsData.setFloat32(28, tanHalf, true);
    device.queue.writeBuffer(displaySettings, 0, settingsData.buffer as ArrayBuffer);
    device.queue.writeBuffer(rangeBuffer, 0, rangeReset);

    const encoder = device.createCommandEncoder();
    // Depth peeling: pass i keeps the nearest surface behind layer i - 1 (plus the umbra offset in umbra mode).
    for (let layer = 0; layer < LAYER_COUNT; layer++) {
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          { view: colorLayerViews[layer], loadOp: 'clear', storeOp: 'store', clearValue: { r: 0.025, g: 0.025, b: 0.03, a: 1 } },
          { view: depthLayerViews[layer], loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
        ],
        depthStencilAttachment: { view: depthAttachment!.createView(), depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 1 },
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(1, peelBindGroups[layer]);
      for (const item of objects) {
        pass.setBindGroup(0, item.bindGroup);
        pass.setVertexBuffer(0, item.mesh.vertexBuffer);
        pass.setIndexBuffer(item.mesh.indexBuffer, 'uint32');
        pass.drawIndexed(item.mesh.indexCount);
      }
      pass.end();
    }

    // Global depth range of the layers; the lens tracer marches only inside it.
    const rangePass = encoder.beginComputePass();
    rangePass.setPipeline(rangePipeline);
    rangePass.setBindGroup(0, rangeBindGroup);
    rangePass.dispatchWorkgroups(Math.ceil(canvas.width / 8), Math.ceil(canvas.height / 8));
    rangePass.end();

    const measureCoverage = !readbackPending && frameIndex % 15 === 0;
    if (measureCoverage) {
      encoder.clearBuffer(countBuffer);
      const compute = encoder.beginComputePass();
      compute.setPipeline(coveragePipeline);
      compute.setBindGroup(0, coverageBindGroup);
      compute.dispatchWorkgroups(Math.ceil(canvas.width / 8), Math.ceil(canvas.height / 8), LAYER_COUNT);
      compute.end();
      encoder.copyBufferToBuffer(countBuffer, 0, readbackBuffer, 0, validationBytes);
    }

    const displayPass = encoder.beginRenderPass({ colorAttachments: [
      { view: context!.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
    ] });
    displayPass.setPipeline(displayPipeline);
    displayPass.setBindGroup(0, displayBindGroup);
    displayPass.draw(3);
    displayPass.end();
    device.queue.submit([encoder.finish()]);

    if (measureCoverage) {
      readbackPending = true;
      const total = canvas.width * canvas.height;
      readbackBuffer.mapAsync(GPUMapMode.READ).then(() => {
        const counts = new Uint32Array(readbackBuffer.getMappedRange().slice(0));
        readbackBuffer.unmap();
        const invalidPixels = counts[LAYER_COUNT];
        coverageText.textContent = 'Non-empty pixels per layer: ' +
          Array.from(counts.slice(0, LAYER_COUNT), (count, i) => `L${i} ${(100 * count / total).toFixed(1)}%`).join(' · ') +
          ` · Depth-order violations: ${invalidPixels} ${invalidPixels === 0 ? '(PASS)' : '(FAIL)'}`;
        coverageText.classList.toggle('error', invalidPixels !== 0);
      }).catch(() => {}).finally(() => { readbackPending = false; });
    }
    // Frame interval (capped by the display refresh rate), smoothed, for a rough cost estimate.
    const now = performance.now();
    frameTimeAverage = frameTimeAverage * 0.95 + (now - lastFrameTime) * 0.05;
    lastFrameTime = now;
    if (frameIndex % 30 === 0) {
      showStatus(`Drag to rotate · Scroll to zoom · Click to focus · ${frameTimeAverage.toFixed(1)} ms/frame`);
    }
    frameIndex++;
    requestAnimationFrame(frame);
  }
  showStatus('Drag to rotate · Scroll to zoom · Click to focus');
  requestAnimationFrame(frame);
}

start().catch((error: unknown) => {
  showStatus(`Startup failed: ${String(error)}`, true);
  console.error(error);
});
