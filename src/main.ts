import { mat4, vec3 } from 'gl-matrix';
import shaderSource from './scene.wgsl?raw';
import displaySource from './display.wgsl?raw';
import './style.css';

const canvas = document.querySelector<HTMLCanvasElement>('#viewport');
const status = document.querySelector<HTMLParagraphElement>('#status');
const viewMode = document.querySelector<HTMLSelectElement>('#view-mode');
if (!canvas || !status || !viewMode) throw new Error('Viewport elements are missing.');

type Mesh = { vertexBuffer: GPUBuffer; indexBuffer: GPUBuffer; indexCount: number };
type SceneObject = { mesh: Mesh; uniformBuffer: GPUBuffer; bindGroup: GPUBindGroup; model: mat4; color: [number, number, number, number] };

function showStatus(message: string, error = false): void {
  status!.textContent = message;
  status!.classList.toggle('error', error);
}

function createMesh(device: GPUDevice, vertices: Float32Array, indices: Uint32Array): Mesh {
  const vertexBuffer = device.createBuffer({ size: vertices.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  const indexBuffer = device.createBuffer({ size: indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(vertexBuffer, 0, vertices.slice().buffer as ArrayBuffer);
  device.queue.writeBuffer(indexBuffer, 0, indices.slice().buffer as ArrayBuffer);
  return { vertexBuffer, indexBuffer, indexCount: indices.length };
}

async function loadBunny(device: GPUDevice): Promise<Mesh> {
  const response = await fetch('/models/stanford-bunny.obj');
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
  const context = canvas!.getContext('webgpu');
  if (!context) return showStatus('Could not create the WebGPU canvas context.', true);
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });

  const module = device.createShaderModule({ code: shaderSource });
  const pipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module, entryPoint: 'vertexMain', buffers: [{ arrayStride: 24, attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },
      { shaderLocation: 1, offset: 12, format: 'float32x3' },
    ] }] },
    fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }, { format: 'r32float' }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  });

  const displayModule = device.createShaderModule({ code: displaySource });
  const displayLayout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
    { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
    { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
  ] });
  const displayPipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [displayLayout] }),
    vertex: { module: displayModule, entryPoint: 'vertexMain' },
    fragment: { module: displayModule, entryPoint: 'fragmentMain', targets: [{ format }] },
    primitive: { topology: 'triangle-list' },
  });
  const displaySettings = device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

  const bunny = await loadBunny(device);
  const floor = createFloor(device);
  const bunnyScale = 1.4;
  function object(mesh: Mesh, color: [number, number, number, number], x: number, z: number, scale: number): SceneObject {
    const model = mat4.create();
    mat4.translate(model, model, [x, 0, z]);
    const size = mesh === bunny ? scale * bunnyScale : scale;
    mat4.scale(model, model, [size, size, size]);
    const uniformBuffer = device.createBuffer({ size: 208, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const bindGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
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
  canvas!.addEventListener('pointerdown', (event) => {
    if (event.button !== 0) return;
    draggingPointer = event.pointerId;
    lastX = event.clientX;
    lastY = event.clientY;
    canvas!.setPointerCapture(event.pointerId);
    canvas!.classList.add('dragging');
  });
  canvas!.addEventListener('pointermove', (event) => {
    if (event.pointerId !== draggingPointer) return;
    yaw -= (event.clientX - lastX) * 0.005;
    pitch = Math.max(-1.4, Math.min(1.4, pitch + (event.clientY - lastY) * 0.005));
    lastX = event.clientX;
    lastY = event.clientY;
  });
  function stopDragging(event: PointerEvent): void {
    if (event.pointerId !== draggingPointer) return;
    draggingPointer = null;
    canvas!.classList.remove('dragging');
  }
  canvas!.addEventListener('pointerup', stopDragging);
  canvas!.addEventListener('pointercancel', stopDragging);
  canvas!.addEventListener('wheel', (event) => {
    event.preventDefault();
    distance = Math.max(3, Math.min(35, distance * Math.exp(event.deltaY * 0.001)));
  }, { passive: false });

  let depthAttachment: GPUTexture;
  let colorTexture: GPUTexture;
  let linearDepthTexture: GPUTexture;
  let displayBindGroup: GPUBindGroup;
  function resize(): void {
    const width = Math.max(1, Math.min(Math.round(canvas!.clientWidth * devicePixelRatio), device.limits.maxTextureDimension2D));
    const height = Math.max(1, Math.min(Math.round(canvas!.clientHeight * devicePixelRatio), device.limits.maxTextureDimension2D));
    if (canvas!.width === width && canvas!.height === height) return;
    canvas!.width = width;
    canvas!.height = height;
    depthAttachment?.destroy();
    colorTexture?.destroy();
    linearDepthTexture?.destroy();
    depthAttachment = device.createTexture({ size: [width, height], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });
    colorTexture = device.createTexture({ size: [width, height], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    linearDepthTexture = device.createTexture({ size: [width, height], format: 'r32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    displayBindGroup = device.createBindGroup({ layout: displayLayout, entries: [
      { binding: 0, resource: colorTexture.createView() },
      { binding: 1, resource: linearDepthTexture.createView() },
      { binding: 2, resource: { buffer: displaySettings } },
    ] });
  }
  new ResizeObserver(resize).observe(canvas!);
  resize();

  let running = true;
  device.lost.then((info) => { running = false; showStatus(`WebGPU device lost: ${info.message || info.reason}`, true); });
  function frame(): void {
    if (!running) return;
    resize();
    const projection = mat4.perspectiveZO(mat4.create(), Math.PI / 4, canvas!.width / canvas!.height, 0.1, 100);
    const eye = vec3.fromValues(
      target[0] + distance * Math.cos(pitch) * Math.sin(yaw),
      target[1] + distance * Math.sin(pitch),
      target[2] + distance * Math.cos(pitch) * Math.cos(yaw),
    );
    const view = mat4.lookAt(mat4.create(), eye, target, [0, 1, 0]);
    const viewProjection = mat4.multiply(mat4.create(), projection, view);
    for (const item of objects) {
      const data = new Float32Array(52);
      data.set(viewProjection, 0);
      data.set(view, 16);
      data.set(item.model, 32);
      data.set(item.color, 48);
      device.queue.writeBuffer(item.uniformBuffer, 0, data);
    }
    const settings = new ArrayBuffer(8);
    const settingsView = new DataView(settings);
    settingsView.setUint32(0, viewMode!.value === 'depth' ? 1 : 0, true);
    // Keep the entire bunny group visible in the diagnostic grayscale view as the camera zooms.
    settingsView.setFloat32(4, distance + 25, true);
    device.queue.writeBuffer(displaySettings, 0, settings);
    const encoder = device.createCommandEncoder();
    const scenePass = encoder.beginRenderPass({
      colorAttachments: [
        { view: colorTexture.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0.025, g: 0.025, b: 0.03, a: 1 } },
        { view: linearDepthTexture.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
      ],
      depthStencilAttachment: { view: depthAttachment.createView(), depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 1 },
    });
    scenePass.setPipeline(pipeline);
    for (const item of objects) {
      scenePass.setBindGroup(0, item.bindGroup);
      scenePass.setVertexBuffer(0, item.mesh.vertexBuffer);
      scenePass.setIndexBuffer(item.mesh.indexBuffer, 'uint32');
      scenePass.drawIndexed(item.mesh.indexCount);
    }
    scenePass.end();
    const displayPass = encoder.beginRenderPass({ colorAttachments: [
      { view: context!.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } },
    ] });
    displayPass.setPipeline(displayPipeline);
    displayPass.setBindGroup(0, displayBindGroup);
    displayPass.draw(3);
    displayPass.end();
    device.queue.submit([encoder.finish()]);
    requestAnimationFrame(frame);
  }
  showStatus('Drag to rotate · Scroll to zoom');
  requestAnimationFrame(frame);
}

start().catch((error: unknown) => {
  showStatus(`Startup failed: ${String(error)}`, true);
  console.error(error);
});
