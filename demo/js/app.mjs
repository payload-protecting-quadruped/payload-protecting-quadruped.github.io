import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const element = (id) => document.getElementById(id);
const canvas = element("view");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
const scene = new THREE.Scene();
const darkQuery = window.matchMedia("(prefers-color-scheme: dark)");
const dark = darkQuery.matches;

function hexToRgb(hex) {
  const digits = hex.trim().replace("#", "");
  return [parseInt(digits.slice(0, 2), 16), parseInt(digits.slice(2, 4), 16), parseInt(digits.slice(4, 6), 16)];
}

function readTheme() {
  const style = getComputedStyle(document.documentElement);
  const token = (name) => style.getPropertyValue(name).trim();
  return {
    scene: token("--scene"),
    ink: token("--ink"),
    muted: token("--muted"),
    line: token("--line-soft"),
    accent: token("--accent"),
    accentWash: token("--accent-wash"),
    mapLow: hexToRgb(token("--map-low")),
    mapZero: hexToRgb(token("--map-zero")),
    mapHigh: hexToRgb(token("--map-high")),
    mapNone: hexToRgb(token("--map-none")),
  };
}

let theme = readTheme();
scene.background = new THREE.Color(theme.scene);
const camera = new THREE.PerspectiveCamera(40, 1, 0.02, 60);
camera.up.set(0, 0, 1);
camera.position.set(-0.9, -1.7, 0.9);
const controls = new OrbitControls(camera, canvas);
controls.target.set(0, 0, 0.3);
controls.enableDamping = true;
controls.maxPolarAngle = 0.49 * Math.PI;
scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8a80, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(2, -3, 5);
sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
sun.shadow.camera.left = -2;
sun.shadow.camera.right = 2;
sun.shadow.camera.top = 2;
sun.shadow.camera.bottom = -2;
scene.add(sun);
scene.add(sun.target);

const terrainGroup = new THREE.Group();
scene.add(terrainGroup);
const robotGroup = new THREE.Group();
scene.add(robotGroup);
const bodyNodes = {};
let visualBodies = [];
let payloadMesh = null;

function resize() {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  renderer.setSize(width, height, false);
  camera.aspect = width / Math.max(height, 1);
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);

function concreteTexture() {
  const size = 256;
  const surface = document.createElement("canvas");
  surface.width = size;
  surface.height = size;
  const context = surface.getContext("2d");
  const image = context.createImageData(size, size);
  let seed = 12345;
  const random = () => {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    return seed / 2147483648;
  };
  for (let pixel = 0; pixel < size * size; pixel += 1) {
    const shade = 214 + Math.round(34 * (random() - 0.5));
    image.data[4 * pixel] = shade;
    image.data[4 * pixel + 1] = shade;
    image.data[4 * pixel + 2] = shade - 3;
    image.data[4 * pixel + 3] = 255;
  }
  context.putImageData(image, 0, 0);
  context.strokeStyle = "rgba(70, 70, 66, 0.55)";
  context.lineWidth = 2;
  context.strokeRect(1, 1, size - 2, size - 2);
  const texture = new THREE.CanvasTexture(surface);
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

const CONCRETE_TEXTURE = concreteTexture();
const TEXTURED_MIN_EXTENT = 0.6;
const CAPSULE_TYPE = 3;
const BOX_TYPE = 6;

function geomMatrix(geom) {
  const m = geom.mat;
  return new THREE.Matrix4().set(m[0], m[1], m[2], geom.pos[0], m[3], m[4], m[5], geom.pos[1], m[6], m[7], m[8], geom.pos[2], 0, 0, 0, 1);
}

function siteMaterial(geom) {
  const color = new THREE.Color().setRGB(geom.rgba[0], geom.rgba[1], geom.rgba[2], THREE.SRGBColorSpace);
  const largest = Math.max(geom.size[0], geom.size[1]) * 2;
  if (geom.type === BOX_TYPE && largest >= TEXTURED_MIN_EXTENT) {
    const texture = CONCRETE_TEXTURE.clone();
    texture.needsUpdate = true;
    texture.repeat.set(Math.max(1, Math.round(2 * geom.size[0])), Math.max(1, Math.round(2 * geom.size[1])));
    return new THREE.MeshStandardMaterial({ color, map: texture, roughness: 0.95 });
  }
  return new THREE.MeshStandardMaterial({ color, roughness: geom.type === CAPSULE_TYPE ? 0.5 : 0.85, metalness: geom.type === CAPSULE_TYPE ? 0.2 : 0.0 });
}

function buildSiteGeom(geom) {
  let mesh;
  if (geom.type === BOX_TYPE) {
    mesh = new THREE.Mesh(new THREE.BoxGeometry(2 * geom.size[0], 2 * geom.size[1], 2 * geom.size[2]), siteMaterial(geom));
    mesh.matrix.copy(geomMatrix(geom));
  } else if (geom.type === CAPSULE_TYPE) {
    mesh = new THREE.Mesh(new THREE.CapsuleGeometry(geom.size[0], 2 * geom.size[1], 4, 10), siteMaterial(geom));
    mesh.matrix.copy(geomMatrix(geom).multiply(new THREE.Matrix4().makeRotationX(0.5 * Math.PI)));
  } else {
    return null;
  }
  mesh.matrixAutoUpdate = false;
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

function buildTerrain(geoms, colored = false) {
  terrainGroup.clear();
  const floorMaterial = new THREE.MeshStandardMaterial({ color: dark ? 0x3a3a37 : 0xd6d6cf, roughness: 0.95 });
  const stepMaterial = new THREE.MeshStandardMaterial({ color: dark ? 0x6a6a64 : 0xb4b4aa, roughness: 0.85 });
  for (const geom of geoms) {
    if (geom.type === 0) {
      const plane = new THREE.Mesh(new THREE.PlaneGeometry(colored ? 120 : 40, colored ? 120 : 40), floorMaterial);
      plane.receiveShadow = true;
      plane.position.z = geom.pos[2];
      terrainGroup.add(plane);
      const grid = new THREE.GridHelper(40, 80, dark ? 0x55554f : 0xb8b8b0, dark ? 0x44443f : 0xc8c8c0);
      grid.rotation.x = 0.5 * Math.PI;
      grid.position.z = geom.pos[2] + 0.001;
      terrainGroup.add(grid);
    } else if (colored) {
      const mesh = buildSiteGeom(geom);
      if (mesh !== null) {
        terrainGroup.add(mesh);
      }
    } else if (geom.type === 6) {
      const box = new THREE.Mesh(new THREE.BoxGeometry(2 * geom.size[0], 2 * geom.size[1], 2 * geom.size[2]), stepMaterial);
      const m = geom.mat;
      box.matrixAutoUpdate = false;
      box.matrix.set(m[0], m[1], m[2], geom.pos[0], m[3], m[4], m[5], geom.pos[1], m[6], m[7], m[8], geom.pos[2], 0, 0, 0, 1);
      box.castShadow = true;
      box.receiveShadow = true;
      terrainGroup.add(box);
    }
  }
}

async function buildRobot() {
  const manifest = await (await fetch("./assets/manifest.json")).json();
  const loader = new GLTFLoader();
  const material = new THREE.MeshStandardMaterial({ color: 0x2b2b2b, roughness: 0.55, metalness: 0.2 });
  const meshes = {};
  for (const name of Object.keys(manifest.meshes)) {
    const gltf = await loader.loadAsync("./assets/meshes/" + name + ".glb");
    gltf.scene.traverse((node) => {
      if (node.isMesh) {
        node.material = material;
        node.castShadow = true;
        node.geometry.computeVertexNormals();
      }
    });
    meshes[name] = gltf.scene;
  }
  for (const entry of manifest.visuals) {
    if (!bodyNodes[entry.body]) {
      const node = new THREE.Group();
      robotGroup.add(node);
      bodyNodes[entry.body] = node;
    }
    const mesh = meshes[entry.mesh].clone();
    mesh.quaternion.set(entry.quat[1], entry.quat[2], entry.quat[3], entry.quat[0]);
    bodyNodes[entry.body].add(mesh);
  }
  payloadMesh = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.19, 0.1), new THREE.MeshStandardMaterial({ color: 0xc8873e, roughness: 0.8 }));
  payloadMesh.position.set(0, 0, 0.107);
  payloadMesh.castShadow = true;
  bodyNodes.trunk.add(payloadMesh);
}

function setPayloadLook(kind) {
  if (payloadMesh) {
    payloadMesh.material.color.set(kind === "box2kg" ? 0xb5642a : 0xe2c79c);
  }
}

const MAP_RANGE_M = 0.2;

function blend(from, to, amount) {
  return [0, 1, 2].map((channel) => Math.round(from[channel] + (to[channel] - from[channel]) * amount));
}

const MAP_DEAD_ZONE = 0.1;

function elevationColor(elevation) {
  const clipped = Math.max(-1, Math.min(1, elevation));
  const strength = Math.max(0, Math.abs(clipped) - MAP_DEAD_ZONE) / (1 - MAP_DEAD_ZONE);
  return clipped >= 0 ? blend(theme.mapZero, theme.mapHigh, strength) : blend(theme.mapZero, theme.mapLow, strength);
}

function mapColor(value, valid) {
  if (!valid) {
    return theme.mapNone;
  }
  return elevationColor((0.02 - value) / MAP_RANGE_M);
}

function drawScaleBar() {
  const target = element("scalebar");
  const context = target.getContext("2d");
  for (let pixelY = 0; pixelY < target.height; pixelY += 1) {
    const color = elevationColor(1 - (2 * pixelY) / (target.height - 1));
    context.fillStyle = "rgb(" + color.join(", ") + ")";
    context.fillRect(0, pixelY, target.width, 1);
  }
}

function drawMap(target, values, valid, columnsX, rowsY, cell) {
  const context = target.getContext("2d");
  const image = context.createImageData(rowsY, columnsX);
  for (let row = 0; row < rowsY; row += 1) {
    for (let column = 0; column < columnsX; column += 1) {
      const index = row * columnsX + column;
      const color = mapColor(values[index], valid[index]);
      const pixelX = rowsY - 1 - row;
      const pixelY = columnsX - 1 - column;
      const offset = 4 * (pixelY * rowsY + pixelX);
      image.data[offset] = color[0];
      image.data[offset + 1] = color[1];
      image.data[offset + 2] = color[2];
      image.data[offset + 3] = 255;
    }
  }
  const scratch = new OffscreenCanvas(rowsY, columnsX);
  scratch.getContext("2d").putImageData(image, 0, 0);
  context.imageSmoothingEnabled = false;
  context.drawImage(scratch, 0, 0, target.width, target.height);
  const robotY = target.height - (-cell.edgeX / cell.size) * (target.height / columnsX);
  const centerX = target.width / 2;
  context.beginPath();
  context.moveTo(centerX, robotY - 7);
  context.lineTo(centerX + 5, robotY + 5);
  context.lineTo(centerX, robotY + 2);
  context.lineTo(centerX - 5, robotY + 5);
  context.closePath();
  context.fillStyle = theme.ink;
  context.fill();
  context.lineWidth = 1;
  context.strokeStyle = "rgb(" + theme.mapZero.join(", ") + ")";
  context.stroke();
}

const TRACE_SECONDS = 8;
const traceSamples = [];

function recordTrace(state) {
  const last = traceSamples[traceSamples.length - 1];
  if (last && state.time < last.time) {
    traceSamples.length = 0;
  }
  if (!last || state.time > last.time) {
    traceSamples.push({ time: state.time, probability: state.probability, skill: state.skill });
  }
  while (traceSamples.length > 0 && traceSamples[0].time < state.time - TRACE_SECONDS) {
    traceSamples.shift();
  }
}

function sizeCanvasToDisplay(target) {
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.round(target.clientWidth * ratio);
  const height = Math.round(target.clientHeight * ratio);
  if (width > 0 && height > 0 && (target.width !== width || target.height !== height)) {
    target.width = width;
    target.height = height;
  }
  return ratio;
}

function drawTrace(now) {
  const target = element("trace");
  const ratio = sizeCanvasToDisplay(target);
  const context = target.getContext("2d");
  const width = target.width;
  const height = target.height;
  const padding = 3 * ratio;
  const plotHeight = height - 2 * padding;
  const xOf = (time) => width - ((now - time) / TRACE_SECONDS) * width;
  const yOf = (probability) => padding + (1 - probability) * plotHeight;
  context.clearRect(0, 0, width, height);
  for (let index = 0; index < traceSamples.length; index += 1) {
    const sample = traceSamples[index];
    if (sample.skill === "walker") {
      continue;
    }
    const next = traceSamples[index + 1];
    const startX = xOf(sample.time);
    const endX = next ? xOf(next.time) : width;
    context.fillStyle = theme.accentWash;
    context.fillRect(startX, 0, Math.max(endX - startX, 1), height);
  }
  context.strokeStyle = theme.line;
  context.lineWidth = ratio;
  for (let second = 1; second < TRACE_SECONDS; second += 1) {
    const gridX = Math.round(xOf(now - second)) + 0.5;
    context.beginPath();
    context.moveTo(gridX, 0);
    context.lineTo(gridX, height);
    context.stroke();
  }
  context.strokeStyle = theme.muted;
  context.setLineDash([3 * ratio, 3 * ratio]);
  context.beginPath();
  context.moveTo(0, Math.round(yOf(0.5)) + 0.5);
  context.lineTo(width, Math.round(yOf(0.5)) + 0.5);
  context.stroke();
  context.setLineDash([]);
  context.fillStyle = theme.muted;
  context.font = 9 * ratio + "px ui-monospace, Menlo, Consolas, monospace";
  context.textBaseline = "bottom";
  context.fillText("0.5", 3 * ratio, yOf(0.5) - ratio);
  if (traceSamples.length < 2) {
    return;
  }
  context.lineWidth = 1.5 * ratio;
  context.lineJoin = "round";
  for (let index = 1; index < traceSamples.length; index += 1) {
    const previous = traceSamples[index - 1];
    const sample = traceSamples[index];
    context.strokeStyle = previous.probability > 0.5 || sample.probability > 0.5 ? theme.accent : theme.ink;
    context.beginPath();
    context.moveTo(xOf(previous.time), yOf(previous.probability));
    context.lineTo(xOf(sample.time), yOf(sample.probability));
    context.stroke();
  }
}

const SKILL_LABELS = { walker: "Walker", balancer: "Balancer", "hand-back": "Hand-back" };
const hudText = {};

function setText(id, text) {
  if (hudText[id] !== text) {
    hudText[id] = text;
    element(id).textContent = text;
  }
}

function eventText(state) {
  if (state.fallen) {
    return "fell, resetting";
  }
  if (state.disturbanceActive.length) {
    return state.disturbanceActive.join(", ").replaceAll("_", " ");
  }
  return state.event ? String(state.event).replaceAll("_", " ") : "–";
}

function updateHud(state) {
  const skillTag = element("skill");
  if (skillTag.dataset.skill !== state.skill) {
    skillTag.dataset.skill = state.skill;
  }
  setText("skilltext", SKILL_LABELS[state.skill] ?? state.skill);
  setText("probability", state.probability.toFixed(3));
  setText("simtime", state.time.toFixed(1));
  setText("switches", state.switches + " to balancer, " + state.returns + " back");
  setText("event", eventText(state));
  element("event").classList.toggle("flash", state.fallen || state.disturbanceActive.length > 0);
  setText("rtf", state.realTimeFactor.toFixed(2) + "×  " + state.stepCostMs.toFixed(1) + " ms/step");
  setText("maprate", element("perception").value === "on" ? "noisy · 2.5–7 Hz" : state.idealEvery === 1 ? "noise-free · 50 Hz" : "noise-free · 25 Hz");
  recordTrace(state);
  drawTrace(state.time);
}

const worker = new Worker(new URL("./worker.mjs", import.meta.url), { type: "module" });
let latest = null;
const trunkPosition = new THREE.Vector3(0, 0, 0.3);

worker.onmessage = (message) => {
  const data = message.data;
  if (data.type === "ready") {
    element("loading").style.display = "none";
    window.demoReady = true;
    window.demoVersion = data.version;
  } else if (data.type === "error") {
    element("loading").classList.add("failed");
    element("loading").querySelector(".loading-box").textContent = "Error: " + data.message;
    window.demoError = data.message;
    console.error(data.message);
  } else if (data.type === "scene") {
    buildTerrain(data.geoms, data.colored);
    camera.far = data.colored ? 120 : 60;
    camera.updateProjectionMatrix();
    visualBodies = data.visualBodies;
  } else if (data.type === "state") {
    latest = data;
    window.demoState = { skill: data.skill, probability: data.probability, switches: data.switches, returns: data.returns, time: data.time, realTimeFactor: data.realTimeFactor, stepCostMs: data.stepCostMs, fallen: data.fallen, event: data.event, trunkHeight: data.trunkHeight, idealEvery: data.idealEvery, position: data.position, autoWalk: data.autoWalk, command: data.command };
  }
};

function render() {
  if (latest !== null && visualBodies.length > 0) {
    visualBodies.forEach((name, index) => {
      const node = bodyNodes[name];
      if (!node) {
        return;
      }
      const p = latest.poses;
      node.position.set(p[7 * index], p[7 * index + 1], p[7 * index + 2]);
      node.quaternion.set(p[7 * index + 4], p[7 * index + 5], p[7 * index + 6], p[7 * index + 3]);
    });
    const next = new THREE.Vector3(latest.poses[0], latest.poses[1], Math.max(0.15, latest.poses[2]));
    const delta = next.clone().sub(trunkPosition);
    trunkPosition.copy(next);
    camera.position.add(delta);
    controls.target.add(delta);
    sun.position.set(trunkPosition.x + 2, trunkPosition.y - 3, 5);
    sun.target.position.copy(trunkPosition);
    updateHud(latest);
    drawMap(element("coarse"), latest.coarse, latest.coarseValid, 11, 7, { edgeX: -0.5, size: 0.1 });
    drawMap(element("patch"), latest.patch, latest.patchValid, 40, 25, { edgeX: -0.3, size: 0.02 });
  }
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(render);
}

const pressed = new Set();
const KEY_MAP = { KeyW: "forward", ArrowUp: "forward", KeyS: "back", ArrowDown: "back", KeyA: "left", ArrowLeft: "left", KeyD: "right", ArrowRight: "right", KeyQ: "slideLeft", KeyE: "slideRight" };

function sendCommand() {
  const vx = (pressed.has("forward") ? 0.3 : 0) - (pressed.has("back") ? 0.15 : 0);
  const vy = (pressed.has("slideLeft") ? 0.15 : 0) - (pressed.has("slideRight") ? 0.15 : 0);
  const wz = (pressed.has("left") ? 0.4 : 0) - (pressed.has("right") ? 0.4 : 0);
  worker.postMessage({ type: "command", command: [vx, vy, wz] });
}

window.addEventListener("keydown", (event) => {
  const action = KEY_MAP[event.code];
  if (!action || event.target.tagName === "SELECT") {
    return;
  }
  event.preventDefault();
  const autoWalk = element("autowalk");
  if (autoWalk.checked) {
    autoWalk.checked = false;
    worker.postMessage({ type: "autoWalk", value: false });
  }
  if (!pressed.has(action)) {
    pressed.add(action);
    sendCommand();
  }
});
window.addEventListener("keyup", (event) => {
  const action = KEY_MAP[event.code];
  if (action && pressed.delete(action)) {
    sendCommand();
  }
});
window.addEventListener("blur", () => {
  pressed.clear();
  sendCommand();
});

function syncAutoWalk(terrain) {
  const checkbox = element("autowalk");
  const hasRoute = terrain.startsWith("site_");
  checkbox.disabled = !hasRoute;
  checkbox.checked = hasRoute;
  worker.postMessage({ type: "autoWalk", value: hasRoute });
}

element("terrain").addEventListener("change", (event) => {
  worker.postMessage({ type: "terrain", value: event.target.value });
  syncAutoWalk(event.target.value);
  event.target.blur();
});
element("autowalk").addEventListener("change", (event) => worker.postMessage({ type: "autoWalk", value: event.target.checked }));
element("payload").addEventListener("change", (event) => {
  worker.postMessage({ type: "payload", value: event.target.value });
  setPayloadLook(event.target.value);
  event.target.blur();
});
element("perception").addEventListener("change", (event) => {
  worker.postMessage({ type: "noise", value: event.target.value === "on" });
  event.target.blur();
});
element("random").addEventListener("change", (event) => worker.postMessage({ type: "random", value: event.target.checked }));
element("push").addEventListener("click", () => worker.postMessage({ type: "push" }));
element("kick").addEventListener("click", () => worker.postMessage({ type: "kick" }));
element("slip").addEventListener("click", () => worker.postMessage({ type: "slip" }));
element("drop").addEventListener("click", () => worker.postMessage({ type: "drop", height: Number(element("height").value) }));
element("reset").addEventListener("click", () => worker.postMessage({ type: "reset" }));

darkQuery.addEventListener("change", () => {
  theme = readTheme();
  scene.background = new THREE.Color(theme.scene);
  drawScaleBar();
});

window.demoCommand = (command) => worker.postMessage({ type: "command", command });
window.demoSend = (message) => worker.postMessage(message);

resize();
drawScaleBar();
await buildRobot();
setPayloadLook("shell");
worker.postMessage({ type: "init", settings: {} });
requestAnimationFrame(render);
