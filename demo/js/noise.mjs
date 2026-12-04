import { COARSE_CAMERAS, EXTRINSICS, MAP_LAYOUT, multiply, opticalRays } from "./maps.mjs";

const STEP_DT = 0.02;
const PATCH_CAMERAS = ["face", "belly"];

function uniform(low, high) {
  return low + (high - low) * Math.random();
}

function integer(low, high) {
  return Math.floor(uniform(low, high + 1));
}

function gaussian() {
  const u = Math.max(Math.random(), 1e-12);
  const v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function rotationFromTilt(angle, azimuth) {
  const axis = [Math.cos(azimuth), Math.sin(azimuth), 0];
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const t = 1 - c;
  const [x, y, z] = axis;
  return [t * x * x + c, t * x * y - s * z, t * x * z + s * y, t * x * y + s * z, t * y * y + c, t * y * z - s * x, t * x * z - s * y, t * y * z + s * x, t * z * z + c];
}

class PhantomSlots {
  constructor(count, settings) {
    this.settings = settings;
    this.enabled = Math.random() < 0.75;
    this.slots = Array.from({ length: count }, () => ({ alive: false, timer: this.deadTime(), bump: null }));
  }

  aliveTime() {
    return this.settings.aliveMedian * Math.exp(this.settings.aliveSigma * gaussian());
  }

  deadTime() {
    return -this.settings.deadMean * Math.log(Math.max(Math.random(), 1e-9));
  }

  newBump() {
    const s = this.settings;
    const focus = Math.random() < 0.7;
    const side = Math.random() < 0.5 ? -1 : 1;
    if (focus) {
      return { x: uniform(...s.focusX), y: side * uniform(...s.focusY), radius: uniform(...s.focusRadius), height: uniform(...s.focusHeight) };
    }
    return { x: uniform(...s.otherX), y: side * uniform(...s.otherY), radius: uniform(...s.otherRadius), height: uniform(...s.otherHeight) };
  }

  advance() {
    if (!this.enabled) {
      return [];
    }
    const bumps = [];
    for (const slot of this.slots) {
      slot.timer -= STEP_DT;
      if (slot.timer <= 0) {
        slot.alive = !slot.alive;
        slot.timer = slot.alive ? this.aliveTime() : this.deadTime();
        slot.bump = slot.alive ? this.newBump() : null;
      }
      if (slot.alive) {
        bumps.push(slot.bump);
      }
    }
    return bumps;
  }
}

const COARSE_PHANTOMS = { aliveMedian: 0.25, aliveSigma: 1.6, deadMean: 0.8, focusX: [-0.45, 0.05], focusY: [0.2, 0.32], focusRadius: [0.05, 0.25], focusHeight: [0.05, 0.4], otherX: [-0.45, 0.55], otherY: [0.0, 0.32], otherRadius: [0.03, 0.08], otherHeight: [0.03, 0.12] };
const PATCH_PHANTOMS = { aliveMedian: 0.15, aliveSigma: 1.4, deadMean: 0.5, focusX: [-0.29, -0.03], focusY: [0.08, 0.18], focusRadius: [0.02, 0.08], focusHeight: [0.05, 0.25], otherX: [-0.29, 0.49], otherY: [0.0, 0.24], otherRadius: [0.02, 0.05], otherHeight: [0.03, 0.12] };

function applyBumps(values, valid, columns, rows, cell, edge, bumps, clip) {
  for (const bump of bumps) {
    for (let row = 0; row < rows; row += 1) {
      for (let column = 0; column < columns; column += 1) {
        const x = edge[0] + (column + 0.5) * cell;
        const y = edge[1] + (row + 0.5) * cell;
        if (Math.hypot(x - bump.x, y - bump.y) <= bump.radius) {
          const index = row * columns + column;
          const base = valid[index] ? values[index] : 0.02;
          values[index] = Math.max(-clip, base - bump.height);
          valid[index] = 1;
        }
      }
    }
  }
}

export class PerceptionNoise {
  constructor(maps) {
    this.maps = maps;
    this.raySets = {};
    this.reset();
  }

  raySet(fov) {
    const key = Math.round(fov);
    if (!this.raySets[key]) {
      this.raySets[key] = opticalRays(key);
    }
    return this.raySets[key];
  }

  reset() {
    const L = MAP_LAYOUT;
    this.step = 0;
    this.cameras = {};
    for (const name of COARSE_CAMERAS) {
      const slow = name === "left" || name === "right";
      this.cameras[name] = { fov: uniform(90, 120), rate: slow ? uniform(2.5, 7) : uniform(5, 7), phase: Math.random(), dead: Math.random() < 0.03, frames: [] };
    }
    this.patchCamera = { rate: uniform(5, 7), phase: Math.random(), frames: [], fov: { face: this.cameras.face.fov, belly: this.cameras.belly.fov } };
    this.latency = integer(7, 15);
    this.patchLatency = integer(7, 15);
    this.tilt = rotationFromTilt((uniform(0, 2) * Math.PI) / 180, uniform(0, 2 * Math.PI));
    this.coarseOffset = uniform(-0.05, 0.05);
    this.patchOffset = uniform(-0.02, 0.02);
    this.coarseHoles = new Uint8Array(L.COARSE_X * L.COARSE_Y);
    const coarseHoleFraction = uniform(0, 0.3) * Math.random();
    this.coarseHoles.forEach((_, index) => { this.coarseHoles[index] = Math.random() < coarseHoleFraction ? 1 : 0; });
    this.patchHoles = new Uint8Array(L.PATCH_X * L.PATCH_Y);
    const patchHoleFraction = uniform(0, 0.3) * Math.random();
    for (let row = 0; row < L.PATCH_Y; row += 5) {
      for (let column = 0; column < L.PATCH_X; column += 5) {
        if (Math.random() < patchHoleFraction) {
          for (let r = row; r < Math.min(row + 5, L.PATCH_Y); r += 1) {
            for (let c = column; c < Math.min(column + 5, L.PATCH_X); c += 1) {
              this.patchHoles[r * L.PATCH_X + c] = 1;
            }
          }
        }
      }
    }
    this.blobs = {};
    this.resampleBlobs();
    this.coarsePhantoms = new PhantomSlots(5, COARSE_PHANTOMS);
    this.patchPhantoms = new PhantomSlots(3, PATCH_PHANTOMS);
    this.odometry = { yawBias: uniform(-0.01, 0.01), drift: uniform(-0.02, 0.02) };
  }

  resampleBlobs() {
    for (const name of COARSE_CAMERAS) {
      const coverage = uniform(0.1, 0.3);
      this.blobs[name] = Array.from({ length: 20 }, () => Math.random() < coverage);
    }
  }

  due(camera) {
    const period = 1 / camera.rate;
    const now = this.step * STEP_DT;
    const previous = now - STEP_DT;
    return Math.floor(now / period + camera.phase) !== Math.floor(previous / period + camera.phase);
  }

  capture(pose) {
    const sim = this.maps.sim;
    for (const name of COARSE_CAMERAS) {
      const camera = this.cameras[name];
      if (camera.dead || !this.due(camera) || Math.random() < 0.05) {
        continue;
      }
      const raySet = this.raySet(camera.fov);
      const raw = this.maps.cameraPoints(name, pose, raySet);
      const points = [];
      for (const point of raw) {
        const row = Math.floor(point.ray / 40);
        const column = point.ray % 40;
        const blob = Math.floor((row * 4) / 32) * 5 + Math.floor((column * 5) / 40);
        if (this.blobs[name][blob]) {
          continue;
        }
        let scale = 1 + (gaussian() * (0.017 + 0.022 * point.depth * point.depth)) / point.depth;
        const outlier = point.depth > 0.5 ? Math.min(0.08, 0.06 * (point.depth - 0.5)) : 0;
        if (Math.random() < outlier) {
          scale *= 1.5;
        }
        const extrinsic = EXTRINSICS[name];
        const mount = extrinsic.position;
        const r = pose.rotation;
        const origin = [0, 1, 2].map((axis) => pose.trunk[axis] + r[3 * axis] * mount[0] + r[3 * axis + 1] * mount[1] + r[3 * axis + 2] * mount[2]);
        const world = [0, 1, 2].map((axis) => origin[axis] + (point.world[axis] - origin[axis]) * scale);
        const relative = [world[0] - pose.trunk[0], world[1] - pose.trunk[1], world[2] - pose.trunk[2]];
        const tilted = [0, 1, 2].map((axis) => this.tilt[3 * axis] * relative[0] + this.tilt[3 * axis + 1] * relative[1] + this.tilt[3 * axis + 2] * relative[2]);
        points.push([pose.trunk[0] + tilted[0], pose.trunk[1] + tilted[1], pose.trunk[2] + tilted[2]]);
      }
      camera.frames.push({ points, time: this.step, pose: { x: pose.trunk[0], y: pose.trunk[1], yaw: pose.yaw } });
      if (camera.frames.length > 7) {
        camera.frames.shift();
      }
    }
    if (this.due(this.patchCamera) && Math.random() >= 0.05) {
      const surface = this.maps.patchSurface(pose);
      const visible = this.maps.visibleFrom(surface, pose, PATCH_CAMERAS, { face: this.cameras.face.dead ? null : this.raySet(this.patchCamera.fov.face), belly: this.cameras.belly.dead ? null : this.raySet(this.patchCamera.fov.belly) });
      const points = [];
      surface.forEach((point, index) => {
        if (point === null || !visible[index]) {
          return;
        }
        const range = Math.hypot(point[0] - pose.trunk[0], point[1] - pose.trunk[1], point[2] - pose.trunk[2]);
        points.push([point[0] + 0.01 * gaussian(), point[1] + 0.01 * gaussian(), point[2] + gaussian() * (0.017 + 0.022 * range * range)]);
      });
      this.patchCamera.frames.push({ points, time: this.step, pose: { x: pose.trunk[0], y: pose.trunk[1], yaw: pose.yaw } });
      if (this.patchCamera.frames.length > 4) {
        this.patchCamera.frames.shift();
      }
    }
  }

  toHeading(point, frame, pose) {
    const age = (this.step - frame.time) * STEP_DT;
    const yawError = this.odometry.yawBias * age;
    const driftX = this.odometry.drift * (pose.trunk[0] - frame.pose.x);
    const driftY = this.odometry.drift * (pose.trunk[1] - frame.pose.y);
    const dx = point[0] - pose.trunk[0] + driftX;
    const dy = point[1] - pose.trunk[1] + driftY;
    const yaw = pose.yaw + yawError;
    const c = Math.cos(yaw);
    const s = Math.sin(yaw);
    return [c * dx + s * dy, -s * dx + c * dy, point[2] - pose.trunk[2]];
  }

  delivered(frames, latency) {
    return frames.filter((frame) => this.step - frame.time >= latency).sort((a, b) => b.time - a.time);
  }

  compute() {
    const L = MAP_LAYOUT;
    this.step += 1;
    if (this.step % 25 === 0) {
      this.resampleBlobs();
    }
    const pose = this.maps.pose();
    this.capture(pose);
    const rankPoints = [[], []];
    for (const name of COARSE_CAMERAS) {
      const frames = this.delivered(this.cameras[name].frames, this.latency);
      frames.slice(0, 2).forEach((frame, rank) => {
        for (const point of frame.points) {
          rankPoints[rank].push(this.toHeading(point, frame, pose));
        }
      });
    }
    const newest = this.maps.coarseFromPoints(rankPoints[0]);
    const older = this.maps.coarseFromPoints(rankPoints[1]);
    const coarse = { values: new Float32Array(77), valid: new Float32Array(77) };
    for (let cell = 0; cell < 77; cell += 1) {
      const source = newest.valid[cell] ? newest : older.valid[cell] ? older : null;
      if (source !== null && !this.coarseHoles[cell]) {
        coarse.values[cell] = Math.max(-1, Math.min(1, source.values[cell] + this.coarseOffset));
        coarse.valid[cell] = 1;
      }
    }
    applyBumps(coarse.values, coarse.valid, L.COARSE_X, L.COARSE_Y, L.COARSE_CELL, L.COARSE_EDGE, this.coarsePhantoms.advance(), L.CLIP);
    const patch = { values: new Float32Array(1000), valid: new Float32Array(1000) };
    const patchFrames = this.delivered(this.patchCamera.frames, this.patchLatency);
    if (patchFrames.length > 0) {
      const frame = patchFrames[0];
      const highest = new Float32Array(1000).fill(-Infinity);
      for (const point of frame.points) {
        const local = this.toHeading(point, frame, pose);
        const column = Math.floor((local[0] - L.PATCH_EDGE[0]) / L.PATCH_CELL);
        const row = Math.floor((local[1] - L.PATCH_EDGE[1]) / L.PATCH_CELL);
        if (column < 0 || column >= L.PATCH_X || row < 0 || row >= L.PATCH_Y) {
          continue;
        }
        const index = row * L.PATCH_X + column;
        highest[index] = Math.max(highest[index], local[2]);
      }
      for (let cell = 0; cell < 1000; cell += 1) {
        if (highest[cell] > -Infinity && !this.patchHoles[cell]) {
          patch.values[cell] = Math.max(-1, Math.min(1, -highest[cell] - L.STANDING + this.patchOffset));
          patch.valid[cell] = 1;
        }
      }
    }
    applyBumps(patch.values, patch.valid, L.PATCH_X, L.PATCH_Y, L.PATCH_CELL, L.PATCH_EDGE, this.patchPhantoms.advance(), L.CLIP);
    return { coarse, patch };
  }
}
