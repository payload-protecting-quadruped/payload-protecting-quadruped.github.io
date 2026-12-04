import { PerceptionNoise } from "./noise.mjs";

const COARSE_X = 11;
const COARSE_Y = 7;
const COARSE_CELL = 0.1;
const COARSE_EDGE = [-0.5, -0.35];
const PATCH_X = 40;
const PATCH_Y = 25;
const PATCH_CELL = 0.02;
const PATCH_EDGE = [-0.3, -0.25];
const PATCH_RAYS = 3;
const STANDING = 0.3;
const CLIP = 1.0;
const MIN_DEPTH = 0.1;
const MAX_DEPTH = 0.85;
const TOLERANCE = 0.015;
const ORIGIN_HEIGHT = 100.0;
const MOUNTS = {
  face: [[0.2785, 0.0125, 0.0167], [Math.PI, 0.0, 0.0]],
  left: [[-0.066, 0.082, -0.0176], [Math.PI, 0.2618, 0.5 * Math.PI]],
  right: [[-0.041, -0.082, -0.0176], [Math.PI, 0.2618, -0.5 * Math.PI]],
  belly: [[-0.0825, 0.0125, -0.04365], [Math.PI, 0.5 * Math.PI, 0.0]],
};
export const COARSE_CAMERAS = ["face", "left", "right", "belly"];
const PATCH_CAMERAS = ["face", "belly"];
const IMAGE_WIDTH = 40;
const IMAGE_HEIGHT = 32;
const CULL_MIN_TERRAIN_GEOMS = 24;
const CULL_REGION_X = [-0.5, 0.6];
const CULL_REGION_HALF_Y = 0.35;
const CULL_MARGIN_IDEAL = 0.1;
const CULL_MARGIN_NOISE = 0.6;
const ACTIVE_TERRAIN_GROUP = 0;
const BOX_GEOM = 6;
const CAPSULE_GEOM = 3;
const CULLED_TERRAIN_GROUP = 2;

function rpyMatrix(roll, pitch, yaw) {
  const cr = Math.cos(roll);
  const sr = Math.sin(roll);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const rx = [1, 0, 0, 0, cr, -sr, 0, sr, cr];
  const ry = [cp, 0, sp, 0, 1, 0, -sp, 0, cp];
  const rz = [cy, -sy, 0, sy, cy, 0, 0, 0, 1];
  return multiply(multiply(rz, ry), rx);
}

export function multiply(a, b) {
  const out = new Array(9).fill(0);
  for (let row = 0; row < 3; row += 1) {
    for (let column = 0; column < 3; column += 1) {
      for (let k = 0; k < 3; k += 1) {
        out[3 * row + column] += a[3 * row + k] * b[3 * k + column];
      }
    }
  }
  return out;
}

const LINK_TO_OPTICAL = rpyMatrix(-0.5 * Math.PI, 0.0, -0.5 * Math.PI);
export const EXTRINSICS = Object.fromEntries(Object.entries(MOUNTS).map(([name, [position, rpy]]) => [name, { rotation: multiply(rpyMatrix(...rpy), LINK_TO_OPTICAL), position }]));

export function opticalRays(horizontalFovDeg) {
  const tanH = Math.tan((0.5 * horizontalFovDeg * Math.PI) / 180);
  const tanV = (tanH * IMAGE_HEIGHT) / IMAGE_WIDTH;
  const rays = [];
  const cosines = [];
  for (let row = 0; row < IMAGE_HEIGHT; row += 1) {
    for (let column = 0; column < IMAGE_WIDTH; column += 1) {
      const x = (((column + 0.5) / IMAGE_WIDTH) * 2 - 1) * tanH;
      const y = (((row + 0.5) / IMAGE_HEIGHT) * 2 - 1) * tanV;
      const norm = Math.hypot(x, y, 1);
      rays.push([x / norm, y / norm, 1 / norm]);
      cosines.push(1 / norm);
    }
  }
  return { rays, cosines, tanH, tanV };
}

const DEFAULT_RAYS = opticalRays(120);

function patchOffsets() {
  const offsets = [];
  for (let row = 0; row < PATCH_Y; row += 1) {
    for (let column = 0; column < PATCH_X; column += 1) {
      for (let k = 0; k < PATCH_RAYS; k += 1) {
        for (let l = 0; l < PATCH_RAYS; l += 1) {
          offsets.push([PATCH_EDGE[0] + column * PATCH_CELL + ((l + 0.5) / PATCH_RAYS) * PATCH_CELL, PATCH_EDGE[1] + row * PATCH_CELL + ((k + 0.5) / PATCH_RAYS) * PATCH_CELL]);
        }
      }
    }
  }
  return offsets;
}

const PATCH_OFFSETS = patchOffsets();

export class CameraMaps {
  constructor(sim) {
    this.sim = sim;
    this.mujoco = sim.mujoco;
    this.terrainAndRobot = [1, 0, 0, 1, 0, 0];
    this.terrainOnly = [1, 0, 0, 0, 0, 0];
    this.buffers = {};
    this.noise = new PerceptionNoise(this);
    this.noiseEnabled = false;
    this.idealEvery = 1;
  }

  reset() {
    this.noise.reset();
    this.cached = null;
    this.calls = 0;
  }

  buffersFor(count) {
    if (!this.buffers[count]) {
      this.buffers[count] = { ids: new this.mujoco.IntBuffer(count), distances: new this.mujoco.DoubleBuffer(count) };
    }
    return this.buffers[count];
  }

  cast(origin, directions, geomgroup, excludeBody, cutoff) {
    const count = directions.length / 3;
    const { ids, distances } = this.buffersFor(count);
    this.mujoco.mj_multiRay(this.sim.model, this.sim.data, origin, directions, geomgroup, 1, excludeBody, ids, distances, null, count, cutoff);
    return { ids: ids.GetView(), distances: distances.GetView() };
  }

  pose() {
    const sim = this.sim;
    const qpos = sim.data.qpos;
    const trunk = [qpos[0], qpos[1], qpos[2]];
    const [w, x, y, z] = [qpos[3], qpos[4], qpos[5], qpos[6]];
    const rotation = [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)];
    const yaw = Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
    return { trunk, rotation, yaw, cos: Math.cos(yaw), sin: Math.sin(yaw) };
  }

  cameraPoints(name, pose, raySet) {
    const { trunk, rotation, cos, sin } = pose;
    const extrinsic = EXTRINSICS[name];
    const world = multiply(rotation, extrinsic.rotation);
    const mount = extrinsic.position;
    const origin = [0, 1, 2].map((axis) => trunk[axis] + rotation[3 * axis] * mount[0] + rotation[3 * axis + 1] * mount[1] + rotation[3 * axis + 2] * mount[2]);
    const count = raySet.rays.length;
    const directions = new Float64Array(3 * count);
    for (let index = 0; index < count; index += 1) {
      const ray = raySet.rays[index];
      for (let axis = 0; axis < 3; axis += 1) {
        directions[3 * index + axis] = world[3 * axis] * ray[0] + world[3 * axis + 1] * ray[1] + world[3 * axis + 2] * ray[2];
      }
    }
    const { ids, distances } = this.cast(origin, directions, this.terrainAndRobot, this.sim.trunkId, 10.0);
    const points = [];
    const terrain = this.sim.terrainGeoms;
    for (let index = 0; index < count; index += 1) {
      const geom = ids[index];
      const distance = distances[index];
      const depth = distance * raySet.cosines[index];
      if (geom < 0 || depth < MIN_DEPTH || depth > MAX_DEPTH || !terrain.has(geom)) {
        continue;
      }
      const hx = origin[0] + distance * directions[3 * index];
      const hy = origin[1] + distance * directions[3 * index + 1];
      const hz = origin[2] + distance * directions[3 * index + 2];
      const dx = hx - trunk[0];
      const dy = hy - trunk[1];
      points.push({ world: [hx, hy, hz], depth, ray: index, heading: [cos * dx + sin * dy, -sin * dx + cos * dy, hz - trunk[2]] });
    }
    return points;
  }

  coarseFromPoints(points) {
    const cells = Array.from({ length: COARSE_X * COARSE_Y }, () => []);
    for (const point of points) {
      const column = Math.floor((point[0] - COARSE_EDGE[0]) / COARSE_CELL);
      const row = Math.floor((point[1] - COARSE_EDGE[1]) / COARSE_CELL);
      if (column < 0 || column >= COARSE_X || row < 0 || row >= COARSE_Y) {
        continue;
      }
      cells[row * COARSE_X + column].push(Math.min(CLIP, Math.max(-CLIP, -point[2] - STANDING)));
    }
    const values = new Float32Array(COARSE_X * COARSE_Y);
    const valid = new Float32Array(COARSE_X * COARSE_Y);
    cells.forEach((heights, cell) => {
      if (heights.length === 0) {
        return;
      }
      heights.sort((a, b) => a - b);
      values[cell] = heights[Math.floor(0.25 * (heights.length - 1))];
      valid[cell] = 1;
    });
    return { values, valid };
  }

  patchSurface(pose) {
    const { trunk, cos, sin } = pose;
    const origin = [trunk[0], trunk[1], trunk[2] + ORIGIN_HEIGHT];
    const count = PATCH_OFFSETS.length;
    if (!this.patchDirections) {
      this.patchDirections = new Float64Array(3 * count);
    }
    const directions = this.patchDirections;
    const vz = trunk[2] - STANDING - origin[2];
    for (let index = 0; index < count; index += 1) {
      const ox = PATCH_OFFSETS[index][0];
      const oy = PATCH_OFFSETS[index][1];
      const vx = cos * ox - sin * oy;
      const vy = sin * ox + cos * oy;
      const norm = Math.sqrt(vx * vx + vy * vy + vz * vz);
      directions[3 * index] = vx / norm;
      directions[3 * index + 1] = vy / norm;
      directions[3 * index + 2] = vz / norm;
    }
    const { ids, distances } = this.cast(origin, directions, this.terrainOnly, -1, 1000.0);
    const surface = new Array(count);
    for (let index = 0; index < count; index += 1) {
      const distance = distances[index];
      surface[index] = ids[index] >= 0 ? [origin[0] + distance * directions[3 * index], origin[1] + distance * directions[3 * index + 1], origin[2] + distance * directions[3 * index + 2]] : null;
    }
    return surface;
  }

  visibleFrom(points, pose, cameras, raySets) {
    const { trunk, rotation } = pose;
    const visible = new Uint8Array(points.length);
    for (const name of cameras) {
      const raySet = raySets[name];
      if (!raySet) {
        continue;
      }
      const extrinsic = EXTRINSICS[name];
      const world = multiply(rotation, extrinsic.rotation);
      const mount = extrinsic.position;
      const origin = [0, 1, 2].map((axis) => trunk[axis] + rotation[3 * axis] * mount[0] + rotation[3 * axis + 1] * mount[1] + rotation[3 * axis + 2] * mount[2]);
      const candidates = [];
      const lengths = [];
      const directionList = [];
      points.forEach((point, index) => {
        if (point === null || visible[index]) {
          return;
        }
        const v = [point[0] - origin[0], point[1] - origin[1], point[2] - origin[2]];
        const ox = world[0] * v[0] + world[3] * v[1] + world[6] * v[2];
        const oy = world[1] * v[0] + world[4] * v[1] + world[7] * v[2];
        const oz = world[2] * v[0] + world[5] * v[1] + world[8] * v[2];
        if (oz < MIN_DEPTH || oz > MAX_DEPTH || Math.abs(ox) > raySet.tanH * oz || Math.abs(oy) > raySet.tanV * oz) {
          return;
        }
        const length = Math.hypot(v[0], v[1], v[2]);
        candidates.push(index);
        lengths.push(length);
        directionList.push(v[0] / length, v[1] / length, v[2] / length);
      });
      if (candidates.length === 0) {
        continue;
      }
      const directions = Float64Array.from(directionList);
      const { ids, distances } = this.cast(origin, directions, this.terrainAndRobot, this.sim.trunkId, 10.0);
      candidates.forEach((index, position) => {
        if (ids[position] < 0 || distances[position] >= lengths[position] - TOLERANCE) {
          visible[index] = 1;
        }
      });
    }
    return visible;
  }

  patchFromSurface(surface, visible, trunkZ) {
    const cells = PATCH_X * PATCH_Y;
    const rays = PATCH_RAYS * PATCH_RAYS;
    const values = new Float32Array(cells);
    const valid = new Float32Array(cells);
    for (let cell = 0; cell < cells; cell += 1) {
      let highest = -Infinity;
      for (let ray = 0; ray < rays; ray += 1) {
        const index = cell * rays + ray;
        if (visible[index] && surface[index] !== null) {
          highest = Math.max(highest, surface[index][2]);
        }
      }
      if (highest > -Infinity) {
        values[cell] = Math.min(CLIP, Math.max(-CLIP, trunkZ - highest - STANDING));
        valid[cell] = 1;
      }
    }
    return { values, valid };
  }

  idealMaps() {
    const pose = this.pose();
    const points = [];
    for (const name of COARSE_CAMERAS) {
      for (const point of this.cameraPoints(name, pose, DEFAULT_RAYS)) {
        points.push(point.heading);
      }
    }
    const coarse = this.coarseFromPoints(points);
    const surface = this.patchSurface(pose);
    const visible = this.visibleFrom(surface, pose, PATCH_CAMERAS, { face: DEFAULT_RAYS, belly: DEFAULT_RAYS });
    const patch = this.patchFromSurface(surface, visible, pose.trunk[2]);
    return { coarse, patch };
  }

  cullableTerrain() {
    const model = this.sim.model;
    const candidates = Array.from(this.sim.terrainGeoms).filter((geom) => model.geom_type[geom] !== 0);
    if (candidates.length <= CULL_MIN_TERRAIN_GEOMS) {
      return [];
    }
    const positions = this.sim.data.geom_xpos;
    const orientations = this.sim.data.geom_xmat;
    return candidates.map((geom) => {
      const size = model.geom_size.slice(3 * geom, 3 * geom + 3);
      const matrix = orientations.slice(9 * geom, 9 * geom + 9);
      const halfExtent = [0, 1].map((axis) => {
        if (model.geom_type[geom] === BOX_GEOM) {
          return Math.abs(matrix[3 * axis]) * size[0] + Math.abs(matrix[3 * axis + 1]) * size[1] + Math.abs(matrix[3 * axis + 2]) * size[2];
        }
        if (model.geom_type[geom] === CAPSULE_GEOM) {
          return Math.abs(matrix[3 * axis + 2]) * size[1] + size[0];
        }
        return model.geom_rbound[geom];
      });
      const x = positions[3 * geom];
      const y = positions[3 * geom + 1];
      return { geom, minX: x - halfExtent[0], maxX: x + halfExtent[0], minY: y - halfExtent[1], maxY: y + halfExtent[1] };
    });
  }

  cullDistantTerrain() {
    if (this.cullable === undefined) {
      this.cullable = this.cullableTerrain();
    }
    if (this.cullable.length === 0) {
      return;
    }
    const { trunk, cos, sin } = this.pose();
    const margin = this.noiseEnabled ? CULL_MARGIN_NOISE : CULL_MARGIN_IDEAL;
    const corners = [[CULL_REGION_X[0] - margin, -CULL_REGION_HALF_Y - margin], [CULL_REGION_X[0] - margin, CULL_REGION_HALF_Y + margin], [CULL_REGION_X[1] + margin, -CULL_REGION_HALF_Y - margin], [CULL_REGION_X[1] + margin, CULL_REGION_HALF_Y + margin]];
    const worldX = corners.map(([along, across]) => trunk[0] + cos * along - sin * across);
    const worldY = corners.map(([along, across]) => trunk[1] + sin * along + cos * across);
    const regionMinX = Math.min(...worldX);
    const regionMaxX = Math.max(...worldX);
    const regionMinY = Math.min(...worldY);
    const regionMaxY = Math.max(...worldY);
    const groups = this.sim.model.geom_group;
    let active = 0;
    for (const box of this.cullable) {
      const inside = box.maxX >= regionMinX && box.minX <= regionMaxX && box.maxY >= regionMinY && box.minY <= regionMaxY;
      groups[box.geom] = inside ? ACTIVE_TERRAIN_GROUP : CULLED_TERRAIN_GROUP;
      active += inside ? 1 : 0;
    }
    this.activeTerrainGeoms = active;
  }

  compute() {
    this.calls = (this.calls ?? 0) + 1;
    this.cullDistantTerrain();
    let maps;
    if (this.noiseEnabled) {
      maps = this.noise.compute();
    } else if (this.idealEvery > 1 && this.cached && this.calls % this.idealEvery !== 0) {
      maps = this.cached;
    } else {
      maps = this.idealMaps();
      this.cached = maps;
    }
    const vector = new Float32Array(2154);
    for (let cell = 0; cell < 77; cell += 1) {
      vector[cell] = maps.coarse.values[cell] * maps.coarse.valid[cell];
      vector[77 + cell] = maps.coarse.valid[cell];
    }
    for (let cell = 0; cell < 1000; cell += 1) {
      vector[154 + cell] = maps.patch.values[cell] * maps.patch.valid[cell];
      vector[1154 + cell] = maps.patch.valid[cell];
    }
    return { vector, coarse: maps.coarse, patch: maps.patch };
  }
}

export const MAP_LAYOUT = { COARSE_X, COARSE_Y, COARSE_CELL, COARSE_EDGE, PATCH_X, PATCH_Y, PATCH_CELL, PATCH_EDGE, PATCH_RAYS, STANDING, CLIP, PATCH_CAMERAS, PATCH_OFFSETS };
