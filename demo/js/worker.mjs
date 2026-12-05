import loadMujoco from "../vendor/mujoco/mujoco.js";
import { unpackTensors } from "./nets.mjs";
import { GoSim, Networks, STAND_Z, STATE_NAMES } from "./sim.mjs";

const STEP_DT = 0.02;
const VISUAL_BODIES = ["trunk", "FL_hip", "FL_thigh", "FL_calf", "FR_hip", "FR_thigh", "FR_calf", "RL_hip", "RL_thigh", "RL_calf", "RR_hip", "RR_thigh", "RR_calf"];
const RANDOM_KINDS = [["push", 0.4], ["trip", 0.2], ["slip", 0.15], ["lift_drop", 0.25]];
const FALL_TILT = 1.0;
const FALL_TRUNK_CLEARANCE = 0.2;
const ROUTE_SPEED = 0.3;
const ROUTE_HOLD_AT_END = 3.0;

let mujoco = null;
let manifest = null;
let networks = null;
let scenes = {};
let sim = null;
const settings = { terrain: "flat", payload: "shell", noise: false, randomDisturbances: false, command: [0, 0, 0], paused: false, autoWalk: false };
let routeEndReachedAt = null;
let nextRandomAt = Infinity;
let fallenSince = null;
let lastEvent = "";
let wallStart = 0;
let simTimeRun = 0;
let mapEvery = 1;
let lastMapAdaptAt = 0;
const MAP_ADAPT_COST_MS = 18;
const MAP_EVERY_MAX = 4;
let stepCostMs = 0;
let budgetLate = 0;
const rtfWindow = [];

function base(path) {
  return new URL("../assets/" + path, import.meta.url);
}

async function loadAssets() {
  mujoco = await loadMujoco({ locateFile: (file) => new URL("../vendor/mujoco/" + file, import.meta.url).href });
  manifest = await (await fetch(base("manifest.json"))).json();
  const buffer = await (await fetch(base(manifest.nets_fp16.file))).arrayBuffer();
  networks = new Networks(unpackTensors(buffer, manifest.nets_fp16.tensors), manifest.stay_prior_logit_gap);
  for (const terrain of manifest.terrains) {
    scenes[terrain] = await (await fetch(base("scene_" + terrain + ".xml"))).text();
  }
}

function terrainGeometry() {
  const model = sim.model;
  const geoms = [];
  for (let geom = 0; geom < model.ngeom; geom += 1) {
    if (model.geom_contype[geom] !== 1) {
      continue;
    }
    geoms.push({
      type: model.geom_type[geom],
      size: Array.from(model.geom_size.slice(3 * geom, 3 * geom + 3)),
      pos: Array.from(sim.data.geom_xpos.slice(3 * geom, 3 * geom + 3)),
      mat: Array.from(sim.data.geom_xmat.slice(9 * geom, 9 * geom + 9)),
      rgba: Array.from(model.geom_rgba.slice(4 * geom, 4 * geom + 4)),
    });
  }
  return geoms;
}

function buildSim() {
  if (sim !== null) {
    sim.data.delete();
    sim.model.delete();
  }
  sim = new GoSim(mujoco, scenes[settings.terrain], networks, { latency: 3 });
  sim.setPayload(manifest.payloads[settings.payload]);
  sim.setFriction(0.8);
  sim.maps.noiseEnabled = settings.noise;
  sim.maps.idealEvery = mapEvery;
  resetRobot();
  self.postMessage({ type: "scene", terrain: settings.terrain, geoms: terrainGeometry(), visualBodies: VISUAL_BODIES, colored: currentRoute() !== null });
}

function resetRobot() {
  sim.reset([0, 0, STAND_Z], 0);
  sim.maps.noiseEnabled = settings.noise;
  fallenSince = null;
  routeEndReachedAt = null;
  nextRandomAt = settings.randomDisturbances ? sim.time + 3 + 3 * Math.random() : Infinity;
  lastEvent = "reset";
}

function totalMass() {
  const trunk = sim.model.body("trunk").id;
  const roots = sim.model.body_rootid;
  return Array.from(sim.model.body_mass).reduce((sum, value, body) => sum + (roots[body] === trunk ? value : 0), 0);
}

function describe(event) {
  if (event.kind === "push") {
    const impulse = Math.hypot(...event.force) * event.duration;
    return "push " + impulse.toFixed(0) + " N s (about " + (impulse / totalMass()).toFixed(1) + " m/s) over " + event.duration.toFixed(2) + " s";
  }
  if (event.kind === "kick") {
    return "kick " + Math.hypot(...event.deltaV).toFixed(2) + " m/s";
  }
  if (event.kind === "lift_drop") {
    return "lift and drop " + Math.round(100 * event.height) + " cm";
  }
  if (event.kind === "trip") {
    return "trip " + event.force.toFixed(0) + " N";
  }
  return "slip, friction " + event.friction.toFixed(2);
}

function scheduleRandom() {
  let pick = Math.random();
  let kind = RANDOM_KINDS[0][0];
  for (const [name, weight] of RANDOM_KINDS) {
    if (pick < weight) {
      kind = name;
      break;
    }
    pick -= weight;
  }
  const event = sim.disturbances.schedule(kind, sim.time + 0.02, Math.random());
  lastEvent = "random " + describe(event);
  nextRandomAt = sim.time + 3 + 4 * Math.random();
}

function currentRoute() {
  return manifest && manifest.routes ? manifest.routes[settings.terrain] ?? null : null;
}

function groundBelowTrunk() {
  const trunk = sim.data.qpos;
  const { ids, distances } = sim.maps.cast([trunk[0], trunk[1], trunk[2]], new Float64Array([0, 0, -1]), sim.maps.terrainOnly, -1, 10.0);
  return ids[0] >= 0 ? trunk[2] - distances[0] : 0;
}

function trunkClearance() {
  return currentRoute() === null ? sim.data.qpos[2] : sim.data.qpos[2] - groundBelowTrunk();
}

function fallen() {
  const [roll, pitch] = sim.rollPitch();
  return Math.hypot(roll, pitch) > FALL_TILT || (sim.contacts.bodyContact && trunkClearance() < FALL_TRUNK_CLEARANCE);
}

function yawOfTrunk() {
  const [w, x, y, z] = sim.data.qpos.slice(3, 7);
  return Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
}

function routeCommand(route) {
  if (sim.data.qpos[0] >= route.end_x) {
    if (routeEndReachedAt === null) {
      routeEndReachedAt = sim.time;
      lastEvent = "end of course";
    }
    return [0, 0, 0];
  }
  const lateral = route.lane_y - sim.data.qpos[1];
  const heading = -yawOfTrunk();
  const sideways = Math.max(-0.15, Math.min(0.15, 0.5 * lateral));
  const turn = Math.max(-0.4, Math.min(0.4, heading + 0.6 * lateral));
  return [ROUTE_SPEED, sideways, turn];
}

function activeCommand() {
  const route = currentRoute();
  if (settings.autoWalk && route !== null) {
    return routeCommand(route);
  }
  return settings.command.slice();
}

function stepOnce() {
  sim.command = activeCommand();
  if (routeEndReachedAt !== null && sim.time - routeEndReachedAt > ROUTE_HOLD_AT_END) {
    resetRobot();
    return;
  }
  if (sim.time >= nextRandomAt && fallenSince === null) {
    scheduleRandom();
  }
  const started = performance.now();
  sim.step();
  const cost = performance.now() - started;
  stepCostMs = 0.95 * stepCostMs + 0.05 * cost;
  const wallNow = performance.now();
  if (stepCostMs > MAP_ADAPT_COST_MS && mapEvery < MAP_EVERY_MAX && wallNow - lastMapAdaptAt > 2000 && wallNow - wallStart > 3000) {
    mapEvery = mapEvery * 2;
    sim.maps.idealEvery = mapEvery;
    lastMapAdaptAt = wallNow;
  }
  if (fallen()) {
    if (fallenSince === null) {
      fallenSince = sim.time;
      lastEvent = "fell";
    } else if (sim.time - fallenSince > 2.0) {
      resetRobot();
    }
  } else if (fallenSince !== null && sim.time - fallenSince > 0.5) {
    fallenSince = null;
  }
}

function snapshot() {
  const xpos = sim.data.xpos;
  const xquat = sim.data.xquat;
  const poses = new Float32Array(7 * VISUAL_BODIES.length);
  VISUAL_BODIES.forEach((name, index) => {
    const body = sim.model.body(name).id;
    for (let axis = 0; axis < 3; axis += 1) {
      poses[7 * index + axis] = xpos[3 * body + axis];
    }
    for (let axis = 0; axis < 4; axis += 1) {
      poses[7 * index + 3 + axis] = xquat[4 * body + axis];
    }
  });
  const perception = sim.lastPerception;
  const now = performance.now();
  rtfWindow.push([now, simTimeRun]);
  while (rtfWindow.length > 2 && now - rtfWindow[0][0] > 3000) {
    rtfWindow.shift();
  }
  const wall = (now - rtfWindow[0][0]) / 1000;
  const simulated = simTimeRun - rtfWindow[0][1];
  return {
    type: "state",
    poses,
    coarse: perception.coarse.values.slice(),
    coarseValid: perception.coarse.valid.slice(),
    patch: perception.patch.values.slice(),
    patchValid: perception.patch.valid.slice(),
    skill: STATE_NAMES[sim.state],
    probability: sim.probability,
    switches: sim.switches,
    returns: sim.returns,
    time: sim.time,
    realTimeFactor: wall > 0.2 ? simulated / wall : 1,
    stepCostMs,
    idealEvery: sim.maps.idealEvery,
    fallen: fallenSince !== null,
    event: lastEvent,
    disturbanceActive: sim.disturbances.active(sim.time).map((event) => event.kind),
    command: sim.command,
    position: [sim.data.qpos[0], sim.data.qpos[1], sim.data.qpos[2]],
    autoWalk: settings.autoWalk && currentRoute() !== null,
    trunkHeight: sim.data.qpos[2],
  };
}

function loop() {
  const now = performance.now();
  if (!settings.paused && sim !== null) {
    const elapsed = Math.min((now - loop.last) / 1000, 0.1);
    loop.debt += elapsed;
    let steps = 0;
    while (loop.debt >= STEP_DT && steps < 4) {
      stepOnce();
      loop.debt -= STEP_DT;
      simTimeRun += STEP_DT;
      steps += 1;
    }
    if (loop.debt > STEP_DT) {
      budgetLate += 1;
      loop.debt = 0;
    }
    if (steps > 0) {
      self.postMessage(snapshot());
    }
  }
  loop.last = now;
  setTimeout(loop, 4);
}
loop.debt = 0;
loop.last = performance.now();

self.onmessage = async (message) => {
  const data = message.data;
  if (data.type === "init") {
    Object.assign(settings, data.settings ?? {});
    try {
      await loadAssets();
      buildSim();
      wallStart = performance.now();
      simTimeRun = 0;
      self.postMessage({ type: "ready", version: mujoco.mj_versionString() });
      loop.last = performance.now();
      loop();
    } catch (error) {
      self.postMessage({ type: "error", message: String(error && error.stack ? error.stack : error) });
    }
    return;
  }
  if (sim === null) {
    return;
  }
  if (data.type === "command") {
    settings.command = data.command;
  } else if (data.type === "terrain") {
    settings.terrain = data.value;
    buildSim();
  } else if (data.type === "payload") {
    settings.payload = data.value;
    sim.setPayload(manifest.payloads[settings.payload]);
    resetRobot();
  } else if (data.type === "noise") {
    settings.noise = data.value;
    sim.maps.noiseEnabled = data.value;
    sim.maps.noise.reset();
  } else if (data.type === "random") {
    settings.randomDisturbances = data.value;
    nextRandomAt = data.value ? sim.time + 1 + 2 * Math.random() : Infinity;
  } else if (data.type === "push") {
    lastEvent = describe(sim.disturbances.schedule("push", sim.time + 0.02, 0.1 + 0.4 * Math.random()));
  } else if (data.type === "drop") {
    const event = sim.disturbances.schedule("lift_drop", sim.time + 0.02, 0.5, { height: data.height, rise: 0.6, hold: 0.4 });
    lastEvent = describe(event);
  } else if (data.type === "kick") {
    const event = sim.disturbances.schedule("kick", sim.time + 0.02, 0.5, { deltaV: [Math.random() - 0.5, Math.random() - 0.5, 0] });
    lastEvent = describe(event);
  } else if (data.type === "slip") {
    lastEvent = describe(sim.disturbances.schedule("slip", sim.time + 0.02, Math.random()));
  } else if (data.type === "autoWalk") {
    settings.autoWalk = data.value;
    routeEndReachedAt = null;
  } else if (data.type === "reset") {
    resetRobot();
  } else if (data.type === "pause") {
    settings.paused = data.value;
  } else if (data.type === "mapsRate") {
    mapEvery = data.value;
    sim.maps.idealEvery = data.value;
  }
};
