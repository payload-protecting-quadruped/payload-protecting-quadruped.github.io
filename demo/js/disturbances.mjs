const GRAVITY = 9.80665;

function rng() {
  return Math.random();
}

function uniform(low, high) {
  return low + (high - low) * rng();
}

function quatMultiply(a, b) {
  return [
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
    a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
  ];
}

function quatToRotationVector(q) {
  const sign = q[0] < 0 ? -1 : 1;
  const w = sign * q[0];
  const v = [sign * q[1], sign * q[2], sign * q[3]];
  const sine = Math.hypot(v[0], v[1], v[2]);
  if (sine < 1e-9) {
    return [2 * v[0], 2 * v[1], 2 * v[2]];
  }
  const angle = 2 * Math.atan2(sine, w);
  return v.map((value) => (value / sine) * angle);
}

export const KINDS = ["push", "trip", "slip", "lift_drop", "kick"];

export class Disturbances {
  constructor(sim) {
    this.sim = sim;
    this.events = [];
    this.footBodies = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"].map((name) => sim.model.body(name).id);
    this.footGeoms = this.footBodies.map((body) => sim.robotGeoms.filter((geom) => sim.model.geom_bodyid[geom] === body));
    this.slipActive = false;
  }

  clear() {
    this.events = [];
    this.restoreFriction();
    const xfrc = this.sim.data.xfrc_applied;
    for (let index = 0; index < xfrc.length; index += 1) {
      xfrc[index] = 0;
    }
  }

  restoreFriction() {
    if (this.slipActive && this.sim.baseFriction !== undefined) {
      this.sim.setFriction(this.sim.baseFriction);
    }
    this.slipActive = false;
  }

  schedule(kind, onset, quantile = rng(), overrides = {}) {
    const event = { kind, onset, quantile, started: false, duration: 0 };
    if (kind === "push") {
      const duration = uniform(0.05, 0.3);
      const impulse = 2 + quantile * 28;
      const azimuth = overrides.azimuth ?? uniform(0, 2 * Math.PI);
      const vertical = uniform(-0.25, 0.15);
      const norm = Math.hypot(1, vertical);
      const magnitude = Math.min(impulse / duration, 450);
      const axis = [rng() - 0.5, rng() - 0.5, rng() - 0.5];
      const axisNorm = Math.hypot(...axis);
      const torque = uniform(0, 6) * quantile;
      Object.assign(event, { duration, force: [magnitude * Math.cos(azimuth) / norm, magnitude * Math.sin(azimuth) / norm, magnitude * vertical / norm], torque: axis.map((value) => (value / axisNorm) * torque) });
    } else if (kind === "trip") {
      Object.assign(event, { duration: uniform(0.06, 0.3), force: 30 + quantile * 130, upward: uniform(-0.3, 0.1) });
    } else if (kind === "slip") {
      Object.assign(event, { duration: uniform(0.4, 2.0), friction: uniform(0.03, 0.2), allFeet: rng() < 0.5, axle: rng() < 0.5 ? 0 : 1 });
    } else if (kind === "lift_drop") {
      const rise = overrides.rise ?? uniform(0.3, 0.7);
      const angle = uniform(0, 2 * Math.PI);
      Object.assign(event, { duration: rise + (overrides.hold ?? uniform(0, 1)), rise, height: overrides.height ?? 0.05 + quantile * 0.55, tilt: overrides.tilt ?? (uniform(0, 25) * Math.PI) / 180, tiltAxis: [Math.cos(angle), Math.sin(angle), 0] });
    } else if (kind === "kick") {
      const azimuth = overrides.azimuth ?? uniform(0, 2 * Math.PI);
      const speed = overrides.speed ?? 0.3 + quantile * 1.2;
      Object.assign(event, { duration: 0, deltaV: overrides.deltaV ?? [speed * Math.cos(azimuth), speed * Math.sin(azimuth), 0] });
    }
    this.events.push(event);
    return event;
  }

  active(time) {
    return this.events.filter((event) => event.onset <= time && time < event.onset + Math.max(event.duration, 1e-9));
  }

  apply(time) {
    const sim = this.sim;
    const data = sim.data;
    const xfrc = data.xfrc_applied;
    for (let index = 0; index < xfrc.length; index += 1) {
      xfrc[index] = 0;
    }
    const trunk = sim.trunkId;
    let slipping = null;
    for (const event of this.events) {
      if (event.kind === "kick" && !event.started && time >= event.onset) {
        event.started = true;
        for (let axis = 0; axis < 3; axis += 1) {
          data.qvel[axis] += event.deltaV[axis];
        }
      }
    }
    for (const event of this.active(time)) {
      if (!event.started) {
        event.started = true;
        if (event.kind === "lift_drop") {
          event.startZ = data.qpos[2];
          event.startQuat = sim.quaternion();
        }
        if (event.kind === "trip") {
          const feet = sim.contacts ? sim.contacts.simFeet : [0, 0, 0, 0];
          let foot = 0;
          feet.forEach((value, index) => { if (value + 1e-3 * rng() < feet[foot]) { foot = index; } });
          const speed = Math.hypot(data.qvel[0], data.qvel[1]);
          const yaw = Math.atan2(2 * (data.qpos[3] * data.qpos[6] + data.qpos[4] * data.qpos[5]), 1 - 2 * (data.qpos[5] * data.qpos[5] + data.qpos[6] * data.qpos[6]));
          const heading = speed > 0.05 ? [data.qvel[0] / speed, data.qvel[1] / speed] : [Math.cos(yaw), Math.sin(yaw)];
          const direction = [-heading[0], -heading[1], event.upward];
          const norm = Math.hypot(...direction);
          event.foot = foot;
          event.direction = direction.map((value) => value / norm);
        }
      }
      if (event.kind === "push") {
        for (let axis = 0; axis < 3; axis += 1) {
          xfrc[6 * trunk + axis] += event.force[axis];
          xfrc[6 * trunk + 3 + axis] += event.torque[axis];
        }
      } else if (event.kind === "trip") {
        const body = this.footBodies[event.foot];
        for (let axis = 0; axis < 3; axis += 1) {
          xfrc[6 * body + axis] += event.direction[axis] * event.force;
        }
      } else if (event.kind === "slip") {
        slipping = event;
      } else if (event.kind === "lift_drop") {
        const fraction = Math.min((time - event.onset) / event.rise, 1);
        const targetZ = event.startZ + event.height * fraction;
        const weight = Array.from(sim.model.body_mass).reduce((sum, value, body) => sum + (sim.model.body_rootid[body] === trunk ? value : 0), 0) * GRAVITY;
        const vertical = Math.min(Math.max(weight + 1500 * (targetZ - data.qpos[2]) - 150 * data.qvel[2], 0), 2.5 * weight);
        xfrc[6 * trunk] += -60 * data.qvel[0];
        xfrc[6 * trunk + 1] += -60 * data.qvel[1];
        xfrc[6 * trunk + 2] += vertical;
        const half = 0.5 * event.tilt * fraction;
        const tiltQuat = [Math.cos(half), Math.sin(half) * event.tiltAxis[0], Math.sin(half) * event.tiltAxis[1], 0];
        const target = quatMultiply(tiltQuat, event.startQuat);
        const current = sim.quaternion();
        const error = quatToRotationVector(quatMultiply(target, [current[0], -current[1], -current[2], -current[3]]));
        const m = [1 - 2 * (current[2] ** 2 + current[3] ** 2), 2 * (current[1] * current[2] - current[3] * current[0]), 2 * (current[1] * current[3] + current[2] * current[0]), 2 * (current[1] * current[2] + current[3] * current[0]), 1 - 2 * (current[1] ** 2 + current[3] ** 2), 2 * (current[2] * current[3] - current[1] * current[0]), 2 * (current[1] * current[3] - current[2] * current[0]), 2 * (current[2] * current[3] + current[1] * current[0]), 1 - 2 * (current[1] ** 2 + current[2] ** 2)];
        const w = [data.qvel[3], data.qvel[4], data.qvel[5]];
        const angular = [m[0] * w[0] + m[1] * w[1] + m[2] * w[2], m[3] * w[0] + m[4] * w[1] + m[5] * w[2], m[6] * w[0] + m[7] * w[1] + m[8] * w[2]];
        let torque = error.map((value, axis) => 40 * value - 4 * angular[axis]);
        const magnitude = Math.hypot(...torque);
        if (magnitude > 15) {
          torque = torque.map((value) => (value * 15) / magnitude);
        }
        for (let axis = 0; axis < 3; axis += 1) {
          xfrc[6 * trunk + 3 + axis] += torque[axis];
        }
      }
    }
    this.applySlip(slipping);
  }

  applySlip(event) {
    const sim = this.sim;
    if (event === null) {
      this.restoreFriction();
      return;
    }
    if (sim.baseFriction !== undefined) {
      for (const geom of sim.robotGeoms) {
        sim.model.geom_friction[3 * geom] = sim.baseFriction;
      }
    }
    const feet = event.allFeet ? [0, 1, 2, 3] : event.axle === 0 ? [0, 1] : [2, 3];
    for (const foot of feet) {
      for (const geom of this.footGeoms[foot]) {
        sim.model.geom_friction[3 * geom] = event.friction;
      }
    }
    this.slipActive = true;
  }

  pending(time) {
    return this.events.some((event) => event.onset + event.duration > time);
  }
}
