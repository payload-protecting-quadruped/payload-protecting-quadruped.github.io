import { ActuatorNet, BalancerNet, SelectorNet, WalkerNet } from "./nets.mjs";
import { CameraMaps } from "./maps.mjs";
import { Disturbances } from "./disturbances.mjs";

export const SIM_JOINT_NAMES = ["FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint", "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint", "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint"];
export const DEFAULT_POSE = [0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5];
export const STATE_WALK = 0;
export const STATE_BALANCE = 1;
export const STATE_HANDOVER = 2;
export const STATE_NAMES = ["walker", "balancer", "hand-back"];
const SDK_INDEX_OF_SIM = [1, 5, 9, 0, 4, 8, 3, 7, 11, 2, 6, 10];
const SDK_FEET = ["FR_foot", "FL_foot", "RR_foot", "RL_foot"];
const SIM_FEET = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"];
const URDF_LIMITS = { hip: [-0.863, 0.863], thigh: [-0.686, 4.501], calf: [-2.818, -0.888] };
const MARGIN = 0.05;
const NOMINAL_KP = 20;
const NOMINAL_KD = 0.5;
const KD_PER_KP = 0.035;
const KP_CHANGE_PER_ACTUATOR_STEP = 5;
const TORQUE_LIMIT = 23.7;
const SATURATION = 23.7;
const MOTOR_VELOCITY_LIMIT = 30.0;
const JOINT_VELOCITY_LIMIT = SIM_JOINT_NAMES.map((name) => (name.includes("_calf_") ? 20.06 : 30.1));
const EXTRA_DAMPING = SIM_JOINT_NAMES.map((name) => (name.includes("_calf_") ? 0.55 : 1.0));
const SLEW_PER_SUBSTEP = 0.125;
const HANDOVER_S = 0.1;
const STANDBY_FRAMES = 25;
const HISTORY = 25;
const SELECTOR_HISTORY = 10;
const ACTUATOR_DT = 0.005;
const DECIMATION = 4;
const GRAVITY = 9.80665;
const IMU_POINT = [-0.01592, -0.06659, -0.00617];
export const STAND_Z = 0.33;
const WALKER_TERMS = [["base_ang_vel", 3], ["projected_gravity", 3], ["velocity_commands", 3], ["joint_pos", 12], ["joint_vel", 12], ["actions", 12]];
const BALANCER_TERMS = [["base_ang_vel", 3], ["projected_gravity", 3], ["joint_pos", 12], ["joint_vel", 12], ["actions", 24]];

export function quatToMatrix(q) {
  const [w, x, y, z] = q;
  return [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)];
}

export function matVec(m, v) {
  return [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2], m[6] * v[0] + m[7] * v[1] + m[8] * v[2]];
}

export function matTVec(m, v) {
  return [m[0] * v[0] + m[3] * v[1] + m[6] * v[2], m[1] * v[0] + m[4] * v[1] + m[7] * v[2], m[2] * v[0] + m[5] * v[1] + m[8] * v[2]];
}

function cross(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function tiedKd(kp) {
  return Math.max(NOMINAL_KD + KD_PER_KP * (kp - NOMINAL_KP), 0.02 * kp);
}

function clamp(value, low, high) {
  return Math.min(high, Math.max(low, value));
}

function solveLinear(matrix, rhs) {
  const size = rhs.length;
  const a = matrix.map((row, index) => [...row, rhs[index]]);
  for (let column = 0; column < size; column += 1) {
    let pivot = column;
    for (let row = column + 1; row < size; row += 1) {
      if (Math.abs(a[row][column]) > Math.abs(a[pivot][column])) {
        pivot = row;
      }
    }
    [a[column], a[pivot]] = [a[pivot], a[column]];
    for (let row = 0; row < size; row += 1) {
      if (row !== column) {
        const factor = a[row][column] / a[column][column];
        for (let entry = column; entry <= size; entry += 1) {
          a[row][entry] -= factor * a[column][entry];
        }
      }
    }
  }
  return a.map((row, index) => row[size] / row[index]);
}

export class Networks {
  constructor(tensors, gap) {
    this.walker = new WalkerNet(tensors);
    this.balancer = new BalancerNet(tensors);
    this.selector = new SelectorNet(tensors, gap);
    this.actuator = new ActuatorNet(tensors);
  }
}

export class GoSim {
  constructor(mujoco, xml, networks, options = {}) {
    this.mujoco = mujoco;
    this.networks = networks;
    mujoco.FS.writeFile("/scene.xml", xml);
    this.model = mujoco.MjModel.mj_loadXML("/scene.xml");
    this.data = new mujoco.MjData(this.model);
    const model = this.model;
    this.physicsPerActuator = Math.round(ACTUATOR_DT / model.opt.timestep);
    this.qposIndex = SIM_JOINT_NAMES.map((name) => model.jnt_qposadr[model.jnt(name).id]);
    this.dofIndex = SIM_JOINT_NAMES.map((name) => model.jnt_dofadr[model.jnt(name).id]);
    this.actuatorIndex = SIM_JOINT_NAMES.map((name) => model.actuator(name.replace("_joint", "")).id);
    this.lower = SIM_JOINT_NAMES.map((name) => URDF_LIMITS[name.split("_")[1]][0] + MARGIN);
    this.upper = SIM_JOINT_NAMES.map((name) => URDF_LIMITS[name.split("_")[1]][1] - MARGIN);
    this.trunkId = model.body("trunk").id;
    this.robotGeoms = [];
    this.terrainGeoms = new Set();
    for (let geom = 0; geom < model.ngeom; geom += 1) {
      if (model.geom_contype[geom] === 2) {
        this.robotGeoms.push(geom);
      } else if (model.geom_contype[geom] === 1) {
        this.terrainGeoms.add(geom);
      }
    }
    this.sdkFootBodies = SDK_FEET.map((name) => model.body(name).id);
    this.simFootBodies = SIM_FEET.map((name) => model.body(name).id);
    this.fallBodies = new Set(["trunk", "FL_hip", "FR_hip", "RL_hip", "RR_hip"].map((name) => model.body(name).id));
    this.baseTrunk = { mass: model.body_mass[this.trunkId] };
    this.forceBuffer = new mujoco.DoubleBuffer(6);
    this.maps = new CameraMaps(this);
    this.disturbances = new Disturbances(this);
    this.latency = options.latency ?? 3;
    this.selectorMode = options.selectorMode ?? "learned";
    this.payloadDescriptor = [-0.8666667, 0, -0.24];
  }

  setPayload(info) {
    const model = this.model;
    const trunk = this.trunkId;
    model.body_mass[trunk] = info.mass;
    for (let axis = 0; axis < 3; axis += 1) {
      model.body_ipos[3 * trunk + axis] = info.ipos[axis];
      model.body_inertia[3 * trunk + axis] = info.inertia[axis];
    }
    for (let axis = 0; axis < 4; axis += 1) {
      model.body_iquat[4 * trunk + axis] = info.iquat[axis];
    }
    this.mujoco.mj_setConst(model, this.data);
    this.payloadDescriptor = info.descriptor.slice();
  }

  setFriction(value) {
    for (const geom of this.robotGeoms) {
      this.model.geom_friction[3 * geom] = value;
    }
    this.baseFriction = value;
  }

  jointPosition() {
    const qpos = this.data.qpos;
    return this.qposIndex.map((index) => qpos[index]);
  }

  jointVelocity() {
    const qvel = this.data.qvel;
    return this.dofIndex.map((index) => qvel[index]);
  }

  quaternion() {
    const qpos = this.data.qpos;
    return [qpos[3], qpos[4], qpos[5], qpos[6]];
  }

  angularVelocityBody() {
    const qvel = this.data.qvel;
    return [qvel[3], qvel[4], qvel[5]];
  }

  projectedGravity() {
    const m = quatToMatrix(this.quaternion());
    return [-m[6], -m[7], -m[8]];
  }

  rollPitch() {
    const [w, x, y, z] = this.quaternion();
    const roll = Math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y));
    const pitch = Math.asin(clamp(2 * (w * y - z * x), -1, 1));
    return [roll, pitch];
  }

  setState(position, quaternion) {
    const mujoco = this.mujoco;
    mujoco.mj_resetData(this.model, this.data);
    const qpos = this.data.qpos;
    for (let axis = 0; axis < 3; axis += 1) {
      qpos[axis] = position[axis];
    }
    for (let axis = 0; axis < 4; axis += 1) {
      qpos[3 + axis] = quaternion[axis];
    }
    this.qposIndex.forEach((index, joint) => { qpos[index] = DEFAULT_POSE[joint]; });
    mujoco.mj_forward(this.model, this.data);
  }

  actuatorTorque(target) {
    const position = this.jointPosition();
    const velocity = this.jointVelocity();
    const error = new Array(12);
    for (let joint = 0; joint < 12; joint += 1) {
      error[joint] = this.stiffnessRatio[joint] * (target[joint] - position[joint]);
    }
    this.errorHistory.unshift(error);
    this.errorHistory.pop();
    this.velocityHistory.unshift(velocity);
    this.velocityHistory.pop();
    const torque = new Array(12);
    const inputs = new Float64Array(6);
    for (let joint = 0; joint < 12; joint += 1) {
      inputs[0] = -this.errorHistory[0][joint];
      inputs[1] = -this.errorHistory[1][joint];
      inputs[2] = -this.errorHistory[2][joint];
      inputs[3] = this.velocityHistory[0][joint];
      inputs[4] = this.velocityHistory[1][joint];
      inputs[5] = this.velocityHistory[2][joint];
      const computed = this.networks.actuator.torque(inputs);
      const extra = EXTRA_DAMPING[joint] * this.dampingDelta[joint] * velocity[joint];
      const effort = computed - extra;
      const speed = velocity[joint];
      const maximum = clamp(SATURATION * (1 - speed / MOTOR_VELOCITY_LIMIT), 0, SATURATION);
      const minimum = clamp(SATURATION * (-1 - speed / MOTOR_VELOCITY_LIMIT), -SATURATION, 0);
      torque[joint] = clamp(effort, minimum, maximum);
    }
    return torque;
  }

  velocityLimitImpulse() {
    const velocity = this.jointVelocity();
    const over = [];
    for (let joint = 0; joint < 12; joint += 1) {
      if (Math.abs(velocity[joint]) > JOINT_VELOCITY_LIMIT[joint]) {
        over.push(joint);
      }
    }
    if (over.length === 0) {
      return;
    }
    const mujoco = this.mujoco;
    const nv = this.model.nv;
    const count = over.length;
    const selector = new Array(count * nv).fill(0);
    over.forEach((joint, row) => { selector[row * nv + this.dofIndex[joint]] = 1; });
    const solved = new mujoco.DoubleBuffer(count * nv);
    try {
      mujoco.mj_solveM(this.model, this.data, solved, selector);
      const result = solved.GetView();
      const matrix = over.map((_, row) => over.map((joint) => result[row * nv + this.dofIndex[joint]]));
      const rhs = over.map((joint) => Math.sign(velocity[joint]) * JOINT_VELOCITY_LIMIT[joint] - velocity[joint]);
      const impulse = solveLinear(matrix, rhs);
      const qvel = this.data.qvel;
      for (let dof = 0; dof < nv; dof += 1) {
        let change = 0;
        for (let row = 0; row < count; row += 1) {
          change += result[row * nv + dof] * impulse[row];
        }
        qvel[dof] += change;
      }
    } finally {
      solved.delete();
    }
  }

  physicsStep(torque) {
    const ctrl = this.data.ctrl;
    this.actuatorIndex.forEach((index, joint) => { ctrl[index] = torque[joint]; });
    for (let step = 0; step < this.physicsPerActuator; step += 1) {
      this.mujoco.mj_step(this.model, this.data);
      this.velocityLimitImpulse();
    }
  }

  contactSummary() {
    const contacts = this.data.contact;
    const sdkFeet = [0, 0, 0, 0];
    const simFeet = [0, 0, 0, 0];
    let bodyContact = false;
    const count = this.data.ncon;
    for (let index = 0; index < count; index += 1) {
      const contact = contacts.get(index);
      const geoms = [contact.geom1, contact.geom2];
      contact.delete();
      let forceNorm = null;
      for (let side = 0; side < 2; side += 1) {
        const geom = geoms[side];
        const other = geoms[1 - side];
        const body = this.model.geom_bodyid[geom];
        const sdkFoot = this.sdkFootBodies.indexOf(body);
        const simFoot = this.simFootBodies.indexOf(body);
        if (sdkFoot >= 0 || simFoot >= 0) {
          if (forceNorm === null) {
            this.mujoco.mj_contactForce(this.model, this.data, index, this.forceBuffer);
            const force = this.forceBuffer.GetView();
            forceNorm = Math.hypot(force[0], force[1], force[2]);
          }
          if (sdkFoot >= 0) {
            sdkFeet[sdkFoot] += forceNorm;
          }
          if (simFoot >= 0) {
            simFeet[simFoot] += forceNorm;
          }
        }
        if (this.fallBodies.has(body) && this.terrainGeoms.has(other)) {
          bodyContact = true;
        }
      }
    }
    contacts.delete();
    return { sdkFeet, simFeet, bodyContact };
  }

  reset(position = [0, 0, STAND_Z], yaw = 0) {
    this.setState(position, [Math.cos(0.5 * yaw), 0, 0, Math.sin(0.5 * yaw)]);
    const target = DEFAULT_POSE.slice();
    this.walkerLastAction = new Float32Array(24);
    this.requestedKp = new Array(12).fill(NOMINAL_KP);
    this.appliedKp = new Array(12).fill(NOMINAL_KP);
    this.appliedKd = this.appliedKp.map(tiedKd);
    this.targetHistory = Array.from({ length: this.latency + 1 }, () => target.slice());
    this.gainHistory = Array.from({ length: this.latency + 1 }, () => this.requestedKp.slice());
    this.stiffnessRatio = this.appliedKp.map((kp) => kp / NOMINAL_KP);
    this.dampingDelta = this.appliedKd.map((kd) => kd - NOMINAL_KD);
    const position0 = this.jointPosition();
    this.errorHistory = [0, 1, 2].map(() => target.map((value, joint) => (value - position0[joint]) * this.stiffnessRatio[joint]));
    this.velocityHistory = [0, 1, 2].map(() => this.jointVelocity());
    this.command = [0, 0, 0];
    this.walkerHistory = null;
    this.state = STATE_WALK;
    this.stateTime = 0;
    this.timeSinceSwitch = 10;
    this.stepsSinceReset = 0;
    this.lastSentTarget = DEFAULT_POSE.slice();
    this.balancerSentTarget = this.lastSentTarget.slice();
    this.desiredTarget = this.lastSentTarget.slice();
    this.balancerAction = new Float32Array(24);
    this.balancerHistory = null;
    this.previousImuVelocity = null;
    this.accelerometer = [0, 0, GRAVITY];
    this.selectorRing = null;
    this.switches = 0;
    this.returns = 0;
    this.probability = 0;
    this.time = 0;
    this.stepCount = 0;
    this.disturbances.clear();
    this.maps.reset();
    this.pushWalkerObservation();
    this.pushBalancerObservation(this.warmAction());
    this.contacts = this.contactSummary();
    this.pushSelectorFrame();
  }

  warmAction() {
    const action = new Float32Array(24);
    for (let joint = 0; joint < 12; joint += 1) {
      action[joint] = clamp((this.lastSentTarget[joint] - DEFAULT_POSE[joint]) / 0.25, -10, 10);
    }
    return action;
  }

  velocityInput() {
    const m = quatToMatrix(this.quaternion());
    const qvel = this.data.qvel;
    const body = matTVec(m, [qvel[0], qvel[1], qvel[2]]);
    return [body[0], body[1], body[2], 0];
  }

  pushWalkerObservation() {
    const perception = this.maps.compute();
    this.lastPerception = perception;
    const position = this.jointPosition();
    const frames = {
      base_ang_vel: this.angularVelocityBody(),
      projected_gravity: this.projectedGravity(),
      velocity_commands: this.command.slice(),
      joint_pos: position.map((value, joint) => value - DEFAULT_POSE[joint]),
      joint_vel: this.jointVelocity(),
      actions: Array.from(this.walkerLastAction.slice(0, 12)),
    };
    if (this.walkerHistory === null) {
      this.walkerHistory = {};
      for (const [name] of WALKER_TERMS) {
        this.walkerHistory[name] = Array.from({ length: HISTORY }, () => Float32Array.from(frames[name]));
      }
    } else {
      for (const [name] of WALKER_TERMS) {
        this.walkerHistory[name].shift();
        this.walkerHistory[name].push(Float32Array.from(frames[name]));
      }
    }
    const observation = new Float32Array(3298);
    let offset = 0;
    for (const [name] of WALKER_TERMS) {
      for (const frame of this.walkerHistory[name]) {
        observation.set(frame, offset);
        offset += frame.length;
      }
    }
    observation.set(perception.vector.subarray(0, 154), offset);
    offset += 154;
    observation.set(this.payloadDescriptor, offset);
    offset += 3;
    for (let joint = 0; joint < 12; joint += 1) {
      observation[offset + joint] = clamp(this.walkerLastAction[12 + joint], 0, 1);
    }
    offset += 12;
    observation.set(this.velocityInput(), offset);
    offset += 4;
    observation.set(perception.vector.subarray(154), offset);
    this.walkerObservation = observation;
  }

  pushBalancerObservation(lastAction) {
    const frames = {
      base_ang_vel: this.angularVelocityBody(),
      projected_gravity: this.projectedGravity(),
      joint_pos: this.jointPosition().map((value, joint) => value - DEFAULT_POSE[joint]),
      joint_vel: this.jointVelocity(),
      actions: Array.from(lastAction),
    };
    if (this.balancerHistory === null) {
      this.balancerHistory = {};
      for (const [name] of BALANCER_TERMS) {
        this.balancerHistory[name] = Array.from({ length: HISTORY }, () => Float32Array.from(frames[name]));
      }
    } else {
      for (const [name] of BALANCER_TERMS) {
        this.balancerHistory[name].shift();
        this.balancerHistory[name].push(Float32Array.from(frames[name]));
      }
    }
  }

  balancerObservation() {
    const observation = new Float32Array(1353);
    let offset = 0;
    for (const [name] of BALANCER_TERMS) {
      for (const frame of this.balancerHistory[name]) {
        observation.set(frame, offset);
        offset += frame.length;
      }
    }
    observation.set(this.payloadDescriptor, offset);
    return observation;
  }

  imuVelocityWorld() {
    const m = quatToMatrix(this.quaternion());
    const angular = matVec(m, this.angularVelocityBody());
    const lever = matVec(m, IMU_POINT);
    const spin = cross(angular, lever);
    const qvel = this.data.qvel;
    return [qvel[0] + spin[0], qvel[1] + spin[1], qvel[2] + spin[2]];
  }

  updateAccelerometer() {
    const velocity = this.imuVelocityWorld();
    if (this.previousImuVelocity !== null) {
      const acceleration = velocity.map((value, axis) => (value - this.previousImuVelocity[axis]) / ACTUATOR_DT);
      acceleration[2] += GRAVITY;
      this.accelerometer = matTVec(quatToMatrix(this.quaternion()), acceleration);
    }
    this.previousImuVelocity = velocity;
  }

  pushSelectorFrame() {
    const position = this.jointPosition();
    const velocity = this.jointVelocity();
    const frame = new Float32Array(37);
    frame.set(this.angularVelocityBody(), 0);
    frame.set(this.projectedGravity(), 3);
    frame.set(this.accelerometer.map((value) => value / GRAVITY), 6);
    for (let index = 0; index < 12; index += 1) {
      const joint = SDK_INDEX_OF_SIM[index];
      frame[9 + index] = position[joint] - DEFAULT_POSE[joint];
      frame[21 + index] = 0.1 * velocity[joint];
    }
    frame.set(this.contacts.sdkFeet.map((value) => value / 100), 33);
    if (this.selectorRing === null) {
      this.selectorRing = Array.from({ length: SELECTOR_HISTORY }, () => frame.slice());
    } else {
      this.selectorRing.shift();
      this.selectorRing.push(frame);
    }
  }

  decisionAvailable() {
    if (this.state === STATE_WALK) {
      return this.stepsSinceReset >= STANDBY_FRAMES;
    }
    return this.state === STATE_BALANCE;
  }

  selectorDecision() {
    const walking = this.state === STATE_WALK;
    const balancing = this.state === STATE_BALANCE;
    const available = this.decisionAvailable();
    const forced = balancing ? 1 : 0;
    const observation = new Float32Array(381);
    this.selectorRing.forEach((frame, index) => observation.set(frame, 37 * index));
    observation.set([walking ? 1 : 0, balancing ? 1 : 0, Math.min(this.timeSinceSwitch, 5) / 5, this.command[0], this.command[1], this.command[2], this.payloadDescriptor[0], this.payloadDescriptor[1], this.payloadDescriptor[2], available ? 1 : 0, forced], 370);
    this.probability = this.networks.selector.balancerProbability(observation);
    if (this.selectorMode === "walker_only") {
      return false;
    }
    return available ? this.probability > 0.5 : Boolean(forced);
  }

  step() {
    const wantsBalancer = this.selectorDecision();
    let returnRequested = false;
    if (this.state === STATE_WALK && this.decisionAvailable() && wantsBalancer) {
      this.state = STATE_BALANCE;
      this.stateTime = 0;
      this.timeSinceSwitch = 0;
      this.balancerSentTarget = this.lastSentTarget.slice();
      this.switches += 1;
    } else if (this.state === STATE_BALANCE && !wantsBalancer) {
      returnRequested = true;
    }
    const stateDuringStep = this.state;
    let action;
    if (this.state === STATE_BALANCE) {
      action = this.networks.balancer.act(this.balancerObservation());
      this.balancerAction = action;
    } else {
      action = this.networks.walker.act(this.walkerObservation);
      this.walkerLastAction = action;
    }
    this.desiredTarget = DEFAULT_POSE.map((value, joint) => value + 0.25 * action[joint]);
    this.requestedKp = Array.from(action.slice(12, 24)).map((value) => NOMINAL_KP * Math.pow(2, clamp(value, 0, 1)));
    for (let substep = 0; substep < DECIMATION; substep += 1) {
      this.disturbances.apply(this.time + substep * ACTUATOR_DT);
      let target;
      if (this.state === STATE_BALANCE) {
        this.balancerSentTarget = this.balancerSentTarget.map((value, joint) => value + clamp(this.desiredTarget[joint] - value, -SLEW_PER_SUBSTEP, SLEW_PER_SUBSTEP));
        target = this.balancerSentTarget.slice();
      } else if (this.state === STATE_HANDOVER) {
        target = this.lastSentTarget.map((value, joint) => value + clamp(this.desiredTarget[joint] - value, -SLEW_PER_SUBSTEP, SLEW_PER_SUBSTEP));
      } else {
        target = this.desiredTarget.slice();
      }
      this.gainHistory.unshift(this.requestedKp.slice());
      this.gainHistory.pop();
      const delayedKp = this.gainHistory[this.latency];
      this.appliedKp = this.appliedKp.map((kp, joint) => kp + clamp(delayedKp[joint] - kp, -KP_CHANGE_PER_ACTUATOR_STEP, KP_CHANGE_PER_ACTUATOR_STEP));
      this.appliedKd = this.appliedKp.map(tiedKd);
      this.stiffnessRatio = this.appliedKp.map((kp) => kp / NOMINAL_KP);
      this.dampingDelta = this.appliedKd.map((kd) => kd - NOMINAL_KD);
      this.targetHistory.unshift(target.slice());
      this.targetHistory.pop();
      const position = this.jointPosition();
      const velocity = this.jointVelocity();
      const delayed = this.targetHistory[this.latency].map((value, joint) => {
        const limited = clamp(value, this.lower[joint], this.upper[joint]);
        const lowest = position[joint] + (-TORQUE_LIMIT + this.appliedKd[joint] * velocity[joint]) / this.appliedKp[joint];
        const highest = position[joint] + (TORQUE_LIMIT + this.appliedKd[joint] * velocity[joint]) / this.appliedKp[joint];
        return clamp(Math.min(Math.max(limited, lowest), highest), this.lower[joint], this.upper[joint]);
      });
      this.physicsStep(this.actuatorTorque(delayed));
      this.updateAccelerometer();
      this.lastSentTarget = target.map((value, joint) => clamp(value, this.lower[joint], this.upper[joint]));
    }
    this.stepCount += 1;
    this.time = this.stepCount * DECIMATION * ACTUATOR_DT;
    this.pushBalancerObservation(stateDuringStep === STATE_BALANCE ? this.balancerAction : this.warmAction());
    this.stateTime += 0.02;
    this.timeSinceSwitch += 0.02;
    this.stepsSinceReset += 1;
    if (returnRequested) {
      this.state = STATE_HANDOVER;
      this.stateTime = 0;
      this.timeSinceSwitch = 0;
      this.returns += 1;
      this.walkerHistory = null;
      this.walkerLastAction = new Float32Array(24);
    } else if (this.state === STATE_HANDOVER && this.stateTime >= HANDOVER_S - 1e-6) {
      this.state = STATE_WALK;
      this.stateTime = 0;
    }
    this.pushWalkerObservation();
    this.contacts = this.contactSummary();
    this.pushSelectorFrame();
  }
}
